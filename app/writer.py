"""Low-memory, portable Ollama client with named writing styles."""
import http.client
import json
import re
import socket
import threading
from urllib.parse import urlsplit

from fidelity import bounded_parts, literal_checks, pack

MODEL = 'hf.co/jialinyyzz/humanizer-GGUF:Q4_K_M'
BASE = 'http://127.0.0.1:11434'
CANCEL = threading.Event()
_ACTIVE = set()
_ACTIVE_LOCK = threading.Lock()


class Cancelled(Exception):
    """The user pressed Stop."""


def check_cancel():
    if CANCEL.is_set():
        raise Cancelled()


def cancel_active():
    """Stop now: flag the job and close any open Ollama socket (Ollama then stops generating)."""
    CANCEL.set()
    with _ACTIVE_LOCK:
        sockets = list(_ACTIVE)
    for sock in sockets:
        try:
            sock.shutdown(socket.SHUT_RDWR)  # wakes a blocked read on macOS/Linux
        except OSError:
            pass
        try:
            # Windows only aborts a blocked read when the handle itself is closed. detach() leaves
            # the socket object holding -1, so the reader fails cleanly instead of reusing the fd.
            socket.socket(fileno=sock.detach()).close()
        except (OSError, ValueError):
            pass


STYLES = {
    'natural': ('Natural', ''),
    'casual': ('Casual', 'Use a relaxed, conversational tone with natural contractions. Avoid forced slang.'),
    'formal': ('Formal', 'Use a formal, measured register with complete sentences and restrained vocabulary. Avoid slang and contractions.'),
    'academic': ('Academic', 'Use precise academic prose, retain qualifiers and citations, and keep terminology consistent. Do not invent sources.'),
    'concise': ('Concise', 'Make the wording concise and direct. Remove repetition but retain every substantive claim.'),
    'plain': ('Plain English', 'Use plain English and short, direct sentences. Retain necessary technical terms rather than changing their meaning.'),
}
INSTRUCTION = '''Rewrite the text below so it reads like a person wrote it, not a language model.

Reorganize it as you see fit. Vary sentence length on purpose. Cut hedging,
throat-clearing, and any sentence that only announces what comes next.
Prefer the concrete word over the abstract one. It is fine to sound uneven.

Every fact, number, unit, date, name and quotation must survive unchanged.'''


def payload(text, style, keep_alive, target_words=None):
    _, guidance = STYLES[style]
    instruction = INSTRUCTION
    if guidance:
        instruction = ('Rewrite the text below using the requested writing style. '
                       'Preserve facts, numbers, units, dates, names, quotes, citations and meaningful qualifiers. '
                       'Return only the rewritten text.\n\n' + guidance)
    instruction += ('\n\nUse British English spelling and vocabulary (e.g. colour, centre, organise). '
                    'Do not change the spelling of proper names, source titles, or direct quotations.')
    if target_words is not None:
        instruction += (f'\n\nAim for about {target_words} words in the rewrite. '
                        'Compress repetitive wording or explain existing points more fully. '
                        'Do not invent facts, citations, or examples to reach the length.')
    return {'model': MODEL, 'raw': True, 'stream': True, 'keep_alive': keep_alive,
            'prompt': instruction + '\n\n' + text.strip() + '\n\n### Rewritten:\n\n',
            'options': {'num_ctx': 2048, 'num_batch': 128, 'num_predict': 1200, 'temperature': 1,
                        'top_p': .95, 'top_k': 0, 'min_p': 0, 'repeat_penalty': 1}}


def read_stream(events):
    chunks = []
    for raw in events:
        if not raw.strip():
            continue
        data = json.loads(raw)
        if data.get('error'):
            raise RuntimeError(data['error'])
        chunks.append(data.get('response', ''))
        if data.get('done'):
            if data.get('done_reason') == 'length':
                raise RuntimeError('Rewrite hit the section token limit. Try a shorter input.')
            result = ''.join(chunks).strip()
            if not result:
                raise RuntimeError('Ollama returned an empty rewrite.')
            return result
    raise RuntimeError('Ollama stream ended before completion.')


def rewrite_chunk(text, style, keep_alive=0, target_words=None):
    """Run one generation in a helper thread so Stop returns at once on every OS."""
    check_cancel()
    box, finished = {}, threading.Event()
    def work():
        try:
            box['value'] = _generate(text, style, keep_alive, target_words)
        except BaseException as error:  # handed back to the job thread below
            box['error'] = error
        finally:
            finished.set()
    threading.Thread(target=work, daemon=True).start()
    while not finished.wait(.2):
        if CANCEL.is_set():
            raise Cancelled()
    if 'error' in box:
        raise box['error']
    return box['value']


def _generate(text, style, keep_alive, target_words):
    check_cancel()
    address = urlsplit(BASE)
    # No time limit: under memory pressure the first token can take minutes to arrive.
    # A raw connection (not urllib) so Stop can shut the socket from another thread.
    connection = http.client.HTTPConnection(address.hostname or '127.0.0.1', address.port)
    sock = None
    try:
        connection.connect()
        # Hold the socket itself: http.client may hand it to the response object later.
        sock = connection.sock
        with _ACTIVE_LOCK:
            _ACTIVE.add(sock)
        check_cancel()
        connection.request('POST', '/api/generate',
                           json.dumps(payload(text, style, keep_alive, target_words)).encode('utf-8'),
                           {'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status == 404:
            raise RuntimeError(f'Rewrite model missing. Run `ollama pull {MODEL}` or setup again.')
        if response.status >= 400:
            raise RuntimeError(f'Ollama returned HTTP {response.status}: {response.read(300).decode("utf-8", "replace")}')
        return read_stream(response)
    except Cancelled:
        raise
    except Exception as error:
        if CANCEL.is_set():
            raise Cancelled() from error
        raise
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE.discard(sock)
        connection.close()


def allocate_words(sections, target_words):
    if target_words is None:
        return [None] * len(sections)
    weights = [len(section.split()) for section in sections]
    if target_words < len(weights):
        raise ValueError('This target is smaller than the number of sections. Rewrite a shorter draft.')
    remaining, total = target_words, sum(weights)
    result = []
    for idx, weight in enumerate(weights):
        budget = min(remaining - (len(weights) - idx - 1), max(1, round(weight * remaining / total)))
        result.append(budget)
        remaining -= budget
        total -= weight
    if max(result, default=0) > 650:
        raise ValueError('The target is too large for one low-memory section. Try a smaller target or split the draft manually.')
    return result


def rewrite(text, style, progress, target_words=None):
    sections = list(pack((part for paragraph in re.split(r'\n[ \t]*\n+', text.strip())
                          for part in bounded_parts(paragraph)), '\n\n'))
    rewrites, warnings = [], []
    for i, (section, budget) in enumerate(zip(sections, allocate_words(sections, target_words), strict=True), 1):
        check_cancel()
        progress(f'Rewriting section {i}/{len(sections)} · {STYLES[style][0]}')
        candidate = rewrite_chunk(section, style, 0 if i == len(sections) else '2m', budget)
        rewrites.append(candidate)
        warnings.extend(f'Section {i}: {item}' for item in literal_checks(section, candidate))
    return '\n\n'.join(rewrites), warnings
