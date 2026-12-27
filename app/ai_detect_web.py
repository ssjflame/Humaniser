"""Humaniser's local web server."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import secrets
import shutil
import signal
from socketserver import TCPServer
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

import ai_detect_core as core
import artifacts
import similarity
import writer
from fidelity import literal_checks

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT.parent / 'outputs' if ROOT.name == 'app' else ROOT / 'outputs'
PORT_LIMIT = 65535
WORD_LIMIT = 3500
BODY_LIMIT = 250_000
REFERENCE_LIMIT = 25_000
TARGETS = {'strong': ('flagged',), 'weaker': ('review',), 'disputed': ('disputed',),
           'all': ('flagged', 'review', 'disputed')}
OLLAMA_PORT = 11434
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
CHILDREN = set()
CHILD_LOCK = threading.Lock()
STOPPING = threading.Event()


def save_output(text, enabled):
    if not enabled:
        return None
    OUTPUTS.mkdir(exist_ok=True)
    name = f'rewrite-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}.txt'
    path = OUTPUTS / name
    with path.open('x', encoding='utf-8') as stream:
        stream.write(text.rstrip() + '\n')
    return name


def terminate_child(child):
    if child.poll() is None:
        try:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=5)
            else:
                os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=6)
        except subprocess.TimeoutExpired:
            try:
                if os.name == 'nt':
                    child.kill()
                else:
                    os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


@contextmanager
def child_process(command, **kwargs):
    with CHILD_LOCK:
        if STOPPING.is_set():
            raise RuntimeError('Humaniser is closing.')
        flags = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}
        child = subprocess.Popen(command, **flags, **kwargs)
        CHILDREN.add(child)
    try:
        yield child
    finally:
        terminate_child(child)
        with CHILD_LOCK:
            CHILDREN.discard(child)


def checked_process(command, text, timeout, env=None):
    child_env = {**(os.environ if env is None else env), 'PYTHONIOENCODING': 'utf-8'}
    with child_process(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, encoding='utf-8', env=child_env, cwd=ROOT) as child:
        stdout, stderr = child.communicate(text, timeout=timeout)
    if child.returncode:
        errors = [line.strip() for line in stderr.splitlines() if line.strip()]
        raise RuntimeError('\n'.join(errors[-5:]) or 'The local process failed.')
    return stdout, stderr


def scan_local(text):
    writer.check_cancel()
    # No time limit: long drafts on a busy machine can legitimately take many minutes.
    stdout, _ = checked_process([sys.executable, '-B', str(ROOT / 'ai_detect_core.py')], text, None)
    writer.check_cancel()
    return json.loads(stdout)


def ollama_ready():
    try:
        with OPENER.open(f'http://127.0.0.1:{OLLAMA_PORT}/api/version', timeout=.6) as response:
            return bool(json.load(response).get('version'))
    except (OSError, ValueError):
        return False


@contextmanager
def ollama_session():
    if ollama_ready():
        yield
        return
    binary = shutil.which('ollama')
    if not binary:
        candidates = [Path('/opt/homebrew/bin/ollama'), Path('/usr/local/bin/ollama'),
                      Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs' / 'Ollama' / 'ollama.exe']
        binary = next((str(path) for path in candidates if path.is_file()), None)
    if not binary:
        raise RuntimeError('Ollama is not installed or not on PATH. See the setup instructions.')
    env = {**os.environ, 'OLLAMA_HOST': f'127.0.0.1:{OLLAMA_PORT}', 'OLLAMA_NO_CLOUD': '1',
           'OLLAMA_FLASH_ATTENTION': '1', 'OLLAMA_KV_CACHE_TYPE': 'q8_0', 'OLLAMA_NUM_PARALLEL': '1'}
    with child_process([binary, 'serve'], env=env, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
        deadline = time.monotonic() + 12
        while not ollama_ready():
            if server.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('Ollama did not start on the local port.')
            time.sleep(.15)
        yield


def revise_flagged(scan_result, round_number, update, style, targets):
    remaining = sum(p['status'] in targets for p in scan_result['passages'])
    total = remaining
    def revise(text):
        nonlocal remaining
        update(f'Round {round_number}/{core.MAX_ROUNDS} · passage {total - remaining + 1}/{total}')
        remaining -= 1
        result = writer.rewrite_chunk(text, style, 0 if remaining == 0 else '2m')
        issues = list(literal_checks(text, result))
        ratio = len(result.split()) / len(text.split())
        if not .65 <= ratio <= 1.5:
            issues.append('the word count changed substantially')
        return result, issues
    with ollama_session():
        return core.replace_flagged(scan_result, revise, targets)


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.job = None
        self.last_scan = None  # (sha256 of exact text, scan result)
        self.meta = {}

    def remember_scan(self, text, scan):
        self.last_scan = (hashlib.sha256(text.encode('utf-8')).hexdigest(), scan)

    def cached_scan(self, text):
        if self.last_scan and self.last_scan[0] == hashlib.sha256(text.encode('utf-8')).hexdigest():
            return self.last_scan[1]
        return None

    def start(self, action, text, style, target, reference, autosave, target_words):
        with self.lock:
            if self.job and self.job['state'] == 'running':
                return None
            uid = secrets.token_urlsafe(18)
            writer.CANCEL.clear()
            self.job = {'id': uid, 'state': 'running', 'message': 'Starting local models…'}
            self.meta = {'action': action, 'style': style, 'text': text, 'started': time.time() * 1000}
        threading.Thread(target=self.run, args=(action, text, style, target, reference, autosave, target_words), daemon=True).start()
        return uid

    def cancel(self, uid):
        """Stop the running job: cut Ollama, kill the scan process. The worker then marks it cancelled."""
        with self.lock:
            if not self.job or self.job['id'] != uid or self.job['state'] != 'running':
                return False
            self.job['message'] = 'Stopping…'
        writer.cancel_active()
        with CHILD_LOCK:
            children = list(CHILDREN)
        for child in children:
            threading.Thread(target=terminate_child, args=(child,), daemon=True).start()
        return True

    def lookup(self, uid):
        with self.lock:
            return self.job.copy() if self.job and uid == self.job['id'] else None

    def current(self):
        """The running job with what started it, so a refreshed page can resume polling."""
        with self.lock:
            if self.job and self.job['state'] == 'running':
                return {**self.job, **self.meta}
            return None

    def update(self, **details):
        with self.lock:
            self.job.update(details)

    def run(self, action, text, style, target, reference, autosave, target_words):
        def update(message):
            self.update(message=message)
        try:
            if action == 'scan':
                update('Scoring passages with Desklib and tropa-mini…')
                result = {'scan': scan_local(text)}
                self.remember_scan(text, result['scan'])
            elif action == 'rewrite':
                update('Rewriting locally in low-memory mode…')
                with ollama_session():
                    output, warnings = writer.rewrite(text, style, update, target_words)
                result = {'text': output, 'warnings': warnings, 'target_words': target_words}
            elif action == 'similarity':
                update('Comparing with your supplied reference…')
                result = {'similarity': similarity.compare(text, reference)}
            elif action == 'web':
                update(f'Searching {similarity.provider_name()} for sampled phrases…')
                result = {'web': similarity.web_compare(text)}
            else:
                known = self.cached_scan(text)
                update('Using your existing scan…' if known else 'Scanning the original before rewriting…')
                result = core.iterate(text, scan_local,
                                      lambda scan, n: revise_flagged(scan, n, update, style, TARGETS[target]),
                                      update, TARGETS[target], initial=known)
                self.remember_scan(result['text'], result['scan'])
            if autosave and (action == 'rewrite' or any(r['accepted'] for r in result.get('rounds', []))):
                try:
                    result['saved'] = save_output(result['text'], True)
                except OSError as exc:
                    result.setdefault('warnings', []).append(f'Could not save to outputs/: {exc}')
            if writer.CANCEL.is_set():
                raise writer.Cancelled()
            self.update(state='done', message='Complete', result=result)
        except writer.Cancelled:
            self.update(state='cancelled', message='Stopped.')
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            if writer.CANCEL.is_set():
                self.update(state='cancelled', message='Stopped.')
            else:
                self.update(state='error', message=str(error)[:900])
        except Exception:
            self.update(state='error', message='An unexpected local worker error occurred.')
            raise


class LocalServer(ThreadingHTTPServer):
    def __init__(self, address, handler):
        super().__init__(address, handler)
        self.jobs = Jobs()

    def server_bind(self):
        # The host is fixed to loopback; no reverse DNS lookup is needed.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def host_ok(self):
        return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

    def reply(self, status, body, kind='application/json; charset=utf-8'):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if not self.host_ok():
            self.reply(403, {'error': 'Open the exact local address printed by the launcher.'})
        elif self.path == '/':
            self.reply(200, (ROOT / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/api/info':
            from detect import MODELS
            self.reply(200, {'writer': writer.MODEL, 'styles': {key: data[0] for key, data in writer.STYLES.items()},
                             'search_provider': similarity.provider_name(),
                             'detectors_ready': all((folder / 'model.safetensors').is_file() for _, folder in MODELS.values())})
        elif self.path == '/api/jobs/current':
            self.reply(200, {'job': self.server.jobs.current()})
        elif self.path.startswith('/api/jobs/'):
            job = self.server.jobs.lookup(self.path.removeprefix('/api/jobs/'))
            self.reply(200 if job else 404, job or {'error': 'The Humaniser server restarted, so that job was lost. Your draft is safe; run it again.', 'lost': True})
        else:
            self.reply(404, {'error': 'Not found.'})

    def do_POST(self):
        origin = self.headers.get('Origin')
        if (not self.host_ok() or self.headers.get('X-Humaniser') != 'local' or
                origin not in (None, f'http://127.0.0.1:{self.server.server_port}')):
            self.reply(403, {'error': 'This endpoint only accepts local app requests.'})
            return
        cancel_path = self.path.removeprefix('/api/jobs/').removesuffix('/cancel')
        if self.path.startswith('/api/jobs/') and self.path.endswith('/cancel'):
            stopped = self.server.jobs.cancel(cancel_path)
            self.reply(202 if stopped else 404, {'stopping': True} if stopped else {'error': 'Nothing is running to stop.'})
            return
        if self.path == '/api/inspect':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= BODY_LIMIT or self.headers.get_content_type() != 'application/json':
                    raise ValueError('Request exceeds the local size limit or is not JSON.')
                data = json.loads(self.rfile.read(length))
                text = data.get('text') if isinstance(data, dict) else None
                if not isinstance(text, str):
                    raise ValueError('Expected text.')
            except ValueError as error:
                self.reply(400, {'error': str(error)})
                return
            found = artifacts.find(text)
            self.reply(200, {'artifacts': [{'text': item['text'], 'reason': item['reason']} for item in found],
                             'cleaned': artifacts.clean(text, found) if found else text})
            return
        if self.path != '/api/jobs':
            self.reply(404, {'error': 'Not found.'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= BODY_LIMIT or self.headers.get_content_type() != 'application/json':
                raise ValueError('Request exceeds the local size limit or is not JSON.')
            self.connection.settimeout(15)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError('Expected a JSON object.')
            action, text = data.get('action'), data.get('text')
            if action not in ('scan', 'rewrite', 'iterate', 'similarity', 'web') or not isinstance(text, str) or not text.strip():
                raise ValueError('Paste some text and choose an action.')
            if action == 'web' and data.get('online_consent') is not True:
                raise ValueError('Online consent is required to send sample phrases to the search provider.')
            style, target, reference = data.get('style', 'natural'), data.get('target', 'all'), data.get('reference', '')
            if not isinstance(style, str) or style not in writer.STYLES or not isinstance(target, str) or target not in TARGETS:
                raise ValueError('Choose a valid writing style and review scope.')
            if action == 'similarity' and (not isinstance(reference, str) or not reference.strip() or len(reference.split()) > REFERENCE_LIMIT):
                raise ValueError('Provide a reference of up to 25,000 words.')
            if len(text.split()) > WORD_LIMIT:
                raise ValueError(f'Please keep each run under {WORD_LIMIT:,} words.')
            target_words = data.get('target_words')
            if target_words is not None and (action != 'rewrite' or type(target_words) is not int or not 15 <= target_words <= WORD_LIMIT):
                raise ValueError('Target words must be a whole number from 15 to 3,500. Leave it blank for Auto.')
        except (ValueError, OSError) as error:
            self.reply(400, {'error': str(error)})
            return
        uid = self.server.jobs.start(action, text, style, target, reference, data.get('autosave') is True, target_words)
        self.reply(202 if uid else 409, {'id': uid} if uid else {'error': 'A local job is already running.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8184)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.port <= PORT_LIMIT:
        parser.error('port is out of range')
    try:
        server = LocalServer(('127.0.0.1', args.port), Handler)
    except OSError:
        if not args.open or args.port == 0:
            raise
        server = LocalServer(('127.0.0.1', 0), Handler)
    with server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'Humaniser: {url}\nKeep this Terminal window open. Press Control+C to stop.', flush=True)
        if args.open:
            webbrowser.open(url)
        def stop(_signal, _frame):
            raise KeyboardInterrupt
        for sig in (getattr(signal, 'SIGHUP', None), signal.SIGTERM):
            if sig is None:
                continue
            signal.signal(sig, stop)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with CHILD_LOCK:
                STOPPING.set()
                active = list(CHILDREN)
            for child in reversed(active):
                terminate_child(child)


if __name__ == '__main__':
    main()
