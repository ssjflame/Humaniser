"""Passage scoring and bounded local rewrite comparisons."""
import gc
import json
import math
import re
import sys

MIN_WORDS = 25
MAX_WORDS = 100
REVIEW_THRESHOLD = 0.5
# tropa-mini's model card rounds the publisher's conservative cutoff to 0.976.
# Its benchmark false-positive rate is not validated for our shorter passages.
TROPA_STRONG_THRESHOLD = 0.976
MAX_ROUNDS = 2


def passages(text):
    bounds = []
    end = 0
    for delimiter in [*re.finditer(r'\n[ \t]*\n+', text), None]:
        stop = delimiter.start() if delimiter else len(text)
        tokens = list(re.finditer(r'\S+', text[end:stop]))
        if tokens:
            groups = math.ceil(len(tokens) / MAX_WORDS)
            stride = math.ceil(len(tokens) / groups)
            for i in range(0, len(tokens), stride):
                j = min(i + stride, len(tokens))
                bounds.append((end + tokens[i].start(), end + tokens[j - 1].end(), j - i))
        end = delimiter.end() if delimiter else stop
    parts = []
    previous = 0
    for start, end, count in bounds:
        parts.append({'gap': text[previous:start], 'text': text[start:end], 'words': count})
        previous = end
    if parts:
        parts[-1]['after'] = text[previous:]
    return parts


def summarize(parts, desklib, tropa):
    labels = ('Human', 'Likely AI-generated', 'Likely AI-edited', 'Likely humanized AI')
    rows = []
    counts = dict.fromkeys(('flagged', 'review', 'disputed', 'clear', 'short'), 0)
    for part, desk, classes in zip(parts, desklib, tropa, strict=True):
        other = None if classes is None else 1 - classes[0]
        if desk is None or other is None:
            status, label = 'short', 'Too short to score'
        elif desk >= REVIEW_THRESHOLD and other >= TROPA_STRONG_THRESHOLD:
            strongest = max(range(4), key=classes.__getitem__)
            status, label = 'flagged', labels[strongest] if strongest else 'Likely AI-related · type uncertain'
        elif desk >= REVIEW_THRESHOLD and other >= REVIEW_THRESHOLD:
            status, label = 'review', 'Both show a signal · below strong cutoff'
        elif desk >= REVIEW_THRESHOLD or other >= REVIEW_THRESHOLD:
            status, label = 'disputed', 'Models disagree'
        else:
            status, label = 'clear', 'Not flagged'
        counts[status] += part['words']
        rows.append({**part, 'status': status, 'label': label,
                     'desklib': desk, 'tropa': other, 'classes': classes})
    words = sum(counts.values())
    return {'words': words, 'counts': counts, 'passages': rows,
            'percent_flagged': round(100 * counts['flagged'] / words, 1) if words else 0,
            'percent_review': round(100 * counts['review'] / words, 1) if words else 0,
            'percent_disputed': round(100 * counts['disputed'] / words, 1) if words else 0,
            'percent_unscored': round(100 * counts['short'] / words, 1) if words else 0}


def weighted(chunks):
    total = sum(tokens for _, tokens, _ in chunks)
    if not total:
        return None, None
    score = sum(value * tokens for value, tokens, _ in chunks) / total
    classes = chunks[0][2]
    if classes is not None:
        classes = [sum(row[i] * tokens for _, tokens, row in chunks) / total for i in range(len(classes))]
    return score, classes


def scan(text):
    from detect import MODELS, score_documents
    parts = passages(text)
    indices = [i for i, part in enumerate(parts) if part['words'] >= MIN_WORDS]
    scores = {kind: [None] * len(parts) for kind in MODELS}
    if indices:
        inputs = [parts[i]['text'] for i in indices]
        for kind, (_, folder) in MODELS.items():
            for index, chunks in zip(indices, score_documents(inputs, folder, kind), strict=True):
                value, classes = weighted(chunks)
                scores[kind][index] = classes if kind == 'tropa' else value
            gc.collect()
    return summarize(parts, scores['desklib'], scores['tropa'])


def replace_flagged(scan_result, rewriter, targets=('flagged',)):
    pieces, warnings = [], []
    accepted = 0
    for index, part in enumerate(scan_result['passages'], 1):
        value = part['text']
        if part['status'] in targets:
            candidate, issues = rewriter(value)
            if issues:
                warnings.extend(f'Passage {index} kept unchanged: {issue}' for issue in issues)
            elif candidate.strip() and candidate.strip() != value:
                value = candidate.strip()
                accepted += 1
        pieces.extend((part['gap'], value, part.get('after', '')))
    return ''.join(pieces), accepted, warnings


def iterate(original, scanner, revise, progress=lambda message: None, targets=('flagged',), initial=None):
    text = original
    before = current = initial if initial is not None else scanner(text)
    rounds, warnings = [], []
    before_coverage = coverage(before)
    for number in range(1, MAX_ROUNDS + 1):
        if not any(p['status'] in targets for p in current['passages']):
            break
        progress(f'Round {number}/{MAX_ROUNDS} · rewriting flagged passages')
        candidate, changed, issues = revise(current, number)
        warnings.extend(issues)
        if not changed:
            break
        progress(f'Round {number}/{MAX_ROUNDS} · rescanning candidate')
        after = scanner(candidate)
        accepted = (after['percent_unscored'] <= current['percent_unscored'] and
                    after['percent_flagged'] <= current['percent_flagged'] and coverage(after) < coverage(current))
        rounds.append({'number': number, 'changed': changed, 'accepted': accepted,
                       'flagged': after['percent_flagged'], 'disputed': after['percent_disputed']})
        if not accepted:
            break
        text, current = candidate, after
    return {'text': text, 'scan': current, 'before': before_coverage, 'after': coverage(current),
            'rounds': rounds, 'warnings': warnings}


def coverage(result):
    if 'counts' in result and result['words']:
        return 100 * sum(result['counts'][key] for key in ('flagged', 'review', 'disputed')) / result['words']
    return sum(result.get(key, 0) for key in ('percent_flagged', 'percent_review', 'percent_disputed'))


if __name__ == '__main__':
    json.dump(scan(sys.stdin.read()), sys.stdout, ensure_ascii=False, allow_nan=False)
