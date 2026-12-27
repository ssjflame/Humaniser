"""Bounded text sections and checks for changes to literal details."""
import re

# Conservative for ordinary English under the launcher's 2,048-token context.
MAX_BYTES = 2100
CITATION = r'\[\d+(?:\s*[,–-]\s*\d+)*\]|https?://[^\s)>\]]+'
QUOTE = r'“([^”\n]+)”|(?<!\w)"([^"\n]+)"'
NUMBER = r'(?<![\w\[])\d+(?:[.,]\d+)*(?:\s?%)?(?![\w\]])'
LIST_LABEL = re.compile(r'(^[ \t]*|\b(?:either|or|and)\s+)([1-9]\d?)\)(?=\s)', re.M | re.I)
IDENTIFIER = r'\b[A-Z][A-Z0-9]*\d+[A-Z0-9]*\b'
UK_US = [('colour', 'color'), ('colours', 'colors'), ('favour', 'favor'),
         ('behaviour', 'behavior'), ('centre', 'center'), ('organise', 'organize'),
         ('recognise', 'recognize'), ('analysed', 'analyzed')]


def size(text):
    return len(text.encode('utf-8'))


def pack(parts, separator):
    current = ''
    for part in parts:
        joined = separator.join(filter(None, (current, part)))
        if current and size(joined) > MAX_BYTES:
            yield current
            current = part
        else:
            current = joined
    if current:
        yield current


def bounded_parts(paragraph):
    if size(paragraph) <= MAX_BYTES:
        yield paragraph
        return
    sentences = re.split(r'(?<=[.!?])\s+', paragraph)
    for section in pack(sentences, ' '):
        if size(section) <= MAX_BYTES:
            yield section
        else:
            for piece in pack(section.split(), ' '):
                if size(piece) > MAX_BYTES:
                    raise ValueError('One unbroken word or URL is too long for low-memory mode.')
                yield piece


def literal_checks(original, rewritten):
    for label, pattern in [('citation/link', CITATION), ('number', NUMBER),
                           ('identifier', IDENTIFIER)]:
        if label == 'number':
            before = set(re.findall(pattern, LIST_LABEL.sub(r'\1', original)))
            after = set(re.findall(pattern, LIST_LABEL.sub(r'\1', rewritten)))
        else:
            before = set(re.findall(pattern, original))
            after = set(re.findall(pattern, rewritten))
        missing = before - after
        if missing:
            yield f'Missing {label}: {", ".join(sorted(missing))}'
        if label == 'number' and after - before:
            yield f'New number: {", ".join(sorted(after - before))}'
    for first, second in dict.fromkeys(re.findall(QUOTE, original)):
        quote = first or second
        if quote not in rewritten:
            yield f'Quote wording changed or missing: {quote}'
    for uk, us in UK_US:
        if (re.search(rf'\b{uk}\b', original, re.I)
                and not re.search(rf'\b{us}\b', original, re.I)
                and re.search(rf'\b{us}\b', rewritten, re.I)):
            yield f'Check British spelling: {uk} → {us}'
