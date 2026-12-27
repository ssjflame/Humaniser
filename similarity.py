"""Local exact overlap against a supplied reference, not a plagiarism verdict."""
import re

MIN_MATCH_WORDS = 8
TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def compare(draft, reference):
    matches = list(TOKEN.finditer(draft))
    draft_words = [m[0].lower().replace('’', "'") for m in matches]
    ref_words = [m[0].lower().replace('’', "'") for m in TOKEN.finditer(reference)]
    n = MIN_MATCH_WORDS
    sources = {tuple(ref_words[i:i+n]) for i in range(len(ref_words)-n+1)}
    ranges = []
    for i in range(len(draft_words)-n+1):
        if tuple(draft_words[i:i+n]) in sources:
            if ranges and i < ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], i+n)
            else:
                ranges.append((i, i+n))
    output = []
    end = matched = 0
    for start_word, end_word in ranges:
        start, stop = matches[start_word].start(), matches[end_word-1].end()
        output.extend(({'match': False, 'text': draft[end:start]}, {'match': True, 'text': draft[start:stop]}))
        end = stop
        matched += end_word-start_word
    output.append({'match': False, 'text': draft[end:]})
    return {'words': len(matches), 'matched_words': matched, 'matches': len(ranges),
            'percent': round(100 * matched / len(matches), 1) if matches else 0,
            'minimum': n, 'parts': output}
