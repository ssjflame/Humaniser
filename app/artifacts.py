"""Spot chat prompts, AI planning notes and reply framing pasted in along with a draft.

Copying a whole message from a chat app can bring the original request, the model's
visible "thinking" notes and its "Here's your essay…" framing with it. These rules flag
whole paragraphs only, and the user always decides whether to remove them.
"""
import re

PARAGRAPH = re.compile(r'[^\n]*\S[^\n]*(?:\n[^\n]*\S[^\n]*)*')
WORK = r'(?:essay|words?|paragraphs?|story|report|article|text|letter|e-?mail|poem|summary|piece|speech|blog|post|assignment|dissertation|draft)'

# Planning notes: anywhere in the draft. Phrased about the act of writing, not the topic.
NOTES = [
    re.compile(r"^(?:now |so |okay,? |alright,? |next,? )?i'?m (?:weighing|sketching|drafting|outlining|mapping out|structuring|"
               r"considering whether|going over|working (?:out|through)|putting together|pulling together|piecing together|"
               r"settling on|deciding (?:how|whether|on))\b", re.I),
    re.compile(r"^(?:now |so |okay,? )?i'?m thinking (?:about|through) (?:how|whether) to\b", re.I),
    re.compile(r"^let me (?:draft|write|structure|outline|start (?:with|by)|think|plan|frame|map out)\b", re.I),
    re.compile(r"^i think i can (?:write|make|do|craft|produce)\b", re.I),
    re.compile(r"\b(?:the|this) user (?:wants|asked|is asking|requested|asked for) (?:me\b|an? |to (?:write|have|get|see)\b|\d)"
               r"|\b(?:the|this) user (?:seems|might be|may be|is likely|is probably|appears) (?:to be )?(?:testing|trying|asking|looking)\b"
               r"|\bnoting (?:that )?the user\b|\bthe user'?s (?:request|prompt|question)\b", re.I),
]
# The original request: first two paragraphs only, short, asking for a piece of writing.
REQUEST = re.compile(r"^(?:pls |please |can you |could you |would you |i want you to |i need you to |hey,? |hi,? )?"
                     r"(?:write|make|create|generate|draft|give|produce|rewrite|paraphrase|compose) (?:me |us )?"
                     r"(?:a|an|the|my|this|some|\d)", re.I)
# Assistant framing: first three or last two paragraphs only.
FRAMING = [
    re.compile(r'^(?:sure|okay|ok|certainly|of course|absolutely)[,!.]', re.I),
    re.compile(r"^(?:here(?:'s| is| are)|below is|below you'?ll find)\b.*\b" + WORK, re.I),
    re.compile(r"^i(?:'ve| have) (?:kept|written|drafted|argued|made|rewritten|put together|framed|aimed|gone with|tried)\b", re.I),
    re.compile(r"^(?:let me know|want me to|would you like|do you want me|hope this helps|i hope this|feel free to|if you'?d like)\b", re.I),
    re.compile(r"^it'?s (?:about|roughly|around|just under|just over) [\d,.]+k? words\b", re.I),
    re.compile(r'^(?:-{3,}|\*{3,}|_{3,})$'),
]


def find(text):
    paragraphs = list(PARAGRAPH.finditer(text))
    found = []
    leading = True  # still inside an unbroken run of chat text at the top
    for index, match in enumerate(paragraphs):
        body = match[0].strip()
        short = len(body.split()) <= 80
        top, bottom = index < 3 or leading, index >= len(paragraphs) - 2
        reason = None
        if any(rule.search(body) for rule in NOTES):
            reason = 'AI planning notes'
        elif (index < 2 or leading) and short and REQUEST.search(body) and re.search(r'\b' + WORK + r'\b', body, re.I):
            reason = 'Chat prompt'
        elif (top or bottom) and short and any(rule.search(body) for rule in FRAMING):
            reason = 'Chat reply framing'
        if reason:
            found.append({'start': match.start(), 'end': match.end(), 'text': body, 'reason': reason})
        else:
            leading = False
    # A separator only counts when it sits next to other flagged chat text.
    flagged = {item['start'] for item in found}
    def near_chat(item):
        if item['text'].strip('-*_'):
            return True
        position = next(i for i, m in enumerate(paragraphs) if m.start() == item['start'])
        return any(paragraphs[i].start() in flagged for i in (position - 1, position + 1)
                   if 0 <= i < len(paragraphs) and paragraphs[i].start() != item['start'])
    return [item for item in found if near_chat(item)]


def clean(text, found=None):
    found = find(text) if found is None else found
    pieces, position = [], 0
    for item in found:
        pieces.append(text[position:item['start']])
        position = item['end']
    pieces.append(text[position:])
    return re.sub(r'\n[ \t]*\n(?:[ \t]*\n)+', '\n\n', ''.join(pieces)).strip()
