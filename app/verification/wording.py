"""Takes judgement out of the AI's text.

The report describes what happened and never says who was at fault. The
prompt asks for that, and this makes sure of it: wording that can be said
neutrally is reworded, and a sentence that can only judge is removed. How
many were removed is counted, so the report can say so.
"""

import re

_ADJECTIVE = r"(?:reckless|careless|negligent|irresponsible|aggressive|dangerous)"
_ADVERB = re.compile(rf"\s*\b{_ADJECTIVE}ly\b", re.IGNORECASE)
_ARTICLE_ADJECTIVE = re.compile(rf"\b(an?)\s+{_ADJECTIVE},?\s+(\w)", re.IGNORECASE)
_BARE_ADJECTIVE = re.compile(rf"\b{_ADJECTIVE}\s+(?=\w)", re.IGNORECASE)

_MANNER = re.compile(rf"\s+in an?\s+(?:very\s+)?{_ADJECTIVE}\s+(?:manner|way|fashion)\b", re.IGNORECASE)

_ACCIDENT = r"(?:accident|collision|crash|incident|impact)"
_REWORD = [
    (re.compile(r"\bfailed to\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bfails to\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bfail to\b", re.IGNORECASE), "do not"),
    (re.compile(r",?\s+(?:and\s+|while\s+)?failing to\b", re.IGNORECASE), " and does not"),
    # "..., causing a collision" says one led to the other; "a collision follows" says what was seen.
    (
        re.compile(
            rf",?\s+(?:thereby\s+|thus\s+)?(?:causing|resulting in|leading to|which (?:causes|caused|results in|resulted in|leads to|led to))"
            rf"\s+(an?|the)\s+((?:[\w-]+\s+)?{_ACCIDENT})\b",
            re.IGNORECASE,
        ),
        r", and \1 \2 follows",
    ),
    # "The lane change led to a collision." Only for events: "after the SUV" would make no sense.
    (
        re.compile(
            rf"^(\W*)(\w)(.*?),?\s+(?:results? in|resulted in|leads? to|led to)\s+(an?|the)\s+((?:[\w-]+\s+)?{_ACCIDENT})\b",
            re.IGNORECASE,
        ),
        lambda m: f"{m.group(1)}After {m.group(2).lower()}{m.group(3)}, {m.group(4)} {m.group(5)} follows",
    ),
]

_JUDGING = re.compile(
    r"\bat[- ]fault\b|\bfault (?:of|for|lies|rests|is)\b|\b(?:his|her|their|its|whose|'s) (?:own )?fault\b"
    r"|\bblam(?:e|ed|es|ing)\b|\bliab(?:le|ility)\b|\bguilt(?:y)?\b|\bculpab\w*|\bnegligence\b"
    rf"|\bresponsib(?:le|ility) for (?:the|this|that|a|an) (?:[\w-]+\s+)?{_ACCIDENT}\b"
    r"|\bshould(?:n't| not)? have\b|\bcould(?:n't| not)? have (?:been )?(?:avoided|prevented)\b|\bavoidable\b|\bpreventable\b"
    # "The SUV was negligent." has nothing left once the word is gone.
    rf"|\b(?:is|are|was|were|be|been|being|seems?|seemed|appears?|appeared|looks?|looked)\s+(?:to be\s+)?(?:\w+\s+)?{_ADJECTIVE}\b(?!\s+\w)"
    r"|\bviolat\w*|\billegal\w*|\bunlawful\w*"
    rf"|\bcaus(?:e|es|ed|ing)\s+(?:of\s+)?(?:the|this|that|an?)\s+(?:[\w-]+\s+)?{_ACCIDENT}\b",
    re.IGNORECASE,
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(])")


def sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text.strip()) if s]


def _fit_article(m: re.Match) -> str:
    article, letter = m.group(1), m.group(2)
    fitting = "an" if letter.lower() in "aeiou" else "a"
    return f"{fitting.capitalize() if article[0].isupper() else fitting} {letter}"


def is_judging(text: str) -> bool:
    return bool(_JUDGING.search(text))


def neutral(text: str) -> tuple[str, int]:
    """(the text without judgement, number of sentences that had to go)."""
    kept, removed = [], 0
    for sentence in sentences(text or ""):
        for pattern, plain in _REWORD:
            sentence = pattern.sub(plain, sentence)
        sentence = _MANNER.sub("", sentence)
        if is_judging(sentence):
            removed += 1
            continue
        sentence = _ARTICLE_ADJECTIVE.sub(_fit_article, sentence)
        kept.append(_BARE_ADJECTIVE.sub("", _ADVERB.sub("", sentence)).strip())
    result = " ".join(kept)
    return result[:1].upper() + result[1:] if text[:1].isupper() else result, removed
