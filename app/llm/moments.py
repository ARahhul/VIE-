"""Moments named in the AI's text ("at 11.0 seconds", "from 3.2 s to 5 s").

The time fields of a claim are plain numbers, easy to move to another
timeline. A moment inside a sentence is not, and a reader would look for it at
the wrong place in the clip. The prompt asks the model to leave them out; this
takes care of the ones that slip in. Durations ("for 3 s", "2 s before") are
not moments and stay as they are.
"""

import re
from collections.abc import Callable

_NUMBER = r"\d+(?:\.\d+)?"
_UNIT = r"(?:seconds?|secs?|s)\b"
_MOMENT = re.compile(
    rf"\b(?P<lead>(?:at|by|until|till|from|between|around|near|since)\s+(?:(?:about|around|approximately|roughly)\s+)?(?:t\s*=\s*)?|t\s*=\s*)"
    rf"(?P<a>{_NUMBER})(?:\s*(?:{_UNIT})?(?P<join>\s*[-–]\s*|\s+(?:to|and|until)\s+)(?P<b>{_NUMBER}))?\s*{_UNIT}"
    r"(?:\s+(?:into|of|in)\s+(?:the|this)\s+(?:clip|video|footage|part|window|recording))?"
    r"(?!\s+(?:before|after|later|earlier|prior|of|long|away|ahead|behind|apart|gap)\b)",
    re.IGNORECASE,
)
# "Shortens the gap by 2 s" is a duration after all.
_CHANGES_BY = re.compile(
    r"\b(?:reduc|shrink|shrank|shorten|narrow|clos|extend|increas|decreas|drop|grow|grew|delay|lengthen|widen)\w*(?:\s+\w+){0,2}\s*$",
    re.IGNORECASE,
)


def _replace(text: str, said: Callable[[float], str | None], unit: str) -> str:
    def moment(m: re.Match) -> str:
        if m["lead"].lower().startswith("by") and _CHANGES_BY.search(text[: m.start()]):
            return m[0]
        a, b = said(float(m["a"])), said(float(m["b"])) if m["b"] else None
        if a is None or (m["b"] and b is None):
            return m[0]
        lead = re.sub(r"t\s*=\s*$", "" if m["lead"].lower().lstrip()[0] != "t" else "at ", m["lead"], flags=re.IGNORECASE)
        return f"{lead}{a}{m['join'] + b if b else ''}{unit}"

    return _MOMENT.sub(moment, text)


def shift_moments(text: str, offset: float, length: float | None = None) -> str:
    """Moments counted from the start of a video part, counted from the start
    of the whole window instead. Those later than the part is long were
    already counted from there."""

    def said(t: float) -> str | None:
        return f"{t + offset:.1f}" if length is None or t <= length + 1 else None

    return _replace(text, said, " s") if text and offset else text


def moments_on_clock(text: str, offset: float, clock: Callable[[float], str]) -> str:
    """Moments counted from the start of the window, as the time a video player shows."""
    return _replace(text, lambda t: clock(t + offset), "") if text else text
