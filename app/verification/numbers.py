"""Holds every speed and distance in the AI's text against what was measured.

A number has weight in a report, so one that nothing supports is worse than
none. A quoted value passes when any road user, the camera car or the rig's
distance sensor had it, give or take its own error, around the time the text
speaks of. The check doesn't try to work out whose number it is: it catches
invented numbers and leaves the rest to the reader, who sees the table.
"""

import re
from dataclasses import dataclass, field

from app.kinematics.ego import EgoMotionPoint
from app.kinematics.sensor_log import SensorSample
from app.kinematics.summary import summarize_motion

_NUMBER = r"(\d+(?:[.,]\d+)?)"
_RANGE = rf"{_NUMBER}(?:\s*(?:-|–|to|and)\s*{_NUMBER})?"
_SPEED_UNIT = (
    r"(km/h|kmh|kmph|kph|kilomet(?:er|re)s?\s+(?:per|an)\s+hour|mph|miles\s+(?:per|an)\s+hour"
    r"|m/s|mps|met(?:er|re)s?\s+per\s+second)"
)
_DISTANCE_UNIT = r"(met(?:er|re)s?|m|cm|centimet(?:er|re)s?|feet|foot|ft)"
_ERROR = r"(?:\s*(?:±|\+\s*/?\s*-)\s*\d+(?:[.,]\d+)?)?"
# A number right after "±" is an error, not a value; m/s² is an acceleration.
_NOT_AN_ERROR = r"(?<![\d.,±])(?<!±\s)(?<!-)(?<!-\s)"
_SPEED = re.compile(rf"{_NOT_AN_ERROR}{_RANGE}{_ERROR}\s*{_SPEED_UNIT}\b(?!\s*[\^²/])", re.IGNORECASE)
_DISTANCE = re.compile(rf"{_NOT_AN_ERROR}{_RANGE}{_ERROR}[\s-]*{_DISTANCE_UNIT}\b(?!\s*[\^²/])(?!\s+per\b)", re.IGNORECASE)
# Words that make clear a speed is meant against the camera car, not over the road.
_RELATIVE = re.compile(r"\b(?:relative|clos(?:es|ed|ing|er)|approach\w*|against the|compared|than the|gap|away from)\b", re.IGNORECASE)

# "A 40 km/h sign" is something seen, not something measured.
_ON_A_SIGN = re.compile(r"\b(?:limit|signs?|zone|signpost\w*)\b", re.IGNORECASE)
SIGN_WITHIN_CHARS = 30

TIME_SLACK_S = 1.0
MIN_SPEED_TOLERANCE_MPS = 1.0
# The model has the measured values in front of it, so a faithful quote is
# close to one of them. An unsure reading must not vouch for just any number.
QUOTE_SHARE = 0.25
QUOTE_SLACK_MPS = 2.0
DISTANCE_TOLERANCE = 0.4  # sizes in the picture give a distance to about a third
MIN_DISTANCE_TOLERANCE_M = 0.3


def _to_mps(value: float, unit: str) -> float:
    unit = unit.lower()
    if unit.startswith(("km", "kph", "kilo")):
        return value / 3.6
    return value * 0.44704 if unit.startswith(("mph", "mile")) else value


def _to_m(value: float, unit: str) -> float:
    unit = unit.lower()
    if unit.startswith(("cm", "centi")):
        return value / 100
    return value * 0.3048 if unit.startswith("f") else value


def _tolerance(speed: float, error: float) -> float:
    return max(min(error, max(QUOTE_SHARE * speed, QUOTE_SLACK_MPS)), MIN_SPEED_TOLERANCE_MPS)


@dataclass
class Measured:
    """Everything the AI's numbers may refer to, on the timeline of its claims."""

    points: list[dict] = field(default_factory=list)  # the rows of kinematics.json
    ego: list[EgoMotionPoint] = field(default_factory=list)
    distances: list[SensorSample] = field(default_factory=list)  # samples that have a depth_m
    speeds_usable: bool = True  # False when the sensor log contradicts the video

    def _speeds(self, start: float, end: float, over_the_road: bool) -> list[tuple[float, float]]:
        """(speed, how far off it may be) of everything measured in that time."""
        method = "fused" if over_the_road else "vision-only"
        found = [
            (p["speed_mps"], p.get("error_mps") or p.get("error_margin", 0.35) * p["speed_mps"])
            for p in self.points
            if p["method"] == method and start <= p["t"] <= end
        ]
        found += [
            (m.typical_mps, m.error_mps or 0.35 * m.typical_mps)
            for m in summarize_motion(self.points).values()
            if m.method == method
        ]
        if over_the_road:
            found += [(p.speed_mps, 0.05 * p.speed_mps) for p in self.ego if start <= p.t <= end]
        return found

    def _distances(self, start: float, end: float) -> list[float]:
        found = [p["distance_m"] for p in self.points if p.get("distance_m") and start <= p["t"] <= end]
        return found + [s.depth_m for s in self.distances if start <= s.t <= end]


@dataclass
class Problem:
    text: str  # the number as written
    span: tuple[int, int]
    reason: str


def _values(m: re.Match, convert) -> list[float]:
    unit = m.group(3)
    return [convert(float(v.replace(",", ".")), unit) for v in m.group(1, 2) if v]


def check_numbers(text: str, measured: Measured, start_s: float, end_s: float) -> list[Problem]:
    """The speeds and distances in text that nothing measured between start_s
    and end_s supports."""
    start, end = start_s - TIME_SLACK_S, end_s + TIME_SLACK_S
    problems = []
    for m in _SPEED.finditer(text or ""):
        quoted = " ".join(m.group(0).split())
        if _ON_A_SIGN.search(text[max(0, m.start() - SIGN_WITHIN_CHARS) : m.end() + SIGN_WITHIN_CHARS]):
            continue
        if not measured.speeds_usable:
            problems.append(Problem(quoted, m.span(), f"{quoted} rests on a sensor log that contradicts the video"))
            continue

        def known(value: float, over_the_road: bool) -> bool:
            return any(
                abs(value - speed) <= _tolerance(speed, error)
                for speed, error in measured._speeds(start, end, over_the_road)
            )

        values = _values(m, _to_mps)
        if all(known(v, True) for v in values):
            continue
        if all(known(v, True) or known(v, False) for v in values):
            if not _RELATIVE.search(text):
                problems.append(
                    Problem(quoted, m.span(), f"{quoted} is a speed against the camera car, not over the road")
                )
            continue
        problems.append(Problem(quoted, m.span(), f"{quoted} doesn't match any speed measured at that time"))

    for m in _DISTANCE.finditer(text or ""):
        quoted = " ".join(m.group(0).split())
        near = measured._distances(start, end)
        fits = all(
            any(abs(v - d) <= max(DISTANCE_TOLERANCE * d, MIN_DISTANCE_TOLERANCE_M) for d in near)
            for v in _values(m, _to_m)
        )
        if not fits:
            problems.append(Problem(quoted, m.span(), f"{quoted} doesn't match any distance measured at that time"))
    return problems


def take_out(text: str, problems: list[Problem], instead: str = "[not measured]") -> str:
    """The text with those numbers replaced, so that none stands unsupported."""
    for p in sorted(problems, key=lambda p: -p.span[0]):
        text = text[: p.span[0]] + instead + text[p.span[1] :]
    return text
