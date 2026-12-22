"""Observations from the second, driver-facing camera.

Observation only, never cause: the no-fault rule matters more here than
anywhere else in the system. The model therefore doesn't write a single
word of this section. It picks from fixed answers (eyes on or off the road,
hands on the wheel, which way the head points), and the sentences are put
together here. An answer outside the list counts as "not visible".
"""

import json
from dataclasses import asdict, dataclass, field

# The clip is looked at from this long before the accident to this long after it.
BEFORE_S = 15.0
AFTER_S = 5.0
MAX_OBSERVATIONS = 12

EYES = {"on_road": "eyes on the road", "off_road": "eyes off the road", "not_visible": "eyes not visible"}
HANDS = {
    "both": "both hands on the wheel",
    "one": "one hand on the wheel",
    "none": "no hands on the wheel",
    "not_visible": "hands not visible",
}
HEAD = {
    "forward": "head forward",
    "left": "head turned left",
    "right": "head turned right",
    "down": "head down",
    "up": "head up",
    "not_visible": "head not visible",
}
VISIBLE = ("yes", "partly", "no")


@dataclass
class DriverObservation:
    start_s: float  # on the timeline of the cut accident window
    end_s: float
    eyes: str
    hands: str
    head: str
    confidence: str

    @property
    def text(self) -> str:
        said = ", ".join((EYES[self.eyes], HANDS[self.hands], HEAD[self.head]))
        return said[0].upper() + said[1:]


@dataclass
class DriverState:
    driver_visible: str = "no"  # yes | partly | no
    observations: list[DriverObservation] = field(default_factory=list)


def _pick(value, allowed, otherwise: str) -> str:
    value = value.strip().lower() if isinstance(value, str) else None
    return value if value in allowed else otherwise


def parse_driver_state(raw: dict, start_s: float, end_s: float) -> DriverState:
    """The model's answer, whose times count from start_s, held to the fixed
    list of answers and to the stretch of video it was shown."""
    if not isinstance(raw, dict) or not isinstance(raw.get("observations", []), list):
        raise ValueError("expected an object with driver_visible and a list of observations")
    visible = _pick(raw.get("driver_visible"), VISIBLE, "partly")
    observations = []
    for o in raw.get("observations", []) if visible != "no" else []:
        try:
            first, last = float(o["start_s"]) + start_s, float(o["end_s"]) + start_s
        except (TypeError, KeyError, ValueError):
            continue
        first, last = max(first, start_s), min(last, end_s)
        if not first <= last:  # outside the video, or not a number
            continue
        seen = DriverObservation(
            start_s=round(first, 2),
            end_s=round(last, 2),
            eyes=_pick(o.get("eyes"), EYES, "not_visible"),
            hands=_pick(o.get("hands"), HANDS, "not_visible"),
            head=_pick(o.get("head"), HEAD, "not_visible"),
            confidence=_pick(o.get("confidence"), ("high", "medium", "low"), "low"),
        )
        if (seen.eyes, seen.hands, seen.head) != ("not_visible",) * 3:
            observations.append(seen)
    observations.sort(key=lambda o: o.start_s)
    if not observations and visible == "yes":
        visible = "partly"
    return DriverState(visible, observations[:MAX_OBSERVATIONS])


def save_driver_state(state: DriverState, path: str) -> None:
    with open(path, "w") as f:
        json.dump(asdict(state), f)


def load_driver_state(path: str) -> DriverState:
    with open(path) as f:
        raw = json.load(f)
    return DriverState(raw["driver_visible"], [DriverObservation(**o) for o in raw["observations"]])
