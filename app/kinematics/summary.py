"""One road user's motion in a few numbers.

The report, the web page, the video-LLM's context and the claim checks all
take their speeds from here, so they can't tell different stories.
"""

from dataclasses import dataclass
from statistics import median

# "At the accident" means the readings taken this close to it.
EVENT_SPAN_S = 1.0
# With more than this share of its readings contradicted by the optical flow,
# a road user's speed counts as contradicted.
MAX_CONTRADICTED = 1 / 3

DIRECTION_LABELS = {
    # over the road, when the camera car's own speed is known
    "same_way": "Same way as the camera car",
    "oncoming": "Oncoming",
    "crossing": "Crossing",
    "standing": "Standing or very slow",
    "unclear": "Unclear, may be standing",
    # against the camera car, when it isn't
    "closing": "Getting closer",
    "leaving": "Moving away",
    "sideways": "Moving sideways",
    "steady": "Keeping its distance",
}


@dataclass
class TrackMotion:
    track_id: int
    method: str  # "fused": over the road. "vision-only": against the camera car
    confidence: str
    typical_mps: float  # median over the time it was tracked
    low_mps: float  # the middle 90 % of the readings lies between these two
    high_mps: float
    error_mps: float | None = None  # None: from a file written before errors were worked out
    error_margin: float | None = None
    direction: str | None = None
    event_mps: float | None = None  # around the accident
    event_error_mps: float | None = None
    event_direction: str | None = None
    event_distance_m: float | None = None
    flow_agrees: bool | None = None  # None: the optical flow couldn't tell

    @property
    def over_the_road(self) -> bool:
        return self.method == "fused"

    @property
    def direction_label(self) -> str | None:
        return DIRECTION_LABELS.get(self.direction or "")


def _most_common(values: list):
    values = [v for v in values if v is not None]
    return max(sorted(set(values)), key=values.count) if values else None


def _median(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return median(values) if values else None


def _share(ordered: list[float], share: float) -> float:
    return ordered[round(share * (len(ordered) - 1))]


def summarize_motion(points: list[dict], event_s: float | None = None) -> dict[int, TrackMotion]:
    """points: the rows of kinematics.json. event_s: the accident, on the same timeline."""
    by_track: dict[int, list[dict]] = {}
    for p in points:
        by_track.setdefault(p["track_id"], []).append(p)

    found = {}
    for track_id, pts in by_track.items():
        # A log with holes in its speed gives a road user both kinds of speed.
        # They mean different things, so only the more common kind is summed up.
        method = _most_common([p["method"] for p in pts])
        pts = [p for p in pts if p["method"] == method]
        speeds = sorted(p["speed_mps"] for p in pts)
        verdicts = [p["flow_agrees"] for p in pts if p.get("flow_agrees") is not None]
        agrees = verdicts.count(False) <= MAX_CONTRADICTED * len(verdicts) if verdicts else None
        near = [p for p in pts if event_s is not None and abs(p["t"] - event_s) <= EVENT_SPAN_S]
        found[track_id] = TrackMotion(
            track_id=track_id,
            method=method,
            confidence="low" if agrees is False else _most_common([p["confidence"] for p in pts]),
            typical_mps=median(speeds),
            low_mps=_share(speeds, 0.05),
            high_mps=_share(speeds, 0.95),
            error_mps=_median([p.get("error_mps") for p in pts]),
            error_margin=pts[-1].get("error_margin"),
            direction=_most_common([p.get("direction") for p in pts]),
            event_mps=_median([p["speed_mps"] for p in near]),
            event_error_mps=_median([p.get("error_mps") for p in near]),
            event_direction=_most_common([p.get("direction") for p in near]),
            event_distance_m=_median([p.get("distance_m") for p in near]),
            flow_agrees=agrees,
        )
    return found
