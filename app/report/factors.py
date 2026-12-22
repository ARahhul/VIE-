"""Contributing factors: conditions around the accident that may matter to
whoever studies it. Described, not adjudicated: nothing here says that a
condition led to the accident.

Two sources. What can be measured (the gap to the vehicle ahead, the camera
car's speed and braking) is worked out here. What can only be seen (a red
light, a wet road, a blocked view) comes from the video model's checked list
of conditions.
"""

from dataclasses import dataclass

from app.kinematics.distance import depth_readings
from app.kinematics.ego import EgoMotionPoint, ego_speed_at, hardest_braking
from app.kinematics.sensor_log import SensorSample
from app.report.clock import clock
from app.report.speeds import BRAKING_BEFORE_S, MIN_BRAKING_MPS2, MPS_TO_KMH

KIND_LABELS = {
    "following_distance": "Following distance",
    "speed": "Speed and braking",
    "signals": "Signals and signs",
    "road_layout": "Road layout",
    "visibility": "Light and visibility",
    "weather": "Weather and road surface",
    "obstruction": "Blocked view",
    "lane_position": "Position on the road",
}

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}
# The gap to the vehicle ahead is given for this moment before the accident, or as near to it as there is one.
GAP_BEFORE_S = 2.0
GAP_SLACK_S = 1.0
# Ahead means in the camera car's own lane: its middle no further to the side than this.
AHEAD_HALF_WIDTH_M = 1.5
AHEAD_MAX_M = 60.0
# Slower than this, a gap in seconds of driving says nothing.
MIN_TIME_GAP_SPEED_MPS = 2.0
# How long before the accident the camera car's speed is compared with its speed at it.
SPEED_BEFORE_S = 3.0
SAME_SPEED_MPS = 1.0
DEPTH_BEFORE_S = 5.0
# A measured gap that changed by less than this share, or by less than this, stayed the same.
SAME_GAP, SAME_GAP_M = 0.05, 0.05


@dataclass
class Factor:
    kind: str
    what: str
    source: str
    confidence: str
    start_s: float | None = None  # clip timeline
    end_s: float | None = None
    verified: bool = True
    note: str | None = None

    @property
    def label(self) -> str:
        return KIND_LABELS.get(self.kind, "Other")

    @property
    def when(self) -> str | None:
        if self.start_s is None:
            return None
        start, end = clock(self.start_s), clock(self.end_s)
        return start if start == end else f"{start} – {end}"


def vehicle_ahead(points: list[dict], classes: dict[int, str], t: float) -> dict | None:
    """The row of kinematics.json for the nearest vehicle in the camera car's
    lane around t. None for files written before the position was measured."""
    nearest: dict[int, dict] = {}
    for p in points:
        if (
            abs(p["t"] - t) <= GAP_SLACK_S
            and (p.get("distance_m") or AHEAD_MAX_M + 1) <= AHEAD_MAX_M
            and abs(p.get("offset_m") if p.get("offset_m") is not None else 99) <= AHEAD_HALF_WIDTH_M
            and p.get("direction") not in ("oncoming", "crossing", "sideways")
            and classes.get(p["track_id"]) in VEHICLES
        ):
            best = nearest.get(p["track_id"])
            if best is None or abs(p["t"] - t) < abs(best["t"] - t):
                nearest[p["track_id"]] = p
    return min(nearest.values(), key=lambda p: p["distance_m"], default=None)


def _measured_gap(samples: list[SensorSample], impact: float, offset: float) -> Factor | None:
    readings = depth_readings(samples, impact - DEPTH_BEFORE_S, impact)
    if not readings:
        return None
    first, last = readings[0], readings[-1]

    def said(s: SensorSample) -> str:
        return f"{s.depth_m:.2f} m ({impact - s.t:.1f} s before the accident)"

    if last.t - first.t < 0.5:
        what = f"The distance to what was straight ahead was {said(last)}."
    elif abs(last.depth_m - first.depth_m) <= max(SAME_GAP_M, SAME_GAP * first.depth_m):
        what = (
            f"The distance to what was straight ahead was about {last.depth_m:.2f} m both {impact - first.t:.1f} s and "
            f"{impact - last.t:.1f} s before the accident."
        )
    else:
        verb = "shrank" if last.depth_m < first.depth_m else "grew"
        what = f"The distance to what was straight ahead {verb} from {said(first)} to {said(last)}."
    return Factor("following_distance", what, "Rig's two cameras", "medium", first.t + offset, last.t + offset)


def _estimated_gap(
    points: list[dict],
    classes: dict[int, str],
    names: dict[int, str],
    ego: list[EgoMotionPoint],
    impact: float,
    offset: float,
    scale_error: float,
) -> Factor | None:
    p = vehicle_ahead(points, classes, impact - GAP_BEFORE_S)
    if p is None:
        return None
    gap, error = p["distance_m"], scale_error * p["distance_m"]
    who = names.get(p["track_id"]) or classes[p["track_id"]]
    what = (
        f"{impact - p['t']:.1f} s before the accident, the {who} ahead was about {gap:.0f} m away "
        f"(± {max(1, round(error))} m, judged by its size in the picture)."
    )
    own = ego_speed_at(ego, p["t"]) if ego else None
    if own is not None and own.speed_mps >= MIN_TIME_GAP_SPEED_MPS:
        what += f" At the camera car's {own.speed_mps * MPS_TO_KMH:.0f} km/h, that is {gap / own.speed_mps:.1f} s of driving."
    return Factor("following_distance", what, "Video measurement", "low", p["t"] + offset, p["t"] + offset)


def _own_speed(ego: list[EgoMotionPoint], impact: float, offset: float) -> Factor | None:
    before, at = ego_speed_at(ego, impact - SPEED_BEFORE_S), ego_speed_at(ego, impact)
    if before is None or at is None:
        return None
    v0, v1 = before.speed_mps * MPS_TO_KMH, at.speed_mps * MPS_TO_KMH
    if at.speed_mps < SAME_SPEED_MPS and before.speed_mps < SAME_SPEED_MPS:
        what = "The camera car was standing still."
    elif abs(at.speed_mps - before.speed_mps) <= SAME_SPEED_MPS:
        what = f"The camera car kept about {v1:.0f} km/h in the last {SPEED_BEFORE_S:.0f} s before the accident."
    else:
        verb = "slowed" if v1 < v0 else "sped up"
        what = f"The camera car {verb} from {v0:.0f} to {v1:.0f} km/h in the last {SPEED_BEFORE_S:.0f} s before the accident."
    braking = hardest_braking(ego, impact - BRAKING_BEFORE_S, impact)
    if braking and braking[1] >= MIN_BRAKING_MPS2:
        what += f" It braked hardest at {clock(braking[0] + offset)}, by {braking[1]:.1f} m/s²."
    source = "Vehicle sensor" if at.source == "obd" else "GPS"
    return Factor("speed", what, source, "high", impact - SPEED_BEFORE_S + offset, impact + offset)


def measured_factors(
    points: list[dict],
    classes: dict[int, str],
    names: dict[int, str],
    ego: list[EgoMotionPoint],
    samples: list[SensorSample],
    impact_cut_s: float | None,
    offset: float,
    scale_error: float,
) -> list[Factor]:
    """names: the narrative's plain labels, by track_id. Times in are on the
    cut window's timeline, times out on the uploaded clip's."""
    if impact_cut_s is None:
        return []
    gap = _measured_gap(samples, impact_cut_s, offset) or _estimated_gap(
        points, classes, names, ego, impact_cut_s, offset, scale_error
    )
    speed = _own_speed(ego, impact_cut_s, offset) if ego else None
    return [f for f in (gap, speed) if f is not None]
