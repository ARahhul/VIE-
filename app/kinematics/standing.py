"""The camera's scale, read off road users that stand still.

A parked car comes towards the camera car at exactly the camera car's own
speed. So once the sensor log has that speed, every parked car shows how far
the assumed lens is off: through a lens twice as narrow as assumed, all of them
seem to come at half the speed. Traffic can't pass for parked cars, because no
stream of vehicles keeps to one share of the camera car's speed while that
speed changes.
"""

import math
from dataclasses import dataclass
from statistics import median

import numpy as np

from app.kinematics.ego import EgoMotionPoint, ego_speed_at
from app.kinematics.relative import RelativeMotionPoint

# Slower than this, a parked car hardly grows in the picture.
MIN_EGO_MPS = 4.0
# What one vehicle must offer: enough readings that are clear, agree, and come from ahead.
MIN_READINGS = 5
MAX_NOISE = 0.15
MAX_SPREAD = 0.2
MAX_SIDEWAYS = 0.35
# Shares of the camera car's speed that are looked at. Near 0 is traffic that keeps up with it.
SHARES = (0.2, 4.0)
# Two parked vehicles differ by about this much, mostly because one is taller.
SAME = 0.2
MIN_VEHICLES = 5
# Between standing and driving at a third of the camera car's speed, how the
# share follows that speed differs by about this much.
MAX_SLOPE = 0.3
# The camera car's speed has to vary by at least this share (one standard deviation) for the slope to mean anything.
MIN_LEVER = 0.15
# How much vehicles of one kind differ in height.
SIZE_SPREAD = 0.08
# Readings of one vehicle are taken this far apart, so that each says something new.
APART_S = 1.0


@dataclass(frozen=True)
class Standing:
    share: float  # their speed in the picture, as a share of the camera car's measured speed
    vehicles: int
    start_s: float
    end_s: float


@dataclass(frozen=True)
class _Vehicle:
    share: float
    t: float
    readings: list[tuple[float, float, float]]  # (share, the camera car's speed, noise of the share), APART_S apart


def _vehicle(rows: list[tuple[float, float, float, float]]) -> _Vehicle | None:
    """rows: (time, share, the camera car's speed, noise of the share). None if they are too few or don't agree."""
    share = float(median(r[1] for r in rows))
    spread = 1.4826 * median(abs(r[1] - share) for r in rows)
    if len(rows) < MIN_READINGS or spread > MAX_SPREAD or not SHARES[0] <= share <= SHARES[1]:
        return None
    readings, last = [], -math.inf
    for t, s, v, noise in sorted(rows):
        if t - last >= APART_S and s > 0:
            readings.append((s, v, noise))
            last = t
    return _Vehicle(share, float(median(r[0] for r in rows)), readings)


def _keeps_its_share(group: list[_Vehicle]) -> bool:
    """Standing vehicles pass at one share of the camera car's speed, whatever
    that speed is, and whatever the lens. Vehicles with a speed of their own
    don't: while the camera car speeds up, the share of those it overtakes
    grows, and that of oncoming ones shrinks. The slope is worked out on
    logarithms, and has to be flat for certain, not just on average."""
    readings = np.array([r for v in group for r in v.readings])
    if len(readings) <= MIN_VEHICLES:
        return False
    shares, speeds = np.log(readings[:, 0]), np.log(readings[:, 1])
    weight = 1 / (SIZE_SPREAD**2 + (readings[:, 2] / readings[:, 0]) ** 2)
    weight /= weight.sum()
    off = speeds - weight @ speeds
    lever = float(weight @ off**2)
    if lever < MIN_LEVER**2:
        return False
    slope = float(weight @ (off * shares)) / lever
    rest = shares - weight @ shares - slope * off
    count = 1 / float((weight**2).sum())  # how many equally good readings they are worth
    unsure = math.sqrt(float(weight @ rest**2) / max(count - 2, 1) / lever)
    return abs(slope) + 2 * unsure <= MAX_SLOPE


def find_standing(
    relative: list[RelativeMotionPoint], agrees: list[bool | None], ego: list[EgoMotionPoint]
) -> Standing | None:
    """The largest group of vehicles that all pass at the same share of the
    camera car's speed. None when there is no such group, or when nothing
    tells it from traffic."""
    rows: dict[int, list[tuple[float, float, float, float]]] = {}
    for p, ok in zip(relative, agrees):
        measured = ego_speed_at(ego, p.t)
        if measured is None or measured.speed_mps < MIN_EGO_MPS or ok is False:
            continue
        v = measured.speed_mps
        if p.noise_mps <= MAX_NOISE * v and abs(p.lateral_mps) <= MAX_SIDEWAYS * v:
            rows.setdefault(p.track_id, []).append((p.t, -p.forward_mps / v, v, p.noise_mps / v))
    vehicles = [v for v in map(_vehicle, rows.values()) if v is not None]

    def near(share: float) -> list[_Vehicle]:
        return [v for v in vehicles if abs(math.log(v.share / share)) <= SAME]

    group = max((near(v.share) for v in vehicles), key=len, default=[])
    if group:
        group = near(median(v.share for v in group))
    if len(group) < MIN_VEHICLES or not _keeps_its_share(group):
        return None
    return Standing(median(v.share for v in group), len(group), min(v.t for v in group), max(v.t for v in group))
