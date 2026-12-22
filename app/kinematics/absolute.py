"""absolute_speed(other road user) = ego_speed(OBD/GPS) (+) relative_speed(vision)

(+) adds directions, not sizes. A parked car comes towards the camera car at
exactly the camera car's own speed, so the two cancel out and it stands
still. Adding the sizes would have it drive at twice that speed.

The error of each speed is the sum of its parts: the scale of the picture (a
share of the relative motion only), the ego speed sensor, and the jitter of
the boxes. So a car driving level with the camera car is known well, and an
oncoming one is not.

Without a measured ego speed there is no absolute speed to give. The motion
against the camera car is still reported, as "vision-only".
"""

import math
from collections.abc import Collection
from dataclasses import dataclass

from app.kinematics.ego import EgoMotionPoint, ego_speed_at
from app.kinematics.relative import RelativeMotionPoint

DEFAULT_SCALE_ERROR = 0.36  # an uncalibrated camera, see camera.py
EGO_ERROR = {"obd": 0.03, "gps": 0.05}
# Slower than this, a road user counts as standing. People walk at about 1.4 m/s, so for them it is less.
STANDING_MPS = 1.5
WALKER_STANDING_MPS = 0.5
# So does one that is slower than its own error, up to this speed. Above it the
# reading says too little: such a road user could stand or drive.
MAX_STANDING_MPS = 3.0
STEADY_MPS = 1.0
# More uncertain than this, a fused speed is only a rough indication.
LOW_CONFIDENCE_ERROR = 0.35


@dataclass
class AbsoluteSpeedPoint:
    t: float
    track_id: int
    speed_mps: float  # over the road ("fused") or against the camera car ("vision-only")
    error_margin: float  # share of the relative motion that the picture's scale can be off by
    method: str  # "fused" | "vision-only"
    confidence: str  # "medium" | "low"; a speed read from a picture is never "high"
    error_mps: float = 0.0
    forward_mps: float = 0.0  # fused: along the camera car's heading, negative = oncoming. Otherwise: negative = closing
    lateral_mps: float = 0.0
    distance_m: float | None = None
    offset_m: float | None = None  # metres to the right of the camera car's middle
    # fused: same_way | oncoming | crossing | standing | unclear. vision-only: closing | leaving | sideways | steady
    direction: str = "steady"


# A road user that slides sideways faster than this share of the camera car's speed isn't parked.
MAX_PARKED_SIDEWAYS = 0.35


def _direction(forward: float, lateral: float, error: float, fused: bool, walks: bool) -> str:
    speed = math.hypot(forward, lateral)
    below = STEADY_MPS if not fused else WALKER_STANDING_MPS if walks else STANDING_MPS
    if speed <= max(below, error):
        if not fused:
            return "steady"
        return "standing" if speed <= (below if walks else MAX_STANDING_MPS) else "unclear"
    if abs(lateral) > abs(forward):
        return "crossing" if fused else "sideways"
    if fused:
        return "same_way" if forward > 0 else "oncoming"
    return "leaving" if forward > 0 else "closing"


def fuse_absolute_speed(
    relative_points: list[RelativeMotionPoint],
    ego_points: list[EgoMotionPoint] | None,
    scale_error: float = DEFAULT_SCALE_ERROR,
    may_stand_shares: tuple[float, float] | None = None,
    walkers: Collection[int] = (),
) -> list[AbsoluteSpeedPoint]:
    """may_stand_shares: see Camera. Road users in that range get an error that
    reaches down to standing still, and no direction. walkers: the track IDs of
    pedestrians."""
    results: list[AbsoluteSpeedPoint] = []
    for rp in relative_points:
        ego = ego_speed_at(ego_points, rp.t) if ego_points else None
        fused = ego is not None
        forward = rp.forward_mps + (ego.speed_mps if fused else 0.0)
        speed = math.hypot(forward, rp.lateral_mps)
        error = math.hypot(
            scale_error * rp.speed_mps, rp.noise_mps, EGO_ERROR.get(ego.source, 0.05) * ego.speed_mps if fused else 0.0
        )
        direction = _direction(forward, rp.lateral_mps, error, fused, rp.track_id in walkers)
        if (
            fused
            and may_stand_shares
            and direction != "standing"
            and may_stand_shares[0] * ego.speed_mps <= -rp.forward_mps <= may_stand_shares[1] * ego.speed_mps
            and abs(rp.lateral_mps) <= MAX_PARKED_SIDEWAYS * ego.speed_mps
        ):
            direction, error = "unclear", max(error, speed)
        rough = not fused or error > max(2.0, LOW_CONFIDENCE_ERROR * speed) or direction == "unclear"
        results.append(
            AbsoluteSpeedPoint(
                t=rp.t,
                track_id=rp.track_id,
                speed_mps=speed,
                error_margin=scale_error,
                method="fused" if fused else "vision-only",
                confidence="low" if rough else "medium",
                error_mps=error,
                forward_mps=forward,
                lateral_mps=rp.lateral_mps,
                distance_m=rp.distance_m,
                offset_m=rp.offset_m,
                direction=direction,
            )
        )
    return results
