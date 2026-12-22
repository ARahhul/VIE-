"""The camera's geometry: what one pixel is worth.

Taken from the unit's device profile (focal length, height above the road,
tilt). What the profile doesn't hold is assumed, and the assumption is
carried into the error of every speed instead of being hidden.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from app.db.models import DeviceProfile

# Focal length as a share of the picture's width when the lens is unknown:
# about 70 degrees wide, between a webcam (55) and a wide dashcam (90).
DEFAULT_FOCAL_SHARE = 0.7
# How far parked vehicles may be off the camera car's speed before the log, not the lens, must be wrong.
SHARE_KNOWN_LENS = (0.7, 1.4)
SHARE_ASSUMED_LENS = (0.37, 2.0)
# A calibration made at another shape of picture (4:3 against 16:9) describes a
# different crop of the sensor, so it can't be scaled to fit.
MAX_ASPECT_CHANGE = 0.02
# Closer to the horizon than this, one pixel is worth several metres of road.
MIN_DEPRESSION_DEG = 2.0

# How far off each ingredient can be, as a share of the result.
FOCAL_ERROR_KNOWN = 0.03
FOCAL_ERROR_STANDING = 0.10  # worked out from parked vehicles, see standing.py
FOCAL_ERROR_ASSUMED = 0.45  # real lenses, and videos cut to a part of the picture, go from half to twice the assumed one
SIZE_ERROR = 0.20  # the real vehicle against the typical one of its kind
GROUND_ERROR = 0.15  # with a measured camera height; mostly the car's own pitching


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    focal_px: float
    centre_x: float
    centre_y: float
    focal_known: bool = False
    mount_height_m: float | None = None
    pitch_deg: float = 0.0  # tilted down = positive
    standing_vehicles: int = 0  # how many parked vehicles the focal length was worked out from

    @property
    def scale_error(self) -> float:
        """How far a relative speed can be off because of the scale alone."""
        size = GROUND_ERROR if self.mount_height_m else SIZE_ERROR
        if self.focal_known:
            return math.hypot(size, FOCAL_ERROR_KNOWN)
        return math.hypot(size, FOCAL_ERROR_STANDING if self.standing_vehicles else FOCAL_ERROR_ASSUMED)

    def explains(self, share: float) -> bool:
        """Can parked vehicles pass at this share of the camera car's speed
        because the lens is another one than assumed?"""
        low, high = SHARE_KNOWN_LENS if self.focal_known else SHARE_ASSUMED_LENS
        return low <= share <= high

    @property
    def may_stand_shares(self) -> tuple[float, float] | None:
        """With a guessed lens, a road user that passes at anything between
        these shares of the camera car's speed may just as well be parked.
        None once the lens is known."""
        return None if self.focal_known or self.standing_vehicles else SHARE_ASSUMED_LENS

    def corrected(self, share: float, vehicles: int) -> "Camera":
        """The camera with which parked vehicles pass at the camera car's speed."""
        return replace(self, focal_px=self.focal_px / share, standing_vehicles=vehicles)

    def ground_distance_m(self, y_px: float) -> float | None:
        """Distance to the point where the road is seen at picture row y_px.
        None without a camera height, and for rows at or above the horizon."""
        if not self.mount_height_m:
            return None
        depression = math.radians(self.pitch_deg) + math.atan((y_px - self.centre_y) / self.focal_px)
        if depression < math.radians(MIN_DEPRESSION_DEG):
            return None
        return self.mount_height_m / math.tan(depression)


def lens_matrix(profile: DeviceProfile | None, width: int, height: int) -> np.ndarray | None:
    """The profile's 3x3 camera matrix for a width x height picture, scaled
    when it was measured at another size. None if there is none that fits."""
    intrinsics = (profile.intrinsics if profile is not None else None) or {}
    if not intrinsics.get("K"):
        return None
    k = np.array(intrinsics["K"], dtype=np.float64)
    if k.shape != (3, 3) or k[0, 0] <= 0 or k[1, 1] <= 0:
        return None
    own_w, own_h = intrinsics.get("width"), intrinsics.get("height")
    if own_w and own_h and (own_w, own_h) != (width, height):
        if abs((width / height) / (own_w / own_h) - 1) > MAX_ASPECT_CHANGE:
            return None
        k[0] *= width / own_w
        k[1] *= height / own_h
    return k


def camera_for(
    profile: DeviceProfile | None, width: int, height: int, source_size: tuple[int, int] | None = None
) -> Camera:
    """The camera behind the analysed video. source_size is the size of the
    video before the quality gate: undistorting changes the focal length, and
    upscaling multiplies it."""
    from app.preprocessing.undistort import matrix_after_undistort

    src_w, src_h = source_size or (width, height)
    k = matrix_after_undistort(profile, src_w, src_h)
    if k is None:
        k = lens_matrix(profile, src_w, src_h)
    known = k is not None
    scale = width / src_w
    return Camera(
        width=width,
        height=height,
        focal_px=float(k[0, 0]) * scale if known else DEFAULT_FOCAL_SHARE * width,
        centre_x=float(k[0, 2]) * scale if known else width / 2,
        centre_y=float(k[1, 2]) * scale if known else height / 2,
        focal_known=known,
        mount_height_m=(profile.mount_height_m or None) if profile is not None else None,
        pitch_deg=(profile.pitch_deg or 0.0) if profile is not None else 0.0,
    )
