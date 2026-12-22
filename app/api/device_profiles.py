"""Camera profiles: what is known about the lens and the mounting of each
camera, by device ID, not per clip. The better known, the smaller the error of
every speed.

The lens (intrinsics, distortion) is measured once per camera with a
checkerboard; height and tilt once per installation. Both hold until the
camera is moved or swapped.
"""

import math

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import APIError
from app.db.base import get_db
from app.db.models import DeviceProfile, Incident

router = APIRouter()

MAX_ID_LENGTH = 100


class DeviceProfileIn(BaseModel):
    """A field that is left out keeps its value; null clears it."""

    mount_height_m: float | None = Field(None, gt=0, le=5, description="lens above the road")
    pitch_deg: float | None = Field(None, ge=-45, le=45, description="tilted down = positive")
    yaw_deg: float | None = Field(None, ge=-180, le=180)
    intrinsics: dict | None = Field(None, description='{"K": 3x3 matrix, "width": px, "height": px}')
    fisheye_coeffs: dict | None = Field(None, description='{"model": "fisheye" | "standard", "D": [...]}')

    @field_validator("intrinsics")
    @classmethod
    def _camera_matrix(cls, value: dict | None) -> dict | None:
        if value is None:
            return None
        k = value.get("K")
        numbers = [n for row in k for n in row] if isinstance(k, list) and all(isinstance(r, list) for r in k) else []
        if len(numbers) != 9 or len(k) != 3 or not all(_is_number(n) for n in numbers):
            raise ValueError("K must be a matrix of 3 rows with 3 numbers")
        if k[0][0] <= 0 or k[1][1] <= 0:
            raise ValueError("the focal lengths in K must be above 0")
        size = [value.get("width"), value.get("height")]
        if any(s is not None for s in size) and not all(isinstance(s, int) and s > 0 for s in size):
            raise ValueError("width and height must be whole numbers of pixels")
        return {"K": k, **({"width": size[0], "height": size[1]} if size[0] else {})}

    @field_validator("fisheye_coeffs")
    @classmethod
    def _distortion(cls, value: dict | None) -> dict | None:
        if value is None:
            return None
        model, d = value.get("model", "fisheye"), value.get("D")
        if model not in ("fisheye", "standard"):
            raise ValueError('model must be "fisheye" or "standard"')
        if not isinstance(d, list) or not all(_is_number(n) for n in d):
            raise ValueError("D must be a list of numbers")
        allowed = (4,) if model == "fisheye" else (4, 5, 8, 12, 14)
        if len(d) not in allowed:
            raise ValueError(f"D must have {' or '.join(map(str, allowed))} numbers for a {model} lens")
        return {"model": model, "D": d}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class DeviceProfileOut(BaseModel):
    device_id: str
    mount_height_m: float | None
    pitch_deg: float | None
    yaw_deg: float | None
    intrinsics: dict | None
    fisheye_coeffs: dict | None
    investigations: int = 0  # how many used this camera


def _out(profile: DeviceProfile, investigations: int) -> DeviceProfileOut:
    fields = {k: getattr(profile, k) for k in DeviceProfileIn.model_fields}
    return DeviceProfileOut(device_id=profile.device_id, investigations=investigations, **fields)


def _used(db: Session, device_id: str) -> int:
    return db.execute(select(func.count()).select_from(Incident).where(Incident.device_id == device_id)).scalar_one()


@router.get("/device-profiles", response_model=list[DeviceProfileOut])
def list_device_profiles(db: Session = Depends(get_db)) -> list[DeviceProfileOut]:
    counts = dict(db.execute(select(Incident.device_id, func.count()).group_by(Incident.device_id)).all())
    profiles = db.execute(select(DeviceProfile).order_by(DeviceProfile.device_id)).scalars().all()
    return [_out(p, counts.get(p.device_id, 0)) for p in profiles]


# ":path", because an ID may contain a slash.
@router.put("/device-profiles/{device_id:path}", response_model=DeviceProfileOut)
def put_device_profile(device_id: str, body: DeviceProfileIn, db: Session = Depends(get_db)) -> DeviceProfileOut:
    device_id = device_id.strip()
    if not device_id or len(device_id) > MAX_ID_LENGTH:
        raise APIError(422, "invalid_device_id", f"The device ID must have 1 to {MAX_ID_LENGTH} characters.")
    profile = db.get(DeviceProfile, device_id)
    if profile is None:
        profile = DeviceProfile(device_id=device_id)
        db.add(profile)
    for name in body.model_fields_set:
        setattr(profile, name, getattr(body, name))
    db.commit()
    return _out(profile, _used(db, device_id))


@router.delete("/device-profiles/{device_id:path}", status_code=204)
def delete_device_profile(device_id: str, db: Session = Depends(get_db)) -> Response:
    profile = db.get(DeviceProfile, device_id)
    if profile is None:
        raise APIError(404, "device_not_found", "This camera doesn't exist.")
    used = _used(db, device_id)
    if used:
        raise APIError(
            409,
            "device_in_use",
            f"{used} investigation{'s' if used != 1 else ''} used this camera, so it can't be removed. You can clear its measurements.",
        )
    db.delete(profile)
    db.commit()
    return Response(status_code=204)
