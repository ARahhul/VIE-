"""Ego-motion — the vehicle's own speed/heading, measured from OBD/GPS/IMU.

This is the primary kinematic input, not a cross-check: ego speed is
measured directly rather than estimated from pixels, so the vision layer
(relative.py) only has to solve the easier relative-motion problem.
"""

import math
from bisect import bisect_left
from dataclasses import dataclass

from app.kinematics.sensor_log import SensorSample

# A measured speed speaks for a moment only when it was taken this close to it.
# GPS units report once a second; two missed reports in a row are a gap.
MAX_GAP_S = 1.5
# Accelerations are fitted over this long: a GPS speed alone wobbles by 0.1 m/s.
ACCELERATION_SPAN_S = 1.0


@dataclass
class EgoMotionPoint:
    t: float
    speed_mps: float
    heading_deg: float | None
    source: str  # "obd" | "gps"


def _haversine_speed(a: SensorSample, b: SensorSample) -> float | None:
    if None in (a.gps_lat, a.gps_lon, b.gps_lat, b.gps_lon) or b.t <= a.t:
        return None
    r = 6371000.0
    lat1, lat2 = math.radians(a.gps_lat), math.radians(b.gps_lat)
    dlat = math.radians(b.gps_lat - a.gps_lat)
    dlon = math.radians(b.gps_lon - a.gps_lon)
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    distance_m = 2 * r * math.asin(math.sqrt(h))
    return distance_m / (b.t - a.t)


def _bearing_deg(a: SensorSample, b: SensorSample) -> float | None:
    if None in (a.gps_lat, a.gps_lon, b.gps_lat, b.gps_lon):
        return None
    lat1, lat2 = math.radians(a.gps_lat), math.radians(b.gps_lat)
    dlon = math.radians(b.gps_lon - a.gps_lon)
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def compute_ego_motion(samples: list[SensorSample]) -> list[EgoMotionPoint]:
    """OBD speed wins when present (most direct measurement); GPS speed is
    the fallback, then GPS-derived speed from consecutive fixes. A log may
    hold one sensor per entry, so the fix before is not always the entry before."""
    points: list[EgoMotionPoint] = []
    last_fix: SensorSample | None = None
    for s in samples:
        has_fix = s.gps_lat is not None and s.gps_lon is not None
        heading = _bearing_deg(last_fix, s) if last_fix and has_fix else None

        if s.obd_speed_mps is not None:
            points.append(EgoMotionPoint(s.t, s.obd_speed_mps, heading, "obd"))
        elif s.gps_speed_mps is not None:
            points.append(EgoMotionPoint(s.t, s.gps_speed_mps, heading, "gps"))
        elif last_fix and has_fix:
            derived = _haversine_speed(last_fix, s)
            if derived is not None:
                points.append(EgoMotionPoint(s.t, derived, heading, "gps"))
        if has_fix:
            last_fix = s
    if any(p.source == "obd" for p in points):
        # Mixing both in one log makes the speed jump between two instruments.
        points = [p for p in points if p.source == "obd"]
    return points


def ego_speed_at(points: list[EgoMotionPoint], t: float, max_gap_s: float = MAX_GAP_S) -> EgoMotionPoint | None:
    """Nearest-neighbor lookup in time-ordered points — sensor logs and video
    frames are rarely on identical timebases, so this is intentionally not
    interpolation. None when nothing was measured near t."""
    if not points:
        return None
    i = bisect_left(points, t, key=lambda p: p.t)
    near = min(points[max(0, i - 1) : i + 1], key=lambda p: abs(p.t - t))
    return near if abs(near.t - t) <= max_gap_s else None


def hardest_braking(points: list[EgoMotionPoint], start_s: float, end_s: float) -> tuple[float, float] | None:
    """(when, how hard in m/s2) the measured speed fell fastest between two
    moments, or None when it was not measured often enough to tell."""
    inside = [p for p in points if start_s <= p.t <= end_s]
    best: tuple[float, float] | None = None
    first = 0
    for last in range(1, len(inside)):
        while first + 1 < last and inside[last].t - inside[first + 1].t >= ACCELERATION_SPAN_S:
            first += 1
        part = inside[first : last + 1]
        span = part[-1].t - part[0].t
        if not ACCELERATION_SPAN_S * 0.9 <= span <= 2 * MAX_GAP_S:
            continue
        tm, vm = sum(p.t for p in part) / len(part), sum(p.speed_mps for p in part) / len(part)
        slope = sum((p.t - tm) * (p.speed_mps - vm) for p in part) / sum((p.t - tm) ** 2 for p in part)
        if best is None or -slope > best[1]:
            best = ((part[0].t + part[-1].t) / 2, -slope)
    return best if best and best[1] > 0 else None
