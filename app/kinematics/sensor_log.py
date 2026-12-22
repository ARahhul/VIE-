"""Parses the VigilNetra sensor log: raw IMU/GPS/OBD time-series accompanying
a clip. JSON schema (one object per sample, uploaded alongside the video):

    [{"t": 0.0, "obd_speed_mps": 12.3, "gps_speed_mps": 12.1,
      "gps_lat": 12.97, "gps_lon": 77.59,
      "imu_ax": 0.1, "imu_ay": -0.2, "imu_az": 9.8}, ...]

All fields except "t" are optional — a real VigilNetra unit logs all of
them, but partial logs (GPS-only, IMU-only) still parse.
"""

import json
import math
from dataclasses import dataclass


@dataclass
class SensorSample:
    t: float
    obd_speed_mps: float | None = None
    gps_speed_mps: float | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    imu_ax: float | None = None
    imu_ay: float | None = None
    imu_az: float | None = None

    @property
    def imu_magnitude(self) -> float | None:
        if self.imu_ax is None or self.imu_ay is None or self.imu_az is None:
            return None
        return math.sqrt(self.imu_ax**2 + self.imu_ay**2 + self.imu_az**2)


_FIELDS = ("t", "obd_speed_mps", "gps_speed_mps", "gps_lat", "gps_lon", "imu_ax", "imu_ay", "imu_az")


class SensorLogError(ValueError):
    """The sensor log isn't usable; the message says why, in plain words."""


def _number(value, field: str, index: int) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SensorLogError(f"sample {index}: {field} must be a number")
    return float(value)


def load_sensor_log(path: str) -> list[SensorSample]:
    """Parse and validate a sensor log. Unknown fields are ignored (units log
    more than the pipeline uses); samples are returned sorted by time."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except UnicodeDecodeError as exc:
        raise SensorLogError("the file isn't UTF-8 text") from exc
    except json.JSONDecodeError as exc:
        raise SensorLogError(f"it isn't valid JSON (line {exc.lineno}, column {exc.colno})") from exc

    if not isinstance(raw, list):
        raise SensorLogError("it must be a JSON list of samples, like [{\"t\": 0.0, ...}, ...]")
    if not raw:
        raise SensorLogError("it contains no samples")

    samples = []
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            raise SensorLogError(f"sample {i} must be an object")
        if r.get("t") is None:
            raise SensorLogError(f"sample {i} has no \"t\" (time in seconds)")
        samples.append(SensorSample(**{k: _number(r.get(k), k, i) for k in _FIELDS}))
    samples.sort(key=lambda s: s.t)
    return samples


GRAVITY_MPS2 = 9.81
# A spike must stand out from the log's own noise floor (robust z-score)...
MIN_SPIKE_SCORE = 6.0
# ...and be physically large: 0.4 g of deviation is beyond hard braking or potholes.
MIN_SPIKE_MPS2 = 0.4 * GRAVITY_MPS2
# Without an IMU, a speed drop this sharp (m/s per second, ~0.7 g) counts as an impact.
MIN_DECEL_MPS2 = 0.7 * GRAVITY_MPS2


@dataclass
class ImpactDetection:
    t: float  # seconds from the start of the clip
    method: str  # "imu_spike" | "speed_drop"
    peak_mps2: float  # deviation from gravity, or deceleration
    score: float  # how far above the log's noise floor (robust z-score); inf for speed drops

    @property
    def peak_g(self) -> float:
        return self.peak_mps2 / GRAVITY_MPS2


def _robust_scores(values: list[float]) -> list[float]:
    ordered = sorted(values)
    med = ordered[len(ordered) // 2]
    mad = sorted(abs(v - med) for v in values)[len(values) // 2]
    spread = 1.4826 * mad or 0.05  # floor: a perfectly flat log would divide by zero
    return [(v - med) / spread for v in values]


def detect_impact(samples: list[SensorSample]) -> ImpactDetection | None:
    """The anomaly that marks the accident, or None when the log shows none.

    IMU first: the sample whose acceleration deviates most from gravity, if
    it is both large in absolute terms and far outside the log's own noise
    (median/MAD, so a bumpy road doesn't trigger it and a single crash spike
    doesn't hide itself by inflating a standard deviation). Logs without an
    IMU fall back to the sharpest drop in measured speed.
    """
    imu = [(s.t, abs(s.imu_magnitude - GRAVITY_MPS2)) for s in samples if s.imu_magnitude is not None]
    if len(imu) >= 3:
        scores = _robust_scores([dev for _, dev in imu])
        i = max(range(len(imu)), key=lambda k: imu[k][1])
        t, peak = imu[i]
        if peak >= MIN_SPIKE_MPS2 and scores[i] >= MIN_SPIKE_SCORE:
            return ImpactDetection(t=t, method="imu_spike", peak_mps2=round(peak, 2), score=round(scores[i], 1))
        return None

    speeds = [(s.t, s.obd_speed_mps if s.obd_speed_mps is not None else s.gps_speed_mps) for s in samples]
    speeds = [(t, v) for t, v in speeds if v is not None]
    best: tuple[float, float] | None = None
    for (t0, v0), (t1, v1) in zip(speeds, speeds[1:]):
        if t1 <= t0:
            continue
        decel = (v0 - v1) / (t1 - t0)
        if best is None or decel > best[1]:
            best = (t1, decel)
    if best and best[1] >= MIN_DECEL_MPS2:
        return ImpactDetection(t=best[0], method="speed_drop", peak_mps2=round(best[1], 2), score=float("inf"))
    return None


def find_impact_timestamp(samples: list[SensorSample], gravity_mps2: float = GRAVITY_MPS2) -> float | None:
    """The sample whose acceleration deviates most from gravity, with no
    significance test. Kept for callers that only need the biggest spike;
    use detect_impact() to decide whether an accident is in the log at all."""
    candidates = [(s.t, abs(s.imu_magnitude - gravity_mps2)) for s in samples if s.imu_magnitude is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[1])[0]
