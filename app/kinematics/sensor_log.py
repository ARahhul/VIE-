"""Parses the VigilNetra sensor log: raw IMU/GPS/OBD time-series accompanying
a clip. JSON schema (one object per sample, uploaded alongside the video):

    [{"t": 0.0, "obd_speed_mps": 12.3, "gps_speed_mps": 12.1,
      "gps_lat": 12.97, "gps_lon": 77.59,
      "imu_ax": 0.1, "imu_ay": -0.2, "imu_az": 9.8,
      "depth_m": 1.42, "impact_switch": "front"}, ...]

All fields except "t" are optional — a real VigilNetra unit logs all of
them, but partial logs (GPS-only, IMU-only) still parse. The Raspberry Pi rig
(export_incident.py) writes one object per reading, each with only the fields
that sensor measured.

depth_m: metres to whatever fills the centre of the view, from the rig's two
cameras. Absent when it could not be measured.
impact_switch: the bumper switch pressed at that moment.
"""

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from statistics import median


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
    depth_m: float | None = None
    impact_switch: str | None = None  # one of SWITCH_NAMES

    @property
    def imu_magnitude(self) -> float | None:
        if self.imu_ax is None or self.imu_ay is None or self.imu_az is None:
            return None
        return math.sqrt(self.imu_ax**2 + self.imu_ay**2 + self.imu_az**2)


_FIELDS = ("t", "obd_speed_mps", "gps_speed_mps", "gps_lat", "gps_lon", "imu_ax", "imu_ay", "imu_az", "depth_m")
# A closed list, because this text reaches the report and the video-LLM's prompt.
SWITCH_NAMES = ("front", "back", "left", "right")


class SensorLogError(ValueError):
    """The sensor log isn't usable; the message says why, in plain words."""


def _number(value, field: str, index: int) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SensorLogError(f"sample {index}: {field} must be a number")
    return float(value)


def _switch(value, index: int) -> str | None:
    if value is None:
        return None
    name = value.strip().lower() if isinstance(value, str) else None
    if name not in SWITCH_NAMES:
        raise SensorLogError(f"sample {index}: impact_switch must be one of {', '.join(SWITCH_NAMES)}")
    return name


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
        sample = SensorSample(
            **{k: _number(r.get(k), k, i) for k in _FIELDS}, impact_switch=_switch(r.get("impact_switch"), i)
        )
        if sample.depth_m is not None and sample.depth_m <= 0:
            raise SensorLogError(f"sample {i}: depth_m must be more than 0 (leave it out when there is no reading)")
        samples.append(sample)
    samples.sort(key=lambda s: s.t)
    return samples


GRAVITY_MPS2 = 9.81
# A spike must stand out from the log's own noise floor (robust z-score)...
MIN_SPIKE_SCORE = 6.0
# ...and be physically large: 0.4 g of deviation is beyond hard braking or potholes.
MIN_SPIKE_MPS2 = 0.4 * GRAVITY_MPS2
# Without an IMU, a speed drop this sharp (m/s per second, ~0.7 g) counts as an impact.
MIN_DECEL_MPS2 = 0.7 * GRAVITY_MPS2
# The jolt that belongs to a switch hit is the hardest one this close to it...
SWITCH_JOLT_WINDOW_S = 0.3
# ...measured against how the rig was moving just before.
JOLT_REFERENCE_S = 2.0
# Below this the motion sensor felt nothing: a press by hand, or the lightest touch.
MIN_JOLT_G = 0.1


@dataclass
class ImpactDetection:
    t: float  # seconds from the start of the clip
    method: str  # "switch" | "imu_spike" | "speed_drop"
    peak_mps2: float | None  # deviation from gravity, deceleration, or jolt_at() for a switch; None: a hit with no IMU
    score: float  # how far above the log's noise floor (robust z-score); inf for switches and speed drops
    switch: str | None = None  # which one, for method "switch"

    @property
    def peak_g(self) -> float | None:
        return None if self.peak_mps2 is None else self.peak_mps2 / GRAVITY_MPS2


def _robust_scores(values: list[float]) -> list[float]:
    ordered = sorted(values)
    med = ordered[len(ordered) // 2]
    mad = sorted(abs(v - med) for v in values)[len(values) // 2]
    spread = 1.4826 * mad or 0.05  # floor: a perfectly flat log would divide by zero
    return [(v - med) / spread for v in values]


def jolt_at(samples: list[SensorSample], t: float) -> float | None:
    """How hard the rig was shaken at t, in m/s2: the largest change in its
    acceleration within SWITCH_JOLT_WINDOW_S. None without an IMU there.

    Taken as a vector against the median just before. The size of the
    acceleration alone hides a bump from the front, because gravity acts at a
    right angle to it: a real 0.5 g would show as 0.1 g. samples must be in
    time order, as load_sensor_log returns them."""

    def between(start: float, end: float) -> list[tuple[float, float, float]]:
        first = bisect_left(samples, start, key=lambda s: s.t)
        last = bisect_right(samples, end, key=lambda s: s.t)
        return [(s.imu_ax, s.imu_ay, s.imu_az) for s in samples[first:last] if s.imu_magnitude is not None]

    near = between(t - SWITCH_JOLT_WINDOW_S, t + SWITCH_JOLT_WINDOW_S)
    if not near:
        return None
    before = between(t - SWITCH_JOLT_WINDOW_S - JOLT_REFERENCE_S, t - SWITCH_JOLT_WINDOW_S)
    rest = [median(axis) for axis in zip(*(before if len(before) >= 3 else near))]
    return max(math.dist(a, rest) for a in near)


def _switch_impact(samples: list[SensorSample], hits: list[SensorSample]) -> ImpactDetection:
    """The switch hit that marks the accident: with several, the one with the
    hardest real jolt around it, or the first when none stands out."""
    jolts = {id(hit): jolt_at(samples, hit.t) for hit in hits}

    def rank(hit: SensorSample) -> tuple[float, float]:
        jolt = jolts[id(hit)] or 0.0
        return (jolt if jolt >= MIN_SPIKE_MPS2 else 0.0, -hit.t)

    hit = max(hits, key=rank)
    peak = jolts[id(hit)]
    return ImpactDetection(
        t=hit.t,
        method="switch",
        peak_mps2=None if peak is None else round(peak, 2),
        score=float("inf"),
        switch=hit.impact_switch,
    )


def detect_impact(samples: list[SensorSample]) -> ImpactDetection | None:
    """The anomaly that marks the accident, or None when the log shows none.

    A bumper switch wins over everything else: it is contact itself, while the
    hardest jolt of a drive can be a kerb. Otherwise:

    IMU first: the sample whose acceleration deviates most from gravity, if
    it is both large in absolute terms and far outside the log's own noise
    (median/MAD, so a bumpy road doesn't trigger it and a single crash spike
    doesn't hide itself by inflating a standard deviation). Logs without an
    IMU fall back to the sharpest drop in measured speed.
    """
    hits = [s for s in samples if s.impact_switch]
    if hits:
        return _switch_impact(samples, hits)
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
