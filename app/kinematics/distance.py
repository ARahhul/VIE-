"""Distance ahead: what the rig's two cameras measured, looked up by time.

The readings come from the sensor log (about two a second) and cover only the
centre of the view. A gap means "could not be measured", never "nothing
there", so nothing here interpolates or carries an old reading forward.
"""

from app.kinematics.sensor_log import SensorSample

# A reading speaks for a moment only when it was taken this close to it.
MAX_GAP_S = 0.4
MOMENTS_BEFORE_IMPACT_S = (5.0, 2.0, 1.0, 0.0)


def depth_readings(samples: list[SensorSample], start_s: float, end_s: float) -> list[SensorSample]:
    return [s for s in samples if s.depth_m is not None and start_s <= s.t <= end_s]


def reading_at(samples: list[SensorSample], t: float) -> SensorSample | None:
    """The reading taken closest to t, or None if there is none near it."""
    near = depth_readings(samples, t - MAX_GAP_S, t + MAX_GAP_S)
    return min(near, key=lambda s: abs(s.t - t), default=None)


def last_before(samples: list[SensorSample], t: float, within_s: float = 5.0) -> SensorSample | None:
    """The last reading taken at or before t."""
    return max(depth_readings(samples, t - within_s, t), key=lambda s: s.t, default=None)
