"""Event window: the part of the clip that gets analysed.

The accident time comes from one of two places, decided at upload:
- the sensor log's impact spike (app.kinematics.sensor_log.detect_impact):
  exact, high confidence;
- a time the uploader typed in, for clips without a usable sensor log:
  as good as the person's reading of the footage, medium confidence.

There is deliberately no video-only fallback. Running detection, tracking
and a video-LLM over a whole clip (up to 10 minutes) without knowing where
the accident is costs too much for what it finds, so ingest refuses such
uploads and asks for the time instead.

The window runs PRE_S before the accident to POST_S after it: a minute of
lead-up shows how the situation developed; 15 s after covers the impact
and where everyone came to rest. Everything downstream works on the clip
cut to this window.
"""

from dataclasses import dataclass

PRE_S = 60.0
POST_S = 15.0


@dataclass
class EventWindow:
    start_s: float
    end_s: float
    center_s: float  # the accident time, in seconds from the start of the uploaded clip
    source: str  # "sensor_log" | "user"
    confidence: str  # "high" | "medium"


def window_around(incident_t: float, duration_s: float, source: str, pre_s: float = PRE_S, post_s: float = POST_S) -> EventWindow:
    """The window around incident_t, clamped to the clip."""
    start = max(0.0, incident_t - pre_s)
    end = min(duration_s, incident_t + post_s) if duration_s > 0 else incident_t + post_s
    return EventWindow(
        start_s=round(start, 3),
        end_s=round(end, 3),
        center_s=round(incident_t, 3),
        source=source,
        confidence="high" if source == "sensor_log" else "medium",
    )
