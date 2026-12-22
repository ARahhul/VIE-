"""Compact per-object context for the video-LLM prompt.

Previously the raw per-frame tracks JSON (every bbox for every frame for
every tracked object) was dumped straight into the prompt. On a clip with
40+ tracked vehicles that blew past the model's context window (verified:
400 "maximum context length is 32768 tokens... requested 51933") and
failed narrative generation outright. This summarizes each track to one
row, which is also a better-shaped input: the model reasons over
per-vehicle behaviour, not thousands of boxes.

Each row also says where the object was and how it was moving around the
event, measured from its boxes, so the model can lean on geometry instead
of guessing it from a handful of sampled frames. Short-lived tracks (a few
detections) are almost always detector flicker, so they're dropped and
counted rather than listed as road users.
"""

from dataclasses import asdict, dataclass

from app.kinematics.consistency import LogConflict
from app.kinematics.distance import depth_readings
from app.kinematics.ego import compute_ego_motion, ego_speed_at, hardest_braking
from app.kinematics.sensor_log import GRAVITY_MPS2, MIN_JOLT_G, SensorSample, jolt_at
from app.kinematics.summary import DIRECTION_LABELS, summarize_motion
from app.perception.detect_track import TrackPoint, load_tracks

MIN_DETECTIONS = 3
MAX_TRACKS_IN_CONTEXT = 60
# Box-area ratio (end / start) beyond which an object is called approaching / receding.
APPROACH_RATIO = 1.25
# Measured distances and ego speeds are listed from this long before the accident to this long after it.
DISTANCE_BEFORE_S = 10.0
DISTANCE_AFTER_S = 2.0
EGO_SPEED_AFTER_S = 5
# Slowing down more gently than this is just traffic, not braking.
MIN_BRAKING_MPS2 = 2.0
MPS_TO_KMH = 3.6


@dataclass
class TrackSummary:
    track_id: int
    class_name: str
    first_seen_s: float
    last_seen_s: float
    num_detections: int
    mean_confidence: float
    visible_in_event_window: bool = False
    position_at_event: str | None = None  # e.g. "centre, near"
    apparent_motion_at_event: str | None = None  # e.g. "approaching, drifting left"
    # Speeds are in km/h, the unit the report uses, so the model has nothing to convert.
    speed_is: str | None = None  # "over the road" | "against the ego vehicle"
    typical_speed_kmh: int | None = None
    speed_at_accident_kmh: int | None = None
    speed_error_kmh: int | None = None
    direction_at_accident: str | None = None
    distance_at_accident_m: int | None = None
    speed_confidence: str | None = None


def _center(b: list[float]) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _position(point: TrackPoint, frame_w: int, frame_h: int) -> str:
    cx, _ = _center(point.bbox)
    lateral = "left" if cx < frame_w / 3 else "right" if cx > 2 * frame_w / 3 else "centre"
    frac = _area(point.bbox) / float(frame_w * frame_h)
    distance = "near" if frac > 0.08 else "mid" if frac > 0.015 else "far"
    return f"{lateral}, {distance}"


def _motion(points: list[TrackPoint], frame_w: int) -> str | None:
    if len(points) < 2:
        return None
    first, last = points[0], points[-1]
    parts = []
    a0, a1 = _area(first.bbox), _area(last.bbox)
    if a0 > 0:
        ratio = a1 / a0
        if ratio >= APPROACH_RATIO:
            parts.append("approaching (box growing)")
        elif ratio <= 1 / APPROACH_RATIO:
            parts.append("receding (box shrinking)")
        else:
            parts.append("roughly constant distance")
    dx = _center(last.bbox)[0] - _center(first.bbox)[0]
    if abs(dx) > 0.08 * frame_w:
        parts.append("moving left in frame" if dx < 0 else "moving right in frame")
    return ", ".join(parts) or None


def _in_window(t: float, window: dict) -> bool:
    start, end = window.get("start_s"), window.get("end_s")
    if start is None or end is None:
        return False
    return start <= t <= end


def _summarize_tracks(
    tracks: list[TrackPoint],
    event_window: dict,
    frame_size: tuple[int, int] | None,
) -> tuple[dict[int, TrackSummary], int]:
    by_id: dict[int, list[TrackPoint]] = {}
    for t in tracks:
        by_id.setdefault(t.track_id, []).append(t)

    summaries: dict[int, TrackSummary] = {}
    dropped = 0
    center_s = event_window.get("center_s")
    for track_id, points in by_id.items():
        if len(points) < MIN_DETECTIONS:
            dropped += 1
            continue
        points.sort(key=lambda p: p.frame_index)
        # Class can flicker between frames (car/truck); the majority label is the stable one.
        classes = [p.class_name for p in points]
        summary = TrackSummary(
            track_id=track_id,
            class_name=max(set(classes), key=classes.count),
            first_seen_s=round(points[0].timestamp_s, 2),
            last_seen_s=round(points[-1].timestamp_s, 2),
            num_detections=len(points),
            mean_confidence=round(sum(p.confidence for p in points) / len(points), 3),
        )

        in_window = [p for p in points if _in_window(p.timestamp_s, event_window)]
        summary.visible_in_event_window = bool(in_window)
        if frame_size and frame_size[0] and frame_size[1]:
            w, h = frame_size
            ref_points = in_window or points
            anchor_t = center_s if center_s is not None else ref_points[len(ref_points) // 2].timestamp_s
            anchor = min(ref_points, key=lambda p: abs(p.timestamp_s - anchor_t))
            summary.position_at_event = _position(anchor, w, h)
            summary.apparent_motion_at_event = _motion(ref_points, w)
        summaries[track_id] = summary
    return summaries, dropped


def _kmh(mps: float | None) -> int | None:
    return None if mps is None else round(mps * MPS_TO_KMH)


def _merge_kinematics(summaries: dict[int, TrackSummary], kinematics_points: list[dict], event_window: dict) -> None:
    for track_id, motion in summarize_motion(kinematics_points, event_window.get("center_s")).items():
        s = summaries.get(track_id)
        if s is None:
            continue
        s.speed_is = "over the road" if motion.over_the_road else "against the ego vehicle"
        s.typical_speed_kmh = _kmh(motion.typical_mps)
        s.speed_at_accident_kmh = _kmh(motion.event_mps)
        error = motion.event_error_mps if motion.event_error_mps is not None else motion.error_mps
        if error is None and motion.error_margin is not None:
            error = motion.error_margin * motion.typical_mps
        s.speed_error_kmh = _kmh(error)
        direction = DIRECTION_LABELS.get(motion.event_direction or "")
        s.direction_at_accident = direction.lower().replace("camera car", "ego vehicle") if direction else None
        s.distance_at_accident_m = None if motion.event_distance_m is None else round(motion.event_distance_m)
        s.speed_confidence = motion.confidence


def _speed_reliability(kinematics_points: list[dict], log_conflict: LogConflict | None = None) -> str:
    if log_conflict is not None:
        return (
            "Do not quote any speed. The sensor log contradicts what the video shows (it may belong to another drive "
            "or start at another moment), and every speed here is built on it. Describe motion qualitatively only."
        )
    methods = {p["method"] for p in kinematics_points}
    if not methods:
        return "No speed estimates are available. Describe motion qualitatively only."
    over_the_road = (
        "Speeds \"over the road\" add the ego vehicle's measured speed and each road user's motion in the picture."
    )
    against_ego = (
        "Speeds \"against the ego vehicle\" say only how fast a road user came closer or moved away, because the ego "
        "vehicle's own speed is not known. They are not road speeds: a parked car and an oncoming one can have the "
        "same number. Never present one as how fast a road user was driving; prefer qualitative wording."
    )
    notes = [over_the_road] if "fused" in methods else []
    notes += [against_ego] if "vision-only" in methods else []
    notes.append(
        "speed_error_kmh is how far off each speed can be; always give it with the number. distance_at_accident_m is a "
        "rough estimate from the size in the picture."
    )
    return " ".join(notes)


def _hit(samples: list[SensorSample], hit: SensorSample) -> dict:
    jolt = jolt_at(samples, hit.t)
    row = {"t": round(hit.t, 2), "side": hit.impact_switch}
    return row if jolt is None else {**row, "jolt_g": round(jolt / GRAVITY_MPS2, 2)}


def _ego_speed(samples: list[SensorSample], event_window: dict) -> dict:
    """The camera car's own speed, second by second around the accident."""
    centre, start, end = (event_window.get(k) for k in ("center_s", "start_s", "end_s"))
    points = compute_ego_motion(samples)
    if None in (centre, start, end) or not points:
        return {}
    moments = [centre + k for k in range(-int(DISTANCE_BEFORE_S), EGO_SPEED_AFTER_S + 1) if start <= centre + k <= end]
    readings = [(t, ego_speed_at(points, t)) for t in moments]
    readings = [{"t": round(t, 1), "kmh": _kmh(p.speed_mps)} for t, p in readings if p is not None]
    if not readings:
        return {}
    found = {
        "meaning": "How fast the ego vehicle itself was driving, in km/h, measured by its own sensors (t in seconds). "
        "The most reliable speeds here.",
        "readings": readings,
    }
    braking = hardest_braking(points, max(start, centre - DISTANCE_BEFORE_S), centre)
    if braking and braking[1] >= MIN_BRAKING_MPS2:
        found["hardest_braking_before_the_accident"] = {"t": round(braking[0], 1), "mps2": round(braking[1], 1)}
    return {"ego_vehicle_speed": found}


def _rig_measurements(samples: list[SensorSample], event_window: dict) -> dict:
    """What the camera car itself felt and measured. Each key is there only
    when there is data for it, and says what it means: the prompt around this
    JSON may be an older version managed in Langfuse."""
    found: dict = {}
    start, end = event_window.get("start_s"), event_window.get("end_s")
    if start is None or end is None:
        return found
    hits = [_hit(samples, s) for s in samples if s.impact_switch and start <= s.t <= end]
    if hits:
        found["impact_switch_hits"] = {
            "meaning": "Bumper switches on the ego vehicle and when each was pressed (t in seconds). A press means "
            "something touched the ego vehicle on that side. jolt_g is how hard its motion sensor was shaken at that "
            f"moment; under {MIN_JOLT_G} it was not shaken.",
            "rules": "This was measured by a sensor. You did not see it. Report it as recorded by the bumper switch. "
            "Do not write that a jolt, a shake or contact is visible, and do not set collision_observed to \"yes\", "
            "because of it: only a change in the picture itself counts. If the view just before and just after the "
            "press is the same, say that the footage shows no change.",
            "hits": hits,
        }
    centre = event_window.get("center_s")
    if centre is not None:
        start, end = max(start, centre - DISTANCE_BEFORE_S), min(end, centre + DISTANCE_AFTER_S)
    readings = depth_readings(samples, start, end)
    if readings:
        found["distance_ahead"] = {
            "meaning": "Measured distance in metres from the ego vehicle to whatever fills the centre of the view (t in "
            "seconds), from two cameras side by side. It says nothing about the sides of the view. A gap in the times "
            "means no measurement was possible, not that the way was clear.",
            "readings": [{"t": round(s.t, 2), "m": round(s.depth_m, 2)} for s in readings],
        }
    return found


def build_context_summary(
    tracks_path: str | None,
    kinematics_points: list[dict],
    event_window: dict,
    clip: dict | None = None,
    samples: list[SensorSample] | None = None,
    log_conflict: LogConflict | None = None,
) -> dict:
    """clip: optional {"duration_s", "fps", "width", "height"} of the analysed video.
    samples: optional sensor log on the same timeline as the event window.
    log_conflict: set when the log doesn't fit the video; its speeds are then left out."""
    tracks = load_tracks(tracks_path) if tracks_path else []
    frame_size = (clip.get("width"), clip.get("height")) if clip else None
    summaries, dropped = _summarize_tracks(tracks, event_window, frame_size)
    if log_conflict is None:
        _merge_kinematics(summaries, kinematics_points, event_window)

    # Objects present at the event first, then the longest-lived; cap the list on very busy clips.
    ordered = sorted(
        summaries.values(),
        key=lambda s: (not s.visible_in_event_window, -s.num_detections, s.track_id),
    )
    listed = ordered[:MAX_TRACKS_IN_CONTEXT]

    context = {
        "event_window": event_window,
        "num_tracked_objects": len(summaries),
        "num_short_tracks_dropped": dropped,
        "speed_reliability": _speed_reliability(kinematics_points, log_conflict),
        "tracked_objects": [asdict(s) for s in sorted(listed, key=lambda s: s.track_id)],
    }
    if clip:
        context = {"clip": clip, **context}
    if samples:
        if log_conflict is None:
            context.update(_ego_speed(samples, event_window))
        context.update(_rig_measurements(samples, event_window))
    if len(ordered) > len(listed):
        context["num_tracks_omitted_for_length"] = len(ordered) - len(listed)
    return context
