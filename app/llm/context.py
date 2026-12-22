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
from statistics import median

from app.perception.detect_track import TrackPoint, load_tracks

MIN_DETECTIONS = 3
MAX_TRACKS_IN_CONTEXT = 60
# Box-area ratio (end / start) beyond which an object is called approaching / receding.
APPROACH_RATIO = 1.25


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
    min_speed_mps: float | None = None
    max_speed_mps: float | None = None
    mean_speed_mps: float | None = None
    median_speed_in_event_mps: float | None = None
    speed_error_margin: float | None = None
    kinematics_method: str | None = None
    kinematics_confidence: str | None = None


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


def _merge_kinematics(summaries: dict[int, TrackSummary], kinematics_points: list[dict], event_window: dict) -> None:
    by_id: dict[int, list[dict]] = {}
    for p in kinematics_points:
        by_id.setdefault(p["track_id"], []).append(p)

    for track_id, points in by_id.items():
        if track_id not in summaries:
            continue
        speeds = [p["speed_mps"] for p in points]
        s = summaries[track_id]
        s.min_speed_mps = round(min(speeds), 2)
        s.max_speed_mps = round(max(speeds), 2)
        s.mean_speed_mps = round(sum(speeds) / len(speeds), 2)
        in_window = [p["speed_mps"] for p in points if _in_window(p["t"], event_window)]
        if in_window:
            s.median_speed_in_event_mps = round(median(in_window), 2)
        s.speed_error_margin = points[-1].get("error_margin")
        s.kinematics_method = points[-1]["method"]
        s.kinematics_confidence = points[-1]["confidence"]


def _speed_reliability(kinematics_points: list[dict]) -> str:
    methods = {p["method"] for p in kinematics_points}
    if not methods:
        return "No speed estimates are available. Describe motion qualitatively only."
    if methods == {"fused"}:
        return (
            "Ego speed is measured by the vehicle's sensors; other vehicles' speeds add a coarse vision "
            "estimate (about +/-15%). Treat them as approximate."
        )
    return (
        "Some or all speeds are vision-only, from box movement with an assumed lane width (about +/-35% "
        "or worse). Treat them as rough indications and prefer qualitative wording."
    )


def build_context_summary(
    tracks_path: str | None,
    kinematics_points: list[dict],
    event_window: dict,
    clip: dict | None = None,
) -> dict:
    """clip: optional {"duration_s", "fps", "width", "height"} of the analysed video."""
    tracks = load_tracks(tracks_path) if tracks_path else []
    frame_size = (clip.get("width"), clip.get("height")) if clip else None
    summaries, dropped = _summarize_tracks(tracks, event_window, frame_size)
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
        "speed_reliability": _speed_reliability(kinematics_points),
        "tracked_objects": [asdict(s) for s in sorted(listed, key=lambda s: s.track_id)],
    }
    if clip:
        context = {"clip": clip, **context}
    if len(ordered) > len(listed):
        context["num_tracks_omitted_for_length"] = len(ordered) - len(listed)
    return context
