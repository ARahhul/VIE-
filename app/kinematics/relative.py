"""Relative motion of tracked vehicles vs. the ego frame — the vision term.

Scale recovery here is the lane-width prior (~3.0-3.5m for an Indian
highway/urban lane): the coarsest of the three methods in the architecture
notes, used because it needs no per-frame vanishing-point estimation.
Homography/vanishing-point calibration (method 2) and Depth Anything V2
(method 3, scale-anchored by 1 or 2) are the documented upgrade path once
Phase 4 has calibrated test clips to validate against — this MVP scale
should be treated as coarse, not production-grade.

Speed is measured over a span of about SPAN_S seconds rather than between
consecutive frames. Box centres jitter by a few pixels per frame; over a
1/30 s step that jitter alone reads as several m/s. Measuring over ~0.5 s
divides that noise by ~15 while still resolving braking and swerves.
"""

from dataclasses import dataclass

from app.perception.detect_track import TrackPoint

DEFAULT_LANE_WIDTH_M = 3.5
# Fraction of frame width assumed to correspond to one lane, at the vehicle's
# on-screen scale — a placeholder until vanishing-point calibration lands.
ASSUMED_LANE_WIDTH_FRACTION = 0.3
SPAN_S = 0.5
# A detection gap longer than this means the track was lost and re-found;
# don't measure motion across it.
MAX_GAP_S = 1.5


@dataclass
class RelativeMotionPoint:
    t: float
    track_id: int
    speed_mps: float  # relative to the ego vehicle, magnitude only


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def compute_relative_motion(
    tracks: list[TrackPoint],
    frame_width: int,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
    span_s: float = SPAN_S,
) -> list[RelativeMotionPoint]:
    meters_per_pixel = lane_width_m / (frame_width * ASSUMED_LANE_WIDTH_FRACTION)

    by_track: dict[int, list[TrackPoint]] = {}
    for tp in tracks:
        by_track.setdefault(tp.track_id, []).append(tp)

    points: list[RelativeMotionPoint] = []
    for track_id, pts in by_track.items():
        pts.sort(key=lambda p: p.frame_index)
        for segment in _split_at_gaps(pts):
            for prev, curr in _span_pairs(segment, span_s):
                dt = curr.timestamp_s - prev.timestamp_s
                (px1, py1), (px2, py2) = _bbox_center(prev.bbox), _bbox_center(curr.bbox)
                pixel_dist = ((px2 - px1) ** 2 + (py2 - py1) ** 2) ** 0.5
                speed_mps = (pixel_dist * meters_per_pixel) / dt
                points.append(RelativeMotionPoint(t=curr.timestamp_s, track_id=track_id, speed_mps=speed_mps))
    return points


def _split_at_gaps(pts: list[TrackPoint]) -> list[list[TrackPoint]]:
    segments = [[pts[0]]] if pts else []
    for prev, curr in zip(pts, pts[1:]):
        if curr.timestamp_s - prev.timestamp_s > MAX_GAP_S:
            segments.append([curr])
        else:
            segments[-1].append(curr)
    return segments


def _span_pairs(seg: list[TrackPoint], span_s: float) -> list[tuple[TrackPoint, TrackPoint]]:
    """(start, end) pairs about span_s apart, one per detection once the span
    is filled. A segment shorter than span_s yields one end-to-end pair."""
    if len(seg) < 2:
        return []
    if seg[-1].timestamp_s - seg[0].timestamp_s < span_s:
        return [(seg[0], seg[-1])] if seg[-1].timestamp_s > seg[0].timestamp_s else []
    pairs = []
    j = 0
    for i in range(1, len(seg)):
        # Move the start forward while the span would still be at least span_s.
        while j + 1 < i and seg[i].timestamp_s - seg[j + 1].timestamp_s >= span_s:
            j += 1
        if seg[i].timestamp_s - seg[j].timestamp_s >= span_s:
            pairs.append((seg[j], seg[i]))
    return pairs
