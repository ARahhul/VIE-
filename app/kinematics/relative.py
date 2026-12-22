"""Relative motion of tracked road users against the camera car: the vision term.

Two signed numbers per moment, both in metres per second:
- forward: how fast the distance changes. Negative = getting closer.
- lateral: how fast it moves sideways. Positive = to the right.

Forward comes from the height of the box. A road user twice as tall in the
picture is half as far away, so the rate at which the box grows gives the
closing speed. Height, not width: a car seen from its side is much wider than
from behind, but just as tall.

Scale is the lane-width prior (3.0-3.5 m for an Indian lane), applied where
the road user is: a car is about 0.43 of a lane's width tall, so its box says
how many pixels one lane is worth at that distance. A device profile with the
camera's height above the road replaces that guess of the vehicle's size with
geometry (see camera.py).

Each number is a straight-line fit over about SPAN_S seconds of boxes. Box
edges jitter by a pixel or two, which between two frames alone reads as tens
of metres per second. The fit averages that out, and what is left of it is
reported as noise_mps.
"""

import math
from dataclasses import dataclass
from statistics import median

import numpy as np

from app.kinematics.camera import Camera
from app.perception.detect_track import TrackPoint

DEFAULT_LANE_WIDTH_M = 3.5
# How tall each kind of road user is, in lane widths.
HEIGHT_IN_LANES = {
    "car": 0.43,
    "truck": 0.86,
    "bus": 0.89,
    "motorcycle": 0.34,
    "bicycle": 0.30,
    "pedestrian": 0.47,
}
SPAN_S = 1.0
# A detection gap longer than this means the track was lost and re-found;
# don't measure motion across it.
MAX_GAP_S = 1.5
# Smaller than this, a pixel of jitter is worth more than the motion.
MIN_BOX_PX = 16
# How far a box edge wanders even on a sharp picture.
JITTER_PX = 1.0
# A box this close to the picture's edge is cut off: its size says nothing.
EDGE_PX = 2
# How far geometry may correct the assumed size of a vehicle.
SIZE_CORRECTION = (0.6, 1.7)


@dataclass
class RelativeMotionPoint:
    t: float
    track_id: int
    forward_mps: float
    lateral_mps: float = 0.0
    distance_m: float | None = None
    noise_mps: float = 0.0  # one standard deviation, from the jitter of the boxes
    growth_per_s: float | None = None  # share by which the box grows each second
    offset_m: float | None = None  # how far to the right of the camera's axis it is

    @property
    def speed_mps(self) -> float:
        return math.hypot(self.forward_mps, self.lateral_mps)


def _is_whole(p: TrackPoint, camera: Camera) -> bool:
    x1, y1, x2, y2 = p.bbox
    return (
        y2 - y1 >= MIN_BOX_PX
        and x1 > EDGE_PX
        and y1 > EDGE_PX
        and x2 < camera.width - EDGE_PX
        and y2 < camera.height - EDGE_PX
    )


def _line(ts: np.ndarray, ys: np.ndarray, floor: float) -> tuple[float, float, float]:
    """(value at the middle, slope, standard deviation of the slope). One pass
    drops the points far off the line: a box that jumped, or lost its wheels
    behind another car. floor is the noise assumed even when the fit is perfect."""
    keep = np.ones(len(ts), dtype=bool)
    for attempt in range(2):
        t, y = ts[keep], ys[keep]
        tm, ym = t.mean(), y.mean()
        sxx = float(((t - tm) ** 2).sum())
        slope = float(((t - tm) * (y - ym)).sum() / sxx) if sxx > 0 else 0.0
        off = np.abs(ys - (ym + slope * (ts - tm)))
        if attempt or len(ts) < 6:
            break
        limit = 3 * max(1.4826 * float(np.median(off)), floor)
        keep = off <= limit
        if keep.all() or keep.sum() < 4:
            break
    spread = math.sqrt(float((off[keep] ** 2).sum()) / (keep.sum() - 2)) if keep.sum() > 2 else 0.0
    middle = float(ts[0] + ts[-1]) / 2
    return ym + slope * (middle - tm), slope, max(spread, floor) / math.sqrt(sxx) if sxx > 0 else 0.0


def compute_relative_motion(
    tracks: list[TrackPoint],
    camera: Camera,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
    span_s: float = SPAN_S,
    pan_px: dict[int, float] | None = None,
) -> list[RelativeMotionPoint]:
    """pan_px: how far the background has slid sideways by each frame (see
    flow.py). When the camera car turns, the whole world swings around it.
    That swing is taken off, so that a parked car doesn't seem to drive."""
    by_track: dict[int, list[TrackPoint]] = {}
    for tp in tracks:
        by_track.setdefault(tp.track_id, []).append(tp)
    pan_px = pan_px or {}

    points: list[RelativeMotionPoint] = []
    for track_id, all_pts in by_track.items():
        # The label can flicker between car and truck; the size must not.
        names = [p.class_name for p in all_pts]
        share = HEIGHT_IN_LANES.get(max(set(names), key=names.count))
        pts = sorted((p for p in all_pts if _is_whole(p, camera)), key=lambda p: p.frame_index)
        if share is None or len(pts) < 2:
            continue
        size_m = lane_width_m * share * _size_correction(pts, camera, lane_width_m * share)

        for segment in _split_at_gaps(pts):
            t = np.array([p.timestamp_s for p in segment])
            height = np.array([p.bbox[3] - p.bbox[1] for p in segment])
            centre = np.array([(p.bbox[0] + p.bbox[2]) / 2 for p in segment]) - camera.centre_x
            pan = np.array([pan_px.get(p.frame_index, 0.0) for p in segment])
            for start, end in _span_pairs(segment, span_s):
                part = slice(start, end + 1)
                jitter = JITTER_PX / float(height[part].mean())
                log_h, growth, growth_sd = _line(t[part], np.log(height[part]), jitter)
                distance = camera.focal_px * size_m / math.exp(log_h)
                # Metres sideways, with the smoothed height as the scale at each moment.
                middle = float(t[start] + t[end]) / 2
                metres_per_px = size_m / np.exp(log_h + growth * (t[part] - middle))
                pan_middle, pan_rate, _ = _line(t[part], pan[part], 0.0)
                aside = (centre[part] - (pan[part] - pan_middle)) * metres_per_px
                offset, lateral, lateral_sd = _line(t[part], aside, JITTER_PX * size_m / math.exp(log_h))
                # Something off to the side also swings nearer or further.
                turn = -pan_rate / camera.focal_px
                points.append(
                    RelativeMotionPoint(
                        t=middle,
                        track_id=track_id,
                        forward_mps=-growth * distance - turn * offset,
                        lateral_mps=lateral,
                        distance_m=distance,
                        noise_mps=math.hypot(growth_sd * distance, lateral_sd),
                        growth_per_s=growth,
                        offset_m=offset,
                    )
                )
    return points


def _size_correction(pts: list[TrackPoint], camera: Camera, size_m: float) -> float:
    """How much taller or smaller than the typical one this vehicle is, from
    where its wheels touch the road. 1 without a known camera height."""
    ratios = []
    for p in pts:
        ground = camera.ground_distance_m(p.bbox[3])
        if ground is not None:
            ratios.append(ground / (camera.focal_px * size_m / (p.bbox[3] - p.bbox[1])))
    if len(ratios) < 3:
        return 1.0
    return min(max(median(ratios), SIZE_CORRECTION[0]), SIZE_CORRECTION[1])


def _split_at_gaps(pts: list[TrackPoint]) -> list[list[TrackPoint]]:
    segments = [[pts[0]]] if pts else []
    for prev, curr in zip(pts, pts[1:]):
        if curr.timestamp_s - prev.timestamp_s > MAX_GAP_S:
            segments.append([curr])
        else:
            segments[-1].append(curr)
    return segments


def _span_pairs(seg: list[TrackPoint], span_s: float) -> list[tuple[int, int]]:
    """(first, last) indices of stretches about span_s long, one per detection
    once the span is filled. A segment shorter than span_s yields one stretch."""
    if len(seg) < 2:
        return []
    if seg[-1].timestamp_s - seg[0].timestamp_s < span_s:
        return [(0, len(seg) - 1)] if seg[-1].timestamp_s > seg[0].timestamp_s else []
    pairs = []
    j = 0
    for i in range(1, len(seg)):
        # Move the start forward while the span would still be at least span_s.
        while j + 1 < i and seg[i].timestamp_s - seg[j + 1].timestamp_s >= span_s:
            j += 1
        if seg[i].timestamp_s - seg[j].timestamp_s >= span_s:
            pairs.append((j, i))
    return pairs
