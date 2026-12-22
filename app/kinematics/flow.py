"""Motion measured from the picture itself (optical flow).

It never looks at the size of the detector's boxes, so it can check them.
One pass over the video gives three things:

- pan: how far the whole background has slid sideways. When the camera car
  turns, everything in view slides along with it, and relative.py has to take
  that off before it can say who really moved sideways.
- growth: how fast the surface of each tracked road user spreads out in the
  picture (dense flow, Farneback). That is the closing rate relative.py reads from the height of the
  box, measured a second, independent way (see check_growth).
- scene: how much the background moves at all, to hold the speed in the sensor
  log against what the video shows (see consistency.py).
"""

from dataclasses import dataclass, field
from statistics import median

import cv2
import numpy as np

from app.kinematics.relative import RelativeMotionPoint
from app.perception.detect_track import TrackPoint

# The background is worked out on a small copy: 75 s of video then take seconds.
WORK_WIDTH = 480
BACKGROUND_STEP_S = 0.13
# Each road user is worked out on its own cut-out, brought to about this many
# pixels tall. On the small copy, a distant car would melt into the road around it.
CROP_BOX_PX = 72
CROP_MARGIN = 0.35
CROP_STEP_S = 0.2
MAX_CROPS = 10  # per moment, largest first
# Smaller than this in the video, a road user has too little surface to measure.
MIN_BOX_PX = 24
# Flow means nothing on a surface without texture (sky, a plain road).
MIN_TEXTURE = 24.0
MIN_SAMPLES = 15
# A bigger slide between two steps than this share of the width is a cut or a mismatch, not a turn.
MAX_SLIDE = 0.12
# The two measurements may differ by this much before they count as disagreeing.
TOLERANCE_MPS = 2.5
TOLERANCE_SHARE = 0.4


@dataclass
class FlowMeasurements:
    pan_px: dict[int, float] = field(default_factory=dict)  # frame -> pixels of the analysed video, right = positive
    scene: list[tuple[float, float]] = field(default_factory=list)  # (t, share of the picture's width per second)
    growth: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # track -> (t, share per second)


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Least squares with one pass that drops the points far off the fit
    (another vehicle passing in front, a reflection)."""
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    off = np.abs(b - a @ x)
    keep = off <= max(3 * 1.4826 * float(np.median(off)), 0.05)
    if keep.all():
        return x
    if keep.sum() < a.shape[1] + 2:
        return None
    x, *_ = np.linalg.lstsq(a[keep], b[keep], rcond=None)
    return x


def _flow(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(before, after, None, 0.5, 3, 15, 2, 5, 1.1, 0)


def _texture(picture: np.ndarray) -> np.ndarray:
    return np.abs(cv2.Sobel(picture, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(picture, cv2.CV_32F, 0, 1))


def _box_growth(before: np.ndarray, after: np.ndarray, old: list[float], new: list[float]) -> float | None:
    """By what share the surface of a road user grows between two pictures.
    old and new are its boxes, used only to find it, not to measure it."""
    w, h = old[2] - old[0], old[3] - old[1]
    if min(w, h) < MIN_BOX_PX:
        return None
    zoom = min(2.0, CROP_BOX_PX / h)
    cx, cy = (old[0] + old[2]) / 2, (old[1] + old[3]) / 2
    half_w, half_h = w * (0.5 + CROP_MARGIN), h * (0.5 + CROP_MARGIN)
    size = (round(2 * half_w * zoom), round(2 * half_h * zoom))
    shift = (round((new[0] + new[2]) / 2 - cx), round((new[1] + new[3]) / 2 - cy))

    def crop(picture, x, y):
        m = np.float32([[zoom, 0, -(x - half_w) * zoom], [0, zoom, -(y - half_h) * zoom]])
        return cv2.warpAffine(picture, m, size, flags=cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    a, b = crop(before, cx, cy), crop(after, cx + shift[0], cy + shift[1])
    flow, texture = _flow(a, b), _texture(a)
    # The rim of a box is road and sky, not vehicle.
    gx, gy = np.meshgrid(
        np.arange(int(size[0] / 2 - 0.35 * w * zoom), int(size[0] / 2 + 0.35 * w * zoom), 3),
        np.arange(int(size[1] / 2 - 0.35 * h * zoom), int(size[1] / 2 + 0.35 * h * zoom), 3),
    )
    gx, gy = gx.ravel(), gy.ravel()
    good = texture[gy, gx] >= MIN_TEXTURE
    if good.sum() < MIN_SAMPLES:
        return None
    gx, gy = gx[good], gy[good]
    dx, dy = gx - gx.mean(), gy - gy.mean()
    # u = shift_x + growth*dx - turn*dy ; v = shift_y + growth*dy + turn*dx
    one, nil = np.ones_like(dx), np.zeros_like(dx)
    lines = np.concatenate([np.stack([one, nil, dx, -dy], 1), np.stack([nil, one, dy, dx], 1)])
    x = _solve(lines, np.concatenate([flow[gy, gx, 0], flow[gy, gx, 1]]))
    return None if x is None else float(x[2])


def _background(before: np.ndarray, after: np.ndarray, boxes: list[list[float]]) -> tuple[float | None, float | None]:
    """(how much the background moved, how far it slid sideways), in pixels,
    from corners followed from one picture to the next."""
    h, w = before.shape
    mask = np.full_like(before, 255)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, int(y1) - 4) : max(0, int(y2) + 5), max(0, int(x1) - 4) : max(0, int(x2) + 5)] = 0
    corners = cv2.goodFeaturesToTrack(before, maxCorners=400, qualityLevel=0.02, minDistance=7, mask=mask)
    if corners is None or len(corners) < MIN_SAMPLES:
        return None, None
    found, status, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None, winSize=(17, 17), maxLevel=3)
    kept = status.ravel() == 1
    start, shift = corners[kept, 0], (found - corners)[kept, 0]
    if len(start) < MIN_SAMPLES:
        return None, None
    moved = float(np.percentile(np.hypot(shift[:, 0], shift[:, 1]), 75))

    far = (start[:, 1] > h * 0.2) & (start[:, 1] < h * 0.6)  # around the horizon, where things are far away
    if far.sum() < MIN_SAMPLES:
        return moved, None
    x = start[far, 0].astype(float) - w / 2
    # Driving straight spreads the view out from the middle; only the shift at the middle is a turn.
    fit = _solve(np.stack([np.ones_like(x), x], 1), shift[far, 0].astype(float))
    if fit is None or abs(fit[0]) > MAX_SLIDE * w:
        return moved, None
    return moved, float(fit[0])


def measure_flow(video_path: str, tracks: list[TrackPoint]) -> FlowMeasurements:
    by_frame: dict[int, dict[int, list[float]]] = {}
    for p in tracks:
        by_frame.setdefault(p.frame_index, {})[p.track_id] = p.bbox

    out = FlowMeasurements()
    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        back_step, crop_step = max(1, round(BACKGROUND_STEP_S * fps)), max(1, round(CROP_STEP_S * fps))
        scale = 1.0
        last_small = last_full = None
        pan, index = 0.0, 0
        out.pan_px[0] = 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            due_back, due_crop = index % back_step == 0, index % crop_step == 0
            if due_back or due_crop:
                full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if due_back:
                scale = min(1.0, WORK_WIDTH / full.shape[1])
                size = (round(full.shape[1] * scale), round(full.shape[0] * scale))
                small = cv2.resize(full, size, interpolation=cv2.INTER_AREA)
                if last_small is not None:
                    boxes = [[v * scale for v in b] for b in by_frame.get(index - back_step, {}).values()]
                    moved, slid = _background(last_small, small, boxes)
                    if moved is not None:
                        out.scene.append(((index - back_step / 2) / fps, moved / size[0] * fps / back_step))
                    slid = (slid or 0.0) / scale
                    for k in range(1, back_step + 1):
                        out.pan_px[index - back_step + k] = pan + slid * k / back_step
                    pan += slid
                last_small = small
            if due_crop:
                if last_full is not None:
                    old, new = by_frame.get(index - crop_step, {}), by_frame.get(index, {})
                    both = sorted(old.keys() & new.keys(), key=lambda i: old[i][1] - old[i][3])[:MAX_CROPS]
                    for track_id in both:
                        growth = _box_growth(last_full, full, old[track_id], new[track_id])
                        if growth is not None:
                            t = (index - crop_step / 2) / fps
                            out.growth.setdefault(track_id, []).append((t, growth * fps / crop_step))
                last_full = full
            index += 1
        for k in range(index):  # the frames after the last full step
            out.pan_px.setdefault(k, pan)
        return out
    finally:
        cap.release()


def check_growth(
    points: list[RelativeMotionPoint], growth: dict[int, list[tuple[float, float]]], span_s: float
) -> list[bool | None]:
    """For each point: do the box and the flow agree on the closing speed?
    None where the flow could not be measured. A disagreement is reported as
    such and never averaged away: one of the two is wrong, and nothing here
    says which."""
    verdicts: list[bool | None] = []
    for p in points:
        near = [g for t, g in growth.get(p.track_id, []) if abs(t - p.t) <= span_s / 2]
        if len(near) < 3 or p.distance_m is None or p.growth_per_s is None:
            verdicts.append(None)
            continue
        from_flow, from_box = -median(near) * p.distance_m, -p.growth_per_s * p.distance_m
        allowed = max(TOLERANCE_MPS, TOLERANCE_SHARE * max(abs(from_flow), abs(from_box)), 2 * p.noise_mps)
        verdicts.append(abs(from_flow - from_box) <= allowed)
    return verdicts
