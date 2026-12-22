"""Stills from around the accident, with the road users boxed and their
speeds written in."""

from dataclasses import dataclass
from pathlib import Path

import cv2

from app.kinematics.ego import EgoMotionPoint, ego_speed_at
from app.perception.detect_track import TrackPoint
from app.perception.draw import draw_caption, draw_tracks

MOMENTS_S = (-5.0, -2.0, -1.0, 0.0, 2.0)  # around the accident
MAX_WIDTH = 960
# A speed is written on a still only when it was measured this close to it.
SPEED_GAP_S = 0.6
MPS_TO_KMH = 3.6


@dataclass
class EvidenceFrame:
    label: str  # "5 s before impact" | "At impact" | ...
    timestamp_s: float  # clip timeline
    image_path: str
    aspect: float = 16 / 9  # width : height


def speed_note(point: dict) -> str | None:
    """A road user's speed in a few characters, as written into the still
    (OpenCV's fonts are plain ASCII, so no "±"). None when the reading is too
    unsure for that: a picture gets passed on without the report around it."""
    fused = point["method"] == "fused"
    if point.get("flow_agrees") is not True or (fused and point.get("confidence") == "low"):
        return None
    kmh = point["speed_mps"] * MPS_TO_KMH
    error = point.get("error_mps")
    amount = f"{kmh:.0f} km/h" if error is None else f"{kmh:.0f} +/-{max(1, round(error * MPS_TO_KMH))} km/h"
    if fused:
        return "standing" if point.get("direction") == "standing" else amount
    verb = {"closing": "closing", "leaving": "leaving"}.get(point.get("direction") or "")
    return f"{verb} {amount}" if verb else None


def _notes(points: list[dict], t: float) -> dict[int, str]:
    nearest: dict[int, dict] = {}
    for p in points:
        gap = abs(p["t"] - t)
        best = nearest.get(p["track_id"])
        if gap <= SPEED_GAP_S and (best is None or gap < abs(best["t"] - t)):
            nearest[p["track_id"]] = p
    notes = {track_id: speed_note(p) for track_id, p in nearest.items()}
    return {track_id: note for track_id, note in notes.items() if note}


def _label(delta: float, impact_known: bool) -> str:
    if not impact_known:
        return "Middle of the window" if abs(delta) < 0.05 else f"{abs(delta):.1f} s {'after' if delta > 0 else 'before'} the middle"
    return "At impact" if abs(delta) < 0.05 else f"{abs(delta):.1f} s {'after' if delta > 0 else 'before'} impact"


def extract_evidence_frames(
    video_path: str,
    tracks: list[TrackPoint],
    output_dir: Path,
    impact_s: float | None,
    offset: float = 0.0,
    speeds: list[dict] | None = None,
    ego: list[EgoMotionPoint] | None = None,
) -> list[EvidenceFrame]:
    """Frames before, at and after the accident (cut timeline in, clip
    timeline out). Without a known accident time, the middle of the cut
    stands in for it. speeds: the rows of kinematics.json."""
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return []
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            return []
        centre = impact_s if impact_s is not None else count / fps / 2

        by_frame: dict[int, list[TrackPoint]] = {}
        for t in tracks:
            by_frame.setdefault(t.frame_index, []).append(t)

        output_dir.mkdir(parents=True, exist_ok=True)
        frames: list[EvidenceFrame] = []
        for idx in sorted({min(count - 1, max(0, round((centre + m) * fps))) for m in MOMENTS_S}):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            t = idx / fps
            draw_tracks(frame, by_frame.get(idx, []), _notes(speeds or [], t))
            own = ego_speed_at(ego, t) if ego else None
            if own is not None:
                draw_caption(frame, f"Camera car: {own.speed_mps * MPS_TO_KMH:.0f} km/h")
            h, w = frame.shape[:2]
            if w > MAX_WIDTH:
                frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
            path = output_dir / f"evidence_{len(frames) + 1}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            label = _label(t - centre, impact_s is not None)
            frames.append(EvidenceFrame(label, timestamp_s=t + offset, image_path=str(path), aspect=w / h))
        return frames
    finally:
        cap.release()
