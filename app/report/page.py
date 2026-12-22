"""The report as data, for the page that shows it next to the video.

Built from the same ReportContext as the PDF, so both always say the same.
Everything the page needs is stored next to the report, in review/: page.json
(the report), boxes.json (where each road user is, picture by picture) and
review_*.mp4 (the analysed video in a form browsers play). Investigations from
before the page existed get theirs the first time somebody opens them.

Times in page.json are seconds of the uploaded clip. boxes.json belongs to the
analysed video, so it counts that video's pictures and seconds.
"""

import json
import logging
import os
import statistics
import threading
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from app.db.models import VideoAsset
from app.kinematics.ego import compute_ego_motion
from app.kinematics.measure import Kinematics, load_kinematics
from app.kinematics.sensor_log import SensorSample, load_sensor_log
from app.perception.detect_track import TrackPoint, load_tracks
from app.preprocessing.playable import make_playable
from app.report.build import ReportContext, build_report_context
from app.report.frames import speed_note
from app.report.speeds import MPS_TO_KMH

logger = logging.getLogger("vie.page")

# Raise this when the shape of page.json or boxes.json changes: older ones are then built again.
FORMAT = 1
MAX_CHART_POINTS = 400
GRAVITY = 9.81
# Boxes are stored as thousandths of the picture's width and height.
UNIT = 1000

_lock = threading.Lock()


def _thin(points: list[list[float]], keep_peaks: bool = False) -> list[list[float]]:
    """At most MAX_CHART_POINTS of [t, value]: of every stretch the middle
    one, or the highest where a short peak is what matters."""
    if len(points) <= MAX_CHART_POINTS:
        return points
    size = len(points) / MAX_CHART_POINTS
    groups = [points[int(i * size) : int((i + 1) * size)] for i in range(MAX_CHART_POINTS)]
    return [max(g, key=lambda p: p[1]) if keep_peaks else g[len(g) // 2] for g in groups if g]


def _series(samples: list[SensorSample], offset: float, end_s: float) -> dict:
    """What the sensors recorded during the analysed part of the clip."""
    samples = [s for s in samples if 0 <= s.t <= end_s]

    def at(t: float) -> float:
        return round(t + offset, 2)

    speed = [[at(p.t), round(p.speed_mps * MPS_TO_KMH, 1)] for p in compute_ego_motion(samples) if 0 <= p.t <= end_s]
    felt = [(s.t, s.imu_magnitude) for s in samples if s.imu_magnitude is not None]
    rest = statistics.median(m for _, m in felt) if felt else 0.0
    shake = [[at(t), round(abs(m - rest) / GRAVITY, 3)] for t, m in felt]
    return {
        "speed": _thin(speed),
        "shake": _thin(shake, keep_peaks=True),
        "distance": [[at(s.t), round(s.depth_m, 2)] for s in samples if s.depth_m is not None],
        "switches": [{"t": at(s.t), "name": s.impact_switch} for s in samples if s.impact_switch],
    }


def _video_facts(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return {"fps": 0.0, "duration_s": 0.0, "width": 0, "height": 0}
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return {"fps": round(fps, 3), "duration_s": round(frames / fps, 3) if fps > 0 else 0.0, "width": width, "height": height}


def page_data(ctx: ReportContext, samples: list[SensorSample], video: dict, folder: Path) -> dict:
    offset = ctx.window_s[0] if ctx.window_s else 0.0
    end_s = (ctx.window_s[1] - offset) if ctx.window_s else video["duration_s"]
    return {
        "format": FORMAT,
        "incident_id": ctx.incident_id,
        "generated_at": ctx.generated_at,
        # Goes into the addresses of the videos and pictures, so a browser never shows those of an earlier run.
        "version": str(time.time_ns() // 1_000_000),
        "summary": ctx.executive_summary,
        "contact": ctx.contact_label,
        "impact_s": ctx.impact_s,
        "window": {"start_s": offset, "end_s": round(offset + end_s, 2)},
        "warnings": ctx.warnings,
        "case_details": ctx.case_details,
        "at_a_glance": ctx.at_a_glance,
        "events": [
            {
                "start_s": e.start_s,
                "end_s": e.end_s,
                "who": e.who,
                "track_id": e.track_id,
                "what": e.what,
                "where": e.where,
                "how": e.how,
                "confidence": e.confidence,
                "verified": e.verified,
                "note": e.note,
                "seen_s": e.evidence_s,
            }
            for e in ctx.timeline
        ],
        "factors": [{**asdict(f), "label": f.label} for f in ctx.factors],
        "speeds": [
            {
                "track_id": r.track_id,
                "label": r.label,
                "detail": r.detail,
                "seen": r.seen,
                "direction": r.direction,
                "typical": r.typical,
                "at_event": r.at_event,
                "source": r.source_label,
                "relative": r.is_relative,
                "confidence": r.confidence,
                "note": r.note,
            }
            for r in ctx.kinematics
        ],
        "speeds_left_out": ctx.kinematics_omitted,
        "distances": [asdict(d) for d in ctx.distances],
        "distance_note": ctx.distance_note,
        "driver": None if ctx.driver is None else {"note": ctx.driver.note, "rows": [asdict(r) for r in ctx.driver.rows]},
        "frames": [
            {
                "label": f.label,
                "t": round(f.timestamp_s, 2),
                "aspect": round(f.aspect, 3),
                "file": Path(f.image_path).resolve().relative_to(folder.resolve()).as_posix(),
            }
            for f in ctx.evidence_frames
        ],
        "confidence": [asdict(c) for c in ctx.confidence_list],
        "limitations": ctx.limitations,
        "disclaimer": ctx.disclaimer,
        "series": _series(samples, offset, end_s),
        "video": {**video, "starts_at_s": offset},
    }


def boxes_data(tracks: list[TrackPoint], kinematics: Kinematics, names: dict[int, str], video: dict) -> dict:
    """Per road user: the picture it first appears in, then its box in every
    picture from there on (null where it was lost), and its speed in words."""
    by_id: dict[int, dict[int, TrackPoint]] = {}
    for t in tracks:
        by_id.setdefault(t.track_id, {})[t.frame_index] = t
    # Speeds that contradict the video are explained in a warning, not drawn next to it.
    speeds: dict[int, list] = {}
    for p in kinematics.points if kinematics.log_conflict is None else []:
        note = speed_note(p)
        if note:
            speeds.setdefault(p["track_id"], []).append([round(p["t"], 1), note.replace("+/-", "± ")])
    w, h = max(1, video["width"]), max(1, video["height"])
    out = []
    for track_id, points in sorted(by_id.items()):
        first, last = min(points), max(points)
        kinds = [p.class_name for p in points.values()]
        out.append(
            {
                "id": track_id,
                "kind": max(sorted(set(kinds)), key=kinds.count),
                "name": names.get(track_id),
                "first": first,
                "boxes": [
                    [round(v * UNIT / side) for v, side in zip(points[i].bbox, (w, h, w, h))] if i in points else None
                    for i in range(first, last + 1)
                ],
                "speeds": speeds.get(track_id, []),
            }
        )
    return {"fps": video["fps"], "unit": UNIT, "tracks": out}


def _write(path: Path, data: dict) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(part, path)


def _exists(path: str | None) -> bool:
    return bool(path) and Path(path).is_file()


def write_page(asset: VideoAsset, ctx: ReportContext, folder: Path, sensor_log_path: str | None) -> dict:
    """Stores what the page needs. The videos are made by playable_video()."""
    review = folder / "review"
    review.mkdir(parents=True, exist_ok=True)
    samples = load_sensor_log(sensor_log_path) if _exists(sensor_log_path) else []
    video = _video_facts(asset.processed_path or asset.file_path)
    data = page_data(ctx, samples, video, folder)
    tracks = load_tracks(asset.tracks_path) if _exists(asset.tracks_path) else []
    kinematics = load_kinematics(asset.kinematics_path) if _exists(asset.kinematics_path) else Kinematics()
    names = {r.track_id: r.name for r in ctx.kinematics if r.track_id is not None and r.name}
    names |= {e.track_id: e.who for e in ctx.timeline if e.track_id is not None}
    _write(review / "boxes.json", boxes_data(tracks, kinematics, names, video))
    _write(review / "page.json", data)
    return data


def load_page(asset: VideoAsset, folder: Path) -> dict:
    """The stored page, built first if it is missing or in an older format."""
    stored = folder / "review" / "page.json"
    with _lock:
        if stored.is_file():
            data = json.loads(stored.read_text(encoding="utf-8"))
            if data.get("format") == FORMAT:
                return data
        log = folder / "sensor_log_segment.json"
        log_path = str(log) if log.is_file() else None
        # Stills of its own: the ones the existing PDF was made from stay as they are.
        ctx = build_report_context(asset, folder / "review" / "stills", log_path)
        return write_page(asset, ctx, folder, log_path)


def playable_video(asset: VideoAsset, folder: Path, driver: bool = False) -> Path | None:
    """The analysed video (or the driver camera's) as H.264, made when it is
    missing. None when it can't be made."""
    source = asset.driver_segment_path if driver else (asset.processed_path or asset.file_path)
    if not _exists(source):
        return None
    # Named after the video it was made from, so an investigation that runs again gets a new one.
    name = "driver" if driver else "review"
    target = folder / "review" / f"{name}_{Path(source).stat().st_mtime_ns // 1_000_000}.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not make_playable(source, str(target)):
        return None
    for old in target.parent.glob(f"{name}_*.mp4"):
        if old != target and not old.name.endswith(".part.mp4"):
            try:
                old.unlink()
            except OSError:  # Windows: somebody is still watching it
                logger.info("could not remove %s yet", old)
    return target
