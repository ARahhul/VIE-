"""The kinematics stage in one place: tracks, video and sensor log in,
checked speeds out.

What it writes (kinematics.json) is the only source of speeds for the
report, the video-LLM's context and the claim checks, so a number that
appears in any of them can be traced back to one row here.
"""

import json
from dataclasses import asdict, dataclass, field
from statistics import median

import cv2

from app.db.models import DeviceProfile
from app.kinematics.absolute import fuse_absolute_speed
from app.kinematics.camera import Camera, camera_for
from app.kinematics.consistency import LogConflict, find_log_conflict
from app.kinematics.ego import EgoMotionPoint, compute_ego_motion
from app.kinematics.flow import check_growth, measure_flow
from app.kinematics.relative import SPAN_S, RelativeMotionPoint, compute_relative_motion
from app.kinematics.sensor_log import SensorSample
from app.kinematics.standing import MIN_READINGS, find_standing
from app.perception.detect_track import TrackPoint

# 250 km/h. A faster "reading" is a box that jumped or was a few pixels small, not a road user.
MAX_PLAUSIBLE_MPS = 70.0
# A road user in view for less than this is mostly entering, leaving or half hidden, which changes
# the size of its box as much as its motion does.
MIN_TRUSTED_TRACK_S = 2.0
# One oncoming vehicle may race. This many in a row, all faster than 144 km/h, don't.
MAX_ONCOMING_MPS = 40.0
MIN_ONCOMING = 4


@dataclass
class Kinematics:
    points: list[dict] = field(default_factory=list)
    method: str = "none"  # fused | vision-only | mixed | none
    camera: dict = field(default_factory=dict)  # how well the camera is known, see measure_motion
    log_conflict: LogConflict | None = None


def _frame_size(video_path: str) -> tuple[int, int]:
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return 0, 0
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


def fit_scale(
    tracks: list[TrackPoint],
    relative: list[RelativeMotionPoint],
    agrees: list[bool | None],
    ego: list[EgoMotionPoint],
    camera: Camera,
    pan_px: dict[int, float] | None = None,
) -> tuple[Camera, list[RelativeMotionPoint], LogConflict | None]:
    """Holds the scale of the picture and the speed in the log against parked
    vehicles (see standing.py). Returns the camera to use and the motion seen
    with it, or, when no lens can explain what is seen, what is wrong with the log."""
    standing = find_standing(relative, agrees, ego)
    if standing is None:
        return camera, relative, None
    if not camera.explains(standing.share):
        kind = "log_too_fast" if standing.share < 1 else "log_too_slow"
        return camera, relative, LogConflict(standing.start_s, standing.end_s, kind)
    if camera.focal_known:
        return camera, relative, None

    fitted = camera.corrected(standing.share, standing.vehicles)
    motion = compute_relative_motion(tracks, fitted, pan_px=pan_px)
    # The lens stays the same for the whole clip, so it has to suit the rest of the traffic too.
    oncoming: dict[int, list[tuple[float, float]]] = {}
    for p, ok in zip(fuse_absolute_speed(motion, ego, fitted.scale_error), agrees):
        if p.direction == "oncoming" and ok is not False:
            oncoming.setdefault(p.track_id, []).append((p.t, p.speed_mps))
    seen = sorted((median(t for t, _ in rows), median(v for _, v in rows)) for rows in oncoming.values() if len(rows) >= MIN_READINGS)
    for i in range(len(seen) - MIN_ONCOMING + 1):
        row = seen[i : i + MIN_ONCOMING]
        if min(v for _, v in row) > MAX_ONCOMING_MPS:
            start, end = min(standing.start_s, row[0][0]), max(standing.end_s, row[-1][0])
            return camera, relative, LogConflict(start, end, "log_unsteady")
    return fitted, motion, None


def measure_motion(
    video_path: str,
    tracks: list[TrackPoint],
    samples: list[SensorSample] | None = None,
    profile: DeviceProfile | None = None,
    source_video_path: str | None = None,
) -> Kinematics:
    """source_video_path: the video before the quality gate, whose size the
    device profile describes."""
    width, height = _frame_size(video_path)
    if not width or not height:
        return Kinematics()
    source_size = _frame_size(source_video_path) if source_video_path else (width, height)
    camera = camera_for(profile, width, height, source_size if all(source_size) else None)
    ego = compute_ego_motion(samples) if samples else []

    flow = measure_flow(video_path, tracks) if tracks or ego else None
    pan_px = flow.pan_px if flow else None
    relative = compute_relative_motion(tracks, camera, pan_px=pan_px)
    agrees = check_growth(relative, flow.growth, SPAN_S) if flow else [None] * len(relative)

    conflict = find_log_conflict(ego, flow.scene) if flow else None
    if ego and conflict is None:
        camera, relative, conflict = fit_scale(tracks, relative, agrees, ego, camera, pan_px)
    walkers = {t.track_id for t in tracks if t.class_name == "pedestrian"}
    absolute = fuse_absolute_speed(relative, ego or None, camera.scale_error, camera.may_stand_shares, walkers)
    seen: dict[int, tuple[float, float]] = {}
    for t in tracks:
        first, last = seen.get(t.track_id, (t.timestamp_s, t.timestamp_s))
        seen[t.track_id] = min(first, t.timestamp_s), max(last, t.timestamp_s)
    points = []
    for p, ok in zip(absolute, agrees):
        if p.speed_mps > MAX_PLAUSIBLE_MPS:
            continue
        row = {k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(p).items()}
        first, last = seen[p.track_id]
        # Two measurements that contradict each other: neither gets to look certain.
        doubtful = ok is False or conflict is not None or last - first < MIN_TRUSTED_TRACK_S
        points.append({**row, "confidence": "low" if doubtful else p.confidence, "flow_agrees": ok})
    methods = {p["method"] for p in points}
    return Kinematics(
        points=points,
        method="none" if not methods else methods.pop() if len(methods) == 1 else "mixed",
        camera={
            "focal_known": camera.focal_known,
            "mount_known": camera.mount_height_m is not None,
            "standing_vehicles": camera.standing_vehicles,
            "focal_share": round(camera.focal_px / width, 3),
            "scale_error": round(camera.scale_error, 3),
        },
        log_conflict=conflict,
    )


def save_kinematics(result: Kinematics, path: str) -> None:
    with open(path, "w") as f:
        json.dump(asdict(result), f)


def load_kinematics(path: str | None) -> Kinematics:
    """Reads kinematics.json. Investigations from before the speeds had a
    direction stored a bare list of points; those still load."""
    if not path:
        return Kinematics()
    with open(path) as f:
        raw = json.load(f)
    if isinstance(raw, list):
        methods = {p["method"] for p in raw}
        return Kinematics(points=raw, method=methods.pop() if len(methods) == 1 else "mixed" if methods else "none")
    conflict = raw.pop("log_conflict", None)
    return Kinematics(**raw, log_conflict=LogConflict(**conflict) if conflict else None)
