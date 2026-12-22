"""The report's speeds: one row per road user that matters, and one for the
camera car."""

from dataclasses import dataclass
from statistics import median

from app.kinematics.consistency import LogConflict
from app.kinematics.ego import EgoMotionPoint, ego_speed_at, hardest_braking
from app.kinematics.summary import TrackMotion, summarize_motion
from app.perception.detect_track import TrackPoint
from app.report.clock import clock

MPS_TO_KMH = 3.6
SOURCE_LABELS = {"fused": "Sensor + video", "vision-only": "Video only", "obd": "Vehicle sensor", "gps": "GPS"}
# Road users listed in the table: those seen this close to the accident...
TABLE_WINDOW_S = 10.0
# ...tracked for at least this long (shorter tracks are mostly detector flicker)...
MIN_TRACK_S = 0.5
# ...and at most this many, most relevant first.
MAX_TABLE_ROWS = 8
# Braking is looked for in this stretch before the accident, and named from this strength on.
BRAKING_BEFORE_S = 10.0
MIN_BRAKING_MPS2 = 2.0


@dataclass
class KinematicsSummaryRow:
    actor: str  # "ego_vehicle" | "track_id=7"
    class_name: str | None
    source: str  # key of SOURCE_LABELS
    confidence: str
    typical_mps: float
    error_mps: float | None = None
    event_mps: float | None = None  # at the accident
    event_error_mps: float | None = None
    direction: str | None = None  # in words
    seen: str | None = None  # "0:12.0–0:58.3" on the clip timeline
    name: str | None = None  # the narrative's plain label for this road user, if it named one
    note: str | None = None

    @property
    def track_id(self) -> int | None:
        return int(self.actor.split("=")[1]) if self.actor.startswith("track_id=") else None

    @property
    def label(self) -> str:
        if self.track_id is None:
            return "Camera car"
        if self.name:
            return self.name[0].upper() + self.name[1:]
        return f"Track {self.track_id}"

    @property
    def detail(self) -> str | None:
        """What stands under the label: "car, track 7"."""
        if self.track_id is None:
            return None
        parts = [self.class_name, f"track {self.track_id}" if self.name else None]
        return ", ".join(p for p in parts if p) or None

    @property
    def source_label(self) -> str:
        return SOURCE_LABELS.get(self.source, self.source)

    @property
    def is_relative(self) -> bool:
        """The number says how fast it moved against the camera car, not over the road."""
        return self.source == "vision-only"

    @staticmethod
    def _text(mps: float | None, error: float | None) -> str:
        if mps is None:
            return "–"
        text = f"{mps * MPS_TO_KMH:.0f}"
        return f"{text} ± {max(1, round(error * MPS_TO_KMH))}" if error else text

    @property
    def typical(self) -> str:
        return self._text(self.typical_mps, self.error_mps)

    @property
    def at_event(self) -> str:
        return self._text(self.event_mps, self.event_error_mps)


def _spans(tracks: list[TrackPoint]) -> dict[int, tuple[float, float, str]]:
    """track_id -> (first seen, last seen, class)."""
    by_id: dict[int, list[TrackPoint]] = {}
    for t in tracks:
        by_id.setdefault(t.track_id, []).append(t)
    spans = {}
    for track_id, points in by_id.items():
        times, names = [p.timestamp_s for p in points], [p.class_name for p in points]
        spans[track_id] = (min(times), max(times), max(sorted(set(names)), key=names.count))
    return spans


def _row(motion: TrackMotion, span: tuple[float, float, str], offset: float) -> KinematicsSummaryRow:
    error = motion.error_mps
    if error is None and motion.error_margin is not None:
        error = motion.error_margin * motion.typical_mps
    # "Oncoming" is a word for traffic, not for somebody on foot.
    comes_on_foot = motion.direction == "oncoming" and span[2] == "pedestrian"
    return KinematicsSummaryRow(
        actor=f"track_id={motion.track_id}",
        class_name=span[2],
        source=motion.method,
        confidence=motion.confidence,
        typical_mps=motion.typical_mps,
        error_mps=error,
        event_mps=motion.event_mps,
        event_error_mps=motion.event_error_mps,
        direction="Towards the camera car" if comes_on_foot else motion.direction_label,
        seen=f"{clock(span[0] + offset)}–{clock(span[1] + offset)}",
        note="Two ways of measuring this speed disagree." if motion.flow_agrees is False else None,
    )


def road_user_rows(
    points: list[dict], tracks: list[TrackPoint], offset: float, impact_cut_s: float | None = None
) -> tuple[list[KinematicsSummaryRow], int]:
    """(rows to show, number of tracked road users left out)."""
    spans = _spans(tracks)
    motions = {k: m for k, m in summarize_motion(points, impact_cut_s).items() if k in spans}

    def relevance(track_id: int) -> tuple[bool, float]:
        first, last, _ = spans[track_id]
        near = impact_cut_s is not None and first - TABLE_WINDOW_S <= impact_cut_s <= last + TABLE_WINDOW_S
        return not near, first - last  # those near the accident first, then the longest seen

    lasting = [k for k in motions if spans[k][1] - spans[k][0] >= MIN_TRACK_S]
    # Brief tracks are mostly detector flicker; keep them only if nothing else was tracked.
    shown = sorted(sorted(lasting or motions, key=relevance)[:MAX_TABLE_ROWS])
    return [_row(motions[k], spans[k], offset) for k in shown], len(motions) - len(shown)


def camera_car_row(ego: list[EgoMotionPoint], offset: float, impact_cut_s: float | None) -> KinematicsSummaryRow | None:
    if not ego:
        return None
    at_event = ego_speed_at(ego, impact_cut_s) if impact_cut_s is not None else None
    note = None
    if impact_cut_s is not None:
        braking = hardest_braking(ego, impact_cut_s - BRAKING_BEFORE_S, impact_cut_s)
        if braking and braking[1] >= MIN_BRAKING_MPS2:
            note = f"Hardest braking before the accident: {braking[1]:.1f} m/s² at {clock(braking[0] + offset)}."
    return KinematicsSummaryRow(
        actor="ego_vehicle",
        class_name=None,
        source=ego[0].source,
        confidence="high",
        typical_mps=median(p.speed_mps for p in ego),
        event_mps=at_event.speed_mps if at_event else None,
        note=note,
    )


def conflict_warning(conflict: LogConflict | None, offset: float) -> str | None:
    if conflict is None:
        return None
    span = f"Between {clock(conflict.start_s + offset)} and {clock(conflict.end_s + offset)}"
    what = {
        "log_moves": f"{span} the sensor log says the camera car was driving, but the video shows it standing still.",
        "video_moves": f"{span} the sensor log says the camera car stood still, but the video shows it moving.",
        "unrelated": "The speed in the sensor log and the movement in the video don't follow each other.",
        "log_too_fast": f"{span} parked vehicles go by far slower than the speed in the sensor log. That speed may be in "
        "another unit, such as km/h instead of m/s.",
        "log_too_slow": f"{span} parked vehicles go by far faster than the speed in the sensor log. That speed may be in "
        "another unit.",
        "log_unsteady": f"{span} the speed in the sensor log doesn't match how fast parked vehicles and oncoming traffic "
        "go by in the video. For at least a part of that time it can't be this car's speed.",
    }[conflict.kind]
    return (
        f"The sensor log and the video don't fit together. {what} Check that both files are from the same drive and "
        "start at the same moment. Until then, don't rely on the speeds in this report."
    )
