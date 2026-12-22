"""Assembles the report context from whatever the pipeline produced.

Structure, in reading order:
1. Case details: what was analysed and how the accident was located.
2. Findings at a glance: contact visible, road users, claim counts, speed data.
3. Summary: the narrative's own paragraph, or a plain statement of the gap.
4. Sequence of events: verified claims in time order, unverified ones marked.
5. Road users and speeds.
6. Distance ahead, when the rig's cameras measured it.
7. Frames before, at and after the accident.
8. Method and limitations.

All times are shown on the uploaded clip's timeline (m:ss). The pipeline
works on the cut window, so cut-relative times are shifted by the window's
start. Every section degrades explicitly: a missing narrative is a stated
gap, not an empty page. Raw exception text never reaches the report.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median

import cv2

from app.db.models import VideoAsset
from app.kinematics.ego import compute_ego_motion
from app.kinematics.distance import MOMENTS_BEFORE_IMPACT_S, last_before, reading_at
from app.kinematics.sensor_log import MIN_JOLT_G, SensorSample, load_sensor_log
from app.perception.detect_track import TrackPoint, load_tracks

DISCLAIMER = (
    "This is an AI-assisted draft investigation report, not a certified forensic or legal "
    "document. It describes what the footage and sensor data support; it does not determine "
    "fault or liability."
)

MPS_TO_KMH = 3.6
_METHOD_LABELS = {
    "fused": "Sensor + video",
    "vision-only": "Video, relative to camera car",
    "obd_gps": "Vehicle sensors",
}
# Road users listed in the speeds table: those seen this close to the impact...
TABLE_WINDOW_S = 10.0
# ...tracked for at least this long (shorter tracks are mostly detector flicker)...
MIN_TRACK_S = 0.5
# ...and at most this many, most relevant first.
MAX_TABLE_ROWS = 8
_SOURCE_LABELS = {"sensor_log": "Impact spike in the sensor log", "user": "Entered by the uploader"}
_CONTACT_LABELS = {
    "yes": ("Yes", "Contact between road users is visible in the footage."),
    "no": ("No", "No contact between road users is visible in the footage."),
    "uncertain": ("Uncertain", "Whether contact occurred can't be confirmed from the footage."),
}


def clock(seconds: float | None) -> str:
    """Seconds -> m:ss.s, the format people use to scrub a video."""
    if seconds is None:
        return "–"
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


@dataclass
class KinematicsSummaryRow:
    actor: str
    class_name: str | None
    min_speed_mps: float
    max_speed_mps: float
    mean_speed_mps: float
    method: str
    confidence: str
    median_speed_mps: float | None = None
    error_margin: float | None = None
    seen: str | None = None  # "0:12.0–0:58.3" on the clip timeline
    name: str | None = None  # the narrative's plain label for this road user, if it named one

    @property
    def label(self) -> str:
        if self.actor == "ego_vehicle":
            return "Camera car"
        if self.name:
            return self.name[0].upper() + self.name[1:]
        return self.actor.replace("track_id=", "Track ")

    @property
    def track_note(self) -> str | None:
        return self.actor.replace("track_id=", "track ") if self.name and self.actor != "ego_vehicle" else None

    @property
    def method_label(self) -> str:
        base = _METHOD_LABELS.get(self.method, self.method)
        return f"{base} (±{self.error_margin * 100:.0f}%)" if self.error_margin else base

    def kmh(self, mps: float | None) -> str:
        return "–" if mps is None else f"{mps * MPS_TO_KMH:.0f}"


@dataclass
class EvidenceFrame:
    label: str  # "5 s before impact" | "At impact" | ...
    timestamp_s: float  # clip timeline
    image_path: str
    track_id: int | None = None


@dataclass
class DistanceRow:
    moment: str  # "5 s before impact" | "At impact" | ...
    measured_at: str  # clip timeline, or "–"
    distance: str  # "1.42 m" | "No reading"


@dataclass
class TimelineEntry:
    start: str
    end: str
    who: str  # plain name: "White SUV", "Camera car"
    track: str | None
    what: str
    where: str
    how: str
    confidence: str
    verified: bool
    note: str | None
    evidence: str


@dataclass
class ConfidenceEntry:
    claim: str
    confidence: str
    source_module: str


@dataclass
class ReportContext:
    incident_id: str
    executive_summary: str
    generated_at: str = ""
    case_details: list[tuple[str, str]] = field(default_factory=list)
    at_a_glance: list[tuple[str, str]] = field(default_factory=list)
    contact_label: str | None = None
    timeline: list[TimelineEntry] = field(default_factory=list)
    kinematics: list[KinematicsSummaryRow] = field(default_factory=list)
    distances: list[DistanceRow] = field(default_factory=list)
    distance_note: str | None = None
    evidence_frames: list[EvidenceFrame] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    kinematics_omitted: int = 0
    disclaimer: str = DISCLAIMER
    # Kept for callers of the previous layout.
    event_timeline: list[dict] = field(default_factory=list)
    confidence_appendix: list[ConfidenceEntry] = field(default_factory=list)


def _load_tracks(tracks_path: str | None) -> list[TrackPoint]:
    if not tracks_path or not Path(tracks_path).exists():
        return []
    return load_tracks(tracks_path)


def _relevant(rows: list["KinematicsSummaryRow"], spans: dict, impact_cut_s: float | None) -> list["KinematicsSummaryRow"]:
    """Road users near the impact first, then the longest-tracked; capped."""
    def key(row):
        first, last, _ = spans[int(row.actor.split("=")[1])]
        near = impact_cut_s is not None and first - TABLE_WINDOW_S <= impact_cut_s <= last + TABLE_WINDOW_S
        return (not near, -(last - first))

    return sorted(rows, key=key)[:MAX_TABLE_ROWS]


def _summarize_kinematics(
    kinematics_path: str | None, tracks: list[TrackPoint], offset: float, impact_cut_s: float | None = None
) -> tuple[list[KinematicsSummaryRow], int]:
    """(rows to show, number of tracked road users left out)."""
    if not kinematics_path or not Path(kinematics_path).exists():
        return [], 0
    with open(kinematics_path) as f:
        points = json.load(f)

    spans: dict[int, tuple[float, float, str]] = {}
    for t in tracks:
        first, last, cls = spans.get(t.track_id, (t.timestamp_s, t.timestamp_s, t.class_name))
        spans[t.track_id] = (min(first, t.timestamp_s), max(last, t.timestamp_s), cls)

    by_track: dict[int, list[dict]] = {}
    for p in points:
        by_track.setdefault(p["track_id"], []).append(p)

    rows = []
    for track_id, pts in sorted(by_track.items()):
        span = spans.get(track_id)
        if span is None:
            continue
        speeds = [p["speed_mps"] for p in pts]
        rows.append(
            KinematicsSummaryRow(
                actor=f"track_id={track_id}",
                class_name=span[2] if span else None,
                min_speed_mps=min(speeds),
                max_speed_mps=max(speeds),
                mean_speed_mps=sum(speeds) / len(speeds),
                median_speed_mps=median(speeds),
                method=pts[-1]["method"],
                confidence=pts[-1]["confidence"],
                error_margin=pts[-1].get("error_margin"),
                seen=f"{clock(span[0] + offset)}–{clock(span[1] + offset)}",
            )
        )
    lasting = [r for r in rows if (lambda sp: sp[1] - sp[0])(spans[int(r.actor.split("=")[1])]) >= MIN_TRACK_S]
    # Brief tracks are mostly detector flicker; keep them only if nothing else was tracked.
    shown = _relevant(lasting or rows, spans, impact_cut_s)
    shown.sort(key=lambda r: int(r.actor.split("=")[1]))
    return shown, len(by_track) - len(shown)


def _load_samples(sensor_log_path: str | None) -> list[SensorSample]:
    if not sensor_log_path or not Path(sensor_log_path).exists():
        return []
    return load_sensor_log(sensor_log_path)


def _ego_vehicle_row(samples: list[SensorSample]) -> KinematicsSummaryRow | None:
    ego_points = compute_ego_motion(samples)
    if not ego_points:
        return None
    speeds = [p.speed_mps for p in ego_points]
    return KinematicsSummaryRow(
        actor="ego_vehicle",
        class_name="camera vehicle",
        min_speed_mps=min(speeds),
        max_speed_mps=max(speeds),
        mean_speed_mps=sum(speeds) / len(speeds),
        median_speed_mps=median(speeds),
        method="obd_gps",
        confidence="high",
    )


def _distance_rows(
    samples: list[SensorSample], impact_cut_s: float | None, offset: float
) -> tuple[list[DistanceRow], str | None]:
    """(the measured distance at fixed moments before the impact, a sentence
    about the last reading before it when there is none at it). Empty when
    the log has no distances."""
    if impact_cut_s is None or not any(s.depth_m is not None for s in samples):
        return [], None
    rows = []
    for before in MOMENTS_BEFORE_IMPACT_S:
        t = impact_cut_s - before
        if t + offset < 0:  # earlier than the start of the clip
            continue
        reading = reading_at(samples, t)
        rows.append(
            DistanceRow(
                moment=f"{before:g} s before impact" if before else "At impact",
                measured_at=clock(reading.t + offset) if reading else "–",
                distance=f"{reading.depth_m:.2f} m" if reading else "No reading",
            )
        )
    if reading_at(samples, impact_cut_s):
        return rows, None
    last = last_before(samples, impact_cut_s)
    note = (
        f"Last reading before the impact: {last.depth_m:.2f} m, {impact_cut_s - last.t:.1f} s before it."
        if last
        else "There was no reading in the last 5 s before the impact."
    )
    return rows, note


def _switch_details(
    samples: list[SensorSample], impact_cut_s: float | None, window_s: float | None, offset: float, by_sensor: bool
) -> tuple[str | None, str | None]:
    """(the switch that located the accident, a line listing the hits when
    that says more than the first)."""
    hits = [s for s in samples if s.impact_switch and s.t >= 0 and (window_s is None or s.t <= window_s)]
    located = None
    if by_sensor and impact_cut_s is not None:
        located = next((h.impact_switch for h in hits if abs(h.t - impact_cut_s) < 0.01), None)
    listing = ", ".join(f"{h.impact_switch} at {clock(h.t + offset)}" for h in hits[:6])
    if len(hits) > 6:
        listing += f" and {len(hits) - 6} more"
    if not hits or (located and len(hits) == 1):
        return located, None
    return located, listing[0].upper() + listing[1:]


def _draw(frame, points: list[TrackPoint]) -> None:
    from app.llm.backends import _draw_tracks

    _draw_tracks(frame, points)


def extract_evidence_frames(
    video_path: str,
    tracks: list[TrackPoint],
    output_dir: Path,
    impact_s: float | None,
    offset: float = 0.0,
) -> list[EvidenceFrame]:
    """Frames before, at and after the accident (cut timeline in, clip
    timeline out), with every tracked road user boxed and labelled. Without
    a known accident time, the middle of the cut stands in for it."""
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return []
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            return []
        duration = count / fps
        centre = impact_s if impact_s is not None else duration / 2
        moments = [centre - 5, centre, centre + 5]

        by_frame: dict[int, list[TrackPoint]] = {}
        for t in tracks:
            by_frame.setdefault(t.frame_index, []).append(t)

        output_dir.mkdir(parents=True, exist_ok=True)
        frames: list[EvidenceFrame] = []
        seen: set[int] = set()
        for t in moments:
            idx = min(count - 1, max(0, int(round(t * fps))))
            if idx in seen:
                continue
            seen.add(idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            _draw(frame, by_frame.get(idx, []))
            h, w = frame.shape[:2]
            if w > 960:
                frame = cv2.resize(frame, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
            path = output_dir / f"evidence_{len(frames) + 1}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            delta = idx / fps - centre
            if impact_s is None:
                label = "Middle of the window" if abs(delta) < 0.05 else f"{abs(delta):.1f} s {'after' if delta > 0 else 'before'} the middle"
            else:
                label = "At impact" if abs(delta) < 0.05 else f"{abs(delta):.1f} s {'after' if delta > 0 else 'before'} impact"
            frames.append(EvidenceFrame(label=label, timestamp_s=idx / fps + offset, image_path=str(path)))
        return frames
    finally:
        cap.release()


def _load_narrative(video_asset: VideoAsset) -> dict | None:
    path = video_asset.narrative_path
    if not (video_asset.narrative_available and path and Path(path).exists()):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


_TRACK_REF = r"track_id\s*=\s*(\d+)(?:\s*\(([a-z ]+)\))?"
_TRACK_LIST = re.compile(rf"(?:{_TRACK_REF}(?:,\s*(?:and\s+)?|\s+and\s+)){{2,}}{_TRACK_REF}", re.IGNORECASE)
_TRACK_PAREN = re.compile(r"\s*\([^()]*track_id\s*=\s*\d+[^()]*(?:\([^()]*\)[^()]*)*\)", re.IGNORECASE)
_TRACK_APPOSITIVE = re.compile(rf",\s*{_TRACK_REF}\s*(?:,|(?=[.;:!?]|$))", re.IGNORECASE)
_TRACK_BARE = re.compile(_TRACK_REF, re.IGNORECASE)
_EGO = re.compile(r"\bego vehicle('s)?\b", re.IGNORECASE)


def _with_article(label: str) -> str:
    return label if re.match(r"(?i)(the|a|an)\s", label) else f"the {label}"


def plain_language(text: str, labels: dict[int, str] | None = None) -> str:
    """Readers have never seen track IDs. The prompt forbids them in prose,
    but older narratives (and the odd slip) still say "track_id=159 (car)":
    swap them for the actor's label, or drop them where they're asides."""
    if not text:
        return text
    labels = labels or {}
    text = _TRACK_LIST.sub("several others", text)
    text = _TRACK_PAREN.sub("", text)
    text = _TRACK_APPOSITIVE.sub("", text)

    def bare(m: re.Match) -> str:
        label = labels.get(int(m.group(1)))
        if label:
            return _with_article(label)
        return f"a {m.group(2).strip()}" if m.group(2) else "a road user"

    text = _TRACK_BARE.sub(bare, text)

    def ego(m: re.Match) -> str:
        word = "camera car" + ("'s" if m.group(1) else "")
        return word[0].upper() + word[1:] if m.group(0)[0].isupper() else word

    text = _EGO.sub(ego, text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _actor_names(claim: dict) -> tuple[str, str | None]:
    """(plain name, "track N" or None) for a claim's actor."""
    who = claim.get("who", "")
    m = re.match(r"\s*track_id\s*=\s*(\d+)(?:\s*\(([^)]*)\))?", who, re.IGNORECASE)
    track = f"track {m.group(1)}" if m else None
    label = (claim.get("label") or "").strip()
    if not label:
        if m:
            label = m.group(2) or "road user"
        elif who.strip().lower().startswith("ego"):
            label = "camera car"
        else:
            label = re.sub(r"(?i)^untracked\s+", "", who).strip() or "road user"
    label = re.sub(r"(?i)^the\s+", "", label)
    return label[0].upper() + label[1:], track


def track_labels(claims: list[dict]) -> dict[int, str]:
    labels = {}
    for c in claims:
        m = re.match(r"\s*track_id\s*=\s*(\d+)", c.get("who", ""), re.IGNORECASE)
        if m and c.get("label"):
            labels.setdefault(int(m.group(1)), c["label"].strip())
    return labels


def _timeline(claims: list[dict], offset: float) -> list[TimelineEntry]:
    labels = track_labels(claims)
    entries = []
    for c in sorted(claims, key=lambda c: (c.get("when_start_s", 0), c.get("when_end_s", 0))):
        evidence = c.get("evidence_frames_s") or []
        name, track = _actor_names(c)
        entries.append(
            TimelineEntry(
                start=clock(c["when_start_s"] + offset),
                end=clock(c["when_end_s"] + offset),
                who=name,
                track=track,
                what=plain_language(c["what"], labels),
                where=plain_language(c.get("where", ""), labels),
                how=plain_language(c.get("how", ""), labels),
                confidence=c["confidence"],
                verified=c.get("grounded", True),
                note=c.get("verification_note"),
                evidence=", ".join(clock(t + offset) for t in evidence),
            )
        )
    return entries


def _limitations(
    video_asset: VideoAsset, rows: list[KinematicsSummaryRow], narrative: dict | None, has_distances: bool = False
) -> list[str]:
    notes = []
    if video_asset.incident_time_source == "user":
        notes.append("The accident time was entered by the uploader, not measured; the window is only as accurate as that reading.")
    methods = {r.method for r in rows if r.actor != "ego_vehicle"}
    if "vision-only" in methods:
        notes.append(
            "Without a sensor log, other road users' speeds are relative to the camera car, from box movement with an "
            "assumed lane width. Treat them as rough indications (±35% or worse), not road speeds."
        )
    elif "fused" in methods:
        notes.append("Other road users' speeds add a video estimate to the measured ego speed; treat them as approximate.")
    if has_distances:
        notes.append(
            "Distances ahead were measured by the rig's two cameras and cover only the centre of the view. \"No reading\" "
            "means the surface was too near, too plain or too unsteady to measure, not that the way was clear."
        )
    if narrative:
        notes.append(
            "The written account was produced by a vision-language model that watched the cut video at about one frame "
            "per second. Every claim was then checked against the tracking data; claims that failed are marked unverified."
        )
    notes.append("Road users the detector missed (heavily occluded, unusual vehicles) don't appear in the tracking data.")
    notes.append("Driver-facing camera analysis isn't part of this report.")
    return notes


def build_report_context(
    video_asset: VideoAsset, evidence_dir: Path, sensor_log_path: str | None = None
) -> ReportContext:
    # Pipeline times are seconds from the start of the cut window.
    offset = video_asset.event_window_start_s or 0.0
    impact_clip_s = video_asset.incident_time_s
    impact_cut_s = impact_clip_s - offset if impact_clip_s is not None else None

    tracks = _load_tracks(video_asset.tracks_path)
    kinematics, omitted = _summarize_kinematics(video_asset.kinematics_path, tracks, offset, impact_cut_s)
    samples = _load_samples(sensor_log_path)
    ego_row = _ego_vehicle_row(samples)
    if ego_row:
        kinematics.insert(0, ego_row)

    narrative = _load_narrative(video_asset)
    contact_label = None
    if narrative:
        contact_label, contact_sentence = _CONTACT_LABELS.get(
            narrative.get("collision_observed", "uncertain"), _CONTACT_LABELS["uncertain"]
        )
        claims = narrative.get("claims", [])
        executive_summary = f"{contact_sentence} {plain_language(narrative['summary'], track_labels(claims))}"
    else:
        # Never interpolate narrative_error here: older rows hold raw exception
        # text (a Pydantic dump once became a report's opening paragraph).
        reason = "no video-LLM backend is configured"
        if video_asset.narrative_error:
            reason = "the video-LLM reasoning step did not complete successfully"
        executive_summary = (
            f"No narrative account of this event was generated, because {reason}. "
            "The sections below reflect only the measured and computed pipeline output: "
            "detected road users, their tracks, and speed estimates."
        )
        claims = []

    timeline = _timeline(claims, offset)
    names = track_labels(claims)
    for row in kinematics:
        if row.actor.startswith("track_id="):
            label = names.get(int(row.actor.split("=")[1]))
            row.name = re.sub(r"(?i)^the\s+", "", label) if label else None
    verified = sum(1 for e in timeline if e.verified)

    source = _SOURCE_LABELS.get(video_asset.incident_time_source or "", "Not recorded")
    end_s = video_asset.event_window_end_s
    switch, switch_hits = _switch_details(
        samples, impact_cut_s, None if end_s is None else end_s - offset, offset,
        by_sensor=video_asset.incident_time_source == "sensor_log",
    )
    if switch:
        source = f"{switch.capitalize()} impact switch"
    if switch and video_asset.impact_peak_g is not None and video_asset.impact_peak_g < MIN_JOLT_G:
        source += ". The motion sensor felt no jolt"
    elif video_asset.incident_time_source == "sensor_log" and video_asset.impact_peak_g:
        source += f" ({video_asset.impact_peak_g:.1f} g)"
    resolution = f"{video_asset.width}×{video_asset.height}" if video_asset.width and video_asset.height else None
    clip_desc = video_asset.original_filename or "–"
    if video_asset.duration_s:
        clip_desc += f", {clock(video_asset.duration_s)} long"
    if resolution:
        clip_desc += f", {resolution}"

    case_details = [
        ("Incident", video_asset.incident_id),
        ("Clip", clip_desc),
        ("Accident time", clock(impact_clip_s)),
        ("How it was located", source),
        ("Window analysed", f"{clock(video_asset.event_window_start_s)} – {clock(video_asset.event_window_end_s)}"
         if video_asset.event_window_end_s is not None else "Whole clip"),
        ("Sensor log", "Attached" if sensor_log_path else "Not attached"),
    ]
    if switch_hits:
        case_details.append(("Impact switches", switch_hits))
    distances, distance_note = _distance_rows(samples, impact_cut_s, offset)

    track_ids = {t.track_id for t in tracks}
    other_methods = {r.method for r in kinematics if r.actor != "ego_vehicle"}
    speed_data = (
        "None" if not kinematics
        else "Measured (vehicle sensors) and estimated (video)" if ego_row and other_methods
        else "Estimated from video only" if other_methods == {"vision-only"}
        else ", ".join(sorted(_METHOD_LABELS.get(m, m) for m in other_methods)) or "Ego vehicle only"
    )
    at_a_glance = [
        ("Contact visible", contact_label or "Not assessed"),
        ("Road users tracked", str(len(track_ids))),
        ("Claims", f"{len(timeline)} ({verified} verified, {len(timeline) - verified} unverified)" if timeline else "None"),
        ("Speed data", speed_data),
    ]

    evidence_frames = extract_evidence_frames(
        video_asset.processed_path or video_asset.file_path, tracks, evidence_dir, impact_cut_s, offset
    )

    return ReportContext(
        incident_id=video_asset.incident_id,
        executive_summary=executive_summary,
        generated_at=datetime.now().strftime("%d %b %Y, %H:%M"),
        case_details=case_details,
        at_a_glance=at_a_glance,
        contact_label=contact_label,
        timeline=timeline,
        kinematics=kinematics,
        kinematics_omitted=omitted,
        distances=distances,
        distance_note=distance_note,
        evidence_frames=evidence_frames,
        limitations=_limitations(video_asset, kinematics, narrative, has_distances=bool(distances)),
        event_timeline=claims,
        confidence_appendix=[ConfidenceEntry(c["what"], c["confidence"], "video_llm_reasoning") for c in claims],
    )
