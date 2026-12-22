"""Assembles the report context from whatever the pipeline produced.

Structure, in reading order:
1. Case details: what was analysed and how the accident was located.
2. Findings at a glance: contact visible, road users, claim counts, speed data.
   Below it, a warning when the uploaded files contradict each other.
3. Summary: the narrative's own paragraph, or a plain statement of the gap.
4. Sequence of events: verified claims in time order, unverified ones marked.
5. Contributing factors: conditions, described and not judged.
6. Road users and speeds.
7. Distance ahead, when the rig's cameras measured it.
8. Driver camera, when one was uploaded.
9. Frames before, at and after the accident.
10. How sure each statement is, and where it comes from.
11. Method and limitations.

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

from app.core.errors import LLM_MESSAGES
from app.db.models import VideoAsset
from app.events.driver_state import AFTER_S, BEFORE_S, DriverState, load_driver_state
from app.kinematics.distance import MOMENTS_BEFORE_IMPACT_S, last_before, reading_at
from app.kinematics.ego import compute_ego_motion
from app.kinematics.measure import Kinematics, load_kinematics
from app.kinematics.sensor_log import MIN_JOLT_G, SensorSample, load_sensor_log
from app.llm.moments import moments_on_clock
from app.perception.detect_track import TrackPoint, load_tracks
from app.report.clock import clock
from app.report.factors import Factor, measured_factors
from app.report.frames import EvidenceFrame, extract_evidence_frames
from app.report.speeds import KinematicsSummaryRow, camera_car_row, conflict_warning, road_user_rows

DISCLAIMER = (
    "This is an AI-assisted draft investigation report, not a certified forensic or legal "
    "document. It describes what the footage and sensor data support; it does not determine "
    "fault or liability."
)

# For investigations that didn't store how well the camera was known.
DEFAULT_SCALE_ERROR = 0.35

_SOURCE_LABELS = {"sensor_log": "Impact spike in the sensor log", "user": "Entered by the uploader"}
AI_SOURCE = "AI, from the video"
DRIVER_SOURCE = "AI, from the driver camera"
_CONTACT_LABELS = {
    "yes": ("Yes", "Contact between road users is visible in the footage."),
    "no": ("No", "No contact between road users is visible in the footage."),
    "uncertain": ("Uncertain", "Whether contact occurred can't be confirmed from the footage."),
}


@dataclass
class DistanceRow:
    moment: str  # "5 s before impact" | "At impact" | ...
    measured_at: str  # clip timeline, or "–"
    distance: str  # "1.42 m" | "No reading"


@dataclass
class TimelineEntry:
    start_s: float  # clip timeline
    end_s: float
    who: str  # plain name: "White SUV", "Camera car"
    track: str | None
    what: str
    where: str
    how: str
    confidence: str
    verified: bool
    note: str | None
    evidence_s: list[float]

    @property
    def start(self) -> str:
        return clock(self.start_s)

    @property
    def end(self) -> str:
        return clock(self.end_s)

    @property
    def evidence(self) -> str:
        return ", ".join(clock(t) for t in self.evidence_s)

    @property
    def track_id(self) -> int | None:
        return int(self.track.split()[1]) if self.track else None


@dataclass
class DriverRow:
    start_s: float  # clip timeline
    end_s: float
    text: str
    confidence: str

    @property
    def when(self) -> str:
        return f"{clock(self.start_s)} – {clock(self.end_s)}"


@dataclass
class DriverSection:
    rows: list[DriverRow] = field(default_factory=list)
    note: str | None = None  # why there is nothing, or only part of it, to say


@dataclass
class ConfidenceEntry:
    statement: str
    confidence: str
    source: str
    verified: bool = True


@dataclass
class ReportContext:
    incident_id: str
    executive_summary: str
    generated_at: str = ""
    impact_s: float | None = None  # clip timeline
    window_s: tuple[float, float] | None = None  # the part of the clip that was analysed
    case_details: list[tuple[str, str]] = field(default_factory=list)
    at_a_glance: list[tuple[str, str]] = field(default_factory=list)
    contact_label: str | None = None
    timeline: list[TimelineEntry] = field(default_factory=list)
    kinematics: list[KinematicsSummaryRow] = field(default_factory=list)
    distances: list[DistanceRow] = field(default_factory=list)
    distance_note: str | None = None
    evidence_frames: list[EvidenceFrame] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # the uploaded files contradict each other
    factors: list[Factor] = field(default_factory=list)
    driver: DriverSection | None = None  # None: no driver camera was uploaded
    confidence_list: list[ConfidenceEntry] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    kinematics_omitted: int = 0
    disclaimer: str = DISCLAIMER


def _load_tracks(tracks_path: str | None) -> list[TrackPoint]:
    if not tracks_path or not Path(tracks_path).exists():
        return []
    return load_tracks(tracks_path)


def _load_samples(sensor_log_path: str | None) -> list[SensorSample]:
    if not sensor_log_path or not Path(sensor_log_path).exists():
        return []
    return load_sensor_log(sensor_log_path)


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
_PLUS_MINUS = re.compile(r"\+\s*/\s*-\s*")
_EGO = re.compile(r"\b(the\s+)?ego(\s+(?:vehicle|car))?('s)?\b", re.IGNORECASE)
# Times inside a verification note, which count from the start of the cut window.
_NOTE_SPAN = re.compile(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\s?s\b")
_NOTE_TIME = re.compile(r"\bt=(\d+(?:\.\d+)?)\s?s\b")


# What a road user does or where it is, at the end of its name: "silver sedan parked on the right".
_DOING = re.compile(r"\s+(?:(?:that|which)\s+is\s+)?(?:parked|stopped|standing|waiting|turning|driving|on the|in the (?:left|right|middle|ego)|ahead|behind)\b.*$", re.IGNORECASE)


def _with_article(label: str) -> str:
    return label if re.match(r"(?i)(the|a|an)\s", label) else f"the {label}"


def plain_language(text: str, labels: dict[int, str] | None = None, offset: float | None = None) -> str:
    """Readers have never seen track IDs. The prompt forbids them in prose,
    but older narratives (and the odd slip) still say "track_id=159 (car)":
    swap them for the actor's label, or drop them where they're asides.

    offset: where the analysed window starts in the clip, to give moments
    named in the text as clip times. None when it isn't known from where they
    count (narratives from before this was kept track of)."""
    if not text:
        return text
    labels = labels or {}
    if offset is not None:
        text = moments_on_clock(text, offset, clock)
    text = _PLUS_MINUS.sub("±", text)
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
        # "Ego vehicle brakes" keeps its missing article; a bare "ego's lane" needs one.
        article = "the " if m.group(1) or not m.group(2) else ""
        word = f"{article}camera car" + (m.group(3) or "")
        return word[0].upper() + word[1:] if m.group(0)[0].isupper() else word

    text = _EGO.sub(ego, text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _plain_note(note: str | None, offset: float) -> str | None:
    """A verification note with track numbers and times as the reader knows them."""
    if not note:
        return note
    note = re.sub(r"track_id=(\d+)", r"track \1", note)
    note = _NOTE_SPAN.sub(lambda m: f"from {clock(float(m[1]) + offset)} to {clock(float(m[2]) + offset)}", note)
    return _NOTE_TIME.sub(lambda m: f"at {clock(float(m[1]) + offset)}", note)


def _actor_names(claim: dict, labels: dict[int, str]) -> tuple[str, str | None]:
    """(plain name, "track N" or None) for a claim's actor. labels: the one
    name each tracked road user goes by in this report."""
    who = claim.get("who", "")
    m = re.match(r"\s*track_id\s*=\s*(\d+)(?:\s*\(([^)]*)\))?", who, re.IGNORECASE)
    track = f"track {m.group(1)}" if m else None
    label = labels.get(int(m.group(1)), "") if m else (claim.get("label") or "").strip()
    if not label:
        if m:
            label = m.group(2) or "road user"
        elif who.strip().lower().startswith("ego"):
            label = "camera car"
        else:
            label = re.sub(r"(?i)^untracked\s+", "", who).strip() or "road user"
    label = re.sub(r"(?i)^the\s+", "", label)
    return label[0].upper() + label[1:], track


def track_labels(claims: list[dict], accident_s: float | None = None) -> dict[int, str]:
    """One name for each tracked road user. The model sometimes gives the same
    one several ("silver sedan parked on the right", later "silver sedan").
    The name from closest to the accident is used, and what the road user does
    is cut off it, unless two of them would then be called the same."""
    said: dict[int, list[tuple[float, int, str]]] = {}
    for c in claims:
        m = re.match(r"\s*track_id\s*=\s*(\d+)", c.get("who", ""), re.IGNORECASE)
        label = (c.get("label") or "").strip()
        if not m or not label:
            continue
        start, end = c.get("when_start_s", 0.0), c.get("when_end_s", 0.0)
        away = 0.0 if accident_s is None else max(start - accident_s, accident_s - end, 0.0)
        said.setdefault(int(m.group(1)), []).append((away, len(label), label))
    names = {track_id: min(found)[2] for track_id, found in said.items()}
    short = {track_id: _DOING.sub("", name) for track_id, name in names.items()}
    taken = [name.lower() for name in short.values()]
    return {t: short[t] if taken.count(short[t].lower()) == 1 else names[t] for t in names}


def _without_subject(what: str, who: str) -> str:
    """The name already stands in front of it: "White car" and "The white car drives ahead" would say it twice."""
    return re.sub(rf"^(?:the\s+)?{re.escape(who)}\s+(?=\w)", "", what.strip(), flags=re.IGNORECASE)


def _timeline(claims: list[dict], labels: dict[int, str], offset: float, text_offset: float | None) -> list[TimelineEntry]:
    entries = []
    for c in sorted(claims, key=lambda c: (c.get("when_start_s", 0), c.get("when_end_s", 0))):
        evidence = c.get("evidence_frames_s") or []
        name, track = _actor_names(c, labels)
        entries.append(
            TimelineEntry(
                start_s=round(c["when_start_s"] + offset, 2),
                end_s=round(c["when_end_s"] + offset, 2),
                who=name,
                track=track,
                what=_without_subject(plain_language(c["what"], labels, text_offset), name),
                where=plain_language(c.get("where", ""), labels, text_offset).rstrip(" ."),
                how=plain_language(c.get("how", ""), labels, text_offset).rstrip(" ."),
                confidence=c["confidence"],
                verified=c.get("grounded", True),
                note=_plain_note(c.get("verification_note"), offset),
                evidence_s=[round(t + offset, 2) for t in evidence],
            )
        )
    return entries


def _as_sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")


def _condition_factors(
    conditions: list[dict], labels: dict[int, str], offset: float, text_offset: float | None
) -> list[Factor]:
    """What the video model saw of the scene, after claim verification."""
    return [
        Factor(
            kind=c.get("kind", ""),
            what=_as_sentence(plain_language(c["what"], labels, text_offset)),
            source=AI_SOURCE,
            confidence=c.get("confidence", "low"),
            start_s=round(c["when_start_s"] + offset, 2),
            end_s=round(c["when_end_s"] + offset, 2),
            verified=c.get("grounded", True),
            note=_plain_note(c.get("verification_note"), offset),
        )
        for c in conditions
    ]


def _driver_section(video_asset: VideoAsset, offset: float) -> DriverSection | None:
    if not video_asset.driver_video_path:
        return None
    path = video_asset.driver_state_path
    if not path or not Path(path).exists():
        return DriverSection(note=video_asset.driver_error or "The driver camera was not analysed.")
    state: DriverState = load_driver_state(path)
    rows = [DriverRow(o.start_s + offset, o.end_s + offset, o.text, o.confidence) for o in state.observations]
    note = None
    if state.driver_visible == "no":
        note = "No driver is visible in this clip."
    elif not rows:
        note = "The driver's eyes, hands and head can't be made out in this clip."
    elif state.driver_visible == "partly":
        note = "The driver is only partly visible."
    return DriverSection(rows, note)


def _warnings(kinematics: Kinematics, offset: float, can_run_again: bool) -> list[str]:
    found = []
    conflict = conflict_warning(kinematics.log_conflict, offset)
    if conflict:
        found.append(conflict)
    if _outdated(kinematics):
        found.append(
            "The speeds were calculated by an earlier version of VigilNetra, which could be far off for road users that "
            "stand still or drive the same way as the camera car. "
            + ("Run the investigation again" if can_run_again else "Upload the clip again, with the accident time,")
            + " to correct them."
        )
    return found


def _outdated(kinematics: Kinematics) -> bool:
    return bool(kinematics.points) and "direction" not in kinematics.points[0]


def _contact_confidence(contact: str, felt: bool) -> str:
    """felt: the car's own sensors registered an impact."""
    if contact == "yes":
        return "high" if felt else "medium"
    if contact == "no":
        return "low" if felt else "medium"
    return "low"


def _confidence_list(ctx: ReportContext, video_asset: VideoAsset, located_by: str, contact: str | None) -> list[ConfidenceEntry]:
    """Every statement of the report with how sure it is and where it comes from."""
    felt = video_asset.incident_time_source == "sensor_log"
    entries = []
    if ctx.impact_s is not None:
        jolt = video_asset.impact_peak_g is not None and video_asset.impact_peak_g >= MIN_JOLT_G
        # Two sensors that agree; one sensor or a person reading the clip; nothing recorded.
        sure = "high" if felt and jolt and "switch" in located_by else "medium" if located_by != "Not recorded" else "low"
        entries.append(ConfidenceEntry(f"The accident was at {clock(ctx.impact_s)}.", sure, located_by))
    if contact:
        entries.append(
            ConfidenceEntry(
                _CONTACT_LABELS[contact][1],
                _contact_confidence(contact, felt),
                f"{AI_SOURCE}, and the impact sensors" if felt and contact != "uncertain" else AI_SOURCE,
            )
        )
    entries += [ConfidenceEntry(f"{e.start} {e.who}: {e.what}", e.confidence, AI_SOURCE, e.verified) for e in ctx.timeline]
    entries += [ConfidenceEntry(f"{f.label}: {f.what}", f.confidence, f.source, f.verified) for f in ctx.factors]
    for r in ctx.kinematics:
        against = " against the camera car" if r.is_relative else ""
        at_event = f", {r.at_event} km/h at the accident" if r.event_mps is not None else ""
        name = f"{r.label} ({r.detail})" if r.detail else r.label
        entries.append(
            ConfidenceEntry(f"Speed of {name}: typically {r.typical} km/h{against}{at_event}.", r.confidence, r.source_label)
        )
    measured = [d for d in ctx.distances if d.measured_at != "–"]
    if measured:
        said = ", ".join(f"{d.distance} {d.moment[0].lower()}{d.moment[1:]}" for d in measured)
        entries.append(ConfidenceEntry(f"Distance ahead: {said}.", "medium", "Rig's two cameras"))
    if ctx.driver:
        entries += [ConfidenceEntry(f"{r.when} Driver: {r.text}", r.confidence, DRIVER_SOURCE) for r in ctx.driver.rows]
    return entries


def _limitations(
    video_asset: VideoAsset,
    kinematics: Kinematics,
    rows: list[KinematicsSummaryRow],
    narrative: dict | None,
    has_distances: bool = False,
) -> list[str]:
    notes = []
    if video_asset.incident_time_source == "user":
        notes.append("The accident time was entered by the uploader, not measured; the window is only as accurate as that reading.")
    sources = {r.source for r in rows if r.actor != "ego_vehicle"}
    if "vision-only" in sources:
        notes.append(
            "Without the camera car's own speed from a sensor log, other road users' speeds only say how fast they moved "
            "against the camera car. They are not road speeds."
        )
    elif "fused" in sources:
        notes.append(
            "Other road users' speeds are the camera car's measured speed plus their motion against it, estimated from "
            "the video. The ± is the possible error."
        )
    if sources and not kinematics.camera.get("focal_known", False):
        share = kinematics.camera.get("scale_error")
        by = f" by about {share * 100:.0f}%" if share else ""
        parked = kinematics.camera.get("standing_vehicles")
        notes.append(
            f"The camera's lens hasn't been measured. Its scale was worked out from {parked} parked vehicles, which have to "
            f"go by at exactly the camera car's speed. Distances and relative speeds can still be off{by}."
            if parked
            else f"The camera's lens hasn't been measured, so distances and relative speeds read from the video can be off{by}. "
            "Adding a camera profile makes this smaller."
        )
    if has_distances:
        notes.append(
            "Distances ahead were measured by the rig's two cameras and cover only the centre of the view. \"No reading\" "
            "means the surface was too near, too plain or too unsteady to measure, not that the way was clear."
        )
    if narrative:
        notes.append(
            "The written account was produced by a vision-language model that watched the cut video at about one frame "
            "per second. Every claim was then checked against the tracking data and the measured speeds; claims that "
            "failed are marked unverified."
        )
        notes += narrative.get("notes") or []
    notes.append("Road users the detector missed (heavily occluded, unusual vehicles) don't appear in the tracking data.")
    if video_asset.driver_state_path:
        notes.append(
            f"The driver camera was looked at from {BEFORE_S:.0f} s before to {AFTER_S:.0f} s after the accident. What it "
            "shows is an observation, never an explanation of the accident."
        )
    return notes


def _no_account(error: str | None) -> str:
    """What stands in for the summary. The stored error is only quoted when it
    is one of our own sentences: older rows hold raw exception text (a Pydantic
    dump once became a report's opening paragraph)."""
    if not error:
        why = "No AI model is set up on this server."
    elif error in LLM_MESSAGES.values():
        why = error
    else:
        why = "The AI step didn't finish."
    return (
        f"There is no written account of this event. {why} "
        "Everything below comes from the video tracking and the sensors alone."
    )


def _kinematics_or_none(path: str | None) -> Kinematics:
    if not path or not Path(path).exists():
        return Kinematics()
    return load_kinematics(path)


def build_report_context(
    video_asset: VideoAsset, evidence_dir: Path, sensor_log_path: str | None = None
) -> ReportContext:
    # Pipeline times are seconds from the start of the cut window.
    offset = video_asset.event_window_start_s or 0.0
    end_s = video_asset.event_window_end_s
    impact_clip_s = video_asset.incident_time_s
    impact_cut_s = impact_clip_s - offset if impact_clip_s is not None else None

    tracks = _load_tracks(video_asset.tracks_path)
    kinematics = _kinematics_or_none(video_asset.kinematics_path)
    samples = _load_samples(sensor_log_path)
    ego = compute_ego_motion(samples)

    rows, omitted = road_user_rows(kinematics.points, tracks, offset, impact_cut_s)
    own_row = camera_car_row(ego, offset, impact_cut_s)
    if own_row:
        rows.insert(0, own_row)

    narrative = _load_narrative(video_asset)
    contact = contact_label = None
    if narrative:
        contact = narrative.get("collision_observed", "uncertain")
        contact = contact if contact in _CONTACT_LABELS else "uncertain"
        contact_label, contact_sentence = _CONTACT_LABELS[contact]
        claims = narrative.get("claims", [])
        labels = track_labels(claims, impact_cut_s)
        text_offset = offset if narrative.get("text_on_window_time") else None
        executive_summary = f"{contact_sentence} {plain_language(narrative['summary'], labels, text_offset)}"
    else:
        executive_summary = _no_account(video_asset.narrative_error)
        claims, labels, text_offset = [], {}, None

    timeline = _timeline(claims, labels, offset, text_offset)
    names = {k: re.sub(r"(?i)^the\s+", "", label) for k, label in labels.items()}
    for row in rows:
        row.name = names.get(row.track_id) or None
    verified = sum(1 for e in timeline if e.verified)

    source = _SOURCE_LABELS.get(video_asset.incident_time_source or "", "Not recorded")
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
        ("Window analysed", f"{clock(offset)} – {clock(end_s)}" if end_s is not None else "Whole clip"),
        ("Sensor log", "Attached" if sensor_log_path else "Not attached"),
    ]
    if switch_hits:
        case_details.append(("Impact switches", switch_hits))
    if video_asset.driver_video_path:
        case_details.append(("Driver camera", "Attached"))
    distances, distance_note = _distance_rows(samples, impact_cut_s, offset)

    others = {r.source for r in rows if r.actor != "ego_vehicle"}
    speed_data = (
        "None" if not rows
        else "Camera car only" if not others
        else "Measured (vehicle sensors) and estimated (video)" if own_row
        else "Estimated from video only"
    )
    at_a_glance = [
        ("Contact visible", contact_label or "Not assessed"),
        ("Road users tracked", str(len({t.track_id for t in tracks}))),
        ("Claims", f"{len(timeline)} ({verified} verified, {len(timeline) - verified} unverified)" if timeline else "None"),
        ("Speed data", speed_data),
    ]

    # Numbers that contradict the video must not travel on in a picture, away from the warning.
    trusted = kinematics.log_conflict is None and not _outdated(kinematics)
    evidence_frames = extract_evidence_frames(
        video_asset.processed_path or video_asset.file_path,
        tracks,
        evidence_dir,
        impact_cut_s,
        offset,
        speeds=kinematics.points if trusted else None,
        ego=ego if trusted else None,
    )

    factors = measured_factors(
        kinematics.points,
        {t.track_id: t.class_name for t in tracks},
        names,
        ego if kinematics.log_conflict is None else [],
        samples,
        impact_cut_s,
        offset,
        kinematics.camera.get("scale_error") or DEFAULT_SCALE_ERROR,
    )
    if narrative:
        factors += _condition_factors(narrative.get("conditions") or [], labels, offset, text_offset)

    ctx = ReportContext(
        incident_id=video_asset.incident_id,
        executive_summary=executive_summary,
        generated_at=datetime.now().strftime("%d %b %Y, %H:%M"),
        impact_s=impact_clip_s,
        window_s=(offset, end_s) if end_s is not None else None,
        case_details=case_details,
        at_a_glance=at_a_glance,
        contact_label=contact_label,
        warnings=_warnings(kinematics, offset, video_asset.incident_time_s is not None),
        timeline=timeline,
        factors=factors,
        kinematics=rows,
        kinematics_omitted=omitted,
        distances=distances,
        distance_note=distance_note,
        driver=_driver_section(video_asset, offset),
        evidence_frames=evidence_frames,
        limitations=_limitations(video_asset, kinematics, rows, narrative, has_distances=bool(distances)),
    )
    ctx.confidence_list = _confidence_list(ctx, video_asset, source, contact)
    return ctx
