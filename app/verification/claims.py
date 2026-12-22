"""Claim verification — every LLM narrative statement gets cross-checked
against the detection/tracking data the pipeline actually computed, before
it goes in a report. Mechanical, not another LLM call: this pass exists
specifically to catch the LLM inventing something the data doesn't support.

Checks, per claim:
- every track_id it names was detected;
- that track was actually visible around the claimed time;
- the class it names for the track matches the tracker's label;
- the time window is inside the clip and ordered;
- cited evidence frames fall inside the claimed window;
- confidence is one of high / medium / low; "high" needs two or more cited frames.

Ungrounded claims aren't dropped — they're downgraded to low confidence and
flagged, so the report shows what wasn't verifiable instead of silently
smoothing it away.
"""

import re

from app.llm.schemas import EventClaim, InvestigationNarrative
from app.perception.detect_track import TrackPoint

_TRACK_REF_RE = re.compile(r"track_id\s*=\s*(\d+)(?:\s*\(\s*([A-Za-z][A-Za-z -]*?)\s*\))?")
_CONFIDENCES = {"high", "medium", "low"}
_COLLISION_VALUES = {"yes", "no", "uncertain"}
# Sampled frames and box timestamps don't line up exactly; allow this much slack.
TIME_TOLERANCE_S = 1.0
EVIDENCE_TOLERANCE_S = 0.5
# Tracker labels the LLM may reasonably paraphrase.
_CLASS_ALIASES = {
    "car": {"car", "vehicle", "suv", "van", "sedan", "hatchback", "taxi"},
    "truck": {"truck", "lorry", "vehicle", "van", "pickup", "tanker"},
    "bus": {"bus", "vehicle", "coach", "minibus"},
    "motorcycle": {"motorcycle", "motorbike", "two-wheeler", "scooter", "bike", "moped"},
    "bicycle": {"bicycle", "cycle", "bike", "two-wheeler", "cyclist"},
    "pedestrian": {"pedestrian", "person", "people", "man", "woman", "child"},
}


def _referenced_track_id(who: str) -> int | None:
    m = _TRACK_REF_RE.search(who)
    return int(m.group(1)) if m else None


def _track_index(tracks: list[TrackPoint]) -> dict[int, tuple[float, float, str]]:
    """track_id -> (first_seen_s, last_seen_s, majority class)."""
    by_id: dict[int, list[TrackPoint]] = {}
    for t in tracks:
        by_id.setdefault(t.track_id, []).append(t)
    index = {}
    for track_id, pts in by_id.items():
        classes = [p.class_name for p in pts]
        index[track_id] = (
            min(p.timestamp_s for p in pts),
            max(p.timestamp_s for p in pts),
            max(set(classes), key=classes.count),
        )
    return index


def _class_matches(claimed: str, tracked: str) -> bool:
    claimed = claimed.strip().lower()
    if claimed == tracked:
        return True
    return any(word in _CLASS_ALIASES.get(tracked, {tracked}) for word in claimed.split())


def _check_claim(
    claim: EventClaim,
    known_track_ids: set[int],
    video_duration_s: float,
    index: dict[int, tuple[float, float, str]],
) -> tuple[list[str], str]:
    reasons: list[str] = []
    text = f"{claim.who} {claim.what}"

    for m in _TRACK_REF_RE.finditer(text):
        track_id = int(m.group(1))
        if track_id not in known_track_ids:
            reasons.append(f"track_id={track_id} was never detected")
            continue
        if track_id in index:
            first, last, cls = index[track_id]
            if claim.when_end_s < first - TIME_TOLERANCE_S or claim.when_start_s > last + TIME_TOLERANCE_S:
                reasons.append(f"track_id={track_id} is only visible {first:.1f}-{last:.1f}s")
            if m.group(2) and not _class_matches(m.group(2), cls):
                reasons.append(f"track_id={track_id} was tracked as {cls}, not {m.group(2).strip()}")

    if claim.when_start_s < 0 or (video_duration_s and claim.when_end_s > video_duration_s + 1e-6):
        reasons.append("time window falls outside the clip")
    if claim.when_end_s < claim.when_start_s:
        reasons.append("end time precedes start time")

    for t in claim.evidence_frames_s:
        outside_clip = t < 0 or (video_duration_s and t > video_duration_s + 1e-6)
        outside_claim = t < claim.when_start_s - EVIDENCE_TOLERANCE_S or t > claim.when_end_s + EVIDENCE_TOLERANCE_S
        if outside_clip or outside_claim:
            reasons.append(f"cited frame t={t:.2f}s is outside the claimed time")
            break

    confidence = claim.confidence.strip().lower()
    if confidence not in _CONFIDENCES:
        reasons.append(f"confidence {claim.confidence!r} is not high, medium or low")
        confidence = "low"
    elif confidence == "high" and len(set(claim.evidence_frames_s)) < 2:
        # Not ungrounded, but the prompt defines "high" as seen in two or more frames.
        confidence = "medium"
    return reasons, confidence


def verify_narrative(
    narrative: InvestigationNarrative,
    known_track_ids: set[int],
    video_duration_s: float,
    tracks: list[TrackPoint] | None = None,
) -> InvestigationNarrative:
    index = _track_index(tracks) if tracks else {}

    verified_claims: list[EventClaim] = []
    for claim in narrative.claims:
        reasons, confidence = _check_claim(claim, known_track_ids, video_duration_s, index)
        grounded = not reasons
        note = None
        if not grounded:
            confidence = "low"
            note = "; ".join(reasons)
        verified_claims.append(
            claim.model_copy(update={"confidence": confidence, "grounded": grounded, "verification_note": note})
        )

    collision = narrative.collision_observed.strip().lower()
    if collision not in _COLLISION_VALUES:
        collision = "uncertain"

    return InvestigationNarrative(collision_observed=collision, summary=narrative.summary, claims=verified_claims)
