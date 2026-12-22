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
- speeds and distances match something that was measured (numbers.py);
- a road user said to be parked wasn't measured driving;
- confidence is one of high / medium / low; "high" needs two or more cited frames.

Ungrounded claims aren't dropped — they're downgraded to low confidence and
flagged, so the report shows what wasn't verifiable instead of silently
smoothing it away. The one exception is a claim that does nothing but judge
(wording.py): this report never says who was at fault, not even as a quote.

The summary has no place for a flag next to a sentence, so an unsupported
number is taken out of it instead.
"""

import re
from statistics import median

from app.llm.schemas import Condition, EventClaim, InvestigationNarrative
from app.perception.detect_track import TrackPoint
from app.verification.numbers import Measured, check_numbers, take_out
from app.verification.wording import neutral

_TRACK_REF_RE = re.compile(r"track_id\s*=\s*(\d+)(?:\s*\(\s*([A-Za-z][A-Za-z -]*?)\s*\))?")
_CONFIDENCES = {"high", "medium", "low"}
_COLLISION_VALUES = {"yes", "no", "uncertain"}
# Sampled frames and box timestamps don't line up exactly; allow this much slack.
TIME_TOLERANCE_S = 1.0
EVIDENCE_TOLERANCE_S = 0.5
# "Parked on the right", "is stationary", but not "is stationary or moving slowly", nor "passes a parked car".
_SAID_STILL = re.compile(
    r"\s*(?:(?:is|was|remains?|stays?|sits?|stands?|appears?(?:\s+to\s+be)?)\s+)?(?:still\s+|fully\s+|completely\s+)?"
    r"(?:parked|stationary|motionless|stopped|standing still)\b",
    re.IGNORECASE,
)
_OR_MOVING = re.compile(r"\b(?:or|then|before|until|slowly|moving|moves)\b", re.IGNORECASE)
CLEARLY_MOVING_MPS = 3.0
MIN_MOVING_READINGS = 3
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

    more, confidence = _check_times(claim, video_duration_s)
    return reasons + more, confidence


def _check_times(item: EventClaim | Condition, video_duration_s: float) -> tuple[list[str], str]:
    """What is wrong with its times and cited frames, and the confidence it may keep."""
    reasons: list[str] = []
    if item.when_start_s < 0 or (video_duration_s and item.when_end_s > video_duration_s + 1e-6):
        reasons.append("time window falls outside the clip")
    if item.when_end_s < item.when_start_s:
        reasons.append("end time precedes start time")

    for t in item.evidence_frames_s:
        outside_clip = t < 0 or (video_duration_s and t > video_duration_s + 1e-6)
        outside_claim = t < item.when_start_s - EVIDENCE_TOLERANCE_S or t > item.when_end_s + EVIDENCE_TOLERANCE_S
        if outside_clip or outside_claim:
            reasons.append(f"cited frame t={t:.2f}s is outside the claimed time")
            break

    confidence = item.confidence.strip().lower()
    if confidence not in _CONFIDENCES:
        reasons.append(f"confidence {item.confidence!r} is not high, medium or low")
        confidence = "low"
    elif confidence == "high" and len(set(item.evidence_frames_s)) < 2:
        # Not ungrounded, but the prompt defines "high" as seen in two or more frames.
        confidence = "medium"
    return reasons, confidence


def _verdict(reasons: list[str], confidence: str) -> dict:
    """The fields claim verification sets."""
    return {
        "confidence": "low" if reasons else confidence,
        "grounded": not reasons,
        "verification_note": "; ".join(reasons) or None,
    }


def _number_reasons(texts: list[str], item: EventClaim | Condition, measured: Measured | None) -> list[str]:
    if measured is None:
        return []
    found = [p.reason for t in texts for p in check_numbers(t, measured, item.when_start_s, item.when_end_s)]
    return list(dict.fromkeys(found))


def _still_reason(claim: EventClaim, measured: Measured | None) -> str | None:
    """A road user said to be parked, while its readings clearly say it moved."""
    track_id = _referenced_track_id(claim.who)
    if measured is None or not measured.speeds_usable or track_id is None:
        return None
    if not any(_SAID_STILL.match(t) and not _OR_MOVING.search(t) for t in (claim.what, claim.how)):
        return None
    seen = [
        p
        for p in measured.points
        if p["track_id"] == track_id
        and p["method"] == "fused"
        and p["confidence"] != "low"
        and claim.when_start_s <= p["t"] <= claim.when_end_s
    ]
    if len(seen) < MIN_MOVING_READINGS:
        return None
    speed, error = median(p["speed_mps"] for p in seen), median(p.get("error_mps") or 0.0 for p in seen)
    if speed - error <= CLEARLY_MOVING_MPS:
        return None
    return f"it was measured moving at about {speed * 3.6:.0f} km/h (±{max(1, round(error * 3.6))}) at that time"


def verify_narrative(
    narrative: InvestigationNarrative,
    known_track_ids: set[int],
    video_duration_s: float,
    tracks: list[TrackPoint] | None = None,
    measured: Measured | None = None,
) -> InvestigationNarrative:
    """measured: what the speeds and distances in the text are held against.
    Without it, numbers are not checked."""
    index = _track_index(tracks) if tracks else {}
    judged = 0  # sentences that judged and had to go

    claims: list[EventClaim] = []
    for claim in narrative.claims:
        cleaned = {}
        for name in ("what", "where", "how"):
            cleaned[name], removed = neutral(getattr(claim, name))
            judged += removed
        if not cleaned["what"]:
            continue
        claim = claim.model_copy(update=cleaned)
        reasons, confidence = _check_claim(claim, known_track_ids, video_duration_s, index)
        reasons += _number_reasons([claim.what, claim.where, claim.how], claim, measured)
        still = _still_reason(claim, measured)
        if still:
            reasons.append(still)
        claims.append(claim.model_copy(update=_verdict(reasons, confidence)))

    conditions: list[Condition] = []
    for condition in narrative.conditions:
        what, removed = neutral(condition.what)
        judged += removed
        if not what:
            continue
        condition = condition.model_copy(update={"what": what})
        reasons, confidence = _check_times(condition, video_duration_s)
        reasons += _number_reasons([what], condition, measured)
        conditions.append(condition.model_copy(update=_verdict(reasons, confidence)))

    collision = narrative.collision_observed.strip().lower()
    if collision not in _COLLISION_VALUES:
        collision = "uncertain"

    summary, removed = neutral(narrative.summary)
    judged += removed
    wrong = check_numbers(summary, measured, 0.0, video_duration_s) if measured else []

    notes = list(narrative.notes)
    if judged:
        notes.append(
            f"{judged} sentence{'s' if judged != 1 else ''} in the AI's text judged instead of describing, and "
            f"{'were' if judged != 1 else 'was'} left out."
        )
    if wrong:
        notes.append(
            f"{len(wrong)} number{'s' if len(wrong) != 1 else ''} in the summary matched nothing that was measured, "
            f"and {'were' if len(wrong) != 1 else 'was'} taken out."
        )
    return InvestigationNarrative(
        collision_observed=collision,
        summary=take_out(summary, wrong),
        claims=claims,
        conditions=conditions,
        notes=notes,
        text_on_window_time=narrative.text_on_window_time,
    )
