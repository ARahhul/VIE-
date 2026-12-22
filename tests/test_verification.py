"""What claim verification does to the wording and the numbers of the AI's text."""

import pytest

from app.kinematics.ego import EgoMotionPoint
from app.kinematics.sensor_log import SensorSample
from app.llm.schemas import InvestigationNarrative
from app.verification.claims import verify_narrative
from app.verification.numbers import Measured, check_numbers, take_out
from app.verification.wording import neutral


@pytest.mark.parametrize(
    "said, kept",
    [
        ("The SUV caused the crash.", ""),
        ("The driver of the van is at fault.", ""),
        ("The SUV failed to yield at the junction.", "The SUV did not yield at the junction."),
        ("The SUV turns left. It was negligent.", "The SUV turns left."),
        ("The van was driving in a reckless manner.", "The van was driving."),
        ("The van is a dangerous distance behind.", "The van is a distance behind."),
        ("The van recklessly overtakes, causing a collision with the bus.", "The van overtakes, and a collision follows with the bus."),
        ("The van violates the red light.", ""),
        ("The lane change led to a collision.", "After the lane change, a collision follows."),
        ("The white car stops at the red light.", "The white car stops at the red light."),
    ],
)
def test_judgement_is_taken_out_and_description_is_kept(said, kept):
    assert neutral(said)[0] == kept


def _row(t, speed, error=1.0, method="fused", track_id=1, **more):
    return {"t": t, "track_id": track_id, "speed_mps": speed, "error_mps": error, "error_margin": 0.2, "method": method,
            "confidence": "medium", "forward_mps": speed, "lateral_mps": 0.0, "distance_m": 12.0, "offset_m": 0.0,
            "direction": "same_way", "flow_agrees": True, **more}


@pytest.fixture
def measured():
    return Measured(
        points=[_row(t, 11.0) for t in (1.0, 2.0, 3.0)] + [_row(t, 60.0, error=58.0, track_id=2) for t in (1.0, 2.0)],
        ego=[EgoMotionPoint(float(t), 14.0, None, "obd") for t in range(6)],
        distances=[SensorSample(t=2.0, depth_m=1.42)],
    )


@pytest.mark.parametrize(
    "text, wrong",
    [
        ("The car drives at about 40 km/h.", []),  # 11 m/s is 39.6 km/h
        ("The camera car travels at 50 km/h.", []),
        ("The camera car travels at 31 mph.", []),
        ("The car drives at 90 km/h.", ["90 km/h"]),  # the 60 +/- 58 m/s reading must not vouch for it
        ("It passes a 90 km/h speed limit sign.", []),
        ("It brakes by 6.1 m/s² for 3 s.", []),
        ("The gap is 1.4 m.", []),
        ("The gap is 40 m.", ["40 m"]),
        ("Nothing to check here.", []),
    ],
)
def test_numbers_need_a_measurement(measured, text, wrong):
    assert [p.text for p in check_numbers(text, measured, 1.0, 3.0)] == wrong


def test_a_speed_against_the_camera_car_is_not_a_road_speed():
    relative = Measured(points=[_row(t, 8.0, method="vision-only", direction="closing") for t in (1.0, 2.0)])
    (problem,) = check_numbers("The van drives at 29 km/h.", relative, 1.0, 2.0)
    assert "against the camera car" in problem.reason
    assert not check_numbers("The van closes in at about 29 km/h.", relative, 1.0, 2.0)


def test_no_speed_counts_when_the_log_contradicts_the_video(measured):
    measured.speeds_usable = False
    (problem,) = check_numbers("The camera car travels at 50 km/h.", measured, 1.0, 3.0)
    assert "contradicts" in problem.reason


def test_unsupported_numbers_are_replaced_in_place(measured):
    text = "It drives at 90 km/h, then at 50 km/h."
    assert take_out(text, check_numbers(text, measured, 0, 5)) == "It drives at [not measured], then at 50 km/h."


def _narrative(**changes):
    claim = {"who": "ego vehicle", "what": "The ego vehicle brakes", "when_start_s": 1.0, "when_end_s": 3.0, "where": "own lane",
             "how": "steadily", "evidence_frames_s": [1.0, 2.0], "confidence": "high"}
    condition = {"kind": "weather", "what": "The road is wet", "when_start_s": 0.0, "when_end_s": 4.0,
                 "evidence_frames_s": [0.5, 3.0], "confidence": "high"}
    return InvestigationNarrative.model_validate(
        {"collision_observed": "yes", "summary": "The camera car brakes.", "claims": [claim | changes.get("claim", {})],
         "conditions": [condition | changes.get("condition", {})]} | changes.get("top", {})
    )


def test_a_clean_narrative_passes_unchanged(measured):
    out = verify_narrative(_narrative(), set(), 5.0, measured=measured)
    assert out.claims[0].grounded and out.conditions[0].grounded and out.notes == []
    assert out.claims[0].confidence == out.conditions[0].confidence == "high"


def test_a_claim_with_an_unmeasured_speed_is_marked_and_kept(measured):
    out = verify_narrative(_narrative(claim={"what": "The ego vehicle races on at 130 km/h"}), set(), 5.0, measured=measured)
    (claim,) = out.claims
    assert not claim.grounded and claim.confidence == "low" and "130 km/h" in claim.verification_note
    assert "130 km/h" in claim.what  # marked, not rewritten


def test_a_claim_that_only_judges_is_dropped_and_counted(measured):
    out = verify_narrative(_narrative(claim={"what": "The ego vehicle is at fault."}), set(), 5.0, measured=measured)
    assert out.claims == [] and "1 sentence" in out.notes[0]


def test_the_summary_loses_judgement_and_unmeasured_numbers(measured):
    summary = "The camera car brakes from 50 km/h. The van caused the accident. It came at 130 km/h."
    out = verify_narrative(_narrative(top={"summary": summary}), set(), 5.0, measured=measured)
    assert out.summary == "The camera car brakes from 50 km/h. It came at [not measured]."
    assert len(out.notes) == 2


def test_conditions_are_checked_like_claims(measured):
    out = verify_narrative(_narrative(condition={"when_end_s": 9.0}), set(), 5.0, measured=measured)
    assert not out.conditions[0].grounded and "outside the clip" in out.conditions[0].verification_note
    out = verify_narrative(_narrative(condition={"evidence_frames_s": [1.0]}), set(), 5.0, measured=measured)
    assert out.conditions[0].grounded and out.conditions[0].confidence == "medium"  # "high" needs two frames


def test_a_malformed_condition_does_not_cost_the_narrative():
    n = InvestigationNarrative.model_validate(
        {"summary": "s", "claims": [], "conditions": [{"kind": "weather"}, "wet", {"kind": "signals", "what": "Red light", "when_start_s": 0, "when_end_s": 1}]}
    )
    assert [c.what for c in n.conditions] == ["Red light"]
    assert InvestigationNarrative.model_validate({"summary": "s", "claims": [], "conditions": None}).conditions == []


def _moving(speed, error=1.0, confidence="medium", track_id=1):
    from app.verification.numbers import Measured

    return Measured(points=[
        {"t": i / 5, "track_id": track_id, "speed_mps": speed, "error_mps": error, "method": "fused", "confidence": confidence} for i in range(30)
    ])


def _said(what, how="steady"):
    from app.llm.schemas import EventClaim, InvestigationNarrative

    claim = EventClaim(who="track_id=1 (car)", label="car", what=what, when_start_s=1.0, when_end_s=4.0, where="right side", how=how,
                       evidence_frames_s=[1.0, 3.0], confidence="high")
    return InvestigationNarrative(collision_observed="no", summary="s", claims=[claim], notes=["Kept."], text_on_window_time=True)


def test_a_parked_road_user_that_was_measured_driving_is_not_verified():
    def check(what, measured, how="steady"):
        return verify_narrative(_said(what, how), {1}, 10.0, measured=measured).claims[0]

    wrong = check("is parked on the right side of the road", _moving(9.0))
    assert not wrong.grounded and wrong.verification_note == "it was measured moving at about 32 km/h (±4) at that time"
    assert not check("stands at the kerb", _moving(9.0), how="stationary").grounded
    assert check("is parked on the right side of the road", _moving(1.2)).grounded
    assert check("is parked on the right side of the road", _moving(9.0, error=9.0)).grounded  # may be standing
    assert check("is parked on the right side of the road", _moving(9.0, confidence="low")).grounded
    assert check("is stationary or moving very slowly", _moving(9.0)).grounded
    assert check("passes a parked van", _moving(9.0)).grounded


def test_what_the_backend_noted_survives_the_checks():
    checked = verify_narrative(_said("drives"), {1}, 10.0)
    assert checked.notes == ["Kept."] and checked.text_on_window_time
