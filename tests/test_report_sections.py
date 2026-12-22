"""The report's contributing factors, warnings, driver section, confidence
list and stills."""

import json
from dataclasses import asdict

import cv2
import numpy as np
import pytest

from app.db.models import VideoAsset
from app.events.driver_state import DriverObservation, DriverState, parse_driver_state, save_driver_state
from app.kinematics.consistency import LogConflict
from app.kinematics.measure import Kinematics, save_kinematics
from app.perception.detect_track import TrackPoint
from app.perception.draw import _tag_box, draw_tracks
from app.report.build import build_report_context, plain_language
from app.report.frames import speed_note
from app.report.render import render_html
from app.report.speeds import road_user_rows

FPS, SECONDS, OFFSET, IMPACT = 10, 8, 60.0, 5.0


def _point(t, track_id=1, speed=11.0, **more):
    return {"t": t, "track_id": track_id, "speed_mps": speed, "error_mps": 1.5, "error_margin": 0.2, "method": "fused",
            "confidence": "medium", "forward_mps": speed, "lateral_mps": 0.0, "distance_m": 14.0, "offset_m": 0.2,
            "direction": "same_way", "flow_agrees": True, **more}


@pytest.fixture
def case(tmp_path):
    """Builds the report of a made-up investigation. Keyword arguments replace
    parts of it."""
    video = str(tmp_path / "clip.mp4")
    out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 360))
    for _ in range(SECONDS * FPS):
        out.write(np.full((360, 640, 3), 90, np.uint8))
    out.release()
    tracks = [TrackPoint(i, i / FPS, 1, 2, "car", [280, 160, 360, 220], 0.9) for i in range(SECONDS * FPS)]
    (tmp_path / "tracks.json").write_text(json.dumps([asdict(t) for t in tracks]))

    def build(points=None, narrative=None, log=None, conflict=None, driver=None, **asset):
        rows = [_point(i / 2) for i in range(SECONDS * 2)] if points is None else points
        save_kinematics(Kinematics(rows, "fused", {"focal_known": False, "scale_error": 0.35}, conflict), str(tmp_path / "k.json"))
        if isinstance(driver, DriverState):
            save_driver_state(driver, str(tmp_path / "driver.json"))
            asset |= {"driver_video_path": "driver.mp4", "driver_state_path": str(tmp_path / "driver.json")}
        if narrative is not None:
            base = {"collision_observed": "yes", "summary": "Two cars touch.", "claims": [], "conditions": [], "notes": []}
            (tmp_path / "n.json").write_text(json.dumps(base | narrative))
            asset |= {"narrative_path": str(tmp_path / "n.json"), "narrative_available": True}
        if log is None:
            log = [{"t": t / 2, "obd_speed_mps": max(0.0, 14.0 - max(0, t / 2 - 3.0) * 5)} for t in range(SECONDS * 2)]
        (tmp_path / "log.json").write_text(json.dumps(log))
        defaults = dict(
            incident_id="i", original_filename="clip.mp4", file_path=video, processed_path=video, duration_s=80.0,
            tracks_path=str(tmp_path / "tracks.json"), kinematics_path=str(tmp_path / "k.json"), incident_time_s=OFFSET + IMPACT,
            incident_time_source="sensor_log", impact_peak_g=2.0, event_window_start_s=OFFSET, event_window_end_s=OFFSET + SECONDS,
        )
        return build_report_context(VideoAsset(**defaults | asset), tmp_path / "evidence", str(tmp_path / "log.json"))

    return build


def test_measured_factors_describe_the_gap_and_the_braking(case):
    gap, speed = case().factors
    assert gap.kind == "following_distance" and "car ahead was about 14 m away (± 5 m" in gap.what
    assert "50 km/h, that is 1.0 s of driving" in gap.what and gap.confidence == "low"
    assert speed.what.startswith("The camera car slowed from 50 to 14 km/h") and "by 5.0 m/s²" in speed.what
    assert speed.source == "Vehicle sensor" and speed.when == "1:02.0 – 1:05.0"


@pytest.mark.parametrize("change", [{"direction": "oncoming"}, {"offset_m": 4.0}, {"distance_m": 90.0}])
def test_only_a_vehicle_ahead_in_the_own_lane_gives_a_gap(case, change):
    factors = case(points=[_point(i / 2, **change) for i in range(16)]).factors
    assert [f.kind for f in factors] == ["speed"]


def test_the_rigs_own_distances_win_over_the_estimate(case):
    log = [{"t": t / 2, "obd_speed_mps": 2.0} for t in range(16)] + [{"t": 1.25, "depth_m": 2.5}, {"t": 4.25, "depth_m": 0.9}]
    gap = case(log=log).factors[0]
    assert "shrank from 2.50 m (3.8 s before the accident) to 0.90 m (0.8 s before the accident)" in gap.what
    assert gap.source == "Rig's two cameras"


def test_a_gap_that_stays_the_same_neither_grows_nor_shrinks(case):
    log = [{"t": t / 2, "obd_speed_mps": 2.0} for t in range(16)] + [{"t": 1.25, "depth_m": 2.5}, {"t": 4.25, "depth_m": 2.52}]
    assert case(log=log).factors[0].what == "The distance to what was straight ahead was about 2.52 m both 3.8 s and 0.8 s before the accident."


def test_seen_conditions_join_the_factors_and_failed_ones_are_marked(case):
    seen = {"kind": "signals", "what": "The light for the ego vehicle shows red", "when_start_s": 1.0, "when_end_s": 4.0,
            "evidence_frames_s": [1.0, 3.0], "confidence": "high", "grounded": True, "verification_note": None}
    failed = seen | {"kind": "weather", "what": "Rain", "grounded": False, "verification_note": "cited frame t=9.00s is outside the claimed time"}
    ctx = case(narrative={"conditions": [seen, failed]})
    light, rain = ctx.factors[-2:]
    assert (light.label, light.what, light.when) == ("Signals and signs", "The light for the camera car shows red.", "1:01.0 – 1:04.0")
    assert not rain.verified and rain.note == "cited frame at 1:09.0 is outside the claimed time"
    html = render_html(ctx)
    assert "Contributing factors" in html and "Unverified: cited frame at 1:09.0" in html


def test_files_that_contradict_each_other_give_a_warning_and_no_speeds_in_pictures(case, monkeypatch):
    given = {}
    monkeypatch.setattr("app.report.build.extract_evidence_frames", lambda *a, speeds, ego, **k: given.update(speeds=speeds, ego=ego) or [])
    ctx = case(conflict=LogConflict(1.0, 4.0, "log_moves"))
    assert "Between 1:01.0 and 1:04.0 the sensor log says the camera car was driving" in ctx.warnings[0]
    assert given == {"speeds": None, "ego": None} and not any(f.kind == "speed" for f in ctx.factors)
    assert "Warning." in render_html(ctx)


def test_speeds_from_before_the_correction_are_called_out(case):
    old = [{k: p[k] for k in ("t", "track_id", "speed_mps", "error_margin", "method", "confidence")} for p in (_point(1.0), _point(2.0))]
    ctx = case(points=old)
    assert "earlier version" in ctx.warnings[0] and ctx.kinematics[1].typical == "40 ± 8"
    assert ctx.warnings[0].endswith("Run the investigation again to correct them.")
    # Without an accident time the stored clip can't be run again.
    assert case(points=old, incident_time_s=None).warnings[0].endswith("Upload the clip again, with the accident time, to correct them.")
    assert case().warnings == []


def test_somebody_on_foot_is_not_called_oncoming():
    points = [_point(i / 2, direction="oncoming") for i in range(8)]
    for class_name, said in (("pedestrian", "Towards the camera car"), ("car", "Oncoming")):
        tracks = [TrackPoint(i, i / 2, 1, 0, class_name, [280, 160, 360, 220], 0.9) for i in range(8)]
        assert road_user_rows(points, tracks, OFFSET)[0][0].direction == said


def test_driver_observations_have_their_own_section(case):
    state = DriverState("partly", [DriverObservation(1.0, 3.0, "off_road", "one", "down", "medium")])
    ctx = case(driver=state)
    assert ctx.driver.rows[0].when == "1:01.0 – 1:03.0" and ctx.driver.note == "The driver is only partly visible."
    assert ctx.driver.rows[0].text == "Eyes off the road, one hand on the wheel, head down"
    assert not any("Eyes off" in f.what for f in ctx.factors)  # an observation, not a factor
    html = render_html(ctx)
    assert "Driver camera" in html and "Observations only" in html
    assert any("driver camera was looked at" in note for note in ctx.limitations)
    assert "Driver camera" not in render_html(case())


def test_a_driver_camera_that_was_not_analysed_says_why(case):
    ctx = case(driver_video_path="driver.mp4", driver_error="No AI model is set up.")
    assert ctx.driver.rows == [] and ctx.driver.note == "No AI model is set up."
    assert not any("driver camera" in note for note in ctx.limitations)  # nobody looked at it


def test_the_drivers_state_comes_only_from_fixed_answers():
    state = parse_driver_state(
        {"driver_visible": "yes", "observations": [
            {"start_s": 0, "end_s": 2, "eyes": "ON_ROAD", "hands": "holding a phone", "head": "forward", "confidence": "very"},
            {"start_s": 1, "end_s": 99, "eyes": "off_road", "hands": "one", "head": "down", "confidence": "high"},
            {"start_s": 3, "end_s": 4, "eyes": "?", "hands": "?", "head": "?"}, {"eyes": "on_road"}, "tired",
        ]}, 10.0, 15.0)
    assert [(o.start_s, o.end_s, o.eyes, o.hands, o.head, o.confidence) for o in state.observations] == [
        (10.0, 12.0, "on_road", "not_visible", "forward", "low"), (11.0, 15.0, "off_road", "one", "down", "high")]
    assert parse_driver_state({"driver_visible": "no", "observations": [{"start_s": 0, "end_s": 1, "eyes": "on_road"}]}, 0, 5).observations == []
    with pytest.raises(ValueError):
        parse_driver_state(["not an object"], 0, 5)


def test_every_statement_appears_in_the_confidence_list(case):
    claim = {"who": "track_id=1 (car)", "label": "red car", "what": "brakes", "when_start_s": 1.0, "when_end_s": 2.0, "where": "ahead", "how": "hard",
             "evidence_frames_s": [], "confidence": "medium", "grounded": True, "verification_note": None}
    log = [{"t": t / 2, "obd_speed_mps": 14.0} for t in range(16)] + [{"t": IMPACT, "impact_switch": "front"}]
    ctx = case(narrative={"claims": [claim]}, log=log, driver=DriverState("yes", [DriverObservation(1.0, 3.0, "on_road", "both", "forward", "high")]))
    listed = {e.statement: (e.confidence, e.source) for e in ctx.confidence_list}
    assert listed["The accident was at 1:05.0."] == ("high", "Front impact switch (2.0 g)")
    assert listed["Contact between road users is visible in the footage."][0] == "high"  # seen, and felt by the sensors
    assert listed["1:01.0 Red car: brakes"] == ("medium", "AI, from the video")
    assert any(s.startswith("Speed of Red car (car, track 1): typically 40 ± 5 km/h, 40 ± 5 km/h at the accident") for s in listed)
    assert any(s.startswith("Following distance") for s in listed) and any("Driver: Eyes on the road" in s for s in listed)
    assert len(ctx.confidence_list) == 2 + len(ctx.timeline) + len(ctx.factors) + len(ctx.kinematics) + len(ctx.driver.rows)


@pytest.mark.parametrize("contact, source, sure", [("yes", "user", "medium"), ("no", "sensor_log", "low"), ("no", "user", "medium"), ("uncertain", "sensor_log", "low")])
def test_contact_is_only_sure_when_camera_and_sensors_agree(case, contact, source, sure):
    ctx = case(narrative={"collision_observed": contact}, incident_time_source=source)
    assert ctx.confidence_list[1].confidence == sure


def test_markup_from_outside_stays_text(case):
    html = render_html(case(narrative={"summary": "A <b>car</b> & a van."}, original_filename="<img src=x>.mp4"))
    assert "&lt;img src=x&gt;.mp4" in html and "A &lt;b&gt;car&lt;/b&gt; &amp; a van." in html


@pytest.mark.parametrize(
    "said, plain",
    [("The ego vehicle brakes", "The camera car brakes"), ("ego's lane", "the camera car's lane"), ("Ego brakes", "The camera car brakes"),
     ("in front of the ego", "in front of the camera car"), ("the ego vehicle's lane", "the camera car's lane"), ("a lego brick", "a lego brick")],
)
def test_readers_never_see_the_word_ego(said, plain):
    assert plain_language(said) == plain


def test_unsure_speeds_stay_out_of_the_pictures():
    assert speed_note(_point(1.0)) == "40 +/-5 km/h"
    assert speed_note(_point(1.0, direction="standing", speed=0.4)) == "standing"
    assert speed_note(_point(1.0, flow_agrees=False)) is None and speed_note(_point(1.0, confidence="low")) is None
    relative = _point(1.0, method="vision-only", direction="closing", confidence="low")
    assert speed_note(relative) == "closing 40 +/-5 km/h" and speed_note(relative | {"direction": "steady"}) is None


def test_labels_of_neighbouring_boxes_do_not_cover_each_other(monkeypatch):
    drawn = []
    monkeypatch.setattr("app.perception.draw._tag", lambda frame, text, x, y, colour, scale, thickness: drawn.append((text, _tag_box(frame, text, x, y, scale, thickness))))
    boxes = [[300, 200, 400, 260], [310, 205, 350, 235], [330, 198, 380, 230], [350, 205, 390, 236]]
    draw_tracks(np.zeros((480, 960, 3), np.uint8), [TrackPoint(0, 0, i + 1, 2, "car", b, 0.9) for i, b in enumerate(boxes)], {1: "40 +/-5 km/h"})
    assert sorted(text for text, _ in drawn) == ["#1 car, 40 +/-5 km/h", "#2 car", "#3 car", "#4 car"]
    for i, (_, a) in enumerate(drawn):
        for _, b in drawn[i + 1 :]:
            assert a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3]


def _claim(track_id, label, start, end, what="drives ahead", **more):
    return {"who": f"track_id={track_id} (car)", "label": label, "what": what, "where": "ahead", "how": "steadily", "when_start_s": start,
            "when_end_s": end, "evidence_frames_s": [start], "confidence": "medium", "grounded": True, "verification_note": None, **more}


def test_a_road_user_goes_by_one_name_everywhere(case):
    ctx = case(narrative={"claims": [
        _claim(1, "silver sedan parked on the right", 0.0, 2.0),
        _claim(1, "silver sedan", 4.0, 6.0),
        _claim(2, "white van parked on the left", 1.0, 2.0),
        _claim(2, "grey van", 7.0, 7.5),
        _claim(3, "blue car on the left", 4.5, 5.5),
        _claim(4, "blue car on the right", 4.5, 5.5),
    ]})
    assert [e.who for e in ctx.timeline] == ["Silver sedan", "Grey van", "Silver sedan", "Blue car on the left", "Blue car on the right", "Grey van"]
    assert next(r.name for r in ctx.kinematics if r.track_id == 1) == "silver sedan"


def test_an_event_does_not_name_its_road_user_twice(case):
    claims = [_claim(1, "white car", 1.0, 2.0, what="The white car drives ahead"), _claim(1, "white car", 3.0, 4.0, what="brakes behind the bus")]
    assert [e.what for e in case(narrative={"claims": claims}).timeline] == ["drives ahead", "brakes behind the bus"]


def test_moments_in_the_text_are_given_as_clip_times(case):
    text = {"summary": "The car stops at 3.0 seconds.", "claims": [_claim(1, "car", 2.0, 4.0, what="slows from 1.5 s, at 11 km/h (+/-2)")]}
    ctx = case(narrative=text | {"text_on_window_time": True})
    assert ctx.executive_summary.endswith("The car stops at 1:03.0.")
    assert ctx.timeline[0].what == "slows from 1:01.5, at 11 km/h (±2)"
    # An older account doesn't say from where its moments count, so they are left as they are.
    assert case(narrative=text).executive_summary.endswith("The car stops at 3.0 seconds.")


def test_a_missing_account_says_what_to_do_about_it(case):
    from app.core.errors import LLM_MESSAGES

    assert LLM_MESSAGES["llm_out_of_budget"] in case(narrative_error=LLM_MESSAGES["llm_out_of_budget"]).executive_summary
    raw = case(narrative_error="ValidationError: 3 errors for InvestigationNarrative").executive_summary
    assert "ValidationError" not in raw and "The AI step didn't finish." in raw
