import json

import cv2
import numpy as np

from app.db.models import VideoAsset
from app.llm.schemas import EventClaim, InvestigationNarrative
from app.report.build import build_report_context
from app.report.render import render_html, render_pdf
from app.verification.claims import verify_narrative


def test_verify_narrative_downgrades_ungrounded_claims():
    narrative = InvestigationNarrative(
        summary="test",
        claims=[
            EventClaim(who="track_id=1", what="braked hard", when_start_s=1.0, when_end_s=2.0, where="lane", how="deceleration", evidence_frames_s=[1.2, 1.8], confidence="high"),
            EventClaim(who="track_id=99", what="appeared from nowhere", when_start_s=1.0, when_end_s=2.0, where="lane", how="?", confidence="high"),
        ],
    )

    verified = verify_narrative(narrative, known_track_ids={1}, video_duration_s=10.0)

    assert verified.claims[0].grounded is True
    assert verified.claims[0].confidence == "high"
    assert verified.claims[1].grounded is False
    assert verified.claims[1].confidence == "low"
    assert "never detected" in verified.claims[1].verification_note


def _write_clip(path, frames=10, size=(160, 120)):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, 10.0, size)
    for _ in range(frames):
        out.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    out.release()


def test_report_renders_pdf_with_and_without_narrative(tmp_path):
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)

    tracks_path = tmp_path / "tracks.json"
    tracks_path.write_text(json.dumps([
        {"frame_index": 0, "timestamp_s": 0.0, "track_id": 1, "class_id": 2, "class_name": "car",
         "bbox": [10, 10, 50, 50], "confidence": 0.9},
    ]))

    kinematics_path = tmp_path / "kinematics.json"
    kinematics_path.write_text(json.dumps([
        {"t": 0.0, "track_id": 1, "speed_mps": 12.0, "error_margin": 0.15, "method": "fused", "confidence": "medium"},
    ]))

    video_asset = VideoAsset(
        id="v1",
        incident_id="i1",
        file_path=str(clip),
        processed_path=str(clip),
        original_filename="clip.mp4",
        size_bytes=1,
        tracks_path=str(tracks_path),
        kinematics_path=str(kinematics_path),
        narrative_available=False,
    )

    ctx = build_report_context(video_asset, tmp_path / "evidence")
    assert "There is no written account of this event. No AI model is set up" in ctx.executive_summary
    assert len(ctx.kinematics) == 1
    assert ctx.kinematics[0].actor == "track_id=1"

    html = render_html(ctx)
    assert "VigilNetra Investigation Report" in html

    pdf_bytes = render_pdf(html)
    assert pdf_bytes[:4] == b"%PDF"


def test_report_summary_never_leaks_raw_error_text(tmp_path):
    """A failed narrative step must not dump its exception into the executive
    summary — a real report once rendered '2 validation errors for
    InvestigationNarrative ... errors.pydantic.dev/2.10/v/missing' as its
    opening paragraph."""
    video_asset = VideoAsset(
        id="v2",
        incident_id="i2",
        file_path="unused.mp4",
        original_filename="clip.mp4",
        size_bytes=1,
        narrative_available=False,
        narrative_error="2 validation errors for InvestigationNarrative\nsummary\n  Field required "
        "[type=missing, input_value={'start_s': 1.9}, input_type=dict]\n"
        "For further information visit https://errors.pydantic.dev/2.10/v/missing",
    )

    ctx = build_report_context(video_asset, tmp_path / "evidence")

    for leaked in ("validation error", "pydantic", "type=missing", "input_value"):
        assert leaked not in ctx.executive_summary.lower()


def test_verify_narrative_checks_visibility_class_and_evidence():
    from app.perception.detect_track import TrackPoint

    tracks = [TrackPoint(i, i / 10.0, 5, 7, "truck", [0, 0, 10, 10], 0.9) for i in range(20, 40)]  # 2.0-3.9 s
    narrative = InvestigationNarrative(
        collision_observed="YES",
        summary="s",
        claims=[
            EventClaim(who="track_id=5 (truck)", what="brakes", when_start_s=2.0, when_end_s=3.0, where="ahead", how="slows", evidence_frames_s=[2.2, 2.8], confidence="High"),
            EventClaim(who="track_id=5 (truck)", what="turns", when_start_s=8.0, when_end_s=9.0, where="ahead", how="turns", confidence="medium"),
            EventClaim(who="track_id=5 (bus)", what="stops", when_start_s=2.0, when_end_s=3.0, where="ahead", how="stops", confidence="medium"),
            EventClaim(who="track_id=5 (truck)", what="swerves", when_start_s=2.0, when_end_s=2.5, where="ahead", how="swerves", evidence_frames_s=[6.0], confidence="medium"),
            EventClaim(who="ego vehicle", what="moves", when_start_s=1.0, when_end_s=2.0, where="lane", how="forward", confidence="high"),
        ],
    )

    out = verify_narrative(narrative, known_track_ids={5}, video_duration_s=10.0, tracks=tracks)

    assert out.collision_observed == "yes"
    assert out.claims[0].grounded and out.claims[0].confidence == "high"
    assert not out.claims[1].grounded and "only visible" in out.claims[1].verification_note
    assert not out.claims[2].grounded and "tracked as truck" in out.claims[2].verification_note
    assert not out.claims[3].grounded and "cited frame" in out.claims[3].verification_note
    # grounded, but "high" without cited frames is capped at medium
    assert out.claims[4].grounded and out.claims[4].confidence == "medium"


def test_report_times_are_on_the_uploaded_clip_timeline(tmp_path):
    """The pipeline works on the cut window; the report must shift times back."""
    clip = tmp_path / "segment.mp4"
    _write_clip(clip)
    narrative_path = tmp_path / "narrative.json"
    narrative_path.write_text(json.dumps({
        "collision_observed": "uncertain",
        "summary": "s",
        "claims": [
            {"who": "track_id=1 (car)", "what": "brakes", "when_start_s": 2.0, "when_end_s": 3.5, "where": "ahead",
             "how": "slows", "evidence_frames_s": [2.5], "confidence": "medium", "grounded": False,
             "verification_note": "track 1 is only visible 0.0-0.5 s"},
        ],
    }))
    video_asset = VideoAsset(
        id="v3", incident_id="i3", file_path=str(clip), processed_path=str(clip), original_filename="clip.mp4",
        size_bytes=1, narrative_available=True, narrative_path=str(narrative_path),
        event_window_start_s=60.0, event_window_end_s=75.0, incident_time_s=61.0, incident_time_source="user",
    )

    ctx = build_report_context(video_asset, tmp_path / "evidence")

    entry = ctx.timeline[0]
    assert (entry.start, entry.end, entry.evidence) == ("1:02.0", "1:03.5", "1:02.5")
    assert (entry.who, entry.track) == ("Car", "track 1") and not entry.verified and "only visible" in entry.note
    assert ("Accident time", "1:01.0") in ctx.case_details
    assert ctx.evidence_frames and all(f.timestamp_s >= 60.0 for f in ctx.evidence_frames)
    html = render_html(ctx)
    assert "Unverified: track 1 is only visible" in html
    assert render_pdf(html)[:4] == b"%PDF"


def test_report_prose_never_shows_track_ids():
    from app.report.build import plain_language

    labels = {871: "white SUV"}
    cases = {
        "including a white car (track_id=1) traveling ahead": "including a white car traveling ahead",
        "A car, track_id=159, is traveling ahead of the ego vehicle.": "A car is traveling ahead of the camera car.",
        "vehicles, including track_id=189, track_id=202, and track_id=258, pass": "vehicles, including several others, pass",
        "a white pickup truck, track_id=553 (car), and a silver SUV, track_id=604 (car).": "a white pickup truck and a silver SUV.",
        "next to a white SUV (track_id=871, later identified as track_id=918) parked": "next to a white SUV parked",
        "stops beside track_id=871 (car)": "stops beside the white SUV",
        "The ego vehicle's lane": "The camera car's lane",
    }
    for raw, expected in cases.items():
        out = plain_language(raw, labels)
        assert out == expected, (raw, out)
        assert "track_id" not in out
