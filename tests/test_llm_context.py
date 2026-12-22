import json

import pytest

from app.llm.context import build_context_summary


def test_context_summary_is_compact_per_track_not_raw_frames(tmp_path):
    """Regression test: the old approach dumped every frame's raw bbox into
    the prompt and blew the model's context window on busy clips (verified
    live — 400 'maximum context length is 32768 tokens... requested 51933'
    on a 45-track clip). The summary must stay O(num_tracks), not
    O(num_tracks * num_frames)."""
    tracks = [
        {
            "frame_index": i,
            "timestamp_s": i / 10.0,
            "track_id": track_id,
            "class_id": 2,
            "class_name": "car",
            "bbox": [10.0, 10.0, 50.0, 50.0],
            "confidence": 0.9,
        }
        for track_id in range(50)
        for i in range(50)
    ]
    tracks_path = tmp_path / "tracks.json"
    tracks_path.write_text(json.dumps(tracks))

    kinematics_points = [
        {"t": i / 10.0, "track_id": track_id, "speed_mps": 10.0 + i, "error_margin": 0.15, "method": "fused", "confidence": "medium"}
        for track_id in range(50)
        for i in range(5)
    ]

    context = build_context_summary(str(tracks_path), kinematics_points, {"start_s": 0.0, "end_s": 5.0, "source": "sensor_log"})

    assert context["num_tracked_objects"] == 50
    assert len(context["tracked_objects"]) == 50
    # one compact row per track, not 2500 raw frame entries
    assert len(json.dumps(context)) < len(json.dumps(tracks))

    row = context["tracked_objects"][0]
    assert row["class_name"] == "car"
    assert row["typical_speed_kmh"] == 43  # 12 m/s, in the report's unit
    assert row["speed_is"] == "over the road"


def test_context_summary_handles_missing_tracks_and_kinematics():
    context = build_context_summary(None, [], {"start_s": None, "end_s": None, "source": "none"})
    assert context["num_tracked_objects"] == 0
    assert context["tracked_objects"] == []


def test_context_marks_event_presence_position_and_drops_flicker(tmp_path):
    tracks = [
        # track 1: in the event window, centre of frame, box growing (approaching)
        {"frame_index": i, "timestamp_s": i / 10.0, "track_id": 1, "class_id": 2, "class_name": "car",
         "bbox": [300 - i, 200 - i, 340 + i, 240 + i], "confidence": 0.9}
        for i in range(30, 60)
    ] + [
        # track 2: two detections only — detector flicker
        {"frame_index": i, "timestamp_s": i / 10.0, "track_id": 2, "class_id": 0, "class_name": "pedestrian",
         "bbox": [10, 10, 20, 40], "confidence": 0.4}
        for i in range(2)
    ]
    path = tmp_path / "tracks.json"
    path.write_text(json.dumps(tracks))

    ctx = build_context_summary(
        str(path), [], {"start_s": 4.0, "end_s": 5.5, "center_s": 4.5, "source": "sensor_log"},
        clip={"duration_s": 10.0, "fps": 10.0, "width": 640, "height": 480},
    )

    assert ctx["num_short_tracks_dropped"] == 1
    assert [r["track_id"] for r in ctx["tracked_objects"]] == [1]
    row = ctx["tracked_objects"][0]
    assert row["visible_in_event_window"] is True
    assert row["position_at_event"].startswith("centre")
    assert "approaching" in row["apparent_motion_at_event"]
    assert "No speed estimates" in ctx["speed_reliability"]


def test_context_gives_directions_and_the_ego_vehicles_own_speed(tmp_path):
    from app.kinematics.consistency import LogConflict
    from app.kinematics.sensor_log import SensorSample

    path = tmp_path / "tracks.json"
    path.write_text(json.dumps([
        {"frame_index": i, "timestamp_s": i / 10.0, "track_id": 1, "class_id": 2, "class_name": "car",
         "bbox": [300, 200, 340, 240], "confidence": 0.9}
        for i in range(100)
    ]))
    points = [
        {"t": i / 10, "track_id": 1, "speed_mps": 12.5, "error_margin": 0.36, "method": "fused", "confidence": "low",
         "error_mps": 9.0, "forward_mps": -12.5, "lateral_mps": 0.0, "distance_m": 24.6, "direction": "oncoming", "flow_agrees": True}
        for i in range(100)
    ]
    samples = [SensorSample(t=i / 10, obd_speed_mps=15.0 if i < 60 else max(0.0, 15 - 0.6 * (i - 60))) for i in range(100)]
    window = {"start_s": 0.0, "end_s": 10.0, "center_s": 8.0, "source": "sensor_log"}

    ctx = build_context_summary(str(path), points, window, samples=samples)
    row = ctx["tracked_objects"][0]
    assert (row["speed_at_accident_kmh"], row["speed_error_kmh"], row["direction_at_accident"]) == (45, 32, "oncoming")
    assert row["distance_at_accident_m"] == 25
    ego = ctx["ego_vehicle_speed"]
    assert {"t": 5.0, "kmh": 54} in ego["readings"]
    assert ego["hardest_braking_before_the_accident"]["mps2"] == 6.0

    # A log that contradicts the video: none of the speeds built on it reach the model.
    ctx = build_context_summary(str(path), points, window, samples=samples, log_conflict=LogConflict(0, 5, "log_moves"))
    assert "ego_vehicle_speed" not in ctx
    assert ctx["tracked_objects"][0]["typical_speed_kmh"] is None
    assert "Do not quote any speed" in ctx["speed_reliability"]


@pytest.mark.parametrize(
    "text, shifted, on_clock",
    [
        ("The event is centered at 11.0 seconds.", "The event is centered at 61.0 s.", "The event is centered at 4:12.0."),
        ("slows from 32 km/h at 1.0s to 0 km/h by 12.0s", "slows from 32 km/h at 51.0 s to 0 km/h by 62.0 s", "slows from 32 km/h at 4:02.0 to 0 km/h by 4:13.0"),
        ("waits from 3.2 s to 5 seconds", "waits from 53.2 to 55.0 s", "waits from 4:04.2 to 4:06.0"),
        ("At around 4 seconds into the video, it turns.", "At around 54.0 s, it turns.", "At around 4:05.0, it turns."),
        ("visible at t=2.5s", "visible at 52.5 s", "visible at 4:03.5"),
        # Durations and distances are not moments.
        ("waits for 3 s", None, None),
        ("brakes at 2 s before the accident", None, None),
        ("shortens the gap by 2 s", None, None),
        ("stops at 3 m from the kerb", None, None),
        ("drives at 40 km/h", None, None),
    ],
)
def test_moments_in_the_text_move_to_the_right_timeline(text, shifted, on_clock):
    from app.llm.moments import moments_on_clock, shift_moments
    from app.report.clock import clock

    assert shift_moments(text, 50.0, 12.5) == (shifted or text)
    assert moments_on_clock(text, 241.0, clock) == (on_clock or text)


def test_a_moment_beyond_the_end_of_its_part_was_already_on_the_window_timeline():
    from app.llm.moments import shift_moments

    assert shift_moments("stops at 61.0 s", 50.0, 12.5) == "stops at 61.0 s"
