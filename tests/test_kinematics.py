import json
import math

import pytest

from app.kinematics.absolute import fuse_absolute_speed
from app.kinematics.camera import Camera
from app.kinematics.ego import EgoMotionPoint, compute_ego_motion, hardest_braking
from app.kinematics.relative import RelativeMotionPoint, compute_relative_motion
from app.kinematics.sensor_log import find_impact_timestamp, load_sensor_log
from app.perception.detect_track import TrackPoint


def test_ego_motion_prefers_obd_over_gps(tmp_path):
    log = [
        {"t": 0.0, "obd_speed_mps": 10.0, "gps_speed_mps": 9.5},
        {"t": 1.0, "obd_speed_mps": 11.0, "gps_speed_mps": 10.4},
    ]
    path = tmp_path / "log.json"
    path.write_text(json.dumps(log))

    samples = load_sensor_log(str(path))
    points = compute_ego_motion(samples)

    assert [p.speed_mps for p in points] == [10.0, 11.0]
    assert all(p.source == "obd" for p in points)


def test_ego_motion_falls_back_to_gps_derived_speed(tmp_path):
    # ~111m north over 10s at the equator ~= 11.1 m/s
    log = [
        {"t": 0.0, "gps_lat": 0.0, "gps_lon": 0.0},
        {"t": 10.0, "gps_lat": 0.001, "gps_lon": 0.0},
    ]
    path = tmp_path / "log.json"
    path.write_text(json.dumps(log))

    points = compute_ego_motion(load_sensor_log(str(path)))
    assert len(points) == 1
    assert 10.0 < points[0].speed_mps < 12.5
    assert points[0].source == "gps"


def test_find_impact_timestamp_picks_the_biggest_g_spike(tmp_path):
    log = [
        {"t": 0.0, "imu_ax": 0.0, "imu_ay": 0.0, "imu_az": 9.81},
        {"t": 1.0, "imu_ax": 0.0, "imu_ay": 0.0, "imu_az": 9.81},
        {"t": 2.0, "imu_ax": 40.0, "imu_ay": 0.0, "imu_az": 9.81},  # the crash
        {"t": 3.0, "imu_ax": 0.0, "imu_ay": 0.0, "imu_az": 9.81},
    ]
    path = tmp_path / "log.json"
    path.write_text(json.dumps(log))

    assert find_impact_timestamp(load_sensor_log(str(path))) == 2.0


CAMERA = Camera(width=1000, height=600, focal_px=700.0, centre_x=500.0, centre_y=300.0)


def _car(i, t, x, y=100.0, w=20.0, h=40.0, track_id=1):
    return TrackPoint(i, t, track_id, 2, "car", [x, y, x + w, y + h], 0.9)


def test_relative_motion_scales_pixel_displacement():
    # A 40 px tall car is 1.5 m tall, so 100 px sideways are 3.8 m.
    points = compute_relative_motion([_car(0, 0.0, 10), _car(1, 1.0, 110)], CAMERA)
    assert len(points) == 1
    assert points[0].lateral_mps == pytest.approx(3.76, abs=0.05)
    assert points[0].forward_mps == pytest.approx(0.0, abs=1e-6)


def test_a_growing_box_means_getting_closer():
    points = compute_relative_motion([_car(i, i / 10, 480, h=40 * 1.02**i) for i in range(21)], CAMERA)
    assert points and all(p.forward_mps < -1 for p in points)
    away = compute_relative_motion([_car(i, i / 10, 480, h=80 * 0.98**i) for i in range(21)], CAMERA)
    assert away and all(p.forward_mps > 1 for p in away)


def test_boxes_cut_off_by_the_edge_are_not_measured():
    cut = [TrackPoint(i, i / 10, 1, 2, "car", [0, 100, 60 + 5 * i, 160], 0.9) for i in range(20)]
    assert compute_relative_motion(cut, CAMERA) == []


@pytest.mark.parametrize(
    ("forward", "expected_speed", "direction"),
    [(5.0, 15.0, "same_way"), (-10.0, 0.0, "standing"), (-25.0, 15.0, "oncoming")],
)
def test_fused_speed_adds_directions_not_sizes(forward, expected_speed, direction):
    """The camera car does 10 m/s. A parked car comes closer at exactly that
    speed; adding the sizes used to report it as doing 20 m/s."""
    relative = [RelativeMotionPoint(t=1.0, track_id=1, forward_mps=forward)]
    ego = [EgoMotionPoint(t=1.0, speed_mps=10.0, heading_deg=None, source="obd")]

    result = fuse_absolute_speed(relative, ego, scale_error=0.2)[0]
    assert result.method == "fused"
    assert result.speed_mps == pytest.approx(expected_speed)
    assert result.direction == direction
    # Only the part read from the picture carries the picture's error.
    assert result.error_mps == pytest.approx(math.hypot(0.2 * abs(forward), 0.03 * 10.0))


def test_confidence_follows_the_error():
    """The part of a speed that is read from the picture is the uncertain
    part: small for a car driving along, large for an oncoming one."""
    ego = [EgoMotionPoint(t=1.0, speed_mps=14.0, heading_deg=None, source="obd")]
    driving_along, oncoming = fuse_absolute_speed(
        [RelativeMotionPoint(t=1.0, track_id=1, forward_mps=1.0), RelativeMotionPoint(t=1.0, track_id=2, forward_mps=-26.0)],
        ego,
    )
    assert (driving_along.confidence, oncoming.confidence) == ("medium", "low")
    assert driving_along.error_mps < 1 < 9 < oncoming.error_mps


def test_fuse_absolute_speed_flags_vision_only_without_sensor_log():
    result = fuse_absolute_speed([RelativeMotionPoint(t=1.0, track_id=1, forward_mps=-5.0)], None)
    assert result[0].method == "vision-only"
    assert result[0].confidence == "low"
    assert result[0].direction == "closing"


def test_a_speed_measured_long_ago_is_not_used():
    relative = [RelativeMotionPoint(t=30.0, track_id=1, forward_mps=-5.0)]
    ego = [EgoMotionPoint(t=2.0, speed_mps=10.0, heading_deg=None, source="gps")]
    assert fuse_absolute_speed(relative, ego)[0].method == "vision-only"


def test_relative_motion_measures_over_a_span_to_suppress_jitter():
    # A stationary car whose box jitters +/-3 px every frame at 30 fps.
    tracks = [
        TrackPoint(i, i / 30.0, 1, 2, "car", [100 + (3 if i % 2 else -3), 100, 140, 140], 0.9)
        for i in range(60)
    ]
    points = compute_relative_motion(tracks, CAMERA)
    assert points
    # Frame-to-frame this jitter reads as ~6 m/s; the fit over a second averages it out.
    assert max(p.speed_mps for p in points) < 0.3


def test_relative_motion_does_not_measure_across_a_lost_track():
    tracks = [
        TrackPoint(0, 0.0, 1, 2, "car", [10, 100, 30, 140], 0.9),
        TrackPoint(1, 0.6, 1, 2, "car", [11, 100, 31, 140], 0.9),
        TrackPoint(100, 5.0, 1, 2, "car", [900, 100, 920, 140], 0.9),
    ]
    points = compute_relative_motion(tracks, CAMERA)
    assert points and all(p.t < 1.0 for p in points)


def test_hardest_braking_finds_the_moment_and_ignores_gaps():
    def drive(t):
        return 15.0 if t < 5 else max(0.0, 15 - 6 * (t - 5))

    points = [EgoMotionPoint(i / 10, drive(i / 10), None, "obd") for i in range(100)]
    when, how_hard = hardest_braking(points, 0, 10)
    assert 5.0 <= when <= 7.5
    assert how_hard == pytest.approx(6.0, abs=0.2)
    # Two readings four seconds apart say nothing about how hard it braked.
    assert hardest_braking([points[40], points[80]], 0, 10) is None


def test_ego_speed_from_fixes_that_share_the_log_with_other_sensors(tmp_path):
    """The Raspberry Pi rig writes one object per reading, so the GPS fix
    before is rarely the entry before."""
    log = [
        {"t": 0.0, "gps_lat": 0.0, "gps_lon": 0.0},
        {"t": 0.5, "imu_ax": 0.0, "imu_ay": 0.0, "imu_az": 9.8},
        {"t": 1.0, "gps_lat": 0.0001, "gps_lon": 0.0},
    ]
    path = tmp_path / "log.json"
    path.write_text(json.dumps(log))
    points = compute_ego_motion(load_sensor_log(str(path)))
    assert [round(p.speed_mps, 1) for p in points] == [11.1]
    assert points[0].heading_deg == pytest.approx(0.0)
