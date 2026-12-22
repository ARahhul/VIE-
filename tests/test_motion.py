"""The whole kinematics stage against simulated drives, where the true speed
of every road user is known (see drive_sim.py)."""

import math
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from drive_sim import Drive, Vehicle  # noqa: E402

from app.db.models import DeviceProfile  # noqa: E402
from app.kinematics.absolute import fuse_absolute_speed  # noqa: E402
from app.kinematics.camera import Camera, camera_for  # noqa: E402
from app.kinematics.consistency import find_log_conflict  # noqa: E402
from app.kinematics.ego import EgoMotionPoint  # noqa: E402
from app.kinematics.flow import measure_flow  # noqa: E402
from app.kinematics.measure import fit_scale, load_kinematics, measure_motion, save_kinematics  # noqa: E402
from app.kinematics.relative import RelativeMotionPoint, compute_relative_motion  # noqa: E402
from app.kinematics.sensor_log import SensorSample  # noqa: E402
from app.kinematics.standing import find_standing  # noqa: E402
from app.perception.detect_track import TrackPoint  # noqa: E402
from app.report.speeds import conflict_warning  # noqa: E402


def _ego(drive):
    return [EgoMotionPoint(i / 10, drive.speed(i / 10), None, "obd") for i in range(int(drive.seconds * 10) + 1)]


def _by_track(points):
    found = {}
    for p in points:
        found.setdefault(p.track_id if hasattr(p, "track_id") else p["track_id"], []).append(p)
    return found


def _halved(tracks):
    return [
        TrackPoint(t.frame_index, t.timestamp_s, t.track_id, t.class_id, t.class_name, [v / 2 for v in t.bbox], t.confidence)
        for t in tracks
    ]


TRAFFIC = [
    Vehicle(1, 3.4, 70),  # parked
    Vehicle(2, 0, 20, vz=14),  # ahead, same speed
    Vehicle(3, -3.4, 150, vz=-12),  # oncoming
    Vehicle(4, 3.0, 25, vz=9),  # being overtaken
    Vehicle(5, 6.5, 60, kind="truck"),  # parked truck
]


def test_speeds_match_a_drive_with_known_speeds():
    drive = Drive(TRAFFIC)
    camera = Camera(1280, 720, 896.0, 640.0, 360.0, focal_known=True)
    points = _by_track(fuse_absolute_speed(compute_relative_motion(drive.tracks(), camera), _ego(drive), camera.scale_error))

    truth = {1: (0, "standing"), 2: (14, "same_way"), 3: (12, "oncoming"), 4: (9, "same_way"), 5: (0, "standing")}
    for track_id, (speed, direction) in truth.items():
        seen = points[track_id]
        directions = [p.direction for p in seen]
        assert median(p.speed_mps for p in seen) == pytest.approx(speed, abs=1.5), track_id
        assert max(set(directions), key=directions.count) == direction, track_id
        inside = [abs(p.speed_mps - speed) <= p.error_mps for p in seen]
        assert np.mean(inside) >= 0.8, f"track {track_id}: the stated error is too small"


def test_camera_height_corrects_a_vehicle_of_unusual_size():
    tall = [Vehicle(1, 3.4, 70, height=1.8), Vehicle(3, -3.4, 120, vz=-12, height=1.8)]
    drive = Drive(tall)

    def off(camera):
        points = _by_track(fuse_absolute_speed(compute_relative_motion(drive.tracks(), camera), _ego(drive)))
        return abs(median(p.speed_mps for p in points[3]) - 12)

    assert off(Camera(1280, 720, 896.0, 640.0, 360.0, True, mount_height_m=1.3)) < 1.5
    assert off(Camera(1280, 720, 896.0, 640.0, 360.0, True)) > 3


def test_a_turning_camera_car_does_not_set_parked_cars_in_motion(tmp_path):
    drive = Drive([Vehicle(1, 3.4, 45)], speed=lambda t: 8.0, yaw_rate=lambda t: 0.15, seconds=3)
    camera = Camera(1280, 720, 896.0, 640.0, 360.0)
    flow = measure_flow(drive.video(str(tmp_path / "turn.mp4")), [])
    pan = {k: v * 2 for k, v in flow.pan_px.items()}
    assert pan[44] == pytest.approx(-896 * 0.15 * 44 / 15, rel=0.15)

    tracks, ego = drive.tracks(), _ego(drive)
    with_pan = median(p.speed_mps for p in fuse_absolute_speed(compute_relative_motion(tracks, camera, pan_px=pan), ego))
    without = median(p.speed_mps for p in fuse_absolute_speed(compute_relative_motion(tracks, camera), ego))
    assert with_pan < 2
    assert without > 4


def _street(**camera) -> Drive:
    """Parked cars on both sides, passed while the camera car speeds up, and one car driving ahead."""
    parked = [Vehicle(i, -5.5 if i % 2 else 5.5, 18 + 13 * i) for i in range(1, 15)]
    return Drive([*parked, Vehicle(50, 0.0, 14, vz=11.0)], speed=lambda t: 5.0 + 1.1 * t, seconds=12.0, **camera)


def _standing(drive: Drive, log_factor: float = 1.0):
    relative = compute_relative_motion(drive.tracks(), camera_for(None, drive.width, drive.height))
    ego = [replace(p, speed_mps=p.speed_mps * log_factor) for p in _ego(drive)]
    return find_standing(relative, [None] * len(relative), ego)


@pytest.mark.parametrize("lens", [0.45, 0.7, 1.3])
def test_parked_cars_show_which_lens_it_was(lens):
    drive = _street(focal=lens * 1280)
    found = _standing(drive)
    camera = camera_for(None, 1280, 720).corrected(found.share, found.vehicles)
    assert found.vehicles >= 6 and camera.focal_px / 1280 == pytest.approx(lens, rel=0.08) and camera.scale_error < 0.25
    points = _by_track(fuse_absolute_speed(compute_relative_motion(drive.tracks(), camera), _ego(drive), camera.scale_error))
    assert median(p.speed_mps for p in points[4]) < 2.0
    assert median(p.speed_mps for p in points[50]) == pytest.approx(11.0, abs=1.0)


def test_slow_traffic_is_not_taken_for_parked_cars():
    traffic = [Vehicle(i, 3.5, 15 + 12 * i, vz=4.0 + 0.2 * i) for i in range(1, 9)]
    assert _standing(Drive(traffic, speed=lambda t: 7.0 + 1.2 * t, seconds=9.0)) is None
    steady = [Vehicle(i, 3.5, 15 + 12 * i) for i in range(1, 9)]
    assert _standing(Drive(steady, speed=lambda t: 12.0, seconds=6.0)) is None  # parked, but nothing proves it


def test_a_log_in_the_wrong_unit_is_noticed(tmp_path):
    drive = _street()
    assert _standing(drive, 3.6).share == pytest.approx(1 / 3.6, rel=0.1)
    log = [SensorSample(t=p.t, obd_speed_mps=p.speed_mps * 3.6) for p in _ego(drive)]
    result = measure_motion(drive.video(str(tmp_path / "street.mp4")), _halved(drive.tracks()), log)
    assert result.log_conflict.kind == "log_too_fast" and all(p["confidence"] == "low" for p in result.points)
    assert "another unit" in conflict_warning(result.log_conflict, 0.0)


def test_a_log_that_is_wrong_for_a_part_of_the_clip_is_noticed():
    """Oncoming traffic first, parked cars later, where the log says twice the
    real speed. A narrower lens would explain the parked cars, but then the
    oncoming ones would have raced."""
    cars = [Vehicle(i, -3.5, 60 + 28 * i, vz=-14.0) for i in range(1, 6)]
    cars += [Vehicle(20 + i, -5.5 if i % 2 else 5.5, 110 + 12 * i) for i in range(1, 19)]
    drive = Drive(cars, speed=lambda t: 14.0 if t < 7 else max(5.0, 14.0 - 3 * (t - 7)) if t < 12 else 5.0 + 0.9 * (t - 12), seconds=25.0)
    camera = camera_for(None, 1280, 720)
    relative = compute_relative_motion(drive.tracks(), camera)
    right = _ego(drive)
    wrong = [replace(p, speed_mps=p.speed_mps * (2.1 if p.t >= 7 else 1.0)) for p in right]
    used, _, conflict = fit_scale(drive.tracks(), relative, [None] * len(relative), right, camera)
    assert conflict is None and used.focal_px == pytest.approx(camera.focal_px, rel=0.1)
    used, _, conflict = fit_scale(drive.tracks(), relative, [None] * len(relative), wrong, camera)
    assert conflict.kind == "log_unsteady" and used is camera


def test_someone_walking_is_not_standing():
    ego = [EgoMotionPoint(1.0, 0.0, None, "obd")]
    point = [RelativeMotionPoint(1.0, 7, 0.1, -1.2, 9.0, noise_mps=0.2)]
    walking, slow_car = (fuse_absolute_speed(point, ego, 0.2, None, walkers)[0] for walkers in ({7}, ()))
    assert walking.direction == "crossing" and slow_car.direction == "standing"
    assert fuse_absolute_speed([RelativeMotionPoint(1.0, 7, 0.1, 0.2, 9.0)], ego, 0.2, None, {7})[0].direction == "standing"


def test_a_guessed_lens_does_not_set_parked_cars_in_motion():
    ego, guessed = [EgoMotionPoint(1.0, 14.0, None, "obd")], camera_for(None, 1280, 720)

    def read(forward, lateral=0.0, camera=guessed):
        return fuse_absolute_speed([RelativeMotionPoint(1.0, 1, forward, lateral, 30.0)], ego, camera.scale_error, camera.may_stand_shares)[0]

    # Passes at half the camera car's speed: a slow car, or a parked one seen through a longer lens.
    unsure = read(-7.0)
    assert unsure.direction == "unclear" and unsure.confidence == "low" and unsure.error_mps >= unsure.speed_mps
    assert read(-26.0).direction == "unclear"  # an oncoming car, or a parked one seen through a wide lens
    assert read(-13.0).direction == "standing"
    ahead = read(-1.0)
    assert ahead.direction == "same_way" and ahead.confidence == "medium"
    assert read(-7.0, lateral=8.0).direction == "crossing"
    known = guessed.corrected(1.0, 8)
    assert read(-7.0, camera=known).direction == "same_way" and read(-26.0, camera=known).direction == "oncoming"


def test_flow_catches_a_box_that_lies_about_its_size(tmp_path):
    drive = Drive([Vehicle(2, 0, 18, vz=10)], speed=lambda t: 10.0, seconds=2.5)
    video = drive.video(str(tmp_path / "steady.mp4"))
    samples = [SensorSample(t=p.t, obd_speed_mps=p.speed_mps) for p in _ego(drive)]

    honest = measure_motion(video, _halved(drive.tracks()), samples)
    assert honest.method == "fused"
    assert {p["flow_agrees"] for p in honest.points} == {True}

    # The same picture, but the detector's box swells as if the car came closer.
    swelling = []
    for t in _halved(drive.tracks()):
        x1, y1, x2, y2 = t.bbox
        grow = (y2 - y1) * (math.exp(0.4 * t.timestamp_s) - 1) / 2
        swelling.append(TrackPoint(t.frame_index, t.timestamp_s, 2, 2, "car", [x1 - grow, y1 - grow, x2 + grow, y2 + grow], 0.9))
    lying = measure_motion(video, swelling, samples)
    verdicts = [p["flow_agrees"] for p in lying.points]
    assert verdicts.count(False) > len(verdicts) / 2
    assert all(p["confidence"] == "low" for p in lying.points if p["flow_agrees"] is False)


def test_a_log_from_another_moment_is_noticed(tmp_path):
    def drive_speed(t):
        return 10.0 if t < 5 else max(0.0, 10 - 4 * (t - 5)) if t < 11 else min(8.0, 3 * (t - 11))

    scene = measure_flow(Drive([], speed=drive_speed, seconds=16).video(str(tmp_path / "stop.mp4"), 0.3), []).scene

    def log(speed):
        return [EgoMotionPoint(i / 10, speed(i / 10), None, "obd") for i in range(161)]

    assert find_log_conflict(log(drive_speed), scene) is None
    assert find_log_conflict(log(lambda t: drive_speed(t - 8)), scene).kind == "log_moves"
    standing = find_log_conflict(log(lambda t: 0.0), scene)
    assert standing.kind == "video_moves"
    assert standing.start_s == 0
    assert find_log_conflict(None, scene) is None


def test_profile_sets_the_camera():
    profile = DeviceProfile(
        device_id="d", mount_height_m=1.2, pitch_deg=2.0, intrinsics={"K": [[350, 0, 176], [0, 350, 144], [0, 0, 1]], "width": 352, "height": 288}
    )
    camera = camera_for(profile, 1408, 1152, source_size=(704, 576))
    assert camera.focal_known and camera.focal_px == pytest.approx(1400)
    assert camera.scale_error < 0.2
    # 1.2 m above the road, looking 2 degrees down: the middle row is about 34 m away.
    assert camera.ground_distance_m(camera.centre_y) == pytest.approx(34.4, abs=0.5)
    assert camera.ground_distance_m(0) is None
    # A calibration at another shape of picture can't be used.
    assert not camera_for(profile, 1280, 720).focal_known
    assert not camera_for(None, 1280, 720).focal_known


def test_kinematics_file_round_trip_and_old_format(tmp_path):
    drive = Drive([Vehicle(2, 0, 18, vz=10)], speed=lambda t: 10.0, seconds=2)
    result = measure_motion(drive.video(str(tmp_path / "v.mp4"), 0.3), [], [SensorSample(t=0.0, obd_speed_mps=10.0)])
    path = tmp_path / "kinematics.json"
    save_kinematics(result, str(path))
    assert load_kinematics(str(path)) == result

    path.write_text('[{"t": 0.0, "track_id": 1, "speed_mps": 12.0, "error_margin": 0.15, "method": "fused", "confidence": "medium"}]')
    old = load_kinematics(str(path))
    assert old.method == "fused" and old.points[0]["speed_mps"] == 12.0
    assert load_kinematics(None).points == []
