"""The helper scripts: the rig's lens file, and the accident times of the benchmark."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from scripts.benchmark import accident_times, verified_share
from scripts.profile_from_rig import lens_file


@pytest.fixture
def calibration(tmp_path):
    k = np.array([[350.0, 0, 175.5], [0, 385.0, 143.5], [0, 0, 1]])
    path = tmp_path / "stereo_calibration.npz"
    np.savez(path, mtxL=k, distL=np.array([[0.01, 0.02, 0.0, 0.0, -0.3]]), mtxR=k * 2, distR=np.zeros((1, 5)), image_size=np.array([352, 288]))
    return path


def test_the_lens_is_carried_over_to_the_size_of_the_recordings(calibration):
    lens = lens_file(calibration, height_m=1.2, tilt_deg=5)
    k = np.array(lens["intrinsics"]["K"])
    assert (k[0, 0], k[1, 1]) == pytest.approx((350 * 640 / 352, 385 * 480 / 288), abs=0.01)
    assert (k[0, 2], k[1, 2]) == pytest.approx((319.5, 239.5), abs=0.01)  # the middle stays the middle
    assert lens["fisheye_coeffs"]["model"] == "standard" and (lens["mount_height_m"], lens["pitch_deg"]) == (1.2, 5)
    with TestClient(app) as client:  # the site takes it as it is
        assert client.put("/device-profiles/rig-left", json=lens).status_code == 200


def test_the_measured_relation_of_the_two_sizes_wins(calibration):
    moved = {"affine": [[2.0, 0, -30.0], [0, 2.0, -40.0]]}
    calibration.with_name("mode_map.json").write_text(json.dumps({"calib_size": [352, 288], "capture_size": [640, 480], "left": moved}))
    k = np.array(lens_file(calibration)["intrinsics"]["K"])
    assert (k[0, 0], k[0, 2], k[1, 2]) == pytest.approx((700.0, 321.0, 247.0))
    # It was measured for this size only.
    assert lens_file(calibration, size=(352, 288))["intrinsics"]["K"][0] == [350.0, 0.0, 175.5]


def test_another_file_is_refused(tmp_path):
    np.savez(tmp_path / "other.npz", a=np.zeros(3))
    with pytest.raises(ValueError, match="isn't the rig's calibration"):
        lens_file(tmp_path / "other.npz")


def test_accident_times_for_the_benchmark(tmp_path):
    own = tmp_path / "own.csv"
    own.write_text("clip,incident_time\nride.mp4,1:23\nother.mp4,4.5\n")
    assert accident_times(own) == {"ride": 83.0, "other": 4.5}
    # The Car Crash Dataset labels each of its 50 pictures, ten a second, from the first one that shows the crash.
    crash = tmp_path / "Crash_Table.csv"
    crash.write_text("vidname,frame_1,frame_2,frame_3,frame_4,weather\n000001,0,0,1,1,Normal\n000002,0,0,0,0,Rain\n")
    assert accident_times(crash) == {"000001": 0.2}


def test_the_share_of_statements_that_held(tmp_path):
    path = tmp_path / "narrative.json"
    path.write_text(json.dumps({"claims": [{"grounded": True}, {"grounded": False}], "conditions": [{"grounded": True}, {"grounded": True}]}))
    assert verified_share(path) == (3, 4)
