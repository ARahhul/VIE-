"""Camera profiles: storing, changing, clearing and removing them."""

import pytest
from fastapi.testclient import TestClient

from app.db.base import SessionLocal
from app.db.models import Incident
from app.main import app

LENS = {"K": [[350.7, 0, 175.5], [0, 377.2, 143.5], [0, 0, 1]], "width": 352, "height": 288}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_a_profile_is_stored_listed_and_removed(client):
    body = {"mount_height_m": 1.2, "pitch_deg": 2, "intrinsics": LENS, "fisheye_coeffs": {"model": "standard", "D": [0.1, 0, 0, 0, 0]}}
    out = client.put("/device-profiles/cam-1", json=body).json()
    assert out["mount_height_m"] == 1.2 and out["intrinsics"] == LENS and out["investigations"] == 0
    assert "cam-1" in [p["device_id"] for p in client.get("/device-profiles").json()]
    assert client.delete("/device-profiles/cam-1").status_code == 204
    assert client.delete("/device-profiles/cam-1").status_code == 404


def test_an_id_may_contain_a_slash(client):
    assert client.put("/device-profiles/dash%201%2Ffront", json={"pitch_deg": 2}).json()["device_id"] == "dash 1/front"
    assert client.delete("/device-profiles/dash%201%2Ffront").status_code == 204


def test_left_out_fields_stay_and_null_clears(client):
    client.put("/device-profiles/cam-2", json={"mount_height_m": 1.2, "pitch_deg": 2})
    out = client.put("/device-profiles/cam-2", json={"pitch_deg": None}).json()
    assert (out["mount_height_m"], out["pitch_deg"]) == (1.2, None)


@pytest.mark.parametrize(
    "body",
    [
        {"mount_height_m": 0}, {"mount_height_m": 9}, {"pitch_deg": 90}, {"mount_height_m": "high"},
        {"intrinsics": {"K": [[1, 0], [0, 1]]}}, {"intrinsics": {"K": [[0, 0, 1], [0, 5, 1], [0, 0, 1]]}}, {"intrinsics": {}},
        {"intrinsics": LENS | {"width": -4}}, {"intrinsics": {"K": [["a", 0, 1], [0, 5, 1], [0, 0, 1]]}},
        {"fisheye_coeffs": {"D": [0, 0, 0, 0, 0]}}, {"fisheye_coeffs": {"model": "magic", "D": [0, 0, 0, 0]}}, {"fisheye_coeffs": {"model": "standard"}},
    ],
)
def test_measurements_that_cannot_be_right_are_refused(client, body):
    r = client.put("/device-profiles/cam-3", json=body)
    assert r.status_code == 422 and r.json()["code"] == "invalid_input"


def test_a_camera_with_investigations_stays(client):
    client.put("/device-profiles/cam-4", json={})
    with SessionLocal() as db:
        db.add(Incident(device_id="cam-4"))
        db.commit()
    r = client.delete("/device-profiles/cam-4")
    assert r.status_code == 409 and "1 investigation used this camera" in r.json()["detail"]
