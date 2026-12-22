"""The report page's API: live steps, the report as data, boxes, stills,
playable video, running an investigation again, and the driver camera. One
investigation goes through the whole pipeline, with a stand-in for the AI."""

import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.base import SessionLocal
from app.db.models import VideoAsset
from app.events.driver_state import DriverObservation, DriverState
from app.llm.schemas import InvestigationNarrative
from app.main import app
from app.preprocessing.playable import _commands, make_playable
from app.report.page import write_page

FPS = 15
LENGTH_S = 6.0
IMPACT_S = 4.0


class StandInAI:
    native_video = False

    def reason(self, video_path, context, **_):
        self.context = json.loads(context)
        return InvestigationNarrative.model_validate({
            "collision_observed": "yes", "summary": "The camera car drives at 130 km/h and stops.",
            "claims": [{"who": "ego vehicle", "what": "The ego vehicle brakes", "when_start_s": 1.0, "when_end_s": 3.0, "where": "own lane",
                        "how": "hard", "evidence_frames_s": [1.0, 2.0], "confidence": "high"}],
            "conditions": [{"kind": "weather", "what": "The road is dry", "when_start_s": 0.0, "when_end_s": 5.0, "evidence_frames_s": [0.0, 4.0], "confidence": "high"}],
        })

    def observe_driver(self, part, accident_s):
        self.driver_part, self.driver_accident = part, accident_s
        return DriverState("yes", [DriverObservation(0.0, 2.0, "on_road", "both", "forward", "high")])


def _clip(path, seconds=LENGTH_S, size=(640, 360)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    pattern = np.random.default_rng(0).integers(0, 255, (size[1] + 40, size[0] + 40, 3), np.uint8)
    pattern = cv2.GaussianBlur(pattern, (0, 0), 3)
    for i in range(int(seconds * FPS)):
        out.write(pattern[i % 20 : i % 20 + size[1], : size[0]])
    out.release()
    return path


def _log(path):
    rows = [{"t": round(i / 10, 1), "obd_speed_mps": 10.0 if i < 30 else 4.0, "imu_ax": 0.1, "imu_ay": 0.0, "imu_az": 9.8} for i in range(60)]
    rows += [{"t": IMPACT_S, "impact_switch": "front"}, {"t": 2.05, "depth_m": 1.5}]
    path.write_text(json.dumps(rows))
    return path


def _wait(client, incident_id):
    for _ in range(600):
        body = client.get(f"/incidents/{incident_id}").json()
        if body["job"]["status"] in ("completed", "failed"):
            return body
        time.sleep(0.1)
    raise AssertionError("the investigation didn't finish")


@pytest.fixture(scope="module")
def ai():
    return StandInAI()


@pytest.fixture(scope="module")
def ready_early():
    """Whether an investigation counted as having a report while its page was still being written."""
    return []


@pytest.fixture(scope="module")
def client(ai, ready_early):
    def write(asset, *rest):
        with SessionLocal() as db:
            ready_early.append(bool(db.get(VideoAsset, asset.id).report_path))
        return write_page(asset, *rest)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("app.graph.nodes.get_backend", lambda: ai)
        patch.setattr("app.graph.nodes.write_page", write)
        with TestClient(app) as c:
            yield c


@pytest.fixture(scope="module")
def done(client, tmp_path_factory):
    d = tmp_path_factory.mktemp("clip")
    with open(_clip(d / "front.mp4"), "rb") as v, open(_log(d / "log.json"), "rb") as s, open(_clip(d / "in.mp4", size=(320, 240)), "rb") as w:
        r = client.post("/ingest", files={"video": ("front.mp4", v), "sensor_log": ("log.json", s), "driver_video": ("in.mp4", w)}, data={"device_id": "rig-1"})
    assert r.status_code == 200, r.text
    assert [s["state"] for s in r.json()["job"]["steps"]] == []  # filled in by the status endpoints
    return _wait(client, r.json()["incident_id"])


def test_every_stage_is_reported_with_its_time(done):
    steps = done["job"]["steps"]
    assert [s["name"] for s in steps] == ["segment", "quality_gate", "detect_and_track", "kinematics", "video_llm_reasoning", "claim_verification", "driver_state", "report_generation"]
    assert all(s["state"] == "done" and s["seconds"] is not None and s["label"] for s in steps)
    assert done["job"]["status"] == "completed" and done["report_available"] and done["can_run_again"]


def test_the_report_counts_as_ready_only_with_its_page(done, ready_early):
    assert ready_early[0] is False and done["report_available"]


def test_the_page_says_what_the_report_says(client, done):
    page = client.get(f"/incidents/{done['incident_id']}/page").json()
    assert page["impact_s"] == IMPACT_S and page["contact"] == "Yes" and page["window"] == {"start_s": 0.0, "end_s": 6.0}
    assert page["events"][0]["who"] == "Camera car" and page["events"][0]["what"] == "brakes"
    assert "[not measured]" in page["summary"]  # nothing drove at 130 km/h
    assert {f["kind"] for f in page["factors"]} == {"following_distance", "speed", "weather"}
    assert page["driver"]["rows"][0]["text"].startswith("Eyes on the road") and page["speeds"][0]["label"] == "Camera car"
    assert page["series"]["speed"][0] == [0.0, 36.0] and page["series"]["switches"] == [{"t": 4.0, "name": "front"}]
    assert page["series"]["distance"] == [[2.05, 1.5]] and max(v for _, v in page["series"]["shake"]) < 0.01
    assert [f["label"] for f in page["frames"]] == ["4.0 s before impact", "2.0 s before impact", "1.0 s before impact", "At impact", "1.9 s after impact"]
    assert page["video"]["duration_s"] == pytest.approx(LENGTH_S, abs=0.1)


def test_the_ai_is_given_the_measured_speed_and_the_drivers_clip(done, ai):
    assert "ego_vehicle_speed" in ai.context
    assert ai.driver_part.start_s == 0.0 and ai.driver_part.end_s == pytest.approx(LENGTH_S, abs=0.1) and ai.driver_accident == IMPACT_S


def test_boxes_and_stills_are_served(client, done):
    url = f"/incidents/{done['incident_id']}"
    boxes = client.get(f"{url}/boxes").json()
    assert boxes["fps"] == FPS and isinstance(boxes["tracks"], list)
    assert client.get(f"{url}/stills/0").content[:2] == b"\xff\xd8"
    assert client.get(f"{url}/stills/99").status_code == 404 and client.get(f"{url}/stills/-1").status_code == 404


@pytest.mark.skipif(not _commands("a", "b", (2, 2)), reason="no H.264 encoder on this machine")
@pytest.mark.parametrize("which", ["video", "driver-video"])
def test_the_video_plays_in_a_browser_and_can_be_sought(client, done, which):
    r = client.get(f"/incidents/{done['incident_id']}/{which}")
    assert r.status_code == 200 and b"avc1" in r.content and b"mp4v" not in r.content
    part = client.get(f"/incidents/{done['incident_id']}/{which}", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100


def test_relative_paths_are_fine_wherever_the_server_was_started(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = cv2.VideoWriter("clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for i in range(20):
        out.write(np.full((240, 320, 3), i * 10, dtype=np.uint8))
    out.release()
    if not _commands("a", "b", (320, 240)):
        pytest.skip("no H.264 encoder on this machine")
    assert make_playable("clip.mp4", "browser.mp4") and (tmp_path / "browser.mp4").is_file()


def test_an_unreadable_video_is_not_made_playable(tmp_path):
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    assert make_playable(str(tmp_path / "broken.mp4"), str(tmp_path / "out.mp4")) is False
    assert not list(tmp_path.glob("out*"))


def test_an_older_report_gets_its_page_when_it_is_opened(client, done):
    folder = settings.upload_dir / done["incident_id"]
    before = client.get(f"/incidents/{done['incident_id']}/page").json()
    pdf_stills = {p.name: p.stat().st_mtime_ns for p in (folder / "evidence").iterdir()}
    for name in ("page.json", "boxes.json"):
        (folder / "review" / name).unlink()
    after = client.get(f"/incidents/{done['incident_id']}/page").json()
    assert after["events"] == before["events"] and after["series"] == before["series"]
    assert after["frames"][0]["file"].startswith("review/stills/")
    assert {p.name: p.stat().st_mtime_ns for p in (folder / "evidence").iterdir()} == pdf_stills
    assert client.get(f"/incidents/{done['incident_id']}/stills/0").status_code == 200
    assert client.get(f"/incidents/{done['incident_id']}/boxes").status_code == 200


def test_unknown_and_unfinished_investigations(client):
    for path in ("", "/page", "/boxes", "/stills/0", "/video", "/driver-video", "/report"):
        assert client.get(f"/incidents/nope{path}").json()["code"] == "incident_not_found"
    assert client.post("/incidents/nope/rerun").status_code == 404


def _files(incident_id):
    folder = settings.upload_dir / incident_id
    return {str(p.relative_to(folder)): p.stat().st_mtime_ns for p in folder.rglob("*") if p.is_file()}


def test_a_written_account_is_not_given_up_for_a_report_without_one(client, done, ai, monkeypatch):
    url, incident_id = f"/incidents/{done['incident_id']}", done["incident_id"]
    r = client.post(f"{url}/rerun")  # no AI model is set up in these tests
    assert r.status_code == 409 and r.json()["code"] == "no_ai_model" and "would lose the one it has" in r.json()["detail"]

    def no_budget(*_, **__):
        raise RuntimeError("boom")

    page, files = client.get(f"{url}/page").json(), _files(incident_id)
    monkeypatch.setattr("app.api.incidents.narrative_backend_status", lambda: ("stand-in", None))
    monkeypatch.setattr(ai, "reason", no_budget)
    assert client.post(f"{url}/rerun").status_code == 202
    body = _wait(client, incident_id)
    assert (body["job"]["status"], body["job"]["error_stage"], body["job"]["error_code"]) == ("failed", "video_llm_reasoning", "llm_failed")
    assert [s["state"] for s in body["job"]["steps"]][-4:] == ["failed", "waiting", "waiting", "waiting"]
    # The report from before is whole, and the failed run left nothing behind.
    assert body["report_available"] and body["can_run_again"] and body["narrative_available"]
    assert client.get(f"{url}/page").json() == page and _files(incident_id) == files


def test_running_again_replaces_the_report_once_it_is_done(client, done, monkeypatch):
    monkeypatch.setattr("app.api.incidents.narrative_backend_status", lambda: ("stand-in", None))
    url = f"/incidents/{done['incident_id']}"
    before = client.get(f"{url}/page").json()
    r = client.post(f"{url}/rerun")
    assert r.status_code == 202 and r.json()["id"] != done["job"]["id"]
    assert client.post(f"{url}/rerun").json()["code"] == "already_running"
    assert client.get(f"{url}/page").json() == before  # the old report stays meanwhile
    body = _wait(client, done["incident_id"])
    after = client.get(f"{url}/page").json()
    assert body["job"]["status"] == "completed" and int(after["version"]) > int(before["version"])
    assert after["events"] == before["events"] and after["driver"] == before["driver"]
    assert client.get(f"{url}/stills/0").status_code == client.get(f"{url}/report").status_code == 200


def test_a_driver_clip_has_to_cover_the_accident(client, tmp_path):
    with open(_clip(tmp_path / "front.mp4", 3), "rb") as v, open(_clip(tmp_path / "in.mp4", 1), "rb") as w:
        r = client.post("/ingest", files={"video": ("a.mp4", v), "driver_video": ("in.mp4", w)}, data={"incident_time": "2"})
    assert r.status_code == 422 and r.json()["code"] == "driver_video_too_short"
    with open(tmp_path / "front.mp4", "rb") as v:
        r = client.post("/ingest", files={"video": ("a.mp4", v), "driver_video": ("in.txt", b"x")}, data={"incident_time": "2"})
    assert r.json()["code"] == "unsupported_format"
