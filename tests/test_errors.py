"""Error handling: every failure gives a readable message and a stable code,
and a rejected upload leaves nothing behind."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.chdir(tmp_path)

    from app.main import app

    with TestClient(app) as c:
        yield c


def _clip(path: Path, frames: int = 20) -> Path:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(frames):
        out.write(np.full((120, 160, 3), i * 5, dtype=np.uint8))
    out.release()
    return path


def _upload_dirs(tmp_path_settings_dir: Path) -> list[Path]:
    return [p for p in tmp_path_settings_dir.iterdir() if p.is_dir()] if tmp_path_settings_dir.exists() else []


def test_missing_video_field_gives_a_readable_message(client):
    resp = client.post("/ingest", data={"device_id": "x"})
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "invalid_input"
    assert isinstance(body["detail"], str) and "video is required" in body["detail"].lower()
    assert resp.headers["x-request-id"] == body["request_id"]


def test_unsupported_format_is_rejected_before_saving(client):
    resp = client.post("/ingest", files={"video": ("clip.txt", b"hello", "text/plain")})
    assert resp.status_code == 422
    assert resp.json()["code"] == "unsupported_format"
    assert "MP4" in resp.json()["detail"]


def test_invalid_sensor_log_is_rejected_and_nothing_is_kept(client, tmp_path):
    from app.core.config import settings

    clip = _clip(tmp_path / "c.mp4")
    before = len(client.get("/incidents").json())
    dirs_before = set(_upload_dirs(Path(settings.upload_dir).resolve()))
    resp = client.post(
        "/ingest",
        files={"video": ("c.mp4", clip.read_bytes(), "video/mp4"), "sensor_log": ("log.json", b"{not json", "application/json")},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "invalid_sensor_log"
    assert "valid JSON" in resp.json()["detail"]
    assert len(client.get("/incidents").json()) == before
    assert set(_upload_dirs(Path(settings.upload_dir).resolve())) == dirs_before


def test_sensor_log_without_time_field_is_explained(client, tmp_path):
    clip = _clip(tmp_path / "c.mp4")
    log = json.dumps([{"obd_speed_mps": 3.0}]).encode()
    resp = client.post(
        "/ingest", files={"video": ("c.mp4", clip.read_bytes(), "video/mp4"), "sensor_log": ("log.json", log, "application/json")}
    )
    assert resp.status_code == 422
    assert '"t"' in resp.json()["detail"]


def test_corrupt_clip_is_explained_and_not_archived(client):
    before = len(client.get("/incidents").json())
    resp = client.post("/ingest", files={"video": ("bad.mp4", b"not a video", "video/mp4")}, data={"incident_time": "1"})
    assert resp.status_code == 422
    assert resp.json()["code"] == "invalid_video"
    assert "corrupt" in resp.json()["detail"]
    assert len(client.get("/incidents").json()) == before


def test_path_traversal_filename_stays_inside_the_incident_folder(client, tmp_path):
    from app.core.config import settings

    clip = _clip(tmp_path / "c.mp4")
    resp = client.post(
        "/ingest", files={"video": ("../../evil.mp4", clip.read_bytes(), "video/mp4")}, data={"incident_time": "0:01"}
    )
    assert resp.status_code == 200
    incident_id = resp.json()["incident_id"]
    assert (Path(settings.upload_dir) / incident_id / "evil.mp4").exists()
    assert not (tmp_path / "evil.mp4").exists()


def test_unknown_job_and_missing_report_have_codes(client):
    resp = client.get("/jobs/does-not-exist")
    assert resp.status_code == 404 and resp.json()["code"] == "job_not_found"
    resp = client.get("/incidents/does-not-exist/report")
    assert resp.status_code == 404 and resp.json()["code"] == "incident_not_found"


def test_health_reports_narrative_configuration(client, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "video_llm_backend", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", None)
    body = client.get("/health").json()
    assert body["narrative_backend"] is None
    assert "GEMINI_API_KEY" in body["narrative_problem"]


def test_interrupted_jobs_are_failed_on_startup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.db.base import SessionLocal, init_db
    from app.db.models import Incident, ReportJob
    from app.jobs.queue import RESTARTED_MESSAGE, fail_interrupted_jobs

    init_db()
    db = SessionLocal()
    incident = Incident()
    db.add(incident)
    db.flush()
    job = ReportJob(incident_id=incident.id, status="running")
    db.add(job)
    db.commit()
    job_id = job.id
    db.close()

    assert fail_interrupted_jobs() >= 1
    db = SessionLocal()
    job = db.get(ReportJob, job_id)
    assert job.status == "failed" and job.error == RESTARTED_MESSAGE and job.error_code == "interrupted"
    db.close()


def test_stage_failure_hides_raw_exception_text():
    from app.core.errors import PipelineError, stage_failure

    fields = stage_failure("quality_gate", RuntimeError("OpenCV(4.10) error: (-215:Assertion failed) !_src.empty()"))
    assert "OpenCV" not in fields["error"]
    assert "OpenCV" in fields["error_detail"]
    assert fields["error_code"] == "quality_gate_failed"

    known = stage_failure("event_detection", PipelineError("invalid_sensor_log", "The sensor log can't be used: x"))
    assert known["error"] == "The sensor log can't be used: x"
    assert known["error_code"] == "invalid_sensor_log"


def test_llm_errors_are_classified():
    import httpx
    import openai

    from app.core.errors import describe_llm_error

    req = httpx.Request("POST", "https://aicredits.in/v1/chat/completions")

    def status_error(cls, code):
        return cls("x", response=httpx.Response(code, request=req), body=None)

    assert describe_llm_error(status_error(openai.AuthenticationError, 401))[0] == "llm_auth"
    assert describe_llm_error(status_error(openai.RateLimitError, 429))[0] == "llm_rate_limited"
    assert describe_llm_error(status_error(openai.NotFoundError, 404))[0] == "llm_model_not_found"
    # An empty account, as the gateway in use says it and as OpenAI does.
    code, message = describe_llm_error(status_error(openai.APIStatusError, 402))
    assert code == "llm_out_of_budget" and "budget or credit" in message and "run the investigation again" in message
    quota = openai.RateLimitError("You exceeded your current quota: insufficient_quota", response=httpx.Response(429, request=req), body=None)
    assert describe_llm_error(quota)[0] == "llm_out_of_budget"
    assert describe_llm_error(openai.APITimeoutError(request=req))[0] == "llm_timeout"
    assert describe_llm_error(json.JSONDecodeError("x", "y", 0))[0] == "llm_bad_output"
    code, message = describe_llm_error(RuntimeError("secret internals"))
    assert code == "llm_failed" and "secret" not in message


def test_no_sensor_log_and_no_time_is_refused_as_too_expensive(client, tmp_path):
    clip = _clip(tmp_path / "c.mp4")
    resp = client.post("/ingest", files={"video": ("c.mp4", clip.read_bytes(), "video/mp4")})
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "incident_time_required"
    assert "too expensive" in body["detail"] and "1:23" in body["detail"]


@pytest.mark.parametrize("value", ["abc", "1:75", "-3"])
def test_unreadable_accident_time_is_explained(client, tmp_path, value):
    clip = _clip(tmp_path / "c.mp4")
    resp = client.post("/ingest", files={"video": ("c.mp4", clip.read_bytes(), "video/mp4")}, data={"incident_time": value})
    assert resp.status_code == 422 and resp.json()["code"] == "invalid_incident_time"


def test_accident_time_outside_the_clip_is_refused(client, tmp_path):
    clip = _clip(tmp_path / "c.mp4")  # 2 s long
    resp = client.post("/ingest", files={"video": ("c.mp4", clip.read_bytes(), "video/mp4")}, data={"incident_time": "0:30"})
    assert resp.status_code == 422
    assert resp.json()["code"] == "incident_time_outside_clip"


def test_sensor_log_without_an_impact_asks_for_the_time(client, tmp_path):
    clip = _clip(tmp_path / "c.mp4")
    calm = json.dumps([{"t": i / 10, "imu_ax": 0.05 * (-1) ** i, "imu_ay": 0, "imu_az": 9.81} for i in range(30)]).encode()
    resp = client.post(
        "/ingest", files={"video": ("c.mp4", clip.read_bytes(), "video/mp4"), "sensor_log": ("log.json", calm, "application/json")}
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "no_impact_in_sensor_log"


def test_parse_clip_time_formats():
    from app.api.ingest import parse_clip_time

    assert parse_clip_time("83") == 83
    assert parse_clip_time("83.5s") == 83.5
    assert parse_clip_time("1:23") == 83
    assert parse_clip_time("0:01:23.5") == 83.5


def test_llm_request_too_large_is_explained():
    import httpx
    import openai

    from app.core.errors import describe_llm_error

    response = httpx.Response(413, request=httpx.Request("POST", "http://gateway"))
    code, message = describe_llm_error(openai.APIStatusError("too large", response=response, body=None))
    assert code == "llm_request_too_large" and "larger than the provider accepts" in message
