from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.jobs import job_out
from app.core.config import narrative_backend_status
from app.core.errors import APIError
from app.db.base import get_db
from app.db.models import Incident, ReportJob, SensorLog, VideoAsset
from app.jobs.queue import enqueue, initial_state
from app.report.page import load_page, playable_video
from app.schemas import ReportJobOut

router = APIRouter()


class IncidentSummary(BaseModel):
    incident_id: str
    created_at: datetime
    device_id: str | None
    original_filename: str | None
    job_status: str | None
    report_available: bool
    num_tracks: int | None
    narrative_available: bool


class IncidentOut(IncidentSummary):
    """One investigation: how far it is, and what can be done with it."""

    job: ReportJobOut | None
    can_run_again: bool


# What a run knows from the upload itself. The rest of its record is what it finds out.
UPLOAD_FIELDS = (
    "incident_id", "file_path", "original_filename", "content_type", "size_bytes", "duration_s", "width", "height", "fps",
    "is_valid", "incident_time_s", "incident_time_source", "impact_peak_g", "driver_video_path",
)


def _latest(db: Session, model, incident_id: str, *conditions):
    query = select(model).where(model.incident_id == incident_id, *conditions).order_by(model.created_at.desc())
    return db.execute(query).scalars().first()


def _with_report(db: Session, incident_id: str) -> VideoAsset | None:
    """The record of the last run that got as far as a report. Every run has a
    record of its own, so a report stays until the next one is done."""
    return _latest(db, VideoAsset, incident_id, VideoAsset.report_path.is_not(None))


def _summary(db: Session, incident: Incident, job: ReportJob | None) -> dict:
    finished = _with_report(db, incident.id)
    asset = finished or _latest(db, VideoAsset, incident.id)
    return {
        "incident_id": incident.id,
        "created_at": incident.created_at,
        "device_id": incident.device_id,
        "original_filename": asset.original_filename if asset else None,
        "job_status": job.status if job else None,
        "report_available": finished is not None,
        "num_tracks": asset.num_tracks if asset else None,
        "narrative_available": asset.narrative_available if asset else False,
    }


@router.get("/incidents", response_model=list[IncidentSummary])
def list_incidents(db: Session = Depends(get_db)) -> list[IncidentSummary]:
    """Archives: every investigation run so far, newest first."""
    incidents = db.execute(select(Incident).order_by(Incident.created_at.desc())).scalars().all()
    return [IncidentSummary(**_summary(db, i, _latest(db, ReportJob, i.id))) for i in incidents]


def _find(db: Session, incident_id: str) -> tuple[Incident, VideoAsset | None]:
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise APIError(404, "incident_not_found", "This investigation doesn't exist.")
    return incident, _latest(db, VideoAsset, incident_id)


def _finished(db: Session, incident_id: str) -> tuple[VideoAsset, Path]:
    """(the record behind the report, its folder) once there is a report."""
    _find(db, incident_id)
    asset = _with_report(db, incident_id)
    if asset is None:
        raise APIError(404, "report_not_ready", "The report for this investigation hasn't been generated yet.")
    folder = Path(asset.report_path).parent
    if not folder.is_dir():
        raise APIError(410, "report_missing", "The report's files are no longer on the server. Run the investigation again.")
    return asset, folder


@router.get("/incidents/{incident_id}", response_model=IncidentOut)
def get_incident(incident_id: str, db: Session = Depends(get_db)) -> IncidentOut:
    incident, asset = _find(db, incident_id)
    job = _latest(db, ReportJob, incident_id)
    return IncidentOut(
        **_summary(db, incident, job),
        job=job_out(db, job) if job else None,
        can_run_again=bool(
            asset
            and asset.incident_time_s is not None
            and Path(asset.file_path).is_file()
            and (job is None or job.status in ("completed", "failed"))
        ),
    )


@router.get("/incidents/{incident_id}/report")
def get_report(incident_id: str, db: Session = Depends(get_db)) -> FileResponse:
    asset, _ = _finished(db, incident_id)
    if not Path(asset.report_path).is_file():
        raise APIError(410, "report_missing", "The report file is no longer on the server. Run the investigation again.")
    return FileResponse(asset.report_path, media_type="application/pdf", filename=f"{incident_id}.pdf")


@router.get("/incidents/{incident_id}/page")
def get_page(incident_id: str, db: Session = Depends(get_db)) -> dict:
    """The report as data (see app.report.page)."""
    return load_page(*_finished(db, incident_id))


@router.get("/incidents/{incident_id}/boxes")
def get_boxes(incident_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Where each road user is, picture by picture."""
    asset, folder = _finished(db, incident_id)
    load_page(asset, folder)  # writes both files when they are missing
    return FileResponse(folder / "review" / "boxes.json", media_type="application/json")


@router.get("/incidents/{incident_id}/stills/{number}")
def get_still(incident_id: str, number: int, db: Session = Depends(get_db)) -> FileResponse:
    asset, folder = _finished(db, incident_id)
    stills = load_page(asset, folder)["frames"]
    if not 0 <= number < len(stills) or not (folder / stills[number]["file"]).is_file():
        raise APIError(404, "still_not_found", "This picture isn't part of the report.")
    return FileResponse(folder / stills[number]["file"], media_type="image/jpeg")


def _video(incident_id: str, db: Session, driver: bool) -> FileResponse:
    asset, folder = _finished(db, incident_id)
    path = playable_video(asset, folder, driver=driver)
    if path is None:
        raise APIError(
            404,
            "video_not_playable",
            "The video can't be shown here: its file is missing, or the server has no encoder for browser video (install ffmpeg).",
        )
    return FileResponse(path, media_type="video/mp4")


@router.get("/incidents/{incident_id}/video")
def get_video(incident_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """The analysed part of the clip, as a browser can play it."""
    return _video(incident_id, db, driver=False)


@router.get("/incidents/{incident_id}/driver-video")
def get_driver_video(incident_id: str, db: Session = Depends(get_db)) -> FileResponse:
    return _video(incident_id, db, driver=True)


@router.post("/incidents/{incident_id}/rerun", response_model=ReportJobOut, status_code=202)
async def run_again(incident_id: str, db: Session = Depends(get_db)) -> ReportJobOut:
    """Analyses the stored upload once more, with the current software and
    camera profile. The old report stays until the new one is done, and for
    good if the new one would lack the written account the old one has."""
    incident, asset = _find(db, incident_id)
    if asset is None or not Path(asset.file_path).is_file():
        raise APIError(410, "clip_missing", "The uploaded clip is no longer on the server. Upload it again.")
    if asset.incident_time_s is None:
        raise APIError(
            422,
            "incident_time_required",
            "This clip was uploaded before the accident time was asked for. Upload it again and enter when the accident happens.",
        )
    job = _latest(db, ReportJob, incident_id)
    if job is not None and job.status in ("queued", "running"):
        raise APIError(409, "already_running", "This investigation is already running.")
    before = _with_report(db, incident_id)
    keep_account = bool(before and before.narrative_available)
    problem = narrative_backend_status()[1]
    if keep_account and problem:
        raise APIError(409, "no_ai_model", f"A new written account can't be made now, and this report would lose the one it has. {problem}")
    log = _latest(db, SensorLog, incident_id)
    log_path = log.file_path if log is not None and Path(log.file_path).is_file() else None

    fresh = VideoAsset(**{name: getattr(asset, name) for name in UPLOAD_FIELDS})
    db.add(fresh)
    db.flush()  # assign fresh.id
    job = ReportJob(incident_id=incident_id, video_asset_id=fresh.id, status="queued")
    db.add(job)
    db.commit()
    db.refresh(job)
    db.refresh(fresh)
    await enqueue(initial_state(fresh, job, incident.device_id, log_path, again=True, keep_account=keep_account))
    return job_out(db, job)
