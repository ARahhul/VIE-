from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import APIError
from app.db.base import get_db
from app.db.models import ReportJob, VideoAsset
from app.jobs.progress import steps
from app.schemas import ReportJobOut, StepOut

router = APIRouter()


def job_out(db: Session, job: ReportJob) -> ReportJobOut:
    asset = db.get(VideoAsset, job.video_asset_id) if job.video_asset_id else None
    if asset is None:  # a job from before every run had its own record
        newest = select(VideoAsset).where(VideoAsset.incident_id == job.incident_id).order_by(VideoAsset.created_at.desc())
        asset = db.execute(newest).scalars().first()
    out = ReportJobOut.model_validate(job)
    out.steps = [StepOut(**s) for s in steps(job, with_driver=bool(asset and asset.driver_video_path))]
    # A job can complete without its narrative (e.g. the model provider was
    # unreachable). Say so, so the person knows why the report has no account.
    if asset is not None and job.status == "completed" and not asset.narrative_available and asset.narrative_error:
        out.warnings = [f"The report has no written account of the event. {asset.narrative_error}"]
    return out


@router.get("/jobs/{job_id}", response_model=ReportJobOut)
def get_job(job_id: str, db: Session = Depends(get_db)) -> ReportJobOut:
    job = db.get(ReportJob, job_id)
    if job is None:
        raise APIError(404, "job_not_found", "This investigation doesn't exist. It may have been removed, or the server's database was reset.")
    return job_out(db, job)
