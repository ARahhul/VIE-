from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import APIError
from app.db.base import get_db
from app.db.models import ReportJob, VideoAsset
from app.schemas import ReportJobOut

router = APIRouter()


@router.get("/jobs/{job_id}", response_model=ReportJobOut)
def get_job(job_id: str, db: Session = Depends(get_db)) -> ReportJobOut:
    job = db.get(ReportJob, job_id)
    if job is None:
        raise APIError(404, "job_not_found", "This investigation doesn't exist. It may have been removed, or the server's database was reset.")

    out = ReportJobOut.model_validate(job)
    # A job can complete without its narrative (e.g. the model provider was
    # unreachable). Say so, so the person knows why the report has no account.
    asset = db.execute(
        select(VideoAsset).where(VideoAsset.incident_id == job.incident_id).order_by(VideoAsset.created_at.desc())
    ).scalars().first()
    if asset is not None and job.status == "completed" and not asset.narrative_available and asset.narrative_error:
        out.warnings = [f"The report has no written account of the event. {asset.narrative_error}"]
    return out
