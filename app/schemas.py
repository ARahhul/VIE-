from datetime import datetime

from pydantic import BaseModel


class VideoAssetOut(BaseModel):
    id: str
    original_filename: str
    size_bytes: int
    duration_s: float | None
    width: int | None
    height: int | None
    fps: float | None
    is_valid: bool
    validation_error: str | None

    model_config = {"from_attributes": True}


class StepOut(BaseModel):
    """One stage of the pipeline, as shown to the person waiting for it."""

    name: str
    label: str
    state: str  # waiting | running | done | failed
    seconds: float | None = None  # how long it took, or has been running so far
    share: float | None = None  # how much of a running stage is done, 0-1, when known


class ReportJobOut(BaseModel):
    id: str
    incident_id: str
    status: str
    error: str | None
    error_code: str | None = None
    error_stage: str | None = None
    warnings: list[str] = []
    steps: list[StepOut] = []
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class IngestResponse(BaseModel):
    incident_id: str
    video_asset: VideoAssetOut
    job: ReportJobOut
