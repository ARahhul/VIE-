import logging
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.errors import APIError
from app.core.validation import validate_video_file
from app.db.base import get_db
from app.db.models import DeviceProfile, Incident, ReportJob, SensorLog, VideoAsset
from app.jobs.queue import enqueue, initial_state
from app.kinematics.sensor_log import SensorLogError, detect_impact, load_sensor_log
from app.schemas import IngestResponse

router = APIRouter()
logger = logging.getLogger("vie.ingest")

MAX_SENSOR_LOG_BYTES = 50 * 1024 * 1024
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._ -]+")
_TIME_RE = re.compile(r"^\s*(?:(\d+):)?(\d+):(\d{1,2}(?:\.\d+)?)\s*$|^\s*(\d+(?:\.\d+)?)\s*s?\s*$")

NEEDS_TIME_MESSAGE = (
    "Analysing a whole clip without knowing when the accident happens is too expensive. "
    "Attach the vehicle's sensor log, or enter when the accident happens in the clip (for example 1:23)."
)


def parse_clip_time(value: str) -> float:
    """'83', '83.5', '83s', '1:23', '0:01:23.5' -> seconds. Raises ValueError."""
    m = _TIME_RE.match(value)
    if not m:
        raise ValueError(value)
    if m.group(4) is not None:
        return float(m.group(4))
    hours = int(m.group(1) or 0)
    minutes, seconds = int(m.group(2)), float(m.group(3))
    if seconds >= 60:
        raise ValueError(value)
    return hours * 3600 + minutes * 60 + seconds


def _fmt(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _safe_filename(name: str | None, fallback_stem: str) -> str:
    """Strip any directory part and unusual characters from a client-supplied
    filename, so it can't escape the incident folder or break on Windows."""
    base = Path((name or "").replace("\\", "/")).name
    stem, suffix = Path(base).stem, Path(base).suffix.lower()
    stem = _UNSAFE_CHARS.sub("_", stem).strip(" ._")[:100] or fallback_stem
    suffix = _UNSAFE_CHARS.sub("", suffix)[:10]
    return f"{stem}{suffix}"


def _check_format(filename: str, problem: str) -> None:
    allowed = settings.allowed_video_extensions
    if Path(filename).suffix not in allowed:
        raise APIError(
            422, "unsupported_format", f"{problem} Upload one of: {', '.join(e.lstrip('.').upper() for e in allowed)}."
        )


async def _save_upload(upload: UploadFile, dest_path: Path, max_bytes: int, label: str) -> int:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with dest_path.open("wb") as out:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                raise APIError(413, "too_large", f"The {label} is larger than the {max_bytes // (1024 * 1024)} MB limit.")
            out.write(chunk)
    if size == 0:
        raise APIError(422, "empty_file", f"The {label} is empty.")
    return size


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    video: UploadFile = File(...),
    sensor_log: UploadFile | None = File(None),
    driver_video: UploadFile | None = File(None),
    device_id: str | None = Form(None),
    incident_time: str | None = Form(None),
    db: Session = Depends(get_db),
) -> IngestResponse:
    # Cheap checks first, before accepting up to 500 MB of upload.
    video_name = _safe_filename(video.filename, "clip")
    _check_format(video_name, "Unsupported video format.")
    if driver_video is not None and not driver_video.filename:
        driver_video = None
    driver_name = f"driver_{_safe_filename(driver_video.filename, 'clip')}" if driver_video else None
    if driver_name:
        _check_format(driver_name, "Unsupported format of the driver camera clip.")
    if sensor_log is not None and not sensor_log.filename:
        sensor_log = None  # browsers send an empty part when no file was chosen
    sensor_name = _safe_filename(sensor_log.filename, "sensor_log") if sensor_log else None
    if sensor_name and Path(sensor_name).suffix != ".json":
        raise APIError(422, "unsupported_sensor_log", "The sensor log must be a .json file.")
    user_time_s: float | None = None
    if incident_time and incident_time.strip():
        try:
            user_time_s = parse_clip_time(incident_time)
        except ValueError:
            raise APIError(
                422, "invalid_incident_time", "Enter the accident time as minutes:seconds (for example 1:23) or as seconds."
            ) from None
    if sensor_log is None and user_time_s is None:
        raise APIError(422, "incident_time_required", NEEDS_TIME_MESSAGE)
    device_id = (device_id or "").strip() or None
    if device_id and len(device_id) > 100:
        raise APIError(422, "invalid_device_id", "The device ID must be 100 characters or fewer.")

    if device_id and db.get(DeviceProfile, device_id) is None:
        db.add(DeviceProfile(device_id=device_id))  # nothing measured yet; the Cameras page can fill it in
        db.flush()
    incident = Incident(device_id=device_id)
    db.add(incident)
    db.flush()  # assign incident.id
    incident_dir = settings.upload_dir / incident.id

    try:
        video_path = incident_dir / video_name
        video_size = await _save_upload(video, video_path, settings.max_upload_size_bytes, "video clip")

        result = validate_video_file(video_path)
        if not result.is_valid:
            raise APIError(422, "invalid_video", f"The clip can't be used: {result.error}.")

        sensor_log_path: str | None = None
        impact = None
        if sensor_log is not None:
            saved = incident_dir / f"sensor_{sensor_name}"
            await _save_upload(sensor_log, saved, MAX_SENSOR_LOG_BYTES, "sensor log")
            try:
                samples = load_sensor_log(str(saved))
            except SensorLogError as exc:
                raise APIError(422, "invalid_sensor_log", f"The sensor log can't be used: {exc}") from exc
            db.add(SensorLog(incident_id=incident.id, file_path=str(saved), original_filename=sensor_log.filename))
            sensor_log_path = str(saved)
            if user_time_s is None:
                impact = detect_impact(samples)
                if impact is None:
                    raise APIError(
                        422,
                        "no_impact_in_sensor_log",
                        "The sensor log shows no clear impact, so the accident can't be located automatically. "
                        "Enter when the accident happens in the clip (for example 1:23).",
                    )

        # The person's own reading of the footage wins over the sensor spike.
        incident_t = user_time_s if user_time_s is not None else impact.t
        source = "user" if user_time_s is not None else "sensor_log"
        if result.duration_s is not None and not 0 <= incident_t <= result.duration_s:
            where = "The accident time you entered" if source == "user" else "The sensor log's impact"
            raise APIError(
                422,
                "incident_time_outside_clip",
                f"{where} ({_fmt(incident_t)}) is outside the clip, which is {_fmt(result.duration_s)} long.",
            )

        driver_path: str | None = None
        if driver_video is not None:
            saved = incident_dir / driver_name
            await _save_upload(driver_video, saved, settings.max_upload_size_bytes, "driver camera clip")
            driver = validate_video_file(saved)
            if not driver.is_valid:
                raise APIError(422, "invalid_driver_video", f"The driver camera clip can't be used: {driver.error}.")
            if driver.duration_s is not None and driver.duration_s < incident_t:
                raise APIError(
                    422,
                    "driver_video_too_short",
                    f"The driver camera clip is {_fmt(driver.duration_s)} long and ends before the accident "
                    f"({_fmt(incident_t)}). It has to start at the same moment as the main clip.",
                )
            driver_path = str(saved)

        video_asset = VideoAsset(
            incident_id=incident.id,
            file_path=str(video_path),
            original_filename=video.filename,
            content_type=video.content_type,
            size_bytes=video_size,
            duration_s=result.duration_s,
            width=result.width,
            height=result.height,
            fps=result.fps,
            is_valid=True,
            incident_time_s=incident_t,
            incident_time_source=source,
            impact_peak_g=round(impact.peak_g, 2) if impact and impact.peak_g is not None else None,
            driver_video_path=driver_path,
        )
        db.add(video_asset)
        db.flush()  # assign video_asset.id
        job = ReportJob(incident_id=incident.id, video_asset_id=video_asset.id, status="queued")
        db.add(job)
        db.commit()
        db.refresh(video_asset)
        db.refresh(job)
    except Exception as exc:
        # A rejected upload leaves nothing behind: no half-made incident in
        # the archive, no orphaned files on disk.
        db.rollback()
        shutil.rmtree(incident_dir, ignore_errors=True)
        if isinstance(exc, APIError):
            raise
        if isinstance(exc, OSError):
            logger.exception("could not store upload for incident %s", incident.id)
            raise APIError(507, "storage_error", "The server couldn't store the upload. Check its free disk space.") from exc
        if isinstance(exc, SQLAlchemyError):
            logger.exception("database error while ingesting incident %s", incident.id)
            raise APIError(503, "database_error", "The server's database is unavailable. Try again shortly.") from exc
        raise

    await enqueue(initial_state(video_asset, job, device_id, sensor_log_path))

    return IngestResponse(incident_id=incident.id, video_asset=video_asset, job=job)
