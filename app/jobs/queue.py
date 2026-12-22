import asyncio
import logging
import shutil
from pathlib import Path

from sqlalchemy import select

from app.core.config import settings
from app.core.errors import GENERIC_STAGE_MESSAGE
from app.db.base import SessionLocal
from app.db.models import ReportJob, VideoAsset
from app.graph.build import compiled_graph
from app.graph.state import InvestigationState

logger = logging.getLogger("vie.jobs")

# Created by start_worker(), inside the running event loop: an asyncio.Queue
# is bound to the loop it's first used in, so a module-level queue breaks as
# soon as the app is started a second time in one process (tests, reloads).
_queue: asyncio.Queue[InvestigationState] | None = None
_worker_task: asyncio.Task | None = None

RESTARTED_MESSAGE = "The server restarted before this investigation finished. Run it again."


def run_folder(incident_id: str, job_id: str) -> Path:
    """Where a second run writes its files. The first one writes next to the upload."""
    return settings.upload_dir / incident_id / f"run_{job_id[:8]}"


def initial_state(
    asset: VideoAsset,
    job: ReportJob,
    device_id: str | None,
    sensor_log_path: str | None,
    again: bool = False,
    keep_account: bool = False,
) -> InvestigationState:
    """What the pipeline starts from: the uploaded files and the accident time."""
    return {
        "incident_id": asset.incident_id,
        "job_id": job.id,
        "video_asset_id": asset.id,
        "work_dir": str(run_folder(asset.incident_id, job.id)) if again else None,
        "keep_account": keep_account,
        "video_path": asset.file_path,
        "sensor_log_path": sensor_log_path,
        "driver_video_path": asset.driver_video_path,
        "device_id": device_id,
        "incident_time_s": asset.incident_time_s,
        "incident_time_source": asset.incident_time_source,
    }


async def enqueue(state: InvestigationState) -> None:
    if _queue is None:
        raise RuntimeError("the job worker isn't running")
    await _queue.put(state)


def _set_status(job_id: str, status: str, error: str | None = None, code: str | None = None, stage: str | None = None) -> None:
    """Never raises: a database hiccup while recording status must not kill
    the worker (every later job would then sit in "queued" forever)."""
    db = SessionLocal()
    try:
        job = db.get(ReportJob, job_id)
        if job is None:
            logger.warning("job %s vanished before its status could be set to %s", job_id, status)
            return
        job.status = status
        job.error = error
        job.error_code = code
        job.error_stage = stage
        db.commit()
    except Exception:  # noqa: BLE001
        logger.exception("could not record status %s for job %s", status, job_id)
        db.rollback()
    finally:
        db.close()


def _clean_up(incident_id: str, job_id: str) -> None:
    """A second run that failed has no report, so nothing refers to its files.
    (A first run has no such folder: its files lie next to the upload.)"""
    shutil.rmtree(run_folder(incident_id, job_id), ignore_errors=True)


def fail_interrupted_jobs() -> int:
    """The queue lives in memory, so jobs that were queued or running when the
    server stopped will never finish. Mark them failed instead of leaving them
    "running" forever."""
    db = SessionLocal()
    try:
        stale = db.execute(select(ReportJob).where(ReportJob.status.in_(("queued", "running")))).scalars().all()
        for job in stale:
            job.status = "failed"
            job.error = RESTARTED_MESSAGE
            job.error_code = "interrupted"
            _clean_up(job.incident_id, job.id)
        db.commit()
        if stale:
            logger.warning("marked %d interrupted job(s) as failed", len(stale))
        return len(stale)
    except Exception:  # noqa: BLE001 - startup must not fail on this
        logger.exception("could not clean up interrupted jobs")
        db.rollback()
        return 0
    finally:
        db.close()


async def _run(state: InvestigationState) -> None:
    job_id = state["job_id"]
    _set_status(job_id, "running")
    config = {"run_name": f"investigation-{state['incident_id']}", "metadata": {"job_id": job_id}}
    try:
        result = await asyncio.to_thread(compiled_graph.invoke, state, config)
    except Exception:  # noqa: BLE001 - job worker must never die on a bad job
        logger.exception("job %s crashed outside a pipeline stage", job_id)
        _set_status(job_id, "failed", GENERIC_STAGE_MESSAGE, "internal_error")
        _clean_up(state["incident_id"], job_id)
        return

    if result.get("error"):
        logger.error(
            "job %s failed at %s (%s): %s",
            job_id, result.get("error_stage"), result.get("error_code"), result.get("error_detail") or result["error"],
        )
        _set_status(job_id, "failed", result["error"], result.get("error_code"), result.get("error_stage"))
        _clean_up(state["incident_id"], job_id)
    else:
        if result.get("narrative_error_code"):
            logger.warning("job %s completed without a narrative (%s)", job_id, result["narrative_error_code"])
        _set_status(job_id, "completed")


async def _worker(queue: asyncio.Queue[InvestigationState]) -> None:
    while True:
        state = await queue.get()
        try:
            await _run(state)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - belt and braces: keep serving the queue
            logger.exception("unexpected worker error for job %s", state.get("job_id"))
        finally:
            queue.task_done()


def start_worker() -> None:
    global _worker_task, _queue
    if _worker_task is None:
        _queue = asyncio.Queue()
        _worker_task = asyncio.get_running_loop().create_task(_worker(_queue))


def stop_worker() -> None:
    global _worker_task
    global _queue
    if _worker_task is not None:
        _worker_task.cancel()
        _worker_task = None
    _queue = None
