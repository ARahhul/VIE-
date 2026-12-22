"""Live progress of a running investigation, for the page that shows it.

Every pipeline stage is written to its job when it starts and when it ends,
and long stages say how far they are. Recording never gets in the way: when
the database can't be written, the investigation goes on without it.
"""

import functools
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass

from app.db.base import SessionLocal
from app.db.models import ReportJob

logger = logging.getLogger("vie.progress")

# The stages a person sees, in order. The two before them take no time.
STAGE_LABELS = {
    "segment": "Cutting out the accident",
    "quality_gate": "Steadying and cleaning the picture",
    "detect_and_track": "Finding and following road users",
    "kinematics": "Measuring speeds",
    "video_llm_reasoning": "AI watches the video",
    "claim_verification": "Checking what the AI wrote",
    "driver_state": "Looking at the driver camera",
    "report_generation": "Writing the report",
}
# At most one write a second while a stage reports how far it is.
SAVE_EVERY_S = 1.0


@dataclass
class _Running:
    job_id: str
    saved_at: float = 0.0


_running: ContextVar[_Running | None] = ContextVar("vie_running_stage", default=None)


def _save(job_id: str, change) -> None:
    db = SessionLocal()
    try:
        job = db.get(ReportJob, job_id)
        if job is None:
            return
        stages = [dict(s) for s in job.stages or []]
        change(stages)
        job.stages = stages  # a new list: a change inside the old one would go unnoticed
        db.commit()
    except Exception:  # noqa: BLE001 - see above
        logger.warning("could not record progress of job %s", job_id, exc_info=True)
        db.rollback()
    finally:
        db.close()


def recorded(name: str, node):
    """The pipeline node, with its start and end written to the job."""

    @functools.wraps(node)
    def run(state):
        job_id = state.get("job_id")
        if not job_id or state.get("error"):
            return node(state)
        started = time.time()
        _save(job_id, lambda stages: stages.append({"name": name, "started_at": started, "seconds": None}))
        token = _running.set(_Running(job_id))
        try:
            result = node(state)
        finally:
            _running.reset(token)

        def finish(stages: list[dict]) -> None:
            if stages and stages[-1]["name"] == name:
                stages[-1] = {"name": name, "started_at": started, "seconds": round(time.time() - started, 1)}
                if result.get("error"):
                    stages[-1]["failed"] = True

        _save(job_id, finish)
        return result

    return run


def report(done: int, total: int) -> None:
    """How far the running stage is. Its loops may call this for every frame."""
    running = _running.get()
    now = time.monotonic()
    if running is None or total <= 0 or now - running.saved_at < SAVE_EVERY_S:
        return
    running.saved_at = now
    share = round(min(1.0, done / total), 2)

    def update(stages: list[dict]) -> None:
        if stages:
            stages[-1] = {**stages[-1], "share": share}

    _save(running.job_id, update)


def steps(job: ReportJob, with_driver: bool) -> list[dict]:
    """Every stage with its state, for the page: waiting | running | done | failed.
    Empty for investigations from before stages were recorded."""
    if not job.stages and job.status in ("completed", "failed"):
        return []
    recorded_stages = {s["name"]: s for s in job.stages or []}
    out = []
    for name, label in STAGE_LABELS.items():
        if name == "driver_state" and not with_driver:
            continue
        s = recorded_stages.get(name)
        if s is None:
            state = "waiting"
        elif s.get("failed"):
            state = "failed"
        elif s.get("seconds") is not None:
            state = "done"
        else:
            # The server stopped in the middle of it, or the stage crashed outside its own error handling.
            state = "running" if job.status == "running" else "failed"
        seconds = s.get("seconds") if s else None
        if state == "running":
            seconds = round(max(0.0, time.time() - s["started_at"]), 1)  # so far; the reader's own clock may be off
        out.append(
            {
                "name": name,
                "label": label,
                "state": state,
                "seconds": seconds,
                "share": s.get("share") if s and state == "running" else None,
            }
        )
    return out
