import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.device_profiles import router as device_profiles_router
from app.api.incidents import router as incidents_router
from app.api.ingest import router as ingest_router
from app.api.jobs import router as jobs_router
from app.api.pi import router as pi_router
from app.core.config import narrative_backend_status
from app.core.errors import install_error_handling
from app.core.tracing import configure_tracing
from app.db.base import init_db
from app.jobs.queue import fail_interrupted_jobs, start_worker, stop_worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("vie")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_tracing()
    init_db()
    fail_interrupted_jobs()
    backend, problem = narrative_backend_status()
    if problem:
        logger.warning("narratives are off: %s", problem)
    else:
        logger.info("narrative backend: %s", backend)
    start_worker()
    yield
    stop_worker()


app = FastAPI(title="VigilNetra Investigation Engine", version="0.1.0", lifespan=lifespan)
install_error_handling(app)
app.include_router(ingest_router)
app.include_router(jobs_router)
app.include_router(device_profiles_router)
app.include_router(incidents_router)
app.include_router(pi_router)


@app.get("/health")
def health() -> dict:
    backend, problem = narrative_backend_status()
    return {"status": "ok", "narrative_backend": backend, "narrative_problem": problem}
