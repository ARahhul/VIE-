from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Session:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from app.db import models  # noqa: F401  (register models on Base.metadata)

    Base.metadata.create_all(bind=engine)
    _add_missing_columns()


# Columns added after the first release. create_all() never alters existing
# tables, so an older vie.db gets them added here (nullable, so it's safe).
_ADDED_COLUMNS = {
    "report_jobs": {"error_code": "VARCHAR", "error_stage": "VARCHAR", "stages": "JSON", "video_asset_id": "VARCHAR"},
    "video_assets": {
        "incident_time_s": "FLOAT",
        "incident_time_source": "VARCHAR",
        "impact_peak_g": "FLOAT",
        "driver_video_path": "VARCHAR",
        "driver_segment_path": "VARCHAR",
        "driver_state_path": "VARCHAR",
        "driver_error": "VARCHAR",
    },
}


def _add_missing_columns() -> None:
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    with engine.begin() as conn:
        for table, columns in _ADDED_COLUMNS.items():
            if not inspector.has_table(table):
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            for name, sql_type in columns.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}"))
