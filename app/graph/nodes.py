import json
import logging
from dataclasses import asdict
from pathlib import Path

import cv2
from langfuse.decorators import langfuse_context

from app.core.config import settings
from app.core.errors import PipelineError, describe_llm_error, stage_failure
from app.db.base import SessionLocal
from app.db.models import DeviceProfile, VideoAsset
from app.events.event_window import window_around
from app.graph.state import InvestigationState
from app.kinematics.absolute import fuse_absolute_speed
from app.kinematics.ego import compute_ego_motion
from app.kinematics.relative import compute_relative_motion
from app.kinematics.sensor_log import SensorLogError, load_sensor_log
from app.llm.backends import get_backend
from app.llm.context import build_context_summary
from app.llm.schemas import InvestigationNarrative
from app.perception.detect_track import detect_and_track, load_tracks
from app.preprocessing.cut import cut_segment, render_llm_parts
from app.preprocessing.pipeline import run_quality_gate
from app.report.build import build_report_context
from app.report.render import render_html, render_pdf
from app.verification.claims import verify_narrative


logger = logging.getLogger("vie.pipeline")


def _fail(state: InvestigationState, stage: str, exc: BaseException) -> InvestigationState:
    """Record a failed stage: a readable message for the job, full detail in the log."""
    if isinstance(exc, PipelineError):
        logger.warning("incident %s: %s rejected input: %s", state.get("incident_id"), stage, exc.message)
    else:
        logger.error("incident %s: %s failed", state.get("incident_id"), stage, exc_info=exc)
    return {**state, **stage_failure(stage, exc)}


def _clip_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        return {
            "duration_s": round(frame_count / fps, 2) if fps > 0 else 0.0,
            "fps": round(fps, 2),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        cap.release()


def _track_drawer(tracks):
    from app.llm.backends import _draw_tracks

    by_frame: dict[int, list] = {}
    for t in tracks:
        by_frame.setdefault(t.frame_index, []).append(t)
    return lambda frame, idx: _draw_tracks(frame, by_frame.get(idx, []))


def _load_samples(state: InvestigationState):
    if not state.get("sensor_log_path"):
        return None
    try:
        return load_sensor_log(state["sensor_log_path"])
    except SensorLogError as exc:
        raise PipelineError("invalid_sensor_log", f"The sensor log can't be used: {exc}") from exc


def ingest_node(state: InvestigationState) -> InvestigationState:
    """Confirms the persisted clip (and sensor log, if any) are on disk.

    Validation itself already happened synchronously in the /ingest endpoint
    before the job was enqueued; this node is the graph's record that the
    ingest stage ran, and the attachment point for the quality gate.
    """
    return {**state, "ingest_ok": True}


def quality_gate_node(state: InvestigationState) -> InvestigationState:
    """Undistort -> stabilize -> conditional super-resolution -> fps normalize.

    Fisheye undistortion runs here, first, before anything else touches the
    frames — a homography fitted downstream (Phase 4) to a warped ground
    plane produces speeds that look plausible but are wrong.
    """
    if state.get("error"):
        return state

    db = SessionLocal()
    try:
        device_profile = None
        if state.get("device_id"):
            device_profile = db.get(DeviceProfile, state["device_id"])

        incident_dir = settings.upload_dir / state["incident_id"]
        incident_dir.mkdir(parents=True, exist_ok=True)
        output_path = incident_dir / f"processed_{Path(state['video_path']).name}"

        result = run_quality_gate(state["video_path"], str(output_path), device_profile)

        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.processed_path = result.output_path
            video_asset.quality_score_pre = result.quality_pre.score
            video_asset.quality_score_post = result.quality_post.score
            video_asset.was_upscaled = result.was_upscaled
            video_asset.was_undistorted = result.was_undistorted
            db.commit()

        return {
            **state,
            "processed_video_path": result.output_path,
            "quality_score_pre": result.quality_pre.score,
            "quality_score_post": result.quality_post.score,
            "was_undistorted": result.was_undistorted,
            "was_upscaled": result.was_upscaled,
        }
    except Exception as exc:  # noqa: BLE001 - surfaced via state, job worker marks the job failed
        return _fail(state, "quality_gate", exc)
    finally:
        db.close()


def event_detection_node(state: InvestigationState) -> InvestigationState:
    """Places the analysis window around the accident: PRE_S before to POST_S
    after. The accident time was fixed at upload, from the sensor log's
    impact spike or from the time the uploader entered."""
    if state.get("error"):
        return state

    db = SessionLocal()
    try:
        incident_t = state.get("incident_time_s")
        if incident_t is None:
            raise PipelineError(
                "incident_time_required",
                "The accident time is unknown, so there is no window to analyse. Upload the clip again with its sensor log or the accident time.",
            )
        duration_s = _clip_info(state["video_path"])["duration_s"]
        window = window_around(incident_t, duration_s, state.get("incident_time_source") or "user")

        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.event_window_start_s = window.start_s
            video_asset.event_window_end_s = window.end_s
            video_asset.event_window_source = window.source
            video_asset.event_window_confidence = window.confidence
            db.commit()

        return {
            **state,
            "event_window_start_s": window.start_s,
            "event_window_end_s": window.end_s,
            "event_window_center_s": window.center_s,
            "event_window_source": window.source,
            "event_window_confidence": window.confidence,
        }
    except Exception as exc:  # noqa: BLE001 - surfaced via state, job worker marks the job failed
        return _fail(state, "event_detection", exc)
    finally:
        db.close()


def segment_node(state: InvestigationState) -> InvestigationState:
    """Cuts the clip to the event window; everything after this node sees only
    the cut. Times downstream are seconds from the start of the cut, so the
    window and the sensor log are shifted onto that timeline too, and
    segment_offset_s records how to map back to the uploaded clip."""
    if state.get("error"):
        return state

    try:
        incident_dir = settings.upload_dir / state["incident_id"]
        incident_dir.mkdir(parents=True, exist_ok=True)
        offset = state["event_window_start_s"]
        segment_path = str(incident_dir / "segment.mp4")
        cut_segment(state["video_path"], segment_path, offset, state["event_window_end_s"])

        sensor_log_path = state.get("sensor_log_path")
        if sensor_log_path:
            shifted = [
                {**asdict(s), "t": round(s.t - offset, 4)} for s in _load_samples(state)
            ]
            sensor_log_path = str(incident_dir / "sensor_log_segment.json")
            with open(sensor_log_path, "w") as f:
                json.dump(shifted, f)

        return {
            **state,
            "source_video_path": state["video_path"],
            "video_path": segment_path,
            "sensor_log_path": sensor_log_path,
            "segment_offset_s": offset,
            "event_window_start_s": 0.0,
            "event_window_end_s": round(state["event_window_end_s"] - offset, 3),
            "event_window_center_s": round(state["event_window_center_s"] - offset, 3),
        }
    except Exception as exc:  # noqa: BLE001 - surfaced via state, job worker marks the job failed
        return _fail(state, "segment", exc)


def detect_and_track_node(state: InvestigationState) -> InvestigationState:
    """YOLOv11 detection + ByteTrack multi-object tracking on the processed clip.

    Produces the per-object trajectory log (bbox, class, track ID, frame
    index, timestamp) that Phase 4's relative-motion estimation is built on.
    """
    if state.get("error"):
        return state

    db = SessionLocal()
    try:
        video_path = state.get("processed_video_path") or state["video_path"]
        incident_dir = settings.upload_dir / state["incident_id"]
        incident_dir.mkdir(parents=True, exist_ok=True)
        tracks_path = incident_dir / "tracks.json"

        summary = detect_and_track(video_path, str(tracks_path))

        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.tracks_path = summary.tracks_path
            video_asset.num_tracks = summary.num_tracks
            db.commit()

        return {**state, "tracks_path": summary.tracks_path, "num_tracks": summary.num_tracks}
    except Exception as exc:  # noqa: BLE001 - surfaced via state, job worker marks the job failed
        return _fail(state, "detect_and_track", exc)
    finally:
        db.close()


def kinematics_node(state: InvestigationState) -> InvestigationState:
    """Fuses ego-motion (OBD/GPS/IMU) with vision-derived relative motion.

    ego_speed is measured directly; vision only has to solve the easier
    relative-motion problem. Without a sensor log, every speed is still
    computed but flagged vision-only/low-confidence rather than withheld.
    """
    if state.get("error"):
        return state

    db = SessionLocal()
    try:
        tracks = load_tracks(state["tracks_path"]) if state.get("tracks_path") else []

        video_path = state.get("processed_video_path") or state["video_path"]
        cap = cv2.VideoCapture(video_path)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()

        relative_points = compute_relative_motion(tracks, frame_width) if tracks and frame_width else []

        ego_points = None
        if state.get("sensor_log_path"):
            ego_points = compute_ego_motion(_load_samples(state))

        absolute_points = fuse_absolute_speed(relative_points, ego_points)

        methods = {p.method for p in absolute_points}
        if not methods:
            method_summary = "none"
        elif len(methods) == 1:
            method_summary = next(iter(methods))
        else:
            method_summary = "mixed"

        incident_dir = settings.upload_dir / state["incident_id"]
        incident_dir.mkdir(parents=True, exist_ok=True)
        kinematics_path = incident_dir / "kinematics.json"
        with open(kinematics_path, "w") as f:
            json.dump(
                [
                    {
                        "t": p.t,
                        "track_id": p.track_id,
                        "speed_mps": p.speed_mps,
                        "error_margin": p.error_margin,
                        "method": p.method,
                        "confidence": p.confidence,
                    }
                    for p in absolute_points
                ],
                f,
            )

        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.kinematics_path = str(kinematics_path)
            video_asset.kinematics_method = method_summary
            db.commit()

        return {
            **state,
            "kinematics_path": str(kinematics_path),
            "kinematics_method": method_summary,
        }
    except Exception as exc:  # noqa: BLE001 - surfaced via state, job worker marks the job failed
        return _fail(state, "kinematics", exc)
    finally:
        db.close()


def video_llm_reasoning_node(state: InvestigationState) -> InvestigationState:
    """Two-pass grounded narrative from the video-LLM, injected with the
    perception-layer data (tracks, kinematics) so it reasons over numbers the
    pipeline already trusts rather than eyeballing the footage for speed.

    Degrades gracefully: without a configured backend (no API key yet), this
    is a no-op rather than a failure — narrative_available=False, no error,
    job still completes. A configured backend that errors at call time is
    also non-fatal, recorded in narrative_error instead of failing the job.
    """
    if state.get("error"):
        return state

    backend = get_backend()
    if backend is None:
        return {**state, "narrative_available": False, "narrative_error": None}

    db = SessionLocal()
    try:
        kinematics_path = state.get("kinematics_path")
        kinematics_points = []
        if kinematics_path:
            with open(kinematics_path) as f:
                kinematics_points = json.load(f)
        video_path = state.get("processed_video_path") or state["video_path"]
        event_window = {
            "start_s": state.get("event_window_start_s"),
            "end_s": state.get("event_window_end_s"),
            "center_s": state.get("event_window_center_s"),
            "source": state.get("event_window_source"),
            "confidence": state.get("event_window_confidence"),
        }
        context = build_context_summary(
            state.get("tracks_path"),
            kinematics_points,
            event_window,
            clip=_clip_info(video_path),
            samples=_load_samples(state),
        )
        tracks = load_tracks(state["tracks_path"]) if state.get("tracks_path") else []
        llm_video_parts = None
        if backend.native_video:
            parts_dir = settings.upload_dir / state["incident_id"] / "llm_video"
            llm_video_parts = render_llm_parts(video_path, parts_dir, draw=_track_drawer(tracks))
        narrative = backend.reason(
            video_path, json.dumps(context), event_window=event_window, tracks=tracks, llm_video_parts=llm_video_parts
        )
        langfuse_context.flush()  # short-lived callers (CLI/benchmark) may exit before the background batcher fires

        incident_dir = settings.upload_dir / state["incident_id"]
        incident_dir.mkdir(parents=True, exist_ok=True)
        narrative_path = incident_dir / "narrative.json"
        with open(narrative_path, "w") as f:
            f.write(narrative.model_dump_json())

        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.narrative_path = str(narrative_path)
            video_asset.narrative_available = True
            video_asset.narrative_error = None
            db.commit()

        return {**state, "narrative_path": str(narrative_path), "narrative_available": True, "narrative_error": None}
    except Exception as exc:  # noqa: BLE001 - non-fatal: report generation flags the gap instead
        code, message = describe_llm_error(exc)
        logger.warning("incident %s: narrative skipped (%s)", state.get("incident_id"), code, exc_info=exc)
        try:
            langfuse_context.flush()
        except Exception:  # noqa: BLE001 - tracing must never turn a skip into a failure
            logger.debug("langfuse flush failed", exc_info=True)
        db.rollback()
        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.narrative_available = False
            video_asset.narrative_error = message
            db.commit()
        return {**state, "narrative_available": False, "narrative_error": message, "narrative_error_code": code}
    finally:
        db.close()


def claim_verification_node(state: InvestigationState) -> InvestigationState:
    """Cross-checks every narrative claim against tracks/timing data.

    Mechanical, not another LLM call — this is what catches the LLM
    inventing a track or a time that doesn't exist. Ungrounded claims are
    downgraded to low confidence and annotated, not dropped.
    """
    if state.get("error"):
        return state
    if not state.get("narrative_available"):
        return {**state, "narrative_verified": False}

    db = SessionLocal()
    try:
        with open(state["narrative_path"]) as f:
            narrative = InvestigationNarrative.model_validate_json(f.read())

        tracks = load_tracks(state["tracks_path"]) if state.get("tracks_path") else []
        known_track_ids = {t.track_id for t in tracks}

        video_path = state.get("processed_video_path") or state["video_path"]
        duration_s = _clip_info(video_path)["duration_s"]

        verified = verify_narrative(narrative, known_track_ids, duration_s, tracks=tracks)
        with open(state["narrative_path"], "w") as f:
            f.write(verified.model_dump_json())

        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.narrative_verified = True
            db.commit()

        return {**state, "narrative_verified": True}
    except Exception as exc:  # noqa: BLE001 - surfaced via state, job worker marks the job failed
        return _fail(state, "claim_verification", exc)
    finally:
        db.close()


def report_generation_node(state: InvestigationState) -> InvestigationState:
    """Renders the structured investigation report (PRD Section 7 schema) to PDF."""
    if state.get("error"):
        return state

    db = SessionLocal()
    try:
        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is None:
            return _fail(state, "report_generation", RuntimeError(f"video_asset {state['video_asset_id']} not found"))

        incident_dir = settings.upload_dir / state["incident_id"]
        incident_dir.mkdir(parents=True, exist_ok=True)
        ctx = build_report_context(video_asset, incident_dir / "evidence", state.get("sensor_log_path"))
        html = render_html(ctx)
        pdf_bytes = render_pdf(html)

        report_path = incident_dir / "report.pdf"
        report_path.write_bytes(pdf_bytes)

        video_asset.report_path = str(report_path)
        db.commit()

        return {**state, "report_path": str(report_path)}
    except Exception as exc:  # noqa: BLE001 - surfaced via state, job worker marks the job failed
        return _fail(state, "report_generation", exc)
    finally:
        db.close()
