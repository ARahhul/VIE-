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
from app.events.driver_state import AFTER_S, BEFORE_S, save_driver_state
from app.events.event_window import window_around
from app.graph.state import InvestigationState
from app.kinematics.ego import compute_ego_motion
from app.kinematics.measure import load_kinematics, measure_motion, save_kinematics
from app.kinematics.sensor_log import SensorLogError, load_sensor_log
from app.llm.backends import get_backend
from app.llm.context import build_context_summary
from app.llm.schemas import InvestigationNarrative
from app.perception.detect_track import detect_and_track, load_tracks
from app.perception.draw import draw_tracks
from app.preprocessing.cut import VideoPart, cut_segment, render_llm_parts, render_llm_video
from app.preprocessing.pipeline import run_quality_gate
from app.report.build import build_report_context
from app.report.page import playable_video, write_page
from app.report.render import render_html, render_pdf
from app.verification.claims import verify_narrative
from app.verification.numbers import Measured


logger = logging.getLogger("vie.pipeline")


def _fail(state: InvestigationState, stage: str, exc: BaseException) -> InvestigationState:
    """Record a failed stage: a readable message for the job, full detail in the log."""
    if isinstance(exc, PipelineError):
        logger.warning("incident %s: %s rejected input: %s", state.get("incident_id"), stage, exc.message)
    else:
        logger.error("incident %s: %s failed", state.get("incident_id"), stage, exc_info=exc)
    return {**state, **stage_failure(stage, exc)}


def _work_dir(state: InvestigationState) -> Path:
    """Where this run writes its files. Running again gets a folder of its
    own, so the report from before stays whole until the new one is done."""
    folder = Path(state.get("work_dir") or settings.upload_dir / state["incident_id"])
    folder.mkdir(parents=True, exist_ok=True)
    return folder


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
    by_frame: dict[int, list] = {}
    for t in tracks:
        by_frame.setdefault(t.frame_index, []).append(t)
    return lambda frame, idx: draw_tracks(frame, by_frame.get(idx, []))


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

        incident_dir = _work_dir(state)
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
        incident_dir = _work_dir(state)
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
        incident_dir = _work_dir(state)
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
    """Fuses ego-motion (OBD/GPS) with vision-derived relative motion, checks
    each speed against optical flow, and the sensor log against the video
    (see app.kinematics.measure).

    Without a measured ego speed, motion is still reported, but only against
    the camera car and flagged vision-only/low-confidence.
    """
    if state.get("error"):
        return state

    db = SessionLocal()
    try:
        tracks = load_tracks(state["tracks_path"]) if state.get("tracks_path") else []
        profile = db.get(DeviceProfile, state["device_id"]) if state.get("device_id") else None
        result = measure_motion(
            state.get("processed_video_path") or state["video_path"],
            tracks,
            samples=_load_samples(state),
            profile=profile,
            source_video_path=state["video_path"],
        )

        incident_dir = _work_dir(state)
        kinematics_path = incident_dir / "kinematics.json"
        save_kinematics(result, str(kinematics_path))

        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.kinematics_path = str(kinematics_path)
            video_asset.kinematics_method = result.method
            db.commit()

        return {
            **state,
            "kinematics_path": str(kinematics_path),
            "kinematics_method": result.method,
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
    Only when the investigation already has a report with a written account
    (keep_account) does the job stop: a report without one must not replace it.
    """
    if state.get("error"):
        return state

    backend = get_backend()
    if backend is None:
        return {**state, "narrative_available": False, "narrative_error": None}

    db = SessionLocal()
    try:
        kinematics = load_kinematics(state.get("kinematics_path"))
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
            kinematics.points,
            event_window,
            clip=_clip_info(video_path),
            samples=_load_samples(state),
            log_conflict=kinematics.log_conflict,
        )
        tracks = load_tracks(state["tracks_path"]) if state.get("tracks_path") else []
        llm_video_parts = None
        if backend.native_video:
            parts_dir = _work_dir(state) / "llm_video"
            llm_video_parts = render_llm_parts(video_path, parts_dir, draw=_track_drawer(tracks))
        narrative = backend.reason(
            video_path, json.dumps(context), event_window=event_window, tracks=tracks, llm_video_parts=llm_video_parts
        )
        langfuse_context.flush()  # short-lived callers (CLI/benchmark) may exit before the background batcher fires

        incident_dir = _work_dir(state)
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
        if state.get("keep_account"):
            return _fail(state, "video_llm_reasoning", PipelineError(code, message))
        video_asset = db.get(VideoAsset, state["video_asset_id"])
        if video_asset is not None:
            video_asset.narrative_available = False
            video_asset.narrative_error = message
            db.commit()
        return {**state, "narrative_available": False, "narrative_error": message, "narrative_error_code": code}
    finally:
        db.close()


def claim_verification_node(state: InvestigationState) -> InvestigationState:
    """Cross-checks every narrative claim against tracks, times and measured
    speeds and distances, and takes judgement out of the wording.

    Mechanical, not another LLM call — this is what catches the LLM
    inventing a track, a time or a number that doesn't exist. Ungrounded
    claims are downgraded to low confidence and annotated, not dropped.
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

        kinematics = load_kinematics(state.get("kinematics_path"))
        samples = _load_samples(state) or []
        measured = Measured(
            points=kinematics.points,
            ego=compute_ego_motion(samples),
            distances=[s for s in samples if s.depth_m is not None],
            speeds_usable=kinematics.log_conflict is None,
        )
        verified = verify_narrative(narrative, known_track_ids, duration_s, tracks=tracks, measured=measured)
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


def driver_state_node(state: InvestigationState) -> InvestigationState:
    """What the driver-facing camera shows around the accident, when the
    uploader added one. Like the narrative, it is an extra: when it can't be
    done the report says why, and the investigation still completes."""
    if state.get("error") or not state.get("driver_video_path"):
        return state

    db = SessionLocal()
    try:
        video_asset = db.get(VideoAsset, state["video_asset_id"])
        incident_dir = _work_dir(state)
        error, state_path = None, None
        try:
            # The same window as the main clip, so both share one timeline.
            offset = state.get("segment_offset_s") or 0.0
            segment = str(incident_dir / "driver_segment.mp4")
            cut_segment(state["driver_video_path"], segment, offset, offset + state["event_window_end_s"])
            if video_asset is not None:
                video_asset.driver_segment_path = segment

            backend = get_backend()
            if backend is None:
                error = "No AI model is set up on this server, so the driver camera was not analysed."
            else:
                impact = state["event_window_center_s"]
                start, end = max(0.0, impact - BEFORE_S), min(_clip_info(segment)["duration_s"], impact + AFTER_S)
                shown = render_llm_video(segment, str(incident_dir / "llm_driver.mp4"), start_s=start, end_s=end)
                seen = backend.observe_driver(VideoPart(shown, start, end), impact)
                state_path = str(incident_dir / "driver_state.json")
                save_driver_state(seen, state_path)
        except Exception as exc:  # noqa: BLE001 - an extra: report it, don't fail the investigation
            logger.warning("incident %s: driver camera skipped", state.get("incident_id"), exc_info=exc)
            code, message = describe_llm_error(exc)
            if isinstance(exc, PipelineError):
                error = exc.message
            elif code == "llm_failed":
                error = "The driver camera couldn't be analysed because of an internal error."
            else:
                error = message
        if video_asset is not None:
            video_asset.driver_state_path = state_path
            video_asset.driver_error = error
            db.commit()
        return {**state, "driver_state_path": state_path}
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

        incident_dir = _work_dir(state)
        ctx = build_report_context(video_asset, incident_dir / "evidence", state.get("sensor_log_path"))
        html = render_html(ctx)
        pdf_bytes = render_pdf(html)

        report_path = incident_dir / "report.pdf"
        report_path.write_bytes(pdf_bytes)

        try:
            write_page(video_asset, ctx, incident_dir, state.get("sensor_log_path"))
            playable_video(video_asset, incident_dir)
            playable_video(video_asset, incident_dir, driver=True)
        except Exception as exc:  # noqa: BLE001 - the report is done; the page is built again when it is opened
            logger.warning("incident %s: could not prepare the report page", state.get("incident_id"), exc_info=exc)

        # Last: from here on the investigation counts as having a report, and its page is opened.
        video_asset.report_path = str(report_path)
        db.commit()
        return {**state, "report_path": str(report_path)}
    except Exception as exc:  # noqa: BLE001 - surfaced via state, job worker marks the job failed
        return _fail(state, "report_generation", exc)
    finally:
        db.close()
