from typing import TypedDict


class InvestigationState(TypedDict, total=False):
    """Shared state threaded through the compiled StateGraph.

    Only the fields needed by nodes that exist today are populated; later
    phases add fields (tracks, ego_motion, kinematics, narrative, ...) and
    new nodes rather than changing how the graph is invoked.
    """

    incident_id: str
    job_id: str
    video_asset_id: str
    work_dir: str | None  # where this run writes its files; None: next to the upload
    keep_account: bool  # there is a report with a written account, which one without must not replace
    video_path: str  # after segment_node: the cut window, not the upload
    source_video_path: str | None  # the clip as uploaded
    segment_offset_s: float | None  # where the cut starts in the uploaded clip
    incident_time_s: float | None  # accident time in the uploaded clip
    incident_time_source: str | None  # sensor_log | user
    sensor_log_path: str | None
    device_id: str | None

    ingest_ok: bool

    processed_video_path: str | None
    quality_score_pre: float | None
    quality_score_post: float | None
    was_undistorted: bool
    was_upscaled: bool

    tracks_path: str | None
    num_tracks: int | None

    kinematics_path: str | None
    kinematics_method: str | None

    event_window_start_s: float | None
    event_window_end_s: float | None
    event_window_center_s: float | None
    event_window_source: str | None
    event_window_confidence: str | None

    narrative_path: str | None
    narrative_available: bool
    narrative_error: str | None
    narrative_error_code: str | None
    narrative_verified: bool

    driver_video_path: str | None  # the uploaded driver-facing clip, if any
    driver_state_path: str | None

    report_path: str | None

    error: str | None  # sentence for the person who uploaded the clip
    error_code: str | None
    error_stage: str | None
    error_detail: str | None  # technical detail, for logs only
