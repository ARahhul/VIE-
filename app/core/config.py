from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./vie.db"
    upload_dir: Path = Path("uploads")

    # The Raspberry Pi rig on the local network (PI_ADDRESS). People can type another one on the page.
    pi_address: str = "192.168.0.109"

    max_upload_size_bytes: int = 500 * 1024 * 1024  # 500MB
    allowed_video_extensions: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv")
    min_video_duration_s: float = 0.5
    max_video_duration_s: float = 600.0

    # Quality gate (Phase 2)
    quality_upscale_threshold: float = 0.5  # QualityReport.score below this triggers SR
    target_fps: float = 15.0

    # LangSmith — every LangGraph node run emits to one unified trace via these
    # env vars; nodes must never open manual create_run calls on top of this.
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    langchain_project: str = "vie-investigation-engine"
    langchain_endpoint: str = "https://api.smith.langchain.com"

    # Langfuse — prompt management/versioning for the Phase 6 video-LLM prompts.
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_sample_rate: float = 1.0  # 0.0-1.0 share of traces sent

    # Phase 6 — video-LLM reasoning backend. "none" until credentials exist;
    # the graph node degrades gracefully (no narrative, no error) when unset
    # rather than failing the whole investigation job.
    video_llm_backend: str = "none"  # none | gemini | qwen_vl | nvidia_nim

    # Google Gemini via an OpenAI-compatible gateway (AICredits by default).
    # Gemini takes several images per request, so unlike NIM the whole clip
    # is represented by max_frames evenly-spaced frames.
    gemini_api_key: str | None = None
    gemini_base_url: str = "https://aicredits.in/v1"
    gemini_model: str = "google/gemini-3-flash-preview"
    gemini_max_frames: int = 12
    gemini_temperature: float = 0.1
    gemini_timeout_s: float = 120.0
    qwen_vl_endpoint: str | None = None  # self-hosted OpenAI-compatible endpoint
    qwen_vl_api_key: str | None = None
    qwen_vl_model: str = "qwen/qwen2.5-vl-7b"
    qwen_vl_max_frames: int = 6

    # NVIDIA NIM — free-tier hosted vision-language models (build.nvidia.com),
    # OpenAI-compatible API. Not video-native like Qwen3-VL: a single frame
    # is sampled and sent as an image instead of the whole clip. Verified
    # live: the hosted llama-3.2-90b-vision-instruct endpoint rejects more
    # than 1 image per request (400: "At most 1 image(s) may be provided in
    # one request") unless you're running it yourself with
    # --limit-mm-per-prompt raised, so this is a real API constraint, not
    # an arbitrary default.
    nvidia_nim_api_key: str | None = None
    nvidia_nim_model: str = "nvidia/nemotron-nano-12b-v2-vl"
    nvidia_nim_endpoint: str = "https://integrate.api.nvidia.com/v1"
    nvidia_nim_max_frames: int = 6


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)


_BACKEND_REQUIREMENTS = {
    "gemini": ("gemini_api_key", "GEMINI_API_KEY"),
    "qwen_vl": ("qwen_vl_endpoint", "QWEN_VL_ENDPOINT"),
    "nvidia_nim": ("nvidia_nim_api_key", "NVIDIA_NIM_API_KEY"),
}


def narrative_backend_status() -> tuple[str | None, str | None]:
    """(active backend, problem). A misconfigured backend silently produced
    reports without narratives; this makes the reason visible at startup
    and on /health."""
    name = (settings.video_llm_backend or "none").strip().lower()
    if name == "none":
        return None, "VIDEO_LLM_BACKEND is set to none, which switches the AI model off."
    if name not in _BACKEND_REQUIREMENTS:
        return None, f"VIDEO_LLM_BACKEND={name!r} isn't recognised. Use gemini, qwen_vl, nvidia_nim or none."
    attr, env = _BACKEND_REQUIREMENTS[name]
    if not getattr(settings, attr):
        return None, f"VIDEO_LLM_BACKEND is {name} but {env} is empty."
    return name, None
