from dataclasses import dataclass
from pathlib import Path

import cv2

from app.core.config import settings


@dataclass
class VideoValidationResult:
    is_valid: bool
    error: str | None = None
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None


def validate_video_file(path: Path) -> VideoValidationResult:
    if path.suffix.lower() not in settings.allowed_video_extensions:
        return VideoValidationResult(False, f"files ending in {path.suffix or '(no extension)'} aren't supported")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return VideoValidationResult(False, "it couldn't be opened as a video (the file may be corrupt)")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        ok, _frame = cap.read()
        if not ok:
            return VideoValidationResult(False, "no frames could be read from it (the file may be corrupt or use an unsupported codec)")

        if not fps or fps <= 0:
            return VideoValidationResult(False, "its frame rate is missing or invalid")
        duration_s = frame_count / fps if frame_count > 0 else None

        if duration_s is not None:
            if duration_s < settings.min_video_duration_s:
                return VideoValidationResult(False, f"it is {duration_s:.1f} s long, and clips must be at least {settings.min_video_duration_s:g} s", duration_s, width, height, fps)
            if duration_s > settings.max_video_duration_s:
                return VideoValidationResult(False, f"it is {duration_s / 60:.1f} minutes long, and clips can be at most {settings.max_video_duration_s / 60:g} minutes", duration_s, width, height, fps)

        if width <= 0 or height <= 0:
            return VideoValidationResult(False, "its resolution is invalid", duration_s, width, height, fps)

        return VideoValidationResult(True, None, duration_s, width, height, fps)
    finally:
        cap.release()
