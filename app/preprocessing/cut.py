"""Cutting the clip to the event window, and making the small copy sent to
the video-LLM.

Two outputs:
- cut_segment(): the window at full resolution, which detection, tracking
  and the rest of the pipeline analyse. Re-encoded frame by frame, so the
  cut lands on the exact frame (a stream copy would snap to keyframes,
  seconds away on dashcam footage) and timestamps stay exact.
- render_llm_parts(): a downscaled copy with the tracked boxes and their
  IDs drawn in, so the model can name what it sees as "track_id=N".
  Sent inline, so each request must stay under the provider's size limit;
  a window too big for one request is split into overlapping parts.

H.264 via imageio-ffmpeg is used when that package is installed (smaller,
universally decodable). Otherwise OpenCV writes MPEG-4 Part 2, which
needs no extra dependency.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.core.errors import PipelineError

logger = logging.getLogger("vie.cut")

# Inline video goes base64-encoded (+33%) in one request. The AICredits
# gateway caps total message content at 5 MiB (HTTP 400) and the request body
# at 10 MiB (HTTP 413). 3.4 MiB of video is about 4.5 MiB encoded, leaving
# room for the prompt and tracking context.
LLM_VIDEO_MAX_BYTES = int(3.4 * 1024 * 1024)


def _ffmpeg_writer(path: str, fps: float, size: tuple[int, int], quality: int):
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    gen = imageio_ffmpeg.write_frames(
        path, size, fps=fps, codec="libx264", pix_fmt_in="bgr24", quality=quality, macro_block_size=2,
        output_params=["-preset", "veryfast", "-movflags", "+faststart"],
    )
    gen.send(None)
    return gen


class _Writer:
    def __init__(self, path: str, fps: float, size: tuple[int, int], quality: int = 8):
        self._ff = _ffmpeg_writer(path, fps, size, quality)
        self._cv = None
        if self._ff is None:
            self._cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not self._cv.isOpened():
                raise PipelineError("cut_failed", "The clip couldn't be cut: no video encoder is available on the server.")

    def write(self, frame: np.ndarray) -> None:
        if self._ff is not None:
            self._ff.send(np.ascontiguousarray(frame))
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._ff is not None:
            self._ff.close()
        if self._cv is not None:
            self._cv.release()


def _copy_range(
    src: str,
    dst: str,
    start_s: float,
    end_s: float,
    *,
    max_width: int | None = None,
    out_fps: float | None = None,
    quality: int = 8,
    draw: Callable[[np.ndarray, int], None] | None = None,
) -> tuple[float, int]:
    """Re-encode src[start_s:end_s] to dst. Returns (fps written, frames written).
    draw(frame, source_frame_index) may annotate each frame in place."""
    cap = cv2.VideoCapture(src)
    try:
        if not cap.isOpened():
            raise PipelineError("cut_failed", "The clip couldn't be opened to cut out the accident window.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        first, last = int(round(start_s * fps)), int(round(end_s * fps))
        step = max(1, round(fps / out_fps)) if out_fps and out_fps < fps else 1
        if max_width and w > max_width:
            size = (max_width, int(round(h * max_width / w / 2)) * 2)
        else:
            size = (w - w % 2, h - h % 2)

        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        writer = _Writer(dst, fps / step, size, quality)
        written = 0
        try:
            for idx in range(first, last + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                rel = idx - first
                if rel % step:
                    continue
                if draw is not None:
                    draw(frame, idx)
                if (frame.shape[1], frame.shape[0]) != size:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                writer.write(frame)
                written += 1
        finally:
            writer.close()
        if written == 0:
            raise PipelineError("cut_failed", "No frames could be read in the accident window of this clip.")
        return fps / step, written
    finally:
        cap.release()


def cut_segment(src: str, dst: str, start_s: float, end_s: float) -> str:
    _copy_range(src, dst, start_s, end_s, quality=9)
    return dst


@dataclass
class VideoPart:
    """A piece of the accident window sent to the model in one request.
    start_s/end_s are on the cut window's timeline."""

    path: str
    start_s: float
    end_s: float


# The gateway limit is per request, so a window too big for one request is
# sent as several parts (one request each) and the answers are merged.
# Parts overlap so an event at a boundary is seen whole in at least one.
PART_OVERLAP_S = 1.0
MAX_PARTS = 8
# Quality for the model: Gemini samples about 1 fps, so 6 fps at 768 px
# loses nothing it would see.
_PART_QUALITY = (768, 6.0, 6)
# Fallback ladder if one part still comes out too big.
_SHRINK = [(640, 4.0, 4), (512, 2.0, 3), (426, 2.0, 2)]


def _duration(src: str) -> float:
    cap = cv2.VideoCapture(src)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        return max(0.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps)
    finally:
        cap.release()


def _render_fitting(src: str, dst: str, start_s: float, end_s: float, draw) -> bool:
    for max_width, fps, quality in [_PART_QUALITY, *_SHRINK]:
        _copy_range(src, dst, start_s, end_s, max_width=max_width, out_fps=fps, quality=quality, draw=draw)
        size = Path(dst).stat().st_size
        if size <= LLM_VIDEO_MAX_BYTES:
            return True
        logger.info("LLM video part is %.1f MB at %dpx/%gfps; shrinking", size / 1e6, max_width, fps)
    return False


def render_llm_parts(
    src: str, out_dir: str | Path, draw: Callable[[np.ndarray, int], None] | None = None
) -> list[VideoPart]:
    """Annotated copy of the (already cut) segment for the video-LLM, split
    into as few parts as fit the gateway's per-request limit."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = _duration(src)
    whole = out_dir / "part_1.mp4"
    max_width, fps, quality = _PART_QUALITY
    _copy_range(src, str(whole), 0.0, 1e9, max_width=max_width, out_fps=fps, quality=quality, draw=draw)
    size = whole.stat().st_size
    if size <= LLM_VIDEO_MAX_BYTES or duration <= 0:
        return [VideoPart(str(whole), 0.0, duration)]

    # Size grows about linearly with length; aim each part at 80% of the cap.
    bytes_per_s = size / duration
    span = max(5.0, 0.8 * LLM_VIDEO_MAX_BYTES / bytes_per_s)
    count = min(MAX_PARTS, math.ceil(duration / span))
    span = duration / count
    logger.info("LLM video is %.1f MB; sending it as %d parts of about %.0f s", size / 1e6, count, span)

    parts = []
    for i in range(count):
        start = max(0.0, i * span - (PART_OVERLAP_S if i else 0.0))
        end = min(duration, (i + 1) * span)
        path = out_dir / f"part_{i + 1}.mp4"
        if not _render_fitting(src, str(path), start, end, draw):
            raise PipelineError(
                "llm_video_too_large", "The accident window is too large to send to the model even in parts."
            )
        parts.append(VideoPart(str(path), round(start, 2), round(end, 2)))
    return parts


def render_llm_video(
    src: str,
    dst: str,
    draw: Callable[[np.ndarray, int], None] | None = None,
    start_s: float = 0.0,
    end_s: float = 1e9,
) -> str:
    """Single-file version, for one short stretch of a video."""
    if not _render_fitting(src, dst, start_s, end_s, draw):
        raise PipelineError("llm_video_too_large", "The accident window is too large to send to the model even after compression.")
    return dst
