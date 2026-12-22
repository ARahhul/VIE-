"""A copy of a video that browsers can play.

The pipeline's own files are MPEG-4 Part 2, which OpenCV can write on every
machine but no browser plays. Browsers need H.264, and the encoder for it
comes from ffmpeg (the imageio-ffmpeg package, or ffmpeg on the PATH: the
Docker image has it) or, on Windows, from the system itself.

The encoder runs in a process of its own: it is somebody else's code, and a
crash in it must not take the server down.
"""

import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import cv2

logger = logging.getLogger("vie.playable")

MAX_WIDTH = 960
TIMEOUT_S = 300
_ROOT = Path(__file__).resolve().parents[2]
# One encoding per file at a time; the others wait for it and find it done.
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _size(width: int, height: int) -> tuple[int, int]:
    """At most MAX_WIDTH wide, and even: H.264 stores colour for 2x2 pixels."""
    scale = min(1.0, MAX_WIDTH / width)
    return int(width * scale) // 2 * 2, int(height * scale) // 2 * 2


def _ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg")


def _facts(path: str) -> tuple[int, int, int, float]:
    cap = cv2.VideoCapture(path)
    try:
        return (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            cap.get(cv2.CAP_PROP_FPS) or 0.0,
        )
    finally:
        cap.release()


def _commands(src: str, dst: str, size: tuple[int, int]) -> list[list[str]]:
    commands = []
    ffmpeg = _ffmpeg()
    if ffmpeg:
        commands.append(
            [ffmpeg, "-y", "-loglevel", "error", "-i", src, "-an", "-vf", f"scale={size[0]}:{size[1]}", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "25", "-g", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
        )
    if sys.platform == "win32":
        commands.append([sys.executable, "-m", "app.preprocessing.playable", src, dst])
    return commands


def make_playable(src: str, dst: str) -> bool:
    """Writes the copy unless it is already there. False when this machine has
    no H.264 encoder, or the video can't be read."""
    # The encoder's process has a working folder of its own.
    src, dst = str(Path(src).resolve()), str(Path(dst).resolve())
    with _locks_guard:
        lock = _locks.setdefault(dst, threading.Lock())
    with lock:
        if Path(dst).is_file():
            return True
        width, height, frames, _ = _facts(src)
        if width <= 0 or frames <= 0:  # OpenCV says -1 for a file it can't open
            return False
        part = f"{dst}.part.mp4"  # encoders choose the format by the ending
        for command in _commands(src, part, _size(width, height)):
            try:
                done = subprocess.run(command, cwd=_ROOT, capture_output=True, timeout=TIMEOUT_S)
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.warning("encoding %s failed: %s", src, exc)
                continue
            # Judged by what was written, not by the exit code: Windows' encoder can stumble while it shuts down.
            written = _facts(part)[2] if Path(part).is_file() else 0
            if written > 0 and abs(written - frames) <= 2:
                os.replace(part, dst)
                return True
            logger.warning("encoding %s gave no usable file: %s", src, done.stderr.decode(errors="replace")[-500:])
        Path(part).unlink(missing_ok=True)
        return False


def _encode_with_windows(src: str, dst: str) -> int:
    cap = cv2.VideoCapture(src)
    width, height, _, fps = _facts(src)
    size = _size(width, height)
    writer = cv2.VideoWriter(dst, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps or 15.0, size)
    if not writer.isOpened():
        return 1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        writer.write(frame)
    writer.release()
    cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(_encode_with_windows(sys.argv[1], sys.argv[2]))
