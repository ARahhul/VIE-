"""Video-LLM backends. Each takes the clip plus the pipeline's already-computed
perception data and returns a structured narrative (see app.llm.prompts).

get_backend() returns None when no backend is configured so callers
degrade gracefully instead of crashing. Each backend's reason() is traced
to Langfuse via @observe — model, the compact per-track context, and the
parsed narrative are all attached to the generation span, so a failure
(e.g. a context-length error) shows up with the exact input that caused it,
not just an exception message.

Accuracy notes:
- Frames are concentrated in the event window. Sampling evenly across the
  whole clip put ~12 s between frames on a 60 s clip, so the impact itself
  was often never shown to the model.
- Tracked boxes are drawn on each frame with their track ID, so the model
  can tie what it sees to the track_id rows in the context and the claim
  verifier can check those references afterwards.
- A response that fails to parse or validate gets one repair round-trip
  with the validation error, instead of losing the whole narrative.
- The gateway caps each request's size, so a long accident window goes as
  several video parts (one request each, in parallel). Their observations
  are merged by one text-only request, or directly if that fails.
"""

import base64
import json
import logging
import re
import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor

import cv2
from langfuse.decorators import langfuse_context, observe
from pydantic import ValidationError

from app.core.config import settings
from app.llm.prompts import merge_prompt, reasoning_prompt
from app.llm.schemas import InvestigationNarrative
from app.perception.detect_track import TrackPoint
from app.preprocessing.cut import VideoPart

logger = logging.getLogger("vie.llm")

_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)

# Share of sampled frames placed inside the event window when one is known.
EVENT_FRAME_SHARE = 0.75

_BOX_COLOURS = [(80, 200, 255), (255, 170, 60), (120, 230, 120), (240, 110, 200), (90, 140, 255), (230, 230, 90)]


def _extract_json_object(text: str) -> str:
    """Strip markdown code fences from a model response before json.loads.
    Some hosted models (e.g. llama-3.2-*-vision-instruct on NVIDIA NIM) ignore
    response_format=json_object and wrap the body in ```json ... ``` anyway."""
    m = _JSON_FENCE.search(text)
    if m:
        return m.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def _even(lo: int, hi: int, n: int) -> list[int]:
    if n <= 0 or hi < lo:
        return []
    if n == 1:
        return [(lo + hi) // 2]
    return [round(lo + i * (hi - lo) / (n - 1)) for i in range(n)]


def _frame_indices(frame_count: int, fps: float, max_frames: int, event_window: dict | None) -> list[int]:
    """Which frames to show the model. Without an event window: evenly across
    the clip. With one: most frames inside the window (always including its
    centre), the rest spread across the clip for scene context."""
    last = frame_count - 1
    if frame_count <= max_frames:
        return list(range(frame_count))

    start_s = (event_window or {}).get("start_s")
    end_s = (event_window or {}).get("end_s")
    center_s = (event_window or {}).get("center_s")
    if start_s is None or end_s is None or end_s <= start_s:
        return _even(0, last, max_frames) if max_frames > 1 else [frame_count // 2]

    w0 = max(0, min(last, int(start_s * fps)))
    w1 = max(w0, min(last, int(end_s * fps)))
    centre = int(center_s * fps) if center_s is not None else (w0 + w1) // 2
    centre = max(0, min(last, centre))

    if max_frames <= 1:
        return [centre]

    n_event = max(1, round(max_frames * EVENT_FRAME_SHARE))
    n_context = max_frames - n_event
    chosen = set(_even(w0, w1, n_event)) | {centre}
    chosen |= set(_even(0, last, n_context + 2)[1:-1]) if n_context else set()
    # Trim back to max_frames, keeping the frames nearest the centre.
    ordered = sorted(chosen, key=lambda i: abs(i - centre))[:max_frames]
    return sorted(ordered)


def _draw_tracks(frame, points: list[TrackPoint]) -> None:
    h, w = frame.shape[:2]
    thickness = max(1, round(w / 400))
    scale = max(0.4, w / 1600)
    for p in points:
        x1, y1, x2, y2 = (int(v) for v in p.bbox)
        colour = _BOX_COLOURS[p.track_id % len(_BOX_COLOURS)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)
        label = f"#{p.track_id} {p.class_name}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        ty = y1 - 4 if y1 - th - 6 > 0 else y2 + th + 4
        cv2.rectangle(frame, (x1, ty - th - 3), (x1 + tw + 4, ty + base - 1), colour, -1)
        cv2.putText(frame, label, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _sample_frames_as_data_urls(
    video_path: str,
    max_frames: int,
    max_width: int = 640,
    event_window: dict | None = None,
    tracks: list[TrackPoint] | None = None,
) -> list[tuple[float, str]]:
    """Sampled frames as (timestamp_s, data-URL) pairs, for backends that
    take images rather than a native video upload.

    Frames are downscaled to max_width pixels wide (aspect preserved) and
    JPEG-encoded at moderate quality — base64-encoded raw 1280x720 frames
    are ~3k tokens each in a VLM's context, which blows past an 8k
    context window at 3+ frames. 640px keeps each frame well under 1k
    tokens with no meaningful loss for scene understanding. Track boxes are
    drawn before downscaling so labels stay legible.
    """
    by_frame: dict[int, list[TrackPoint]] = {}
    for p in tracks or []:
        by_frame.setdefault(p.frame_index, []).append(p)

    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open {video_path} to sample frames")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            return []

        frames = []
        for idx in _frame_indices(frame_count, fps, max_frames, event_window):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            if by_frame:
                _draw_tracks(frame, by_frame.get(idx, []))
            h, w = frame.shape[:2]
            if w > max_width:
                new_h = int(h * (max_width / w))
                frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            data_url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
            frames.append((idx / fps, data_url))
        return frames
    finally:
        cap.release()


_usage_lock = threading.Lock()


def _parse_narrative(raw: str) -> InvestigationNarrative:
    return InvestigationNarrative.model_validate(json.loads(_extract_json_object(raw)))


def _video_part_content(path: str, filename: str = "accident_window.mp4") -> dict:
    with open(path, "rb") as f:
        data_url = "data:video/mp4;base64," + base64.b64encode(f.read()).decode("ascii")
    # The "file" part is what this gateway passes to Gemini as real video
    # (verified: video_url parts were accepted but not actually watched).
    return {"type": "file", "file": {"filename": filename, "file_data": data_url}}


def _shift(narrative: InvestigationNarrative, offset: float) -> InvestigationNarrative:
    """Part-relative times -> accident-window times."""
    claims = [
        c.model_copy(
            update={
                "when_start_s": round(c.when_start_s + offset, 2),
                "when_end_s": round(c.when_end_s + offset, 2),
                "evidence_frames_s": [round(t + offset, 2) for t in c.evidence_frames_s],
            }
        )
        for c in narrative.claims
    ]
    return narrative.model_copy(update={"claims": claims})


# Fallback merge keeps the claims this close to the accident...
COMBINE_WINDOW_S = 15.0
# ...and at most this many.
COMBINE_MAX_CLAIMS = 12


def _combine(parts: list[tuple[VideoPart, InvestigationNarrative]], centre: float | None = None) -> InvestigationNarrative:
    """Fallback when the merge request fails. Contact is "yes" if any part
    saw it, "no" only if all said no. The summary is the one from the part
    holding the accident (the others describe lead-up traffic, in their own
    part-relative times); claims are those around the accident, in order."""
    verdicts = [n.collision_observed.strip().lower() for _, n in parts]
    if "yes" in verdicts:
        collision = "yes"
    elif verdicts and all(v == "no" for v in verdicts):
        collision = "no"
    else:
        collision = "uncertain"

    claims = sorted((c for _, n in parts for c in n.claims), key=lambda c: (c.when_start_s, c.when_end_s))
    if centre is None:
        summary = " ".join(n.summary for _, n in parts)
        return InvestigationNarrative(collision_observed=collision, summary=summary, claims=claims)

    near = [
        c for c in claims
        if c.when_start_s <= centre + COMBINE_WINDOW_S and c.when_end_s >= centre - COMBINE_WINDOW_S
    ]
    if len(near) >= 3:
        claims = near
    if len(claims) > COMBINE_MAX_CLAIMS:
        # keep the claims closest to the accident, then restore time order
        def distance(c):
            return 0.0 if c.when_start_s <= centre <= c.when_end_s else min(abs(c.when_start_s - centre), abs(c.when_end_s - centre))

        claims = sorted(sorted(claims, key=distance)[:COMBINE_MAX_CLAIMS], key=lambda c: (c.when_start_s, c.when_end_s))

    covering = [(p, n) for p, n in parts if p.start_s <= centre <= p.end_s]
    if covering:
        # with overlapping parts, prefer the one where the accident is furthest from an edge
        _, best = max(covering, key=lambda pn: min(centre - pn[0].start_s, pn[0].end_s - centre))
        summary = best.summary
    else:
        summary = " ".join(n.summary for _, n in parts)
    summary = (
        f"(Assembled from {len(parts)} separately analysed parts of the video; times in this paragraph "
        f"may be counted from the start of the part containing the accident.) {summary}"
    )
    return InvestigationNarrative(collision_observed=collision, summary=summary, claims=claims)


class VideoLLMBackend(ABC):
    @abstractmethod
    def reason(
        self,
        video_path: str,
        context_data: str,
        *,
        event_window: dict | None = None,
        tracks: list[TrackPoint] | None = None,
        llm_video_path: str | None = None,
        llm_video_parts: list[VideoPart] | None = None,
    ) -> InvestigationNarrative: ...

    native_video = False


class _OpenAICompatibleBackend(VideoLLMBackend):
    """Shared request path for every backend behind an OpenAI-compatible API."""

    json_mode = False
    max_width = 640
    native_video = False  # True: send the cut video itself instead of sampled frames

    def __init__(self, base_url: str, api_key: str | None, model: str, max_frames: int, *, temperature: float | None = None, timeout_s: float | None = None):
        from openai import OpenAI

        kwargs = {"base_url": base_url, "api_key": api_key or "not-needed", "max_retries": 2}
        if timeout_s:
            kwargs["timeout"] = timeout_s
        self._client = OpenAI(**kwargs)
        self._model = model
        self._max_frames = max_frames
        self._temperature = temperature

    def _create(self, messages: list[dict]):
        kwargs = {"model": self._model, "messages": messages}
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        return self._client.chat.completions.create(**kwargs)

    def _ask(self, messages: list[dict], usage: dict) -> tuple[InvestigationNarrative, bool]:
        """One request, parsed into a narrative; a response that doesn't parse
        or validate gets one repair round-trip. Returns (narrative, repaired)."""

        def call() -> str:
            response = self._create(messages)
            if getattr(response, "usage", None) is not None:
                with _usage_lock:
                    usage["input"] += response.usage.prompt_tokens or 0
                    usage["output"] += response.usage.completion_tokens or 0
                    usage["total"] += response.usage.total_tokens or 0
            return response.choices[0].message.content or ""

        raw = call()
        try:
            return _parse_narrative(raw), False
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning("narrative failed validation, asking the model to repair it: %s", exc)
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "That response could not be used: "
                        f"{str(exc)[:800]}\n"
                        "Return the same analysis as ONE valid JSON object with exactly the keys "
                        "collision_observed, summary and claims, as specified. No other text."
                    ),
                },
            ]
            return _parse_narrative(call()), True

    def _run(
        self,
        video_path: str,
        context_data: str,
        event_window: dict | None,
        tracks: list[TrackPoint] | None,
        llm_video_path: str | None = None,
        llm_video_parts: list[VideoPart] | None = None,
    ) -> InvestigationNarrative:
        langfuse_context.update_current_observation(
            model=self._model,
            model_parameters={"temperature": self._temperature, "max_frames": self._max_frames, "json_mode": self.json_mode},
            input={"video_path": video_path, "event_window": event_window, "context_data": context_data},
        )
        if llm_video_path and not llm_video_parts:
            llm_video_parts = [VideoPart(llm_video_path, 0.0, 0.0)]
        usage = {"input": 0, "output": 0, "total": 0}
        frames: list[tuple[float, str]] = []
        failed_parts: list[int] = []

        if llm_video_parts and len(llm_video_parts) > 1:
            narrative, repaired, failed_parts = self._run_parts(context_data, event_window, llm_video_parts, usage)
            media = f"video in {len(llm_video_parts)} parts"
        else:
            content = []
            if llm_video_parts:
                content.append(_video_part_content(llm_video_parts[0].path))
                media = "video"
            else:
                frames = _sample_frames_as_data_urls(
                    video_path, self._max_frames, self.max_width, event_window=event_window, tracks=tracks
                )
                if not frames:
                    raise ValueError(f"no frames could be sampled from {video_path}")
                for t, data_url in frames:
                    content.append({"type": "text", "text": f"Frame at t={t:.2f}s:"})
                    content.append({"type": "image_url", "image_url": {"url": data_url}})
                media = "frames"
            content.append({"type": "text", "text": reasoning_prompt(context_data, media=media)})
            narrative, repaired = self._ask([{"role": "user", "content": content}], usage)

        langfuse_context.update_current_observation(
            output=narrative.model_dump(),
            usage={**usage, "unit": "TOKENS"} if usage["total"] else None,
            metadata={
                "media": media,
                "frames_sent": [round(t, 2) for t, _ in frames],
                "repaired": repaired,
                "failed_parts": failed_parts,
            },
        )
        return narrative

    def _run_parts(
        self, context_data: str, event_window: dict | None, parts: list[VideoPart], usage: dict
    ) -> tuple[InvestigationNarrative, bool, list[int]]:
        """One request per part (in parallel), then one text-only request
        that merges them. Part times come back on the part's own timeline
        and are shifted here: arithmetic is the code's job, not the model's."""
        centre = (event_window or {}).get("center_s")
        count = len(parts)

        def analyse(i: int) -> InvestigationNarrative:
            part = parts[i]
            content = [
                _video_part_content(part.path, f"accident_window_part_{i + 1}.mp4"),
                {
                    "type": "text",
                    "text": reasoning_prompt(
                        context_data, media="video_part", part=(i + 1, count, part.start_s, part.end_s, centre)
                    ),
                },
            ]
            narrative, _ = self._ask([{"role": "user", "content": content}], usage)
            return _shift(narrative, part.start_s)

        results: list[InvestigationNarrative | None] = [None] * count
        errors: list[BaseException] = []
        with ThreadPoolExecutor(max_workers=min(4, count)) as pool:
            futures = {pool.submit(analyse, i): i for i in range(count)}
            for future, i in futures.items():
                try:
                    results[i] = future.result()
                except Exception as exc:  # noqa: BLE001 - one bad part shouldn't sink the others
                    logger.warning("video part %d of %d failed: %s", i + 1, count, exc)
                    errors.append(exc)
        failed = [i + 1 for i, r in enumerate(results) if r is None]
        if len(failed) == count:
            raise errors[0]
        # The part holding the accident is the one that matters most.
        if centre is not None:
            for i, part in enumerate(parts):
                if results[i] is None and part.start_s <= centre <= part.end_s and not any(
                    results[j] is not None and parts[j].start_s <= centre <= parts[j].end_s for j in range(count)
                ):
                    raise errors[0]

        observations = [
            {
                "part": i + 1,
                "covers_s": [parts[i].start_s, parts[i].end_s],
                **(r.model_dump(exclude={"grounded", "verification_note"}) if r else {"error": "this part could not be analysed"}),
            }
            for i, r in enumerate(results)
        ]
        for o in observations:
            for c in o.get("claims", []):
                c.pop("grounded", None)
                c.pop("verification_note", None)
        try:
            prompt = merge_prompt(context_data, json.dumps(observations, indent=1), count)
            # Same content-list shape as every other request: the gateway
            # answered a plain-string content with HTTP 500.
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            narrative, repaired = self._ask(messages, usage)
            return narrative, repaired, failed
        except Exception as exc:  # noqa: BLE001 - the parts alone still make a usable narrative
            logger.warning("merging the %d video parts failed, combining them directly: %s", count, exc)
            done = [(parts[i], r) for i, r in enumerate(results) if r is not None]
            return _combine(done, centre), False, failed


class QwenVLBackend(_OpenAICompatibleBackend):
    """Self-hosted Qwen-VL behind an OpenAI-compatible endpoint.

    Two deploy targets in practice: vLLM (which does support {"type":
    "video_url"} native video ingest) and LM Studio / llama.cpp (which
    does NOT — it only accepts images via {"type": "image_url"}). Sending
    sampled frames as images works on both, so that's what we do — trading
    Qwen's native timestamp grounding for portability across the deploy
    targets people actually run this on. JSON mode is off: LM Studio
    rejects response_format=json_object for some models.
    """

    def __init__(self, endpoint: str, api_key: str | None, model: str, max_frames: int):
        super().__init__(endpoint, api_key, model, max_frames, temperature=0.1)

    @observe(name="qwen_vl_reason", as_type="generation")
    def reason(
        self, video_path, context_data, *, event_window=None, tracks=None, llm_video_path=None, llm_video_parts=None
    ) -> InvestigationNarrative:
        return self._run(video_path, context_data, event_window, tracks, llm_video_path, llm_video_parts)


class NvidiaNIMBackend(_OpenAICompatibleBackend):
    """NVIDIA NIM (build.nvidia.com) hosted vision-language models — a
    free-tier alternative when no self-hosted Qwen3-VL is set up yet.

    The hosted llama-3.2-90b-vision-instruct endpoint rejects more than 1
    image per request (verified live — 400 "At most 1 image(s) may be
    provided in one request"), so with max_frames=1 a single frame at the
    event-window centre stands in for the whole clip. That's a significant
    accuracy trade-off — this is the "get something running today" backend.
    """

    json_mode = True

    def __init__(self, endpoint: str, api_key: str, model: str, max_frames: int):
        super().__init__(endpoint, api_key, model, max_frames)

    @observe(name="nvidia_nim_reason", as_type="generation")
    def reason(
        self, video_path, context_data, *, event_window=None, tracks=None, llm_video_path=None, llm_video_parts=None
    ) -> InvestigationNarrative:
        return self._run(video_path, context_data, event_window, tracks, llm_video_path, llm_video_parts)


class GeminiBackend(_OpenAICompatibleBackend):
    """Google Gemini (e.g. gemini-3.1-flash) through an OpenAI-compatible
    gateway such as AICredits. Gemini takes many images per request, so the
    event is shown densely (see _frame_indices) at a higher resolution than
    the small self-hosted models can afford. Token usage is attached to the
    Langfuse generation so cost per investigation is visible.
    """

    json_mode = True
    max_width = 960
    native_video = True

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_frames: int,
        temperature: float = 0.1,
        timeout_s: float = 120.0,
    ):
        super().__init__(base_url, api_key, model, max_frames, temperature=temperature, timeout_s=timeout_s)

    @observe(name="gemini_reason", as_type="generation")
    def reason(
        self, video_path, context_data, *, event_window=None, tracks=None, llm_video_path=None, llm_video_parts=None
    ) -> InvestigationNarrative:
        return self._run(video_path, context_data, event_window, tracks, llm_video_path, llm_video_parts)


def get_backend() -> VideoLLMBackend | None:
    if settings.video_llm_backend == "gemini" and settings.gemini_api_key:
        return GeminiBackend(
            settings.gemini_base_url,
            settings.gemini_api_key,
            settings.gemini_model,
            settings.gemini_max_frames,
            settings.gemini_temperature,
            settings.gemini_timeout_s,
        )
    if settings.video_llm_backend == "qwen_vl" and settings.qwen_vl_endpoint:
        return QwenVLBackend(
            settings.qwen_vl_endpoint,
            settings.qwen_vl_api_key,
            settings.qwen_vl_model,
            settings.qwen_vl_max_frames,
        )
    if settings.video_llm_backend == "nvidia_nim" and settings.nvidia_nim_api_key:
        return NvidiaNIMBackend(
            settings.nvidia_nim_endpoint,
            settings.nvidia_nim_api_key,
            settings.nvidia_nim_model,
            settings.nvidia_nim_max_frames,
        )
    return None
