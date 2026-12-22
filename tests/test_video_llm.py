import cv2
import numpy as np

import app.graph.nodes as nodes_module
from app.llm.backends import _sample_frames_as_data_urls


def test_sample_frames_as_data_urls_returns_evenly_spaced_frames(tmp_path):
    clip = tmp_path / "clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(clip), fourcc, 10.0, (64, 48))
    for i in range(30):
        out.write(np.full((48, 64, 3), i, dtype=np.uint8))
    out.release()

    frames = _sample_frames_as_data_urls(str(clip), max_frames=5)

    assert len(frames) == 5
    timestamps = [t for t, _ in frames]
    assert timestamps == sorted(timestamps)
    for _t, data_url in frames:
        assert data_url.startswith("data:image/jpeg;base64,")


def test_video_llm_reasoning_degrades_gracefully_without_backend(monkeypatch):
    """No backend configured (forced here rather than relying on ambient env
    vars — a real .env with credentials must not change this test's outcome):
    the node must not fail the job, just record that no narrative is available."""
    monkeypatch.setattr(nodes_module, "get_backend", lambda: None)
    state = {"incident_id": "i1", "video_asset_id": "v1", "video_path": "unused.mp4"}

    result = nodes_module.video_llm_reasoning_node(state)

    assert result["narrative_available"] is False
    assert result["narrative_error"] is None
    assert "error" not in result or result["error"] is None


def test_video_llm_reasoning_skips_when_upstream_error_present():
    state = {"error": "quality_gate failed: boom"}
    result = nodes_module.video_llm_reasoning_node(state)
    assert result == state


def _write_clip(path, frames=30):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(frames):
        out.write(np.full((48, 64, 3), i, dtype=np.uint8))
    out.release()


class _FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        from types import SimpleNamespace

        self.kwargs = kwargs
        message = SimpleNamespace(content=self.content)
        usage = SimpleNamespace(prompt_tokens=1200, completion_tokens=180, total_tokens=1380)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_gemini_backend_sends_frames_and_parses_fenced_json(tmp_path):
    from types import SimpleNamespace

    from app.llm.backends import GeminiBackend

    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    body = (
        '```json\n{"summary": "Ego vehicle brakes.", "claims": [{"who": "ego vehicle", "what": "brakes", '
        '"when_start_s": 1.0, "when_end_s": 1.5, "where": "ego lane", "how": "hard braking", '
        '"confidence": "medium"}]}\n```'
    )
    fake = _FakeCompletions(body)
    backend = GeminiBackend("https://aicredits.in/v1", "test-key", "gemini-3.1-flash", max_frames=4)
    backend._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))

    narrative = backend.reason(str(clip), '{"tracks": []}')

    assert narrative.summary == "Ego vehicle brakes."
    assert narrative.claims[0].confidence == "medium"
    assert fake.kwargs["model"] == "gemini-3.1-flash"
    assert fake.kwargs["response_format"] == {"type": "json_object"}
    content = fake.kwargs["messages"][0]["content"]
    assert sum(1 for part in content if part["type"] == "image_url") == 4
    assert content[-1]["type"] == "text"


def test_get_backend_selects_gemini_when_configured(monkeypatch):
    from app.core.config import settings
    from app.llm import backends

    monkeypatch.setattr(settings, "video_llm_backend", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    assert isinstance(backends.get_backend(), backends.GeminiBackend)

    monkeypatch.setattr(settings, "gemini_api_key", None)
    assert backends.get_backend() is None


def test_frames_concentrate_in_event_window_and_include_centre():
    from app.llm.backends import _frame_indices

    # 60 s clip at 10 fps; event at 40-44 s, centre 42 s.
    window = {"start_s": 40.0, "end_s": 44.0, "center_s": 42.0}
    idx = _frame_indices(600, 10.0, 12, window)

    assert len(idx) == 12
    assert 420 in idx
    inside = [i for i in idx if 400 <= i <= 440]
    assert len(inside) >= 8
    assert any(i < 400 for i in idx)  # some scene context outside the window


def test_single_frame_backend_gets_the_event_centre():
    from app.llm.backends import _frame_indices

    assert _frame_indices(600, 10.0, 1, {"start_s": 40.0, "end_s": 44.0, "center_s": 42.0}) == [420]


def test_backend_repairs_invalid_json_once(tmp_path):
    from types import SimpleNamespace

    from app.llm.backends import GeminiBackend

    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    good = '{"collision_observed": "no", "summary": "s", "claims": []}'

    class _Seq(_FakeCompletions):
        def __init__(self):
            super().__init__(None)
            self.replies = ['{"summary": "missing claims"}', good]
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            self.content = self.replies[len(self.calls) - 1]
            return super().create(**kwargs)

    fake = _Seq()
    backend = GeminiBackend("https://aicredits.in/v1", "k", "gemini-3.1-flash", max_frames=3)
    backend._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))

    narrative = backend.reason(str(clip), "{}")

    assert narrative.collision_observed == "no"
    assert len(fake.calls) == 2
    assert fake.calls[1]["messages"][-1]["role"] == "user"


class _ByRequest:
    """Fake chat client that answers part requests and the merge request
    differently, and records every request (calls run in parallel)."""

    def __init__(self, part_reply, merge_reply):
        import threading

        self.part_reply, self.merge_reply = part_reply, merge_reply
        self.calls = []
        self._lock = threading.Lock()

    def create(self, **kwargs):
        from types import SimpleNamespace

        with self._lock:
            self.calls.append(kwargs)
        content = kwargs["messages"][0]["content"]
        is_merge = not any(p["type"] == "file" for p in content)
        reply = self.merge_reply if is_merge else self.part_reply
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


_PART_REPLY = (
    '{"collision_observed": "no", "summary": "part at 1.0 s", "claims": [{"who": "ego vehicle", "what": "drives", '
    '"when_start_s": 1.0, "when_end_s": 2.0, "where": "lane", "how": "steady from 1.0 s", "evidence_frames_s": [1.5], '
    '"confidence": "medium"}], "notes": ["the model\'s own"]}'
)


def _parts(tmp_path, spans):
    from app.preprocessing.cut import VideoPart

    parts = []
    for i, (start, end) in enumerate(spans):
        path = tmp_path / f"p{i}.mp4"
        _write_clip(path, frames=10)
        parts.append(VideoPart(str(path), start, end))
    return parts


def test_video_parts_are_sent_separately_shifted_and_merged(tmp_path):
    import json
    from types import SimpleNamespace

    from app.llm.backends import GeminiBackend

    merged = '{"collision_observed": "yes", "summary": "merged", "claims": []}'
    fake = _ByRequest(_PART_REPLY, merged)
    backend = GeminiBackend("https://aicredits.in/v1", "k", "m", max_frames=3)
    backend._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))

    narrative = backend.reason(
        "unused.mp4", "{}", event_window={"center_s": 30.0},
        llm_video_parts=_parts(tmp_path, [(0.0, 25.0), (24.0, 50.0)]),
    )

    assert narrative.summary == "merged" and narrative.collision_observed == "yes"
    def has_video(call):
        return any(p["type"] == "file" for p in call["messages"][0]["content"])

    part_calls = [c for c in fake.calls if has_video(c)]
    merge_calls = [c for c in fake.calls if not has_video(c)]
    assert len(part_calls) == 2 and len(merge_calls) == 1
    # each part request carries exactly one video
    for call in part_calls:
        assert sum(1 for p in call["messages"][0]["content"] if p["type"] == "file") == 1
    # the merge sees part times already on the window timeline (second part shifted by 24 s)
    merge_content = merge_calls[0]["messages"][0]["content"]
    assert isinstance(merge_content, list) and merge_content[0]["type"] == "text"
    merge_text = merge_content[0]["text"]
    observations = json.loads(merge_text.split("## Observations by part\n", 1)[1].split("\n\n## Output", 1)[0])
    assert observations[1]["claims"][0]["when_start_s"] == 25.0
    assert observations[1]["claims"][0]["evidence_frames_s"] == [25.5]


def test_failed_merge_falls_back_to_combining_parts(tmp_path):
    from types import SimpleNamespace

    from app.llm.backends import GeminiBackend

    fake = _ByRequest(_PART_REPLY, RuntimeError("gateway down"))
    backend = GeminiBackend("https://aicredits.in/v1", "k", "m", max_frames=3)
    backend._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))

    narrative = backend.reason(
        "unused.mp4", "{}", event_window={"center_s": 10.0},
        llm_video_parts=_parts(tmp_path, [(0.0, 20.0), (19.0, 40.0)]),
    )

    assert narrative.collision_observed == "no"
    assert [c.when_start_s for c in narrative.claims] == [1.0, 20.0]
    assert narrative.summary == "part at 1.0 s" and narrative.claims[1].how == "steady from 20.0 s"
    assert "didn't work" in narrative.notes[0] and narrative.text_on_window_time


def test_render_llm_parts_splits_a_window_too_big_for_one_request(tmp_path, monkeypatch):
    import app.preprocessing.cut as cut

    clip = tmp_path / "seg.mp4"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    rng = np.random.default_rng(0)
    for _ in range(300):  # 30 s of noise: compresses badly, so size tracks length
        out.write(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    out.release()

    single = cut.render_llm_parts(str(clip), tmp_path / "one")
    assert len(single) == 1
    whole = (tmp_path / "one" / "part_1.mp4").stat().st_size

    monkeypatch.setattr(cut, "LLM_VIDEO_MAX_BYTES", whole // 3)
    parts = cut.render_llm_parts(str(clip), tmp_path / "many")

    assert len(parts) >= 3
    assert parts[0].start_s == 0.0 and abs(parts[-1].end_s - 30.0) < 0.2
    for a, b in zip(parts, parts[1:]):
        assert b.start_s < a.end_s  # overlapping, no gaps
    for p in parts:
        assert (tmp_path / "many" / p.path.split("\\")[-1].split("/")[-1]).stat().st_size <= whole // 3


def test_fallback_combine_keeps_accident_part_summary_and_nearby_claims():
    from app.llm.backends import _combine
    from app.llm.schemas import EventClaim, InvestigationNarrative
    from app.preprocessing.cut import VideoPart

    def claim(t):
        return EventClaim(who="ego vehicle", what=f"at {t}", when_start_s=t, when_end_s=t + 1, where="w", how="h", confidence="medium")

    early = InvestigationNarrative(collision_observed="no", summary="lead-up traffic", claims=[claim(t) for t in range(0, 20, 2)])
    late = InvestigationNarrative(collision_observed="uncertain", summary="the accident part", claims=[claim(t) for t in (50, 55, 60, 65, 70)])

    out = _combine([(VideoPart("a", 0, 25), early), (VideoPart("b", 24, 75), late)], centre=60.0)

    assert out.collision_observed == "uncertain"
    assert "the accident part" in out.summary and "lead-up traffic" not in out.summary
    assert [c.when_start_s for c in out.claims] == [50, 55, 60, 65, 70]
