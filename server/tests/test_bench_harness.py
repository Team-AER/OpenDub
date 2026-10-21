"""Unit tests for the harness plumbing around the metric modules — CPU-only, no models.

Covers transcript normalisation, the judge endpoint selection, the /proc/meminfo sampler and the
model-backed TTS metrics' "dependency missing" paths.
"""
from __future__ import annotations

import builtins
import tempfile
from pathlib import Path

import pytest

from app.models import MediaInfo, PipelineConfig, Project, ProviderChoice, Segment, Speaker, Take
from bench.metrics import translate as translate_metric
from bench.metrics import tts as tts_metric
from bench.metrics.base import BenchCase, MetricContext
from bench.metrics.transcribe import _normalize
from bench.runner import _parse_meminfo


def test_normalize_strips_punctuation_and_case():
    assert _normalize("Hello, World!  It's 5 o'clock.") == "hello world it s 5 o clock"
    assert _normalize("こんにちは、世界。") == "こんにちは 世界"
    assert _normalize("") == ""


def test_parse_meminfo():
    text = "MemTotal:       127600812 kB\nMemFree:  1 kB\nMemAvailable:   122003108 kB\n"
    used = _parse_meminfo(text)
    assert round(used) == round((127600812 - 122003108) / 1024)
    assert _parse_meminfo("MemTotal: 10 kB\n") == 0.0
    assert _parse_meminfo("MemTotal: x kB\nMemAvailable: 1 kB\n") == 0.0


def _ctx(project: Project, target_lang: str = "en") -> MetricContext:
    tmp = Path(tempfile.mkdtemp())
    case = BenchCase(name="t", source=tmp / "s.mp4", source_lang="ja", target_lang=target_lang)
    return MetricContext(project=project, project_dir=tmp, case=case)


def test_judge_endpoint_prefers_env(monkeypatch):
    monkeypatch.setenv("OPENDUB_BENCH_JUDGE_BASE_URL", "http://judge.test/v1/")
    monkeypatch.setenv("OPENDUB_BENCH_JUDGE_MODEL", "judge-model")
    monkeypatch.setenv("OPENDUB_BENCH_JUDGE_API_KEY", "k")
    ctx = _ctx(Project(name="t"))
    base_url, model, key, note = translate_metric._judge_endpoint(ctx)
    assert (base_url, model, key) == ("http://judge.test/v1", "judge-model", "k")
    assert "pinned" in note


def test_judge_endpoint_flags_self_judge(monkeypatch):
    monkeypatch.delenv("OPENDUB_BENCH_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENDUB_BENCH_JUDGE_MODEL", raising=False)
    monkeypatch.setattr(
        translate_metric.config, "provider_options",
        lambda pid: {"base_url": "http://ollama/v1", "model": "m1", "api_key": ""},
    )
    same = Project(name="t", pipeline=PipelineConfig(
        translation=ProviderChoice(provider_id="translation.openai_compatible")))
    _, _, _, note = translate_metric._judge_endpoint(_ctx(same))
    assert note.startswith("SELF-JUDGE")

    other = Project(name="t", pipeline=PipelineConfig(
        translation=ProviderChoice(provider_id="translation.mock")))
    _, _, _, note = translate_metric._judge_endpoint(_ctx(other))
    assert not note.startswith("SELF-JUDGE")


def test_judge_endpoint_none_when_unconfigured(monkeypatch):
    monkeypatch.delenv("OPENDUB_BENCH_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENDUB_BENCH_JUDGE_MODEL", raising=False)
    monkeypatch.setattr(translate_metric.config, "provider_options", lambda pid: {})
    assert translate_metric._judge_endpoint(_ctx(Project(name="t"))) is None


def test_judge_prompt_names_target_language():
    assert "Hindi translation" in translate_metric._JUDGE_SYSTEM.format(
        lang=translate_metric._lang_name("hi"))
    assert translate_metric._lang_name("xx") == "xx"


def _project_with_take(tmp: Path) -> Project:
    from tests.test_bench_metrics import _write_wav

    take = Take(path="audio/segments/s1/take_1.wav", rate_factor=1.0)
    _write_wav(tmp / take.path, 1.0, 300.0, amp=0.5)
    _write_wav(tmp / "speakers/spk_1/reference.wav", 1.0, 200.0, amp=0.5)
    spk = Speaker(id="spk_1", name="A", color="#000000", reference_path="speakers/spk_1/reference.wav")
    seg = Segment(start=0, end=2, translated_text="hello there", takes=[take],
                  active_take_id=take.id, speaker_id="spk_1")
    return Project(name="t", media=MediaInfo(duration=4.0), speakers=[spk], segments=[seg])


@pytest.mark.asyncio
async def test_tts_model_metrics_report_missing_deps(monkeypatch):
    """With faster-whisper / speechbrain unimportable, both metrics are null with a reason."""
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name.split(".")[0] in ("faster_whisper", "speechbrain"):
            raise ImportError(name=name.split(".")[0])
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        ctx = MetricContext(project=_project_with_take(tmp), project_dir=tmp,
                            case=BenchCase(name="t", source=tmp / "s.mp4", target_lang="en"))
        metrics = {m.name: m for m in await tts_metric.score(ctx)}
    assert metrics["tts.degenerate_take_rate"].value == 0.0
    assert metrics["tts.round_trip_wer"].value is None
    assert "faster_whisper not installed" in metrics["tts.round_trip_wer"].note
    assert metrics["tts.speaker_similarity"].value is None
    assert "speechbrain not installed" in metrics["tts.speaker_similarity"].note


@pytest.mark.asyncio
async def test_tts_speaker_similarity_needs_reference():
    """No speaker reference clip → similarity is skipped before any model is loaded."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = _project_with_take(tmp)
        project.speakers[0].reference_path = None
        ctx = MetricContext(project=project, project_dir=tmp,
                            case=BenchCase(name="t", source=tmp / "s.mp4", target_lang="en"))
        m = await tts_metric._speaker_similarity(ctx, [(project.segments[0],
                                                        project.segments[0].active_take())])
    assert m.value is None and "no speaker reference" in m.note
