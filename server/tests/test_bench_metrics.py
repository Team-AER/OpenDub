"""Unit tests for the benchmark metric modules — CPU-only, synthetic fixtures, no GPU/network.

Each test builds a minimal Project + on-disk wavs and asserts the metric module returns the
expected named metrics and that the reference-free ones produce numbers (not None).
"""
from __future__ import annotations

import json
import math
import struct
import tempfile
import wave
from pathlib import Path

import pytest

from app.models import MediaInfo, Project, Segment, SongRegion, Take
from bench.cases import BenchCase
from bench.metrics import mix as mix_metric
from bench.metrics import songs as songs_metric
from bench.metrics import transcribe as transcribe_metric
from bench.metrics import translate as translate_metric
from bench.metrics import tts as tts_metric
from bench.metrics.base import BenchCase as BC
from bench.metrics.base import MetricContext


def _write_wav(path: Path, seconds: float, freq: float, amp: float = 0.3, sr: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(amp * 32767 * math.sin(2 * math.pi * freq * i / sr)) if freq else 0
            frames += struct.pack("<hh", v, v)
        w.writeframes(bytes(frames))


def _write_wav_pieces(path: Path, seconds: float, base: tuple[float, float],
                      pieces: list[tuple[float, float, float, float]], sr: int = 48000) -> None:
    """Stereo s16 wav: `base` = (freq, amp) everywhere except inside each
    (start, end, freq, amp) piece."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            t = i / sr
            freq, amp = base
            for start, end, f, a in pieces:
                if start <= t < end:
                    freq, amp = f, a
            v = int(amp * 32767 * math.sin(2 * math.pi * freq * i / sr)) if freq else 0
            frames += struct.pack("<hh", v, v)
        w.writeframes(bytes(frames))


def _names(metrics) -> set[str]:
    return {m.name for m in metrics}


def _by_name(metrics, name):
    return next(m for m in metrics if m.name == name)


def _ctx(tmp: Path, project: Project, case: BenchCase | None = None) -> MetricContext:
    case = case or BC(name="t", source=tmp / "source.mp4", source_lang="ja")
    return MetricContext(project=project, project_dir=tmp, case=case)


def _project(segments, media_dur=16.0, stages=None, **extra) -> Project:
    return Project(
        name="t", media=MediaInfo(duration=media_dur),
        stages=stages or {}, segments=segments, **extra,
    )


def _song_project(media_dur: float = 8.0) -> Project:
    """keep_original project: a spoken line, a song region [2,6) holding a kept sung line, and a
    spoken line after it. song_keep_spans → [(2.0, 6.0)]."""
    return _project(
        [
            Segment(start=0.5, end=1.5, source_text="a", translated_text="hi"),
            Segment(start=3.0, end=4.0, source_text="la", song_override=True),
            Segment(start=6.5, end=7.5, source_text="b", translated_text="bye"),
        ],
        media_dur=media_dur, song_mode="keep_original",
        song_regions=[SongRegion(start=2.0, end=6.0, source="manual")],
    )


@pytest.mark.asyncio
async def test_songs_vocal_correlation_preserved_vs_karaoke():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = _song_project()
        _write_wav(tmp / "audio/vocals.wav", 8.0, 440.0, amp=0.5)
        # preserved: the mix carries the (attenuated) vocals tone through the song region
        _write_wav(tmp / "audio/dub_mix.wav", 8.0, 440.0, amp=0.2)
        metrics = await songs_metric.score(_ctx(tmp, project))
        assert _by_name(metrics, "songs.kept_seconds").value == 4.0
        corr = _by_name(metrics, "songs.vocal_correlation")
        assert corr.provenance == "free" and corr.higher_is_better is True
        assert corr.value is not None and corr.value > 0.9
        # GT metrics are placeholders without ref_songs.jsonl
        assert _by_name(metrics, "songs.region_iou").value is None
        assert _by_name(metrics, "songs.sung_lines_dubbed").value is None

        # karaoke: the mix has only an unrelated bed tone where the vocals should be
        _write_wav(tmp / "audio/dub_mix.wav", 8.0, 330.0, amp=0.2)
        metrics = await songs_metric.score(_ctx(tmp, project))
        corr = _by_name(metrics, "songs.vocal_correlation")
        assert corr.value is not None and abs(corr.value) < 0.1


@pytest.mark.asyncio
async def test_songs_ground_truth_iou_and_sung_lines_dubbed():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = _song_project()  # keep spans [(2,6)], dubbed lines at 0.5-1.5 and 6.5-7.5
        ref = tmp / "ref_songs.jsonl"
        # [2,4) ∪ [5,8) (end clamped to the 8 s media) → inter 3 s, union 6 s
        ref.write_text('{"start": 2.0, "end": 4.0}\n{"start": 5.0, "end": 9999}\n')
        case = BC(name="t", source=tmp / "s.mp4", source_lang="ja", song_mode="keep_original",
                  ref_songs=ref)
        metrics = await songs_metric.score(_ctx(tmp, project, case))
        iou = _by_name(metrics, "songs.region_iou")
        assert iou.provenance == "gt" and iou.value == pytest.approx(0.5, abs=0.01)
        dubbed = _by_name(metrics, "songs.sung_lines_dubbed")
        assert dubbed.provenance == "gt" and dubbed.higher_is_better is False
        assert dubbed.value == 1  # the 6.5-7.5 spoken line sits inside the [5,8) song span
        # no audio on disk → correlation is a placeholder, not a crash
        assert _by_name(metrics, "songs.vocal_correlation").value is None


@pytest.mark.asyncio
async def test_songs_dub_mode_reports_placeholders():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = _project([Segment(start=0.5, end=1.5, song_override=True)], media_dur=8.0)
        assert project.song_mode == "dub"
        metrics = await songs_metric.score(_ctx(tmp, project))
        assert _names(metrics) == {"songs.kept_seconds", "songs.vocal_correlation",
                                   "songs.region_iou", "songs.sung_lines_dubbed"}
        assert all(m.value is None and m.note == "song mode is 'dub'" for m in metrics)
        assert {m.provenance for m in metrics} == {"free", "gt"}


@pytest.mark.asyncio
async def test_mix_dialogue_bed_margin_ignores_kept_song_spans():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        spoken = [Segment(start=1.0, end=2.0, source_text="a", translated_text="hi"),
                  Segment(start=7.0, end=8.0, source_text="b", translated_text="bye")]
        speech = [(1.0, 2.0, 300.0, 0.5), (7.0, 8.0, 300.0, 0.5)]
        # baseline: quiet bed everywhere outside the two dubbed lines
        _write_wav_pieces(tmp / "audio/dub_mix.wav", 9.0, (200.0, 0.05), speech)
        base = await mix_metric.score(_ctx(tmp, _project(spoken, media_dur=9.0)))
        baseline = _by_name(base, "mix.dialogue_bed_margin")
        assert baseline.value is not None and baseline.value > 15
        assert "song spans excluded" not in baseline.note

        # a loud kept song in the gap between the lines; the kept sung line sits inside it
        _write_wav_pieces(tmp / "audio/dub_mix.wav", 9.0, (200.0, 0.05),
                          speech + [(3.5, 5.5, 440.0, 0.9)])
        song = _project(
            spoken + [Segment(start=4.0, end=5.0, source_text="la", song_override=True)],
            media_dur=9.0, song_mode="keep_original",
            song_regions=[SongRegion(start=3.5, end=5.5, source="manual")],
        )
        got = _by_name(await mix_metric.score(_ctx(tmp, song)), "mix.dialogue_bed_margin")
        assert got.value == pytest.approx(baseline.value, abs=0.5)
        assert "song spans excluded" in got.note

        # sanity: the same loud region counts as bed in dub mode and collapses the margin
        naive = _by_name(await mix_metric.score(_ctx(tmp, _project(spoken, media_dur=9.0))),
                         "mix.dialogue_bed_margin")
        assert naive.value is not None and naive.value < baseline.value - 5


@pytest.mark.asyncio
async def test_mix_metrics_on_healthy_and_silent_lead_in():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # 6s tone file with a silent lead-in. First segment starts at 3.0s, so the metric's
        # lead-in window is [0, min(2.9, 2.4)] = [0, 2.4] — zero past that to keep it silent.
        _write_wav(tmp / "audio/dub_mix.wav", 6.0, 220.0, amp=0.5)
        _zero_head(tmp / "audio/dub_mix.wav", 2.9)

        seg = Segment(start=3.0, end=5.0, source_text="x", translated_text="hi")
        ctx = _ctx(tmp, _project([seg], media_dur=6.0))
        metrics = await mix_metric.score(ctx)
        names = _names(metrics)
        assert "mix.integrated_lufs" in names
        assert "mix.loudness_error" in names
        assert "mix.lead_in_level" in names
        # lead-in is truly silent here, but the metric makes no general noise assumption.
        floor = _by_name(metrics, "mix.lead_in_level").value
        assert floor is not None and floor < -40
        assert _by_name(metrics, "mix.lead_in_noise_floor").value is None


@pytest.mark.asyncio
async def test_mix_missing_file_reports_null():
    with tempfile.TemporaryDirectory() as d:
        ctx = _ctx(Path(d), _project([Segment(start=0, end=1)], media_dur=6.0))
        metrics = await mix_metric.score(ctx)
        assert metrics[0].value is None
        assert "not found" in metrics[0].note


@pytest.mark.asyncio
async def test_tts_flags_degenerate_take():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # good take (1s tone) and a degenerate take (0.04s silence)
        good = Take(path="audio/segments/s1/take_1.wav", rate_factor=1.0)
        bad = Take(path="audio/segments/s2/take_1.wav", rate_factor=1.15)
        _write_wav(tmp / good.path, 1.0, 300.0, amp=0.5)
        _write_wav(tmp / bad.path, 0.04, 0.0)
        s1 = Segment(start=0, end=2, translated_text="hello", takes=[good], active_take_id=good.id)
        s2 = Segment(start=3, end=8, translated_text="world", takes=[bad], active_take_id=bad.id)
        ctx = _ctx(tmp, _project([s1, s2]))
        metrics = await tts_metric.score(ctx)
        dr = _by_name(metrics, "tts.degenerate_take_rate")
        assert dr.value == 0.5  # one of two takes degenerate
        cr = _by_name(metrics, "tts.duration_clamp_rate")
        assert cr.value == 0.5  # bad take's 0.6 is past the 0.8 clamp


@pytest.mark.asyncio
async def test_transcribe_free_metrics_and_wer_with_gt():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        segs = [Segment(start=0, end=2, source_text="hello world"),
                Segment(start=3, end=5, source_text="good morning")]
        # ground-truth transcript with one word wrong
        ref = tmp / "ref_transcript.jsonl"
        ref.write_text('{"start":0,"end":2,"text":"hello world"}\n'
                       '{"start":3,"end":5,"text":"good evening"}\n')
        case = BC(name="t", source=tmp / "s.mp4", source_lang="en", ref_transcript=ref)
        ctx = _ctx(tmp, _project(segs), case)
        metrics = await transcribe_metric.score(ctx)
        names = _names(metrics)
        assert "transcribe.speech_coverage" in names
        assert "transcribe.segments_per_min" in names
        wer = _by_name(metrics, "transcribe.wer")
        assert wer.value is not None and 0 < wer.value < 1  # 1 of 4 words wrong → 0.25


@pytest.mark.asyncio
async def test_translate_budget_compliance():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # 2s slot → budget max(12, 36)=36 chars. One within, one way over.
        segs = [Segment(start=0, end=2, source_text="x", translated_text="short line"),
                Segment(start=3, end=5, source_text="y", translated_text="z" * 90)]
        # no ollama configured in test env → judge reports null, chrf null; budget still computes
        ctx = _ctx(tmp, _project(segs))
        metrics = await translate_metric.score(ctx)
        bc = _by_name(metrics, "translate.budget_compliance")
        assert bc.value == 0.5  # one of two within budget


def _zero_head(path: Path, seconds: float) -> None:
    """Zero the first `seconds` of a wav in place (make a silent lead-in)."""
    with wave.open(str(path), "rb") as r:
        params = r.getparams()
        frames = bytearray(r.readframes(r.getnframes()))
    head = int(seconds * params.framerate) * params.sampwidth * params.nchannels
    for i in range(min(head, len(frames))):
        frames[i] = 0
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        w.writeframes(bytes(frames))


@pytest.mark.asyncio
async def test_missing_and_unreadable_takes_count_as_degenerate(tmp_path):
    missing_take = Take(path='audio/missing.wav')
    broken_take = Take(path='audio/broken.wav')
    (tmp_path / broken_take.path).parent.mkdir(parents=True)
    (tmp_path / broken_take.path).write_bytes(b'not a wav')
    segs = [Segment(start=0, end=1, translated_text='one', takes=[missing_take],
                    active_take_id=missing_take.id),
            Segment(start=2, end=3, translated_text='two', takes=[broken_take],
                    active_take_id=broken_take.id)]
    metrics = await tts_metric.score(_ctx(tmp_path, _project(segs)))
    assert _by_name(metrics, 'tts.degenerate_take_rate').value == 1.0
    assert _by_name(metrics, 'tts.missing_take_count').value == 1
    assert _by_name(metrics, 'tts.unreadable_take_count').value == 1


def test_regression_gate_fails_lost_metric_and_pipeline_error():
    from bench.report import regression_gate

    old = {'results': [{'case': 'sample', 'error': None, 'metrics': [
        {'name': 'tts.degenerate_take_rate', 'value': 0.1, 'higher_is_better': False}]}]}
    new = {'results': [{'case': 'sample', 'error': 'render failed', 'metrics': [
        {'name': 'tts.degenerate_take_rate', 'value': None, 'higher_is_better': False}]}]}
    failures = regression_gate(old, new)
    assert len(failures) == 2
    assert any('pipeline error' in failure for failure in failures)
    assert any('became unavailable' in failure for failure in failures)


@pytest.mark.asyncio
async def test_tts_benchmark_ignores_stale_fitted_verification(tmp_path):
    take = Take(path='audio/take.wav')
    _write_wav(tmp_path / take.path, 1.0, 300)
    seg = Segment(start=0, end=1, translated_text='hello', takes=[take], active_take_id=take.id)
    report = tmp_path / f'quality/segments/{seg.id}.json'
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({
        'synthesis': {'take_id': take.id, 'attempts': [
            {'verification': {'status': 'ok', 'wer': 0.5, 'cer': 0.25}}]},
        'fitted': {'take_id': 'old-take', 'verification': {
            'status': 'ok', 'wer': 0, 'cer': 0}},
    }))
    metrics = await tts_metric.score(_ctx(tmp_path, _project([seg])))
    assert _by_name(metrics, 'tts.round_trip_wer').value == 0.5
    assert _by_name(metrics, 'tts.verification_coverage').value == 1.0


def test_regression_gate_requires_metrics_in_new_cases():
    from bench.report import regression_gate

    old = {'results': []}
    new = {'results': [{'case': 'new', 'error': None, 'metrics': []}]}
    assert 'no metrics' in regression_gate(old, new)[0]
    new['results'][0]['metrics'] = [{'name': 'tts.verification_coverage', 'value': 0}]
    assert any('required metric unavailable' in failure for failure in
               regression_gate(old, new, required=['tts.round_trip_wer']))
