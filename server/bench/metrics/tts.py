"""TTS-stage metrics — reference-free.

The most valuable one is degenerate_take_rate: it flags silent/near-empty takes (exactly the
sung-reference F5-TTS failure we hit, a 0.04s -90 dB clip). round_trip_wer re-transcribes each
active take with faster-whisper and compares to its translated_text — a proxy for intelligibility
that needs no ground truth. speaker_similarity embeds each take and its speaker's reference clip
with ECAPA-TDNN (speechbrain) and reports the mean cosine.

Both model-backed metrics are lazy: without the ``bench-ml`` extra they report null with a reason.
The re-transcription model is independent of the project's transcribe stage and can be pinned with
``OPENDUB_BENCH_ASR_MODEL`` (default ``large-v3-turbo``); the ECAPA weights come from the Hugging
Face hub unless ``OPENDUB_BENCH_ECAPA_SOURCE`` points at a local directory.
"""
from __future__ import annotations

import asyncio
import math
import os
import wave
from pathlib import Path

from app.models import Segment, Take
from app.pipeline.audio import MAX_RATE, MIN_RATE

from .base import Metric, MetricContext, missing
from .transcribe import _normalize

_DEGENERATE_MAX_DUR = 0.25  # seconds
_DEGENERATE_MIN_PEAK = -50.0  # dBFS
_RATE_CLAMP = (MIN_RATE, MAX_RATE)  # mix-stage atempo clamp; a take pinned to a bound didn't fit
# Languages written without word spaces: WER is meaningless, score characters instead.
_CHAR_LANGS = {"ja", "zh", "th", "km", "lo", "my"}
_ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"  # or a local dir via OPENDUB_BENCH_ECAPA_SOURCE
_ECAPA_SR = 16000


def _take_stats(path) -> tuple[float, float] | None:
    """(duration_s, peak_dbfs) for a wav, or None if unreadable."""
    import audioop

    try:
        with wave.open(str(path)) as w:
            sr, width, n = w.getframerate(), w.getsampwidth(), w.getnframes()
            frames = w.readframes(n)
    except (wave.Error, OSError, EOFError):
        return None
    dur = n / sr if sr else 0.0
    if not frames:
        return dur, -math.inf
    peak = audioop.max(frames, width)
    full = float(1 << (8 * width - 1))
    return dur, (20 * math.log10(peak / full) if peak else -math.inf)


async def score(ctx: MetricContext) -> list[Metric]:
    segs = ctx.project.segments
    with_text = [s for s in segs if s.translated_text.strip()]
    if not with_text:
        return [missing("tts.degenerate_take_rate", "no translated segments to synthesize")]

    degenerate = 0
    counted = 0
    clamped = 0
    healthy: list[tuple[Segment, Take]] = []  # takes worth re-transcribing / embedding
    for s in with_text:
        take = s.active_take()
        if take is None:
            degenerate += 1  # a line that should speak but has no active take
            counted += 1
            continue
        stats = _take_stats(ctx.path(take.path))
        if stats is None:
            continue
        counted += 1
        dur, peak = stats
        if dur < _DEGENERATE_MAX_DUR or peak < _DEGENERATE_MIN_PEAK:
            degenerate += 1
        else:
            healthy.append((s, take))
        if take.rate_factor <= _RATE_CLAMP[0] + 1e-3 or take.rate_factor >= _RATE_CLAMP[1] - 1e-3:
            clamped += 1

    out = [
        Metric(
            "tts.degenerate_take_rate",
            round(degenerate / counted, 3) if counted else None, "ratio", "free",
            higher_is_better=False,
            note=f"{degenerate}/{counted} takes silent (<{_DEGENERATE_MAX_DUR}s or "
                 f"<{_DEGENERATE_MIN_PEAK}dBFS) or missing",
        ),
        Metric(
            "tts.duration_clamp_rate",
            round(clamped / counted, 3) if counted else None, "ratio", "free",
            higher_is_better=False,
            note=f"{clamped}/{counted} takes pinned to the {_RATE_CLAMP} atempo clamp "
                 "(spoken length far from slot)",
        ),
    ]
    if not healthy:
        out.append(missing("tts.round_trip_wer", "no healthy takes to re-transcribe", unit="ratio"))
        out.append(missing("tts.speaker_similarity", "no healthy takes to embed", unit="cosine"))
        return out
    out.append(await _round_trip_wer(ctx, healthy))
    out.append(await _speaker_similarity(ctx, healthy))
    return out


# ---------------------------------------------------------------------------------------------
# round-trip intelligibility
# ---------------------------------------------------------------------------------------------

def _asr_model_name() -> str:
    return os.environ.get("OPENDUB_BENCH_ASR_MODEL", "large-v3-turbo")


async def _round_trip_wer(ctx: MetricContext, takes: list[tuple[Segment, Take]]) -> Metric:
    name = "tts.round_trip_wer"
    try:
        import jiwer
        from faster_whisper import WhisperModel
    except ImportError as e:
        return missing(name, f"{e.name} not installed (bench-ml extra)", unit="ratio")

    lang = ctx.case.target_lang
    model_name = _asr_model_name()

    def _run() -> list[str]:
        try:  # the app's provider works around CUDA 12/13 library mismatches; reuse it
            from app.providers.asr.faster_whisper import _preload_cuda_libs
            _preload_cuda_libs()
        except Exception:
            pass
        model = WhisperModel(model_name, device="auto", compute_type="auto")
        hyps = []
        for _seg, take in takes:
            segments, _info = model.transcribe(
                str(ctx.path(take.path)), language=None if lang == "auto" else lang,
                beam_size=5, vad_filter=False,
            )
            hyps.append(" ".join(s.text for s in segments))
        return hyps

    try:
        hyps = await asyncio.to_thread(_run)
    except Exception as e:  # model load / CUDA failure — report, never crash the bench
        return missing(name, f"re-transcription failed: {str(e)[:80]}", unit="ratio")

    refs = [_normalize(seg.translated_text) for seg, _ in takes]
    hyps = [_normalize(h) for h in hyps]
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return missing(name, "no non-empty translations to compare", unit="ratio")
    refs, hyps = (list(x) for x in zip(*pairs))
    if lang in _CHAR_LANGS:
        value, kind = jiwer.cer(refs, hyps), "CER"
    else:
        value, kind = jiwer.wer(refs, hyps), "WER"
    return Metric(name, round(value, 3), "ratio", "free", higher_is_better=False,
                  note=f"{kind} of faster-whisper {model_name} ({lang}) re-transcription vs "
                       f"translated_text, n={len(refs)} takes")


# ---------------------------------------------------------------------------------------------
# speaker similarity
# ---------------------------------------------------------------------------------------------

def _load_mono_16k(path: Path):
    """Read a wav with soundfile and return a float32 torch tensor [1, T] at 16 kHz."""
    import soundfile as sf
    import torch
    import torchaudio.functional as F

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T).mean(dim=0, keepdim=True)
    if sr != _ECAPA_SR:
        wav = F.resample(wav, sr, _ECAPA_SR)
    return wav


async def _speaker_similarity(ctx: MetricContext, takes: list[tuple[Segment, Take]]) -> Metric:
    name = "tts.speaker_similarity"
    try:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError as e:
        return missing(name, f"{e.name} not installed (bench-ml extra)", unit="cosine")

    speakers = {sp.id: sp for sp in ctx.project.speakers}
    pairs: list[tuple[Path, Path]] = []
    for seg, take in takes:
        sp = speakers.get(seg.speaker_id or "")
        if sp is None or not sp.reference_path:
            continue
        ref = ctx.path(sp.reference_path)
        if ref.exists():
            pairs.append((ctx.path(take.path), ref))
    if not pairs:
        return missing(name, "no speaker reference clips to compare against", unit="cosine")

    def _run() -> list[float]:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        source = os.environ.get("OPENDUB_BENCH_ECAPA_SOURCE", _ECAPA_SOURCE)
        enc = EncoderClassifier.from_hparams(source=source, run_opts={"device": device})
        cache: dict[Path, torch.Tensor] = {}

        def embed(p: Path) -> torch.Tensor:
            if p not in cache:
                with torch.no_grad():
                    e = enc.encode_batch(_load_mono_16k(p).to(device))
                cache[p] = e.reshape(-1).float().cpu()
            return cache[p]

        return [float(torch.nn.functional.cosine_similarity(embed(t), embed(r), dim=0))
                for t, r in pairs]

    try:
        sims = await asyncio.to_thread(_run)
    except Exception as e:
        return missing(name, f"embedding failed: {str(e)[:80]}", unit="cosine")
    return Metric(name, round(sum(sims) / len(sims), 3), "cosine", "free", higher_is_better=True,
                  note=f"mean ECAPA-TDNN cosine between each take and its speaker's reference "
                       f"clip, n={len(sims)} takes (min {min(sims):.2f})")
