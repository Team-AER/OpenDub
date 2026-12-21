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
import os
import json
from app.pipeline.quality import audio_stats
from pathlib import Path

from app.models import Segment, Take
from app.pipeline.audio import MIN_RATE

from .base import Metric, MetricContext, missing
from .transcribe import _normalize

_DEGENERATE_MAX_DUR = 0.25  # seconds
_DEGENERATE_MIN_PEAK = -50.0  # dBFS
_STRICT_MAX_RATE = 1.15
# Languages written without word spaces: WER is meaningless, score characters instead.
_CHAR_LANGS = {"ja", "zh", "th", "km", "lo", "my"}
_ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"  # or a local dir via OPENDUB_BENCH_ECAPA_SOURCE
_ECAPA_SR = 16000


async def score(ctx: MetricContext) -> list[Metric]:
    segs = [s for s in ctx.project.segments if s.translated_text.strip() and not ctx.project.keeps_original(s)]
    if not segs:
        return [missing('tts.degenerate_take_rate', 'no translated segments to synthesize')]

    healthy = []
    degenerate = missing_count = unreadable_count = clamped = 0
    wers, cers, similarities, deliveries = [], [], [], []
    for segment in segs:
        take = segment.active_take()
        if take is None:
            missing_count += 1
            degenerate += 1
            continue
        stats = audio_stats(ctx.path(take.path))
        if stats['status'] != 'ok':
            degenerate += 1
            if stats['status'] == 'missing':
                missing_count += 1
            else:
                unreadable_count += 1
            continue
        if (stats['duration_s'] < _DEGENERATE_MAX_DUR or
                stats['peak_dbfs'] < _DEGENERATE_MIN_PEAK):
            degenerate += 1
        else:
            healthy.append((segment, take))
        if take.rate_factor <= MIN_RATE + 1e-3 or take.rate_factor >= _STRICT_MAX_RATE - 1e-3:
            clamped += 1
        report_path = ctx.path(f'quality/segments/{segment.id}.json')
        try:
            report = json.loads(report_path.read_text())
        except (OSError, ValueError):
            report = {}
        synthesis = report.get('synthesis') or {}
        fitted = report.get('fitted') or {}
        if fitted.get('take_id') is not None and fitted['take_id'] != take.id:
            fitted = {}
        if synthesis.get('take_id') is not None and synthesis['take_id'] != take.id:
            synthesis = {}
        verification = (fitted.get('verification') or
                        (synthesis.get('attempts') or [{}])[-1].get('verification') or {})
        if verification.get('status') == 'ok':
            if isinstance(verification.get('wer'), (int, float)):
                wers.append(verification['wer'])
            if isinstance(verification.get('cer'), (int, float)):
                cers.append(verification['cer'])
        similarity = synthesis.get('speaker_similarity') or {}
        if similarity.get('status') == 'ok' and isinstance(similarity.get('cosine'), (int, float)):
            similarities.append(similarity['cosine'])
        delivery = fitted.get('delivery') or synthesis.get('delivery') or {}
        if delivery.get('status') == 'measured' and isinstance(delivery.get('score'), (int, float)):
            deliveries.append(delivery['score'])

    count = len(segs)
    results = [
        Metric('tts.degenerate_take_rate', round(degenerate / count, 3), 'ratio', 'free',
               higher_is_better=False,
               note=f'{degenerate}/{count} degenerate, missing, or unreadable takes'),
        Metric('tts.missing_take_count', missing_count, 'count', 'free', higher_is_better=False),
        Metric('tts.unreadable_take_count', unreadable_count, 'count', 'free',
               higher_is_better=False),
        Metric('tts.duration_clamp_rate', round(clamped / count, 3), 'ratio', 'free',
               higher_is_better=False,
               note=f'{clamped}/{count} takes at the timing limits'),
        Metric('tts.round_trip_wer', round(sum(wers) / len(wers), 3) if wers else None,
               'ratio', 'free', higher_is_better=False,
               note=f'{len(wers)}/{count} takes verified by configured ASR'),
        Metric('tts.round_trip_cer', round(sum(cers) / len(cers), 3) if cers else None,
               'ratio', 'free', higher_is_better=False,
               note=f'{len(cers)}/{count} takes verified by configured ASR'),
        Metric('tts.verification_coverage', round(len(wers) / count, 3), 'ratio', 'free',
               higher_is_better=True, note='fraction of expected takes with numeric ASR WER'),
        Metric('tts.speaker_similarity', round(sum(similarities) / len(similarities), 3)
               if similarities else None, 'cosine', 'free', higher_is_better=True,
               note=f'{len(similarities)}/{count} takes verified by configured embedder'),
        Metric('tts.speaker_coverage', round(len(similarities) / count, 3), 'ratio', 'free',
               higher_is_better=True, note='fraction of expected takes with measured identity'),
        Metric('tts.delivery_score', round(sum(deliveries) / len(deliveries), 3)
               if deliveries else None, 'ratio', 'free', higher_is_better=True,
               note=f'{len(deliveries)}/{count} acoustic delivery comparisons; heuristic only'),
        Metric('tts.delivery_coverage', round(len(deliveries) / count, 3), 'ratio', 'free',
               higher_is_better=True),
    ]
    by_name = {metric.name: metric for metric in results}
    if healthy and not wers:
        by_name["tts.round_trip_wer"] = await _round_trip_wer(ctx, healthy)
    if healthy and not similarities:
        by_name["tts.speaker_similarity"] = await _speaker_similarity(ctx, healthy)
    return list(by_name.values())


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

    try:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError as e:
        return missing(name, f"{e.name} not installed (bench-ml extra)", unit="cosine")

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
