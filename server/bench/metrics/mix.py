"""Mix loudness and same-window stem measurements.

Lead-ins can contain music/effects, so their level is reported as signal, never noise.
"""
from __future__ import annotations

import json
import math

from app.media import ffmpeg
from app.pipeline.audio import Span, merge_spans, song_keep_spans
import wave
from app.pipeline.quality import audio_stats, window_rms

from .base import Metric, MetricContext, missing

_TARGET_LUFS = -16.0


def _gain_metadata(ctx: MetricContext) -> dict | None:
    """Read persisted mix gains when a pipeline version reports both contributions."""
    path = ctx.path('quality/mix_levels.json')
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            return None
        float(data['vocal_gain_db'])
        float(data['background_gain_db'])
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


async def _levels(ctx: MetricContext) -> list[Metric]:
    dub_mix = ctx.path('audio/dub_mix.wav')
    stats = audio_stats(dub_mix)
    if stats['status'] != 'ok':
        reason = 'not found' if stats['status'] == 'missing' else 'unreadable'
        return [missing('mix.integrated_lufs', f"dub_mix.wav {reason}: {stats['reason']}")]

    out = [Metric('mix.sample_peak', round(stats['peak_dbfs'], 2), 'dBFS', 'free',
                  higher_is_better=False,
                  note='PCM sample peak; inter-sample true peak requires oversampled measurement'),
           Metric('mix.clipping_fraction', round(stats['clipping_fraction'], 6), 'ratio', 'free',
                  higher_is_better=False, note='samples at or above -0.1 dBFS')]
    try:
        true_peak = await ffmpeg.measure_true_peak(dub_mix)
    except Exception:  # noqa: BLE001 - optional meter failure is explicitly unavailable
        true_peak = None
    out.append(Metric('mix.true_peak', true_peak, 'dBFS', 'free', higher_is_better=False,
                      note='ffmpeg ebur128 oversampled peak' if true_peak is not None else
                           'ffmpeg true-peak measurement unavailable'))
    gains = _gain_metadata(ctx)
    try:
        lufs = await ffmpeg.measure_loudness(dub_mix)
        target = float((gains or {}).get('target_lufs', _TARGET_LUFS))
        out.extend([Metric('mix.integrated_lufs', round(lufs, 2), 'LUFS', 'free',
                           note=f'target {target} LUFS'),
                    Metric('mix.loudness_error', round(abs(lufs - target), 2), 'LU',
                           'free', higher_is_better=False)])
    except Exception as exc:  # noqa: BLE001 - ffmpeg failure is a missing measurement
        out.extend([missing('mix.integrated_lufs', f'loudness measurement failed: {exc}'),
                    missing('mix.loudness_error', f'loudness measurement failed: {exc}')])

    segs = sorted((s for s in ctx.project.segments if not s.skipped), key=lambda s: s.start)
    first_start = segs[0].start if segs else 0.0
    if first_start > 0.4:
        lead_rms = window_rms(dub_mix, 0, min(first_start - 0.1, first_start * 0.8))
        out.append(Metric('mix.lead_in_level', round(20 * math.log10(lead_rms), 2)
                          if lead_rms and lead_rms > 0 else -120.0 if lead_rms == 0 else None,
                          'dBFS', 'free', note='RMS of lead-in; may be intended music/effects'))
    else:
        out.append(missing('mix.lead_in_level', 'no lead-in before first dub', unit='dBFS'))
    out.append(missing('mix.lead_in_noise_floor',
                       'lead-in may contain intended music/effects; no isolated noise reference',
                       unit='dBFS'))

    vocal = ctx.path('audio/dub_vocals.wav')
    background = ctx.path('audio/background.wav')
    margins = []
    for segment in segs:
        if segment.end <= segment.start:
            continue
        vr = window_rms(vocal, segment.start, segment.end)
        br = window_rms(background, segment.start, segment.end)
        if vr is None or br is None or vr <= 0 or br <= 0:
            continue
        margin = 20 * math.log10(vr / br)
        if gains:
            margin += float(gains['vocal_gain_db']) - float(gains['background_gain_db'])
        margins.append(margin)
    if margins:
        name = 'mix.dialogue_bed_margin' if gains else 'mix.raw_stem_margin'
        out.append(Metric(name, round(sum(margins) / len(margins), 2), 'dB', 'free',
                          higher_is_better=True if gains else None,
                          note=('same-window static-gain estimate; limiting/ducking may alter balance' if gains else
                                'same-window raw stem RMS; final applied gains unavailable')))
    else:
        out.append(missing('mix.dialogue_bed_margin',
                           'no comparable dubbed vocal/background samples in speech windows', unit='dB'))
    if not gains:
        out.append(missing('mix.dialogue_bed_margin',
                           'applied stem gains unavailable; raw_stem_margin is descriptive', unit='dB'))
    return out


def _subtract(span: Span, holes: list[Span]) -> list[Span]:
    """Pieces of ``span`` not covered by ``holes`` (sorted, non-overlapping)."""
    a, b = span
    pieces: list[Span] = []
    for h0, h1 in holes:
        if h0 >= b:
            break
        if h1 <= a:
            continue
        if h0 > a:
            pieces.append((a, h0))
        a = max(a, h1)
    if b > a:
        pieces.append((a, b))
    return pieces


def _peak_dbfs(path, start_s: float, end_s: float) -> float | None:
    """Peak level (dBFS) of a wav window [start_s, end_s). None if the file is unreadable."""
    import audioop  # stdlib; deprecation is fine for an internal bench tool
    import math

    try:
        with wave.open(str(path)) as w:
            sr, width = w.getframerate(), w.getsampwidth()
            w.setpos(min(int(start_s * sr), w.getnframes()))
            n = max(0, int((end_s - start_s) * sr))
            frames = w.readframes(n)
    except (wave.Error, OSError, EOFError):
        return None
    if not frames:
        return -math.inf
    peak = audioop.max(frames, width)
    full = float(1 << (8 * width - 1))
    return 20 * math.log10(peak / full) if peak else -math.inf


async def score(ctx: MetricContext) -> list[Metric]:
    out = await _levels(ctx)
    if any(m.name == "mix.dialogue_bed_margin" and m.value is not None for m in out):
        return out
    dub_mix = ctx.path("audio/dub_mix.wav")
    if not dub_mix.is_file():
        return out
    project = ctx.project
    out = [m for m in out if m.name != "mix.dialogue_bed_margin"]
    holes = merge_spans(song_keep_spans(project) + list(project.untranscribed_vocal_spans))
    segs = sorted((s for s in project.segments if not project.keeps_original(s)),
                  key=lambda s: s.start)
    # 3. Dialogue-vs-bed margin: dubbed-mix peak inside speech slots minus peak outside them.
    #    Positive → dialogue rides above the background bed; near-zero/negative → buried.
    in_peaks, out_peaks = [], []
    duration = ctx.project.media.duration if ctx.project.media else 0.0
    cursor = 0.0
    for s in segs:
        for a, b in _subtract((cursor, s.start), holes):
            gap = _peak_dbfs(dub_mix, a, b) if b - a > 0.3 else None
            if gap is not None and gap != -float("inf"):
                out_peaks.append(gap)
        if not any(h0 < s.end and s.start < h1 for h0, h1 in holes):
            sp = _peak_dbfs(dub_mix, s.start, s.end)
            if sp is not None and sp != -float("inf"):
                in_peaks.append(sp)
        cursor = s.end
    for a, b in _subtract((cursor, duration), holes):
        if b - a > 0.3:
            tail = _peak_dbfs(dub_mix, a, b)
            if tail is not None and tail != -float("inf"):
                out_peaks.append(tail)

    if in_peaks and out_peaks:
        margin = sum(in_peaks) / len(in_peaks) - sum(out_peaks) / len(out_peaks)
        out.append(
            Metric(
                "mix.dialogue_bed_margin", round(margin, 1), "dB", "free", higher_is_better=True,
                note="mean speech-slot peak minus mean non-speech peak"
                     + ("; song spans excluded" if holes else ""),
            )
        )
    else:
        out.append(missing("mix.dialogue_bed_margin", "not enough speech/non-speech regions"))

    return out
