"""Delivery hints read from the source audio — "loud, animated", "soft, slow" — for the
translation and TTS requests of lines whose `emotion` nobody set by hand.

This is acoustics relative to the speaker's own norm, not emotion recognition: nothing here
tells joy from anger — the translator combines the hint with the words. Loudness comes from one
ffmpeg ebur128 pass over the vocal stem (momentary loudness at 10 Hz) and the speaking rate from
the transcript; pitch movement needs librosa (installed with the `tts` extra) and is skipped
without it.
"""
from __future__ import annotations

import asyncio
import statistics
from collections.abc import Callable
from pathlib import Path

from ..media import ffmpeg
from ..models import Segment

LOUD_DB = 3.0  # above the speaker's median line loudness → "loud"
SHOUT_DB = 6.0  # → "shouting"
SOFT_DB = -3.0  # → "soft"
WHISPER_DB = -6.0  # → "whispering"
ANIMATED_RATIO = 1.4  # pitch range vs the speaker's median → "animated"
FLAT_RATIO = 0.6  # → "flat"
FAST_RATIO = 1.3  # source characters per second vs the speaker's median → "fast"
SLOW_RATIO = 0.7  # → "slow"
MIN_SPEECH_FRAMES = 3  # 100 ms frames above the floor a line needs before it is measured


def segment_loudness(momentary: list[float], start: float, end: float) -> float | None:
    """Mean momentary loudness of the louder half of a line's frames (the spoken part; pauses
    and gaps fall below), or None for a line too short or quiet to measure."""
    i0, i1 = max(0, round(start * 10)), min(len(momentary), round(end * 10))
    frames = sorted(m for m in momentary[i0:i1] if m > ffmpeg.SILENCE_LUFS + 10)
    if len(frames) < MIN_SPEECH_FRAMES:
        return None
    top = frames[len(frames) // 2 :]
    return sum(top) / len(top)


def describe(
    loud_delta_db: float | None, pitch_ratio: float | None, rate_ratio: float | None
) -> str:
    """Words for how a line departs from its speaker's norm; "" when it doesn't."""
    parts: list[str] = []
    if loud_delta_db is not None:
        if loud_delta_db >= SHOUT_DB:
            parts.append("shouting")
        elif loud_delta_db >= LOUD_DB:
            parts.append("loud")
        elif loud_delta_db <= WHISPER_DB:
            parts.append("whispering")
        elif loud_delta_db <= SOFT_DB:
            parts.append("soft")
    if pitch_ratio is not None:
        if pitch_ratio >= ANIMATED_RATIO:
            parts.append("animated")
        elif pitch_ratio <= FLAT_RATIO:
            parts.append("flat")
    if rate_ratio is not None:
        if rate_ratio >= FAST_RATIO:
            parts.append("fast")
        elif rate_ratio <= SLOW_RATIO:
            parts.append("slow")
    return ", ".join(parts)


def _relative(
    values: dict[str, float | None],
    speaker_of: dict[str, str],
    diff: Callable[[float, float], float | None],
) -> dict[str, float | None]:
    """Each value compared (by `diff`) with the median of the same speaker's values."""
    by_speaker: dict[str, list[float]] = {}
    for sid, v in values.items():
        if v is not None:
            by_speaker.setdefault(speaker_of[sid], []).append(v)
    medians = {spk: statistics.median(vs) for spk, vs in by_speaker.items()}
    out: dict[str, float | None] = {}
    for sid, v in values.items():
        median = medians.get(speaker_of[sid])
        out[sid] = None if v is None or median is None else diff(v, median)
    return out


def _pitch_ranges(vocals: Path, segments: list[Segment]) -> dict[str, float | None]:
    """p90 - p10 of each line's f0 track in semitones (librosa.yin over the louder frames);
    {} without librosa/soundfile."""
    try:
        import librosa
        import numpy as np
        import soundfile as sf
    except ImportError:
        return {}
    out: dict[str, float | None] = {}
    with sf.SoundFile(str(vocals)) as f:
        sr = f.samplerate
        for s in segments:
            f.seek(min(f.frames, max(0, int(s.start * sr))))
            x = f.read(int(max(0.0, s.duration) * sr), dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if len(x) < sr // 4:
                out[s.id] = None
                continue
            y = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
            f0 = librosa.yin(y, fmin=70, fmax=600, sr=16000, frame_length=1024, hop_length=160)
            rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0]
            n = min(len(f0), len(rms))
            voiced = f0[:n][rms[:n] > rms[:n].max() * 0.2]  # yin has no voicing flag: gate on level
            if len(voiced) < 20:
                out[s.id] = None
                continue
            semitones = 12 * np.log2(voiced / np.median(voiced))
            out[s.id] = float(np.percentile(semitones, 90) - np.percentile(semitones, 10))
    return out


async def detect_delivery(vocals: Path, segments: list[Segment]) -> dict[str, str]:
    """Delivery hint per segment id ("" = nothing remarkable), from the separated vocal stem."""
    if not segments:
        return {}
    momentary = await ffmpeg.momentary_loudness(vocals)
    speaker_of = {s.id: s.speaker_id for s in segments}
    loud = {s.id: segment_loudness(momentary, s.start, s.end) for s in segments}
    rate: dict[str, float | None] = {
        s.id: len(s.source_text.strip()) / s.duration
        if s.duration > 0.3 and s.source_text.strip()
        else None
        for s in segments
    }
    pitch = await asyncio.to_thread(_pitch_ranges, vocals, segments)

    def ratio(v: float, median: float) -> float | None:
        return v / median if median > 0 else None

    loud_rel = _relative(loud, speaker_of, lambda v, m: v - m)
    pitch_rel = _relative(pitch, speaker_of, ratio) if pitch else {}
    rate_rel = _relative(rate, speaker_of, ratio)
    return {
        s.id: describe(loud_rel[s.id], pitch_rel.get(s.id), rate_rel[s.id]) for s in segments
    }
