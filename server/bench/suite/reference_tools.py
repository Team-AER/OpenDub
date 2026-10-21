"""Small callable utilities for SDK recipes and benchmark-only DSP baselines."""
from __future__ import annotations

import asyncio
from pathlib import Path


def atempo(audio: str, directory: str, target_duration: float) -> str:
    """Executed by the recipe adapter in a thread; score intelligibility independently."""
    from app.media import ffmpeg

    async def run():
        source = Path(audio)
        duration = await ffmpeg.wav_duration(source)
        if duration <= 0 or target_duration <= 0:
            raise ValueError("timing fit requires positive source and target durations")
        path = Path(directory) / "fitted.wav"
        await ffmpeg.atempo(source, path, duration / target_duration)
        return str(path)
    return asyncio.run(run())


def loudness(audio: str) -> float:
    from app.media import ffmpeg
    return asyncio.run(ffmpeg.measure_loudness(Path(audio)))


def resample_reference_pool(source: str, directory: str, sample_rate: int = 16000) -> str:
    """Explicit preparation helper; scoring itself never resamples/truncates silently."""
    import math
    import soundfile as sf
    from scipy.signal import resample_poly

    data, sr = sf.read(source, always_2d=True)
    gcd = math.gcd(sr, sample_rate)
    result = resample_poly(data, sample_rate // gcd, sr // gcd, axis=0)
    path = Path(directory) / (Path(source).stem + f"-{sample_rate}.wav")
    sf.write(path, result, sample_rate, subtype="FLOAT")
    return str(path)
