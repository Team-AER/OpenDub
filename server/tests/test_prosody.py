"""Delivery hints from the source audio (pipeline/prosody.py)."""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

from app.media import ffmpeg
from app.models import Segment
from app.pipeline import prosody

SR = 48000


def _write_wav(path: Path, pieces: list[tuple[float, float, float]]) -> None:
    """Stereo s16 wav of consecutive (seconds, freq, amp) pieces; freq 0 = silence."""
    frames = bytearray()
    for seconds, freq, amp in pieces:
        for i in range(int(seconds * SR)):
            v = int(amp * 32767 * math.sin(2 * math.pi * freq * i / SR)) if freq else 0
            frames += struct.pack("<hh", v, v)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(bytes(frames))


def test_describe_words_each_departure_from_the_norm():
    assert prosody.describe(0.0, 1.0, 1.0) == ""
    assert prosody.describe(None, None, None) == ""
    assert prosody.describe(7.0, 1.5, 1.4) == "shouting, animated, fast"
    assert prosody.describe(3.5, 0.5, 0.6) == "loud, flat, slow"
    assert prosody.describe(-6.5, None, None) == "whispering"
    assert prosody.describe(-3.2, 1.0, None) == "soft"
    assert prosody.describe(2.9, 1.39, 1.29) == ""  # just inside every threshold


def test_segment_loudness_uses_the_spoken_half_and_ignores_gaps():
    silence = ffmpeg.SILENCE_LUFS
    track = [silence] * 10 + [-30.0, -20.0, -18.0, -22.0, silence] + [silence] * 5
    assert prosody.segment_loudness(track, 1.0, 1.5) == pytest.approx((-20.0 - 18.0) / 2)
    assert prosody.segment_loudness(track, 0.0, 0.5) is None  # all silence
    assert prosody.segment_loudness(track, 1.0, 1.2) is None  # too short to judge
    assert prosody.segment_loudness(track, 1.0, 99.0) == pytest.approx(-19.0)  # end clamped


async def test_momentary_loudness_tracks_level_over_time(tmp_path: Path):
    wav = tmp_path / "v.wav"
    _write_wav(wav, [(1.0, 0, 0), (1.0, 440, 0.3), (1.0, 440, 0.03)])
    m = await ffmpeg.momentary_loudness(wav)
    assert 28 <= len(m) <= 31
    assert m[3] <= ffmpeg.SILENCE_LUFS + 10  # silence
    assert m[15] - m[25] == pytest.approx(20.0, abs=1.5)  # 10x amplitude = 20 dB


async def test_detect_delivery_flags_the_loud_line_relative_to_its_speaker(tmp_path: Path):
    vocals = tmp_path / "vocals.wav"
    # Three lines by one speaker: normal, normal, +12 dB. Constant-pitch tones carry no pitch
    # movement, and the character rates match, so only loudness can stand out.
    _write_wav(vocals, [
        (0.5, 0, 0), (2.0, 220, 0.05), (0.5, 0, 0), (2.0, 220, 0.05), (0.5, 0, 0),
        (2.0, 220, 0.2), (0.5, 0, 0),
    ])
    segs = [
        Segment(start=0.5, end=2.5, speaker_id="a", source_text="x" * 10),
        Segment(start=3.0, end=5.0, speaker_id="a", source_text="x" * 10),
        Segment(start=5.5, end=7.5, speaker_id="a", source_text="x" * 10),
    ]
    hints = await prosody.detect_delivery(vocals, segs)
    assert hints[segs[2].id] == "shouting"
    assert hints[segs[0].id] == "" and hints[segs[1].id] == ""
    assert await prosody.detect_delivery(vocals, []) == {}


def test_delivery_prefers_the_manual_hint():
    seg = Segment(start=0.0, end=1.0, emotion_detected="loud")
    assert seg.delivery() == "loud"
    seg.emotion = " angry "
    assert seg.delivery() == "angry"
