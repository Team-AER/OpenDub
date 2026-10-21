"""Mix-stage take fitting (`fit_to_duration`) and voice/bed balance (`mix_tracks`)."""
from __future__ import annotations

import cmath
import math
import struct
import wave
from pathlib import Path

import pytest

from app.media import ffmpeg
from app.pipeline import audio

SR = 48000


def _write_wav(path: Path, pieces: list[tuple[float, float, float]]) -> None:
    """Stereo s16 wav made of consecutive (seconds, freq, amp) pieces; freq 0 = silence."""
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _read_mono(path: Path) -> list[float]:
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 2, 2)
        raw = w.readframes(w.getnframes())
    return [s / 32768.0 for s in struct.unpack(f"<{len(raw) // 2}h", raw)[::2]]


def _duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / SR


def _onset(samples: list[float], thresh: float = 0.01) -> float:
    return next((i / SR for i, s in enumerate(samples) if abs(s) > thresh), math.inf)


def _tone_db(samples: list[float], freq: float, start: float, end: float) -> float:
    """Level (dB) of a sine at `freq` within [start, end): single-bin DFT magnitude."""
    chunk = samples[int(start * SR):int(end * SR)]
    acc = sum(s * cmath.exp(-2j * math.pi * freq * i / SR) for i, s in enumerate(chunk))
    return 20 * math.log10(2 * abs(acc) / len(chunk) + 1e-12)


async def test_fit_trims_edge_silence_and_fills_slot(tmp_path: Path) -> None:
    take = tmp_path / "take.wav"
    _write_wav(take, [(0.6, 0, 0), (1.0, 440, 0.3), (0.4, 0, 0)])
    out = tmp_path / "fitted.wav"

    rate, dur = await audio.fit_to_duration(take, out, 1.5)

    # ~1.1 s of speech (50 ms of silence kept each side) into 1.5 s wants 0.73x: clamped.
    assert rate == pytest.approx(audio.MIN_RATE)
    assert dur == pytest.approx(1.5)
    assert _duration(out) == pytest.approx(1.5, abs=0.01)
    samples = _read_mono(out)
    assert _onset(samples) < 0.12  # the 0.6 s silent lead is gone: speech starts at the slot
    assert max(abs(s) for s in samples[int(1.45 * SR):]) < 0.01  # padded, not dragged, tail


async def test_long_take_runs_on_instead_of_being_cut(tmp_path: Path) -> None:
    take = tmp_path / "take.wav"
    _write_wav(take, [(2.0, 440, 0.3)])
    out = tmp_path / "fitted.wav"

    rate, dur = await audio.fit_to_duration(take, out, 1.0, max_target=2.5)

    assert rate == pytest.approx(1.0)
    assert dur == pytest.approx(2.0, abs=0.02)
    assert _duration(out) == pytest.approx(2.0, abs=0.02)
    assert _tone_db(_read_mono(out), 440, 1.5, 1.9) > -20  # the end of the line survived


async def test_rate_clamps_when_there_is_no_room(tmp_path: Path) -> None:
    take = tmp_path / "take.wav"
    _write_wav(take, [(2.0, 440, 0.3)])
    out = tmp_path / "fitted.wav"

    rate, dur = await audio.fit_to_duration(take, out, 1.0, max_target=1.0)

    assert rate == pytest.approx(audio.MAX_RATE)  # 2x wanted: sped up as far as allowed...
    assert dur == pytest.approx(1.0)
    assert _duration(out) == pytest.approx(1.0, abs=0.01)  # ...and hard-trimmed for the rest


async def test_silent_take_is_padded_without_error(tmp_path: Path) -> None:
    take = tmp_path / "take.wav"
    _write_wav(take, [(1.0, 0, 0)])
    out = tmp_path / "fitted.wav"

    _, dur = await audio.fit_to_duration(take, out, 1.5)

    assert dur == pytest.approx(1.5)
    assert _duration(out) == pytest.approx(1.5, abs=0.01)
    assert max(abs(s) for s in _read_mono(out)) == 0.0


def test_background_gain_keeps_the_source_balance() -> None:
    # Source voice at -16.3 LUFS: the dub voice sits at -18, so the bed gets -1.7 dB (not a
    # flat -8) and is then ducked a further BACKGROUND_DUCK_DB.
    assert audio.background_gain(-16.3) == pytest.approx(-1.7 - audio.BACKGROUND_DUCK_DB)
    assert audio.background_gain(-16.3, duck_db=0.0) == pytest.approx(-1.7)
    # Unknown or silent source voice: the fixed duck.
    assert audio.background_gain(None) == audio.DEFAULT_BACKGROUND_GAIN_DB
    assert audio.background_gain(ffmpeg.SILENCE_LUFS) == audio.DEFAULT_BACKGROUND_GAIN_DB
    # Bounded so an absurd measurement can neither blast nor kill the bed.
    assert audio.background_gain(-60.0) == 20.0
    assert audio.background_gain(10.0) == -20.0


async def test_mix_keeps_bed_at_its_source_distance_below_the_voice(tmp_path: Path) -> None:
    source_vocals = tmp_path / "vocals.wav"
    background = tmp_path / "background.wav"
    dub_vocals = tmp_path / "dub_vocals.wav"
    _write_wav(source_vocals, [(4.0, 440, 0.1)])
    _write_wav(background, [(4.0, 3000, 0.003)])  # a bed ~30 dB under the source voice
    _write_wav(dub_vocals, [(4.0, 440, 0.05)])  # TTS comes out quieter than the original
    out = tmp_path / "dub_mix.wav"

    gain = await audio.mix_tracks(dub_vocals, background, out, source_vocals=source_vocals)

    src, bed, mix = _read_mono(source_vocals), _read_mono(background), _read_mono(out)
    source_margin = _tone_db(src, 440, 1, 3) - _tone_db(bed, 3000, 1, 3)
    mix_margin = _tone_db(mix, 440, 1, 3) - _tone_db(mix, 3000, 1, 3)
    assert mix_margin == pytest.approx(source_margin + audio.BACKGROUND_DUCK_DB, abs=1.0)
    assert gain > audio.DEFAULT_BACKGROUND_GAIN_DB  # the quiet bed isn't ducked a further 8 dB


def test_untranscribed_spans_subtracts_dubbed_lines_with_clearance() -> None:
    assert audio.untranscribed_spans([(0.0, 10.0)], [(2.0, 4.0)], 10.0) == [(0.0, 1.85), (4.15, 10.0)]
    # Pieces shorter than the minimum vanish; voiced audio past the duration is clamped.
    assert audio.untranscribed_spans([(0.0, 0.3), (5.0, 12.0)], [], 10.0) == [(5.0, 10.0)]
    assert audio.untranscribed_spans([(1.0, 2.0)], [(0.9, 1.5)], 10.0) == []  # 1.65-2.0 too short
    assert audio.untranscribed_spans([], [(1.0, 2.0)], 10.0) == []


async def test_voiced_spans_keep_short_pauses_inside(tmp_path: Path) -> None:
    vocals = tmp_path / "vocals.wav"
    # 1 s silence, 2 s tone, a 0.1 s pause (shorter than VOICED_MIN_PAUSE), 0.5 s tone, 1 s silence
    _write_wav(vocals, [(1.0, 0, 0), (2.0, 440, 0.1), (0.1, 0, 0), (0.5, 440, 0.1), (1.0, 0, 0)])

    spans = await audio.voiced_spans(vocals, 4.6)

    assert len(spans) == 1
    assert spans[0][0] == pytest.approx(1.0, abs=0.05)
    assert spans[0][1] == pytest.approx(3.6, abs=0.05)
    assert await audio.voiced_spans(vocals, 4.6) == spans  # deterministic
    silent = tmp_path / "silent.wav"
    _write_wav(silent, [(2.0, 0, 0)])
    assert await audio.voiced_spans(silent, 2.0) == []
