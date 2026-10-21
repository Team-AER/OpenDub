"""Timeline assembly for the `mix` stage: fit a TTS take to its slot duration, place clips on a
full-length track, and mix vocals with background music/fx.

All ffmpeg work is delegated to `app/media/ffmpeg.py` (the only module allowed to invoke ffmpeg);
`assemble_track` is pure Python (the `wave` module) per spec, to avoid building giant ffmpeg filter
graphs for shows with hundreds of segments.
"""
from __future__ import annotations

import asyncio
import sys
import wave
from array import array
from pathlib import Path

from ..media import ffmpeg
from ..models import Project

SAMPLE_RATE = 48000
CHANNELS = 2
SAMPLE_WIDTH = 2  # bytes (s16)
_FRAME_SIZE = CHANNELS * SAMPLE_WIDTH

Span = tuple[float, float]

# Take fitting: atempo (WSOLA) outside this range is plainly audible — slower drags and stutters
# like a sticking tape, faster sounds rushed and choppy — so a take that can't fit within it is
# padded or cut instead.
MIN_RATE = 0.8
MAX_RATE = 1.25
MIN_SPEECH = 0.05  # a take with less than this left after edge-trimming counts as silent

# Mix balance: the dub vocals are leveled to VOCAL_TARGET_LUFS and the background bed keeps the
# distance below the voice it had in the source, less BACKGROUND_DUCK_DB (0: the source's own
# balance — a dub that is louder or quieter than the original is heard as "wrong" when the two
# are switched in the player). When the source voice level is unknown the bed is simply ducked
# DEFAULT_BACKGROUND_GAIN_DB. The master lands on the source's integrated loudness (within
# MASTER_LUFS_RANGE), or MASTER_LUFS when there is no source to match.
VOCAL_TARGET_LUFS = -18.0
BACKGROUND_DUCK_DB = 0.0
DEFAULT_BACKGROUND_GAIN_DB = -8.0
MASTER_LUFS = -16.0
MASTER_LUFS_RANGE = (-23.0, -14.0)

# Kept-song track (song_mode == "keep_original"): the original vocals are gated by a gain
# envelope so they only play in song spans, and ducked (not muted) where a dubbed line overlaps.
ENVELOPE_RATE = 1000  # envelope samples per second (ffmpeg upsamples to 48 kHz)
SONG_SEGMENT_PAD = 0.15  # seconds added around each kept segment
SONG_MERGE_GAP = 0.75  # keep spans closer than this are merged
KEEP_FADE = 0.05  # linear fade in/out at each keep-span edge (seconds)
DUCK_DB = -12.0  # kept vocals under a dubbed line
DUCK_ATTACK = 0.08  # seconds to reach the ducked level before a dubbed line
DUCK_RELEASE = 0.25  # seconds to recover after it


async def fit_to_duration(
    take: Path,
    out_wav: Path,
    target: float,
    max_target: float | None = None,
    min_rate: float = MIN_RATE,
    max_rate: float = MAX_RATE,
) -> tuple[float, float]:
    """Normalize `take` to 48k s16 stereo, strip the near-silence TTS leaves at both ends, then
    atempo-stretch it to fill `target` seconds (rate clamped to [min_rate, max_rate]) and pad with
    silence or hard-trim to exactly that length.

    A take longer than `target` is first allowed to run on, unstretched, up to `max_target`
    seconds (the room before the next line): spilling into the pause after a line is far less
    audible than speeding it up or cutting it off.

    Returns (rate, duration): the applied (possibly clamped) rate factor, recorded on the Take for
    the editor UI, and the fitted clip's length in seconds.
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    target = max(0.01, target)
    max_target = max(target, max_target or 0.0)

    tmp_std = out_wav.parent / f".{out_wav.stem}.std.tmp.wav"
    tmp_trim = out_wav.parent / f".{out_wav.stem}.trim.tmp.wav"
    tmp_stretched = out_wav.parent / f".{out_wav.stem}.rate.tmp.wav"
    try:
        await ffmpeg.to_std_wav(take, tmp_std)
        await ffmpeg.trim_silence(tmp_std, tmp_trim)
        src = tmp_trim
        dur = await ffmpeg.wav_duration(tmp_trim)
        if dur < MIN_SPEECH:  # (near-)silent take: nothing to trim around, keep it as is
            src = tmp_std
            dur = await ffmpeg.wav_duration(tmp_std)
        if dur <= 0.0:
            dur = target

        if dur > target:
            target = min(dur, max_target)  # run on into the available room before stretching
        rate = dur / target
        applied = min(max_rate, max(min_rate, rate))

        if abs(applied - 1.0) < 1e-6:
            stretched = src
        else:
            await ffmpeg.atempo(src, tmp_stretched, applied)
            stretched = tmp_stretched

        await ffmpeg.pad_or_trim(stretched, out_wav, target)
        return applied, round(target, 3)
    finally:
        tmp_std.unlink(missing_ok=True)
        tmp_trim.unlink(missing_ok=True)
        tmp_stretched.unlink(missing_ok=True)


async def assemble_track(
    placements: list[tuple[float, Path]], total_duration: float, out_wav: Path
) -> None:
    """Build the full-length dub vocal track in pure Python.

    All `placements` clips are guaranteed 48k s16 stereo (i.e. `fit_to_duration` output). A silence
    buffer of `total_duration` seconds is preallocated and each clip's frames are copied in at its
    start offset, overwriting whatever was there — later entries in `placements` win on overlap.
    Clips extending past `total_duration` are clamped (truncated).

    The assembly (large allocation, per-clip reads, full-track disk write) is blocking CPU/IO
    work, so it runs in a worker thread rather than on the event loop.
    """
    await asyncio.to_thread(_assemble_track_sync, placements, total_duration, out_wav)


def _assemble_track_sync(
    placements: list[tuple[float, Path]], total_duration: float, out_wav: Path
) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, round(max(0.0, total_duration) * SAMPLE_RATE))
    buf = bytearray(total_frames * _FRAME_SIZE)  # all-zero == silence for signed PCM

    for start, clip in placements:
        with wave.open(str(clip), "rb") as wf:
            if (
                wf.getframerate() != SAMPLE_RATE
                or wf.getnchannels() != CHANNELS
                or wf.getsampwidth() != SAMPLE_WIDTH
            ):
                raise ValueError(
                    f"{clip} is not 48k s16 stereo "
                    f"(got {wf.getframerate()}Hz {wf.getnchannels()}ch {wf.getsampwidth() * 8}bit)"
                )
            data = wf.readframes(wf.getnframes())

        offset_frames = max(0, round(start * SAMPLE_RATE))
        if offset_frames >= total_frames:
            continue  # placement starts at/after the end of the track: nothing to copy

        clip_frames = len(data) // _FRAME_SIZE
        avail_frames = total_frames - offset_frames
        copy_frames = min(clip_frames, avail_frames)  # clamp clips extending past the end
        if copy_frames <= 0:
            continue

        copy_bytes = copy_frames * _FRAME_SIZE
        byte_offset = offset_frames * _FRAME_SIZE
        buf[byte_offset : byte_offset + copy_bytes] = data[:copy_bytes]  # overwrite: later wins

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        # Write the bytearray directly — bytes(buf) would materialize a second full-track copy
        # and double peak memory (~GBs on feature-length sources).
        wf.writeframes(buf)


def merge_spans(
    spans: list[Span], gap: float = 0.0, lo: float = 0.0, hi: float | None = None
) -> list[Span]:
    """Sort, clamp to [lo, hi], drop empty spans and merge any that overlap or sit within `gap`
    seconds of each other."""
    clamped: list[Span] = []
    for start, end in spans:
        s = max(lo, start)
        e = end if hi is None else min(hi, end)
        if e > s:
            clamped.append((s, e))
    clamped.sort()
    merged: list[list[float]] = []
    for s, e in clamped:
        if merged and s <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


# Untranscribed original vocals (Project.keep_untranscribed_vocals): voiced spans of the separated
# vocal stem that no dubbed line or kept song covers are mixed in like kept songs.
VOICED_NOISE_DB = -35.0  # silencedetect threshold on vocals.wav; demucs bleed sits well below
VOICED_MIN_PAUSE = 0.3  # a pause shorter than this stays inside a voiced span
UNTRANSCRIBED_MIN_LENGTH = 0.4  # shorter orphan pieces are clicks or bleed, not lines
UNTRANSCRIBED_CLEARANCE = 0.15  # distance kept from every dubbed line / kept song


async def voiced_spans(vocals: Path, duration: float) -> list[Span]:
    """Spans of `vocals` that aren't silence by VOICED_NOISE_DB / VOICED_MIN_PAUSE."""
    silences = await ffmpeg.detect_silence(vocals, duration, VOICED_NOISE_DB, VOICED_MIN_PAUSE)
    spans: list[Span] = []
    cursor = 0.0
    for start, end in silences:
        if start > cursor:
            spans.append((cursor, start))
        cursor = max(cursor, end)
    if duration > cursor:
        spans.append((cursor, duration))
    return spans


def untranscribed_spans(voiced: list[Span], occupied: list[Span], duration: float) -> list[Span]:
    """`voiced` minus every `occupied` span (dubbed lines, kept songs) widened by
    UNTRANSCRIBED_CLEARANCE; pieces shorter than UNTRANSCRIBED_MIN_LENGTH are dropped."""
    holes = merge_spans(
        [(s - UNTRANSCRIBED_CLEARANCE, e + UNTRANSCRIBED_CLEARANCE) for s, e in occupied]
    )
    out: list[Span] = []
    for vs, ve in merge_spans(voiced, hi=duration):
        cursor = vs
        for hs, he in holes:
            if he <= cursor:
                continue
            if hs >= ve:
                break
            if hs > cursor:
                out.append((cursor, hs))
            cursor = max(cursor, he)
        if ve > cursor:
            out.append((cursor, ve))
    return [(round(s, 3), round(e, 3)) for s, e in out if e - s >= UNTRANSCRIBED_MIN_LENGTH]


def song_keep_spans(project: Project) -> list[Span]:
    """Spans where the original vocals are kept: song regions plus every kept segment (padded),
    merged. Empty unless the project keeps original songs."""
    if project.separation_target == "dialogue" or project.song_mode != "keep_original":
        return []
    duration = project.media.duration if project.media and project.media.duration > 0 else None
    spans: list[Span] = [(r.start, r.end) for r in project.song_regions]
    spans += [
        (s.start - SONG_SEGMENT_PAD, s.end + SONG_SEGMENT_PAD)
        for s in project.segments
        if project.keeps_original(s)
    ]
    return merge_spans(spans, gap=SONG_MERGE_GAP, hi=duration)


def build_gain_envelope(
    duration: float, keep_spans: list[Span], duck_spans: list[Span], rate: int = ENVELOPE_RATE
) -> array:
    """Gain envelope (float32, `rate` Hz, `round(duration*rate)` samples) for the kept-song
    track: keep(t) — 1 inside keep spans with `KEEP_FADE` linear edges, 0 elsewhere — times
    duck(t) — `DUCK_DB` under each duck span with an `DUCK_ATTACK` ramp before and a
    `DUCK_RELEASE` ramp after, 1 elsewhere. The product means ducking only matters inside keep
    spans. Pure Python; cost is proportional to the spans, not the region count squared."""
    n = max(1, round(max(0.0, duration) * rate))

    keep = array("f", bytes(4 * n))  # zeros
    for start, end in keep_spans:
        if end <= start:
            continue
        fade = min(KEEP_FADE, (end - start) / 2)
        i0 = max(0, round(start * rate))
        i1 = min(n, round(end * rate))
        for i in range(i0, i1):
            t = i / rate
            g = 1.0 if fade <= 0 else min(1.0, (t - start) / fade, (end - t) / fade)
            if g > keep[i]:
                keep[i] = max(0.0, g)

    duck_gain = 10 ** (DUCK_DB / 20)
    duck = array("f", [1.0]) * n
    for start, end in duck_spans:
        if end <= start:
            continue
        i0 = max(0, round((start - DUCK_ATTACK) * rate))
        i1 = min(n, round((end + DUCK_RELEASE) * rate))
        for i in range(i0, i1):
            t = i / rate
            if t < start:
                g = 1.0 - (1.0 - duck_gain) * (t - (start - DUCK_ATTACK)) / DUCK_ATTACK
            elif t <= end:
                g = duck_gain
            else:
                g = duck_gain + (1.0 - duck_gain) * (t - end) / DUCK_RELEASE
            g = max(duck_gain, min(1.0, g))
            if g < duck[i]:
                duck[i] = g

    env = array("f", (k * d for k, d in zip(keep, duck)))
    return env


async def build_song_track(
    vocals: Path, keep_spans: list[Span], duck_spans: list[Span], duration: float, out_wav: Path
) -> None:
    """Write `out_wav` (48k s16 stereo, exactly `duration` s): `vocals` gated/ducked by the
    envelope from `build_gain_envelope` — silence outside keep spans."""
    # Pure-Python sample loop (≈1 ms of envelope per sample): keep it off the event loop.
    env = await asyncio.to_thread(build_gain_envelope, duration, keep_spans, duck_spans)
    if sys.byteorder != "little":
        env.byteswap()
    await ffmpeg.apply_envelope(vocals, env.tobytes(), ENVELOPE_RATE, out_wav, duration)


def background_gain(source_vocals_lufs: float | None, duck_db: float = BACKGROUND_DUCK_DB) -> float:
    """Static gain (dB) for the background bed under dub vocals leveled to VOCAL_TARGET_LUFS.

    Giving the bed the same gain the *source* voice would have needed to reach that level keeps
    the source's voice/bed balance; `duck_db` then pulls the bed a little further under the dub.
    A fixed -8 dB (the previous rule) assumed voice and bed start level — it buried an already
    quiet bed another 6 dB and left a loud one on top of the dialogue. Falls back to
    DEFAULT_BACKGROUND_GAIN_DB when the source voice level is unknown or silent."""
    if source_vocals_lufs is None or source_vocals_lufs <= ffmpeg.SILENCE_LUFS + 1.0:
        return DEFAULT_BACKGROUND_GAIN_DB
    return max(-20.0, min(VOCAL_TARGET_LUFS - source_vocals_lufs - duck_db, 20.0))


def master_target(source_lufs: float | None) -> float:
    """Integrated loudness the master aims for: the source's own (clamped to MASTER_LUFS_RANGE)
    so original and dub play at one level, or MASTER_LUFS without a usable source."""
    if source_lufs is None or source_lufs <= ffmpeg.SILENCE_LUFS + 1.0:
        return MASTER_LUFS
    return max(MASTER_LUFS_RANGE[0], min(source_lufs, MASTER_LUFS_RANGE[1]))


async def mix_tracks(
    vocals: Path,
    background: Path,
    out_wav: Path,
    background_gain_db: float | None = None,
    song_vocals: Path | None = None,
    source_vocals: Path | None = None,
    source_mix: Path | None = None,
) -> float:
    """Level the dub vocals, set the background under them, mix, and master — all with STATIC
    gains. Returns the background gain (dB) that was applied.

    TTS output level varies wildly between providers (F5-TTS peaks around -15..-20 dB, far below
    a typical music/effects bed), so the vocal track is leveled to a speech-forward
    VOCAL_TARGET_LUFS via a measured, linear gain (R128 gating measures the spoken parts,
    ignoring the gaps). Unless `background_gain_db` is given, the bed's gain comes from
    `background_gain` measured on `source_vocals` (the separated original voice track), so it
    keeps its source balance; everything is amixed (normalize=0) and the result mastered to
    `master_target` of `source_mix` (the original soundtrack) with a -1.5 dBTP limiter.

    `song_vocals` (the kept-song track from `build_song_track`, already silent outside song
    spans) is summed in at the background gain so kept songs keep their place on the bed.

    Static gains only: one-pass loudnorm's dynamic ride pumps on sparse dialogue and lifts the
    noise floor of silent passages (audible hiss before the first line). Output is 48k s16
    stereo."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_vocals = out_wav.parent / f".{out_wav.stem}.voclevel.tmp.wav"
    tmp_premix = out_wav.parent / f".{out_wav.stem}.premix.tmp.wav"
    try:
        if background_gain_db is None:
            source_i = await ffmpeg.measure_loudness(source_vocals) if source_vocals else None
            background_gain_db = background_gain(source_i)

        vocals_i = await ffmpeg.measure_loudness(vocals)
        if vocals_i > ffmpeg.SILENCE_LUFS + 1.0:
            # Static gain to the target, capped at +30 dB so a barely-audible track can't be
            # blasted into pure amplified noise.
            gain = min(VOCAL_TARGET_LUFS - vocals_i, 30.0)
            await ffmpeg.apply_gain(vocals, tmp_vocals, gain, true_peak_db=-1.5)
            leveled = tmp_vocals
        else:
            leveled = vocals  # effectively silent: leave untouched (gain would only raise noise)

        inputs = [(leveled, 0.0), (background, background_gain_db)]
        if song_vocals is not None:
            inputs.append((song_vocals, background_gain_db))
        await ffmpeg.amix_weighted(inputs, tmp_premix)

        target = master_target(
            await ffmpeg.measure_loudness(source_mix) if source_mix is not None else None
        )
        premix_i = await ffmpeg.measure_loudness(tmp_premix)
        master_gain = 0.0 if premix_i <= ffmpeg.SILENCE_LUFS + 1.0 else target - premix_i
        await ffmpeg.apply_gain(
            tmp_premix, out_wav, max(-30.0, min(master_gain, 30.0)), true_peak_db=-1.5
        )
        return background_gain_db
    finally:
        tmp_vocals.unlink(missing_ok=True)
        tmp_premix.unlink(missing_ok=True)
