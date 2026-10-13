"""Zero-dependency song detection: transcript cues + character rate + background-bed loudness.

Sung lines are typically tagged by ASR (``♪``, ``[music]``), stretch few syllables over many
seconds (low character rate) and sit on a loud music bed. Each transcribed segment is scored from
those three cues using only ``re``/``unicodedata`` and the ffmpeg helpers, so the stage runs
without any ML dependency. It never finds regions outside the transcript (``regions == []``) —
the AST classifier does that.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from ...media import ffmpeg
from ...models import SegmentSongScore, SongDetection, SongSegmentInput
from ..base import ConfigField, ProgressFn, ProviderMeta, SongDetectionProvider, register

# Musical note glyphs anywhere in the line, or a bracketed/parenthesised music-style tag.
_NOTE_RE = re.compile(r"[♪♫♬\U0001d11e]")
_MUSIC_TAG_RE = re.compile(
    r"[\[(（【]\s*(?:music|singing|sings|song|humming|vocalizing|♪+|音楽|歌|歌声|노래|音乐)\s*[\])）】]",
    re.IGNORECASE,
)
# Fully bracketed placeholder text (e.g. the mock ASR's ``[line 3]``): nothing to score.
_PLACEHOLDER_RE = re.compile(r"^\s*[\[(（【][^\])）】]*[\])）】]\s*$")

_MIN_DURATION = 1.5  # candidate lines must be at least this long (seconds)
_BED_LUFS = -32.0  # background bed at/above this under the line confirms a candidate
# Passthrough separation leaves an all-silent background: fall back to rate-only with
# stricter limits (half the rate, longer minimum) so ordinary slow speech isn't flagged.
_SILENT_RATE_FACTOR = 0.5
_SILENT_MIN_DURATION = 2.5
_PAD = 0.1  # window pad around a segment when measuring the bed (seconds)


def _count_chars(text: str) -> tuple[int, int]:
    """(letters/marks/numbers, of which CJK-script) in `text`."""
    total = 0
    cjk = 0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] not in "LMN":
            continue
        total += 1
        name = unicodedata.name(ch, "")
        if name.startswith(("CJK", "HIRAGANA", "KATAKANA", "HANGUL")):
            cjk += 1
    return total, cjk


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


@register
class HeuristicSongDetection(SongDetectionProvider):
    meta = ProviderMeta(
        id="song_detection.heuristic",
        kind="song_detection",
        name="Heuristic (transcript + bed loudness)",
        description=(
            "Flags a line as sung when the transcript carries a music tag (♪, [music]) or when it "
            "has a low character rate over a loud background bed. Zero dependencies, always "
            "available; does not find sung passages outside the transcript."
        ),
        runtime="local",
        fields=[
            ConfigField(
                key="rate_threshold",
                label="Max sung rate (chars/s)",
                type="number",
                default=8.0,
                help="Lines slower than this are song candidates (Latin-script and similar).",
            ),
            ConfigField(
                key="rate_threshold_cjk",
                label="Max sung rate, CJK (chars/s)",
                type="number",
                default=4.0,
                help="Same limit for Japanese/Chinese/Korean text, where one char is a syllable.",
            ),
            ConfigField(
                key="min_duration",
                label="Min line duration (s)",
                type="number",
                default=_MIN_DURATION,
                help="Shorter lines are never flagged by rate alone.",
            ),
            ConfigField(
                key="bed_lufs",
                label="Min bed loudness (LUFS)",
                type="number",
                default=_BED_LUFS,
                help="A candidate is confirmed only if the background under it is at least this loud.",
            ),
        ],
    )

    def available(self, deep: bool = False) -> tuple[bool, str]:
        return True, "ready"

    async def detect(
        self,
        vocals: Path,
        background: Path,
        segments: list[SongSegmentInput],
        duration: float,
        language: str,
        progress: ProgressFn,
    ) -> SongDetection:
        rate_latin = self.opt_float("rate_threshold", 8.0)
        rate_cjk = self.opt_float("rate_threshold_cjk", 4.0)
        min_duration = self.opt_float("min_duration", _MIN_DURATION)
        bed_lufs = self.opt_float("bed_lufs", _BED_LUFS)
        # `language` is not needed: the CJK threshold is chosen from the line's own script.

        progress(0.0, "measuring background bed")
        bed_silent = (await ffmpeg.measure_loudness(background)) <= ffmpeg.SILENCE_LUFS + 1.0

        scores: dict[str, SegmentSongScore] = {}
        tmp = background.parent / f".song_bed_{background.stem}.tmp.wav"
        try:
            for i, seg in enumerate(segments):
                progress((i + 1) / max(1, len(segments)), f"scoring line {i + 1}/{len(segments)}")
                text = seg.text.strip()
                if not text:
                    continue
                if _NOTE_RE.search(text) or _MUSIC_TAG_RE.search(text):
                    scores[seg.id] = SegmentSongScore(sung=True, score=1.0)
                    continue
                if _PLACEHOLDER_RE.match(text):
                    continue  # placeholder, nothing to score
                total, cjk = _count_chars(text)
                if total == 0:
                    continue
                seg_dur = max(0.0, seg.end - seg.start)
                if seg_dur <= 0:
                    continue
                rate = total / seg_dur
                is_cjk = cjk * 2 >= total
                threshold = rate_cjk if is_cjk else rate_latin

                if bed_silent:
                    # Rate-only fallback: no bed to confirm against, so be stricter.
                    strict = threshold * _SILENT_RATE_FACTOR
                    rate_score = _clamp01(1.0 - rate / strict) if strict > 0 else 0.0
                    if seg_dur >= _SILENT_MIN_DURATION and rate < strict:
                        scores[seg.id] = SegmentSongScore(sung=True, score=0.5 + 0.5 * rate_score)
                    else:
                        scores[seg.id] = SegmentSongScore(sung=False, score=0.5 * rate_score)
                    continue

                rate_score = _clamp01(1.0 - rate / threshold) if threshold > 0 else 0.0
                candidate = seg_dur >= min_duration and rate < threshold
                if not candidate:
                    scores[seg.id] = SegmentSongScore(sung=False, score=0.5 * rate_score)
                    continue
                await ffmpeg.slice_audio(background, tmp, seg.start, seg.end, pad=_PAD)
                bed = await ffmpeg.measure_loudness(tmp)
                if bed >= bed_lufs:
                    scores[seg.id] = SegmentSongScore(sung=True, score=0.5 + 0.5 * rate_score)
                else:
                    scores[seg.id] = SegmentSongScore(sung=False, score=0.5 * rate_score)
        finally:
            tmp.unlink(missing_ok=True)

        progress(1.0, "done")
        return SongDetection(segments=scores, regions=[])
