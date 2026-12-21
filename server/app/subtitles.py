"""Dependency-free SRT import validation. Imported cues remain the script source of truth."""
from __future__ import annotations

import html
import math
import re
from collections.abc import Sequence

from .models import SubtitleCue

MAX_SUBTITLE_BYTES = 2 * 1024 * 1024
_TIME = r"(\d{2,}):([0-5]\d):([0-5]\d)[,.](\d{3})"
_TIMING = re.compile(rf"^{_TIME}\s*-->\s*{_TIME}$")
_STYLE = re.compile(r"</?(?:b|i|u|s|font)\b[^>]*>", re.IGNORECASE)
_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)
_ALIGNMENT = re.compile(r"\{\\an[1-9]\}")


def _seconds(parts: Sequence[str]) -> float:
    hours, minutes, seconds, millis = map(int, parts)
    try:
        value = hours * 3600 + minutes * 60 + seconds + millis / 1000
    except OverflowError as exc:
        raise ValueError("subtitle timestamps must be finite") from exc
    if not math.isfinite(value):
        raise ValueError("subtitle timestamps must be finite")
    return round(value, 3)


def parse_srt(payload: bytes | str) -> list[SubtitleCue]:
    """Read numbered UTF-8 SRT cues, normalize spoken text, and reject unsafe timings."""
    if isinstance(payload, bytes):
        if len(payload) > MAX_SUBTITLE_BYTES:
            raise ValueError("subtitle file exceeds the 2 MiB limit")
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("subtitle file must use UTF-8 encoding") from exc
    else:
        if len(payload.encode("utf-8")) > MAX_SUBTITLE_BYTES:
            raise ValueError("subtitle file exceeds the 2 MiB limit")
        text = payload.removeprefix("\ufeff")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("subtitle file contains no cues")
    if "\x00" in text:
        raise ValueError("subtitle file contains invalid null characters")

    cues: list[SubtitleCue] = []
    indices: set[int] = set()
    for block in re.split(r"\n(?:[ \t]*\n)+", text):
        lines = block.splitlines()
        if len(lines) < 3 or not re.fullmatch(r"[0-9]+", lines[0].strip()):
            raise ValueError("each SRT cue needs a number, timestamp line, and text")
        try:
            index = int(lines[0].strip())
        except ValueError as exc:
            raise ValueError("subtitle cue number is invalid") from exc
        if index <= 0 or index in indices:
            raise ValueError(f"subtitle cue number {index} must be positive and unique")
        indices.add(index)
        timing = _TIMING.fullmatch(lines[1].strip())
        if timing is None:
            raise ValueError(f"subtitle cue {index} has an invalid timestamp line")
        if any("-->" in line for line in lines[2:]):
            raise ValueError("separate SRT cues with a blank line")
        start, end = _seconds(timing.groups()[:4]), _seconds(timing.groups()[4:])
        if start < 0 or end <= start:
            raise ValueError(f"subtitle cue {index} must end after its non-negative start")
        # These are presentation tags, not words for the voice to read aloud.
        content = _BREAK.sub(" ", " ".join(lines[2:]))
        content = _ALIGNMENT.sub("", _STYLE.sub("", content))
        content = " ".join(html.unescape(content).split())
        if not content:
            raise ValueError(f"subtitle cue {index} has no spoken text")
        cues.append(SubtitleCue(index=index, start=start, end=end, text=content))

    cues.sort(key=lambda cue: (cue.start, cue.end, cue.index))
    for previous, cue in zip(cues, cues[1:]):
        if cue.start < previous.end:
            raise ValueError(
                f"subtitle cues {previous.index} and {cue.index} overlap; "
                "use non-overlapping cues for dubbing"
            )
    return cues


def validate_subtitle_duration(cues: Sequence[SubtitleCue], duration: float) -> None:
    """Validate against known media length; unknown (zero) length is checked after ingest."""
    if not math.isfinite(duration) or duration <= 0:
        return
    for cue in cues:
        if cue.end > duration + 0.001:
            raise ValueError(
                f"subtitle cue {cue.index} ends at {cue.end:.3f}s, beyond the video "
                f"duration of {duration:.3f}s"
            )
