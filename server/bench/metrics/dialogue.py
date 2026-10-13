"""Reference-based dialogue/song evaluation on explicitly annotated overlap intervals.

References retain the source rate, length, channel layout, timing and mixture gain. We never
crop mismatched files, align away delays, or normalize gains. SDR therefore penalizes dropped
or attenuated words/music. Projection diagnostics additionally distinguish leaked dialogue and
lost singing when independent reference stems are available; they are not perceptual scores.
"""
from __future__ import annotations

import math
import unicodedata
from pathlib import Path

from .base import Metric, MetricContext, load_jsonl, missing

_AUDIO = {
    "dialogue_sdr": (True, "dB"),
    "background_sdr": (True, "dB"),
    "background_dialogue_leakage": (False, "dB"),
    "singing_gain_error": (False, "gain"),
}
_TEXT = {"speech_wer": (False, "ratio"), "speech_cer": (False, "ratio")}
_PREFIX = "separation.overlap_"


def _missing(key: str, reason: str) -> Metric:
    higher, unit = {**_AUDIO, **_TEXT}[key]
    result = missing(_PREFIX + key, reason, provenance="gt", unit=unit)
    result.higher_is_better = higher
    return result


def _intervals(rows: list[dict], duration: float | None = None) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for row in rows:
        start, end = float(row["start"]), float(row["end"])
        if not math.isfinite(start + end) or not 0 <= start < end:
            raise ValueError("overlap intervals require finite 0 <= start < end")
        if duration is not None and end > duration + 1e-9:
            raise ValueError("overlap interval extends beyond audio")
        out.append((start, end))
    merged: list[tuple[float, float]] = []
    for start, end in sorted(out):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    if not merged:
        raise ValueError("no annotated speech/singing overlap intervals")
    return merged


def _sdr(reference, estimate) -> float:
    import numpy as np

    energy = float(np.dot(reference, reference))
    if energy / len(reference) < 1e-12:
        raise ValueError("silent reference in overlap; SDR is undefined")
    error = estimate - reference
    ratio = float(np.dot(error, error)) / energy
    return max(-120.0, min(120.0, -10 * math.log10(max(ratio, 1e-12))))


def _gains(estimate, references: list) -> list[float]:
    import numpy as np

    matrix = np.column_stack(references)
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(norms ** 2 / len(estimate) < 1e-12):
        raise ValueError("silent reference in overlap; source gain is undefined")
    normalized = matrix / norms
    if np.linalg.cond(normalized) > 1e6:
        raise ValueError("reference stems are not independent in overlap")
    values, *_ = np.linalg.lstsq(normalized, estimate, rcond=None)
    return list(values / norms)


def overlap_scores(
    dialogue: Path, background: Path, references: dict[str, Path | None],
    spans: list[dict] | None, speech_reference: list[dict] | None = None,
    speech_prediction: list[dict] | None = None,
) -> list[Metric]:
    """Score explicit outputs; ``speech_prediction=None`` means ASR was not run.

    ``references`` accepts dialogue/background/singing WAV paths. Transcript rows and overlap
    intervals use seconds on the same timeline. Text is selected by segment midpoint, so use
    utterance/word boundaries in overlap annotations and keep lyrics out of the reference.
    """
    keys = {**_AUDIO, **_TEXT}
    try:
        windows = _intervals(spans or [])
    except (ValueError, KeyError, TypeError) as exc:
        return [_missing(k, f"invalid/missing ref_overlap: {exc}") for k in keys]
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return [_missing(k, "numpy/soundfile not installed (bench extra)") for k in keys]

    cache: dict[str, tuple] = {}

    def read(path: Path | None, label: str):
        if path is None or not Path(path).is_file():
            raise ValueError(f"missing {label}")
        key = str(path)
        if key not in cache:
            array, rate = sf.read(key, dtype="float64", always_2d=True)
            if not array.size or not np.isfinite(array).all():
                raise ValueError(f"empty or non-finite {label}")
            _intervals(spans or [], len(array) / rate)
            parts = [array[round(s * rate):round(e * rate)].reshape(-1) for s, e in windows]
            selected = np.concatenate(parts)
            if not selected.size:
                raise ValueError("overlap intervals contain no audio samples")
            cache[key] = (selected, (rate, array.shape))
        return cache[key]

    def aligned(*paths: tuple[Path | None, str]):
        data = [read(path, label) for path, label in paths]
        if any(meta != data[0][1] for _, meta in data[1:]):
            raise ValueError("audio must have identical sample rate, length and channel layout; "
                             "references and outputs must be sample-aligned")
        return [audio for audio, _ in data]

    out: list[Metric] = []
    for key in _AUDIO:
        try:
            if key in ("dialogue_sdr", "background_sdr"):
                stem = key.removesuffix("_sdr")
                reference, estimate = aligned(
                    (references.get(stem), f"ref_{stem}.wav"),
                    (dialogue if stem == "dialogue" else background, f"{stem} output"),
                )
                value = _sdr(reference, estimate)
                note = "gain-sensitive SDR over overlap; no gain/delay correction; capped ±120 dB"
            elif key == "background_dialogue_leakage":
                estimate, speech, bed = aligned(
                    (background, "background output"),
                    (references.get("dialogue"), "ref_dialogue.wav"),
                    (references.get("background"), "ref_background.wav"),
                )
                gain = _gains(estimate, [speech, bed])[0]
                value = 20 * math.log10(max(abs(gain), 1e-6))
                note = "dialogue gain fitted jointly with reference background over overlap; " \
                       "0 dB = original dialogue level, floor -120 dB; projection diagnostic"
            else:
                estimate, speech, bed, singing = aligned(
                    (background, "background output"),
                    (references.get("dialogue"), "ref_dialogue.wav"),
                    (references.get("background"), "ref_background.wav"),
                    (references.get("singing"), "ref_singing.wav"),
                )
                other = bed - singing
                sources = [singing, speech]
                if float(np.mean(other ** 2)) >= 1e-12:
                    sources.append(other)
                value = abs(_gains(estimate, sources)[0] - 1.0)
                note = "absolute singing gain error in background over overlap; joint fit with " \
                       "dialogue and non-singing background; 0 preserved, 1 deleted; diagnostic"
            higher, unit = _AUDIO[key]
            out.append(Metric(_PREFIX + key, round(float(value), 5), unit, "gt", higher, note))
        except (ValueError, TypeError, OSError, RuntimeError, np.linalg.LinAlgError) as exc:
            out.append(_missing(key, str(exc)))
    try:
        info = sf.info(str(dialogue))
        _intervals(spans or [], info.frames / info.samplerate)
        out.extend(_speech_scores(windows, speech_reference, speech_prediction,
                                  info.frames / info.samplerate))
    except (ValueError, OSError, RuntimeError) as exc:
        out.extend(_missing(k, f"invalid speech output/overlap timing: {exc}") for k in _TEXT)
    return out


def _normalize_transcript(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in ("P", "S") else c for c in text)
    return " ".join(text.split())


def _edit_distance(reference: list, prediction: list) -> int:
    previous = list(range(len(prediction) + 1))
    for index, expected in enumerate(reference, 1):
        current = [index]
        for column, actual in enumerate(prediction, 1):
            current.append(min(previous[column] + 1, current[-1] + 1,
                               previous[column - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def _speech_scores(windows, reference, prediction, duration: float) -> list[Metric]:
    if reference is None or prediction is None:
        reason = "no ref_speech.jsonl (speech only, excluding lyrics)" if reference is None \
            else "no ASR prediction; run transcription to evaluate spoken-word recovery"
        return [_missing(k, reason) for k in _TEXT]
    try:
        def selected(rows):
            _intervals(rows, duration) if rows else None  # validate all transcript timing
            if any(not isinstance(r.get("text"), str) for r in rows):
                raise ValueError("transcript text must be a string")
            return " ".join(r["text"] for r in sorted(rows, key=lambda r: r["start"])
                            if any(s <= (r["start"] + r["end"]) / 2 < e for s, e in windows))

        expected = _normalize_transcript(selected(reference))
        actual = _normalize_transcript(selected(prediction))
        tokens = {
            "speech_wer": (expected.split(), actual.split(),
                           "NFKC/lowercase/punctuation stripped; whitespace tokenization"),
            "speech_cer": (list(expected.replace(" ", "")), list(actual.replace(" ", "")),
                           "NFKC/lowercase; punctuation and whitespace stripped"),
        }
        out = []
        for key in _TEXT:
            reference_tokens, prediction_tokens, note = tokens[key]
            if not reference_tokens:
                out.append(_missing(key, "no nonempty spoken reference inside overlap"))
            else:
                errors = _edit_distance(reference_tokens, prediction_tokens)
                error_rate = errors / len(reference_tokens)
                out.append(Metric(_PREFIX + key, error_rate, "ratio", "gt", False,
                                  note + "; segment-midpoint selection in overlap"))
        return out
    except (ValueError, KeyError, TypeError) as exc:
        return [_missing(k, f"invalid speech transcript: {exc}") for k in _TEXT]


async def score(ctx: MetricContext) -> list[Metric]:
    """Bridge the full pipeline's references and completed ASR into the overlap evaluator."""
    try:
        spans = load_jsonl(ctx.case.ref_overlap) if ctx.case.has("ref_overlap") else None
        speech = load_jsonl(ctx.case.ref_speech) if ctx.case.has("ref_speech") else None
    except (ValueError, OSError) as exc:
        return [_missing(k, f"invalid reference JSONL: {exc}") for k in {**_AUDIO, **_TEXT}]
    stage = ctx.project.stages.get("transcribe")
    prediction = [dict(start=s.start, end=s.end, text=s.source_text)
                  for s in ctx.project.segments] if stage and stage.status == "done" else None
    return overlap_scores(
        ctx.path("audio/vocals.wav"), ctx.path("audio/background.wav"),
        {k: getattr(ctx.case, f"ref_{k}") for k in ("dialogue", "background", "singing")},
        spans, speech, prediction,
    )
