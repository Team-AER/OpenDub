"""Song-preservation metrics (``song_mode == "keep_original"``).

Reference-free: how much of the timeline keeps the original vocals, and whether those vocals
actually survived into the master — Pearson correlation between the dub mix and the separated
vocals stem over the keep spans (minus any dubbed line that overlaps them). The mix trails the
stems by a few ms (ffmpeg's ``alimiter`` lookahead in the master pass), so the lag is estimated
by cross-correlation within ±``_MAX_LAG`` first; at that lag a preserved song correlates clearly
(> ~0.3 even under the music bed) while a karaoke mix sits near 0.

Ground truth (when ``ref_songs.jsonl`` exists — ``{"start": s, "end": e}`` per line, ``end``
clamped to the media duration): IoU of the keep spans against the sung spans, and the number of
sung lines that were dubbed anyway.
"""
from __future__ import annotations

import math

from app.pipeline.audio import Span, merge_spans, song_keep_spans

from .base import Metric, MetricContext, load_jsonl, missing

_DUB_PAD = 0.3  # seconds around each dubbed line excluded from the correlation window
_MAX_LAG = 0.05  # seconds of mix-vs-stem delay searched before correlating
_LAG_WINDOW = 10.0  # seconds of the longest window used to estimate that delay
_GRID = 0.01  # IoU grid (seconds)
_FREE = (("songs.kept_seconds", "s"), ("songs.vocal_correlation", "r"))
_GT = (("songs.region_iou", "ratio"), ("songs.sung_lines_dubbed", "count"))


async def score(ctx: MetricContext) -> list[Metric]:
    project = ctx.project
    if project.song_mode == "dub":
        reason = "song mode is 'dub'"
        return [missing(n, reason, unit=u) for n, u in _FREE] + [
            missing(n, reason, provenance="gt", unit=u) for n, u in _GT
        ]

    if getattr(project, "separation_target", "vocals") == "dialogue":
        reason = "dialogue separation retains singing in background; vocal keep-span metrics " \
                 "do not apply (use overlap reference metrics)"
        return [missing(n, reason, unit=u) for n, u in _FREE] + [
            missing(n, reason, provenance="gt", unit=u) for n, u in _GT
        ]

    keep = song_keep_spans(project)
    duration = project.media.duration if project.media else 0.0
    out = [
        Metric(
            "songs.kept_seconds", round(sum(e - s for s, e in keep), 2), "s", "free",
            note=f"{len(keep)} keep span(s) of {duration:.1f}s media",
        ),
        _vocal_correlation(ctx, keep),
    ]
    out.extend(_ground_truth(ctx, keep, duration))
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


def _vocal_correlation(ctx: MetricContext, keep: list[Span]) -> Metric:
    name = "songs.vocal_correlation"
    dub_mix, vocals = ctx.path("audio/dub_mix.wav"), ctx.path("audio/vocals.wav")
    if not dub_mix.exists() or not vocals.exists():
        return missing(name, "dub_mix.wav or vocals.wav not found", unit="r")
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return missing(name, "numpy/soundfile not installed (bench extra)", unit="r")

    project = ctx.project
    dubbed = merge_spans([
        (s.start - _DUB_PAD, s.end + _DUB_PAD)
        for s in project.segments if not project.keeps_original(s)
    ])
    windows = [w for k in keep for w in _subtract(k, dubbed)]
    if not windows:
        return missing(name, "no keep span free of dubbed lines", unit="r")

    # Accumulate Pearson sums window by window so a feature-length mix is never fully loaded.
    n = sx = sy = sxx = syy = sxy = 0.0
    with sf.SoundFile(str(dub_mix)) as fx, sf.SoundFile(str(vocals)) as fy:
        if fx.samplerate != fy.samplerate:
            return missing(name, "dub_mix/vocals sample-rate mismatch", unit="r")
        sr = fx.samplerate
        frames = min(len(fx), len(fy))
        lag = _estimate_lag(fx, fy, windows, sr, frames)
        for start, end in windows:
            i0, i1 = int(start * sr), min(int(end * sr), frames)
            if i1 <= i0:
                continue
            fx.seek(max(0, min(i0 + lag, frames)))
            fy.seek(i0)
            x = _mono(fx.read(i1 - i0, dtype="float64", always_2d=True))
            y = _mono(fy.read(i1 - i0, dtype="float64", always_2d=True))
            m = min(len(x), len(y))
            x, y = x[:m], y[:m]
            n += m
            sx += float(x.sum())
            sy += float(y.sum())
            sxx += float(np.dot(x, x))
            syy += float(np.dot(y, y))
            sxy += float(np.dot(x, y))
    if n == 0:
        return missing(name, "keep spans lie outside the audio", unit="r")
    var = (n * sxx - sx * sx) * (n * syy - sy * sy)
    if var <= 0:
        return missing(name, "silent dub_mix or vocals inside keep spans", unit="r")
    r = (n * sxy - sx * sy) / math.sqrt(var)
    return Metric(
        name, round(r, 3), "r", "free", higher_is_better=True,
        note=f"Pearson(dub_mix, vocals) over {n / sr:.1f}s of keep spans minus dubbed lines, "
             f"mix lag {lag} samples; ~0 means the original vocals were dropped (karaoke)",
    )


def _estimate_lag(fx, fy, windows: list[Span], sr: int, frames: int) -> int:
    """Samples by which the mix trails the vocals stem (positive = mix later), from an FFT
    cross-correlation of the longest window (first ``_LAG_WINDOW`` s) within ±``_MAX_LAG``."""
    import numpy as np

    start, end = max(windows, key=lambda w: w[1] - w[0])
    i0 = int(start * sr)
    i1 = min(int(min(end, start + _LAG_WINDOW) * sr), frames)
    max_lag = int(_MAX_LAG * sr)
    if i1 - i0 <= 2 * max_lag:
        return 0
    fx.seek(i0)
    fy.seek(i0)
    x = _mono(fx.read(i1 - i0, dtype="float64", always_2d=True))
    y = _mono(fy.read(i1 - i0, dtype="float64", always_2d=True))
    m = min(len(x), len(y))
    x, y = x[:m] - x[:m].mean(), y[:m] - y[:m].mean()
    size = 1 << (2 * m - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(y, size)), size)
    # cc[k] = sum_i x[i] * y[i - k]: index k (0..max_lag) is the mix trailing by k samples,
    # index size - k is it leading by k.
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([cc[: max_lag + 1], cc[-max_lag:]])
    return int(lags[int(np.argmax(vals))])


def _mono(x):
    return x.mean(axis=1) if x.ndim > 1 else x


def _grid(spans: list[Span]) -> list[tuple[int, int]]:
    return [(round(s / _GRID), round(e / _GRID)) for s, e in spans]


def _overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    """Total overlap (grid cells) of two sorted, non-overlapping interval lists."""
    total = i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _ground_truth(ctx: MetricContext, keep: list[Span], duration: float) -> list[Metric]:
    if not ctx.case.has("ref_songs"):
        return [missing(n, "no ref_songs.jsonl", provenance="gt", unit=u) for n, u in _GT]
    hi = duration if duration > 0 else None
    ref = merge_spans(
        [(float(r["start"]), float(r["end"])) for r in load_jsonl(ctx.case.ref_songs)], hi=hi
    )
    out: list[Metric] = []

    a, b = _grid(keep), _grid(ref)
    inter = _overlap(a, b)
    union = sum(e - s for s, e in a) + sum(e - s for s, e in b) - inter
    if union <= 0:
        out.append(missing("songs.region_iou", "no song spans in keep or ref_songs",
                           provenance="gt", unit="ratio"))
    else:
        out.append(
            Metric(
                "songs.region_iou", round(inter / union, 3), "ratio", "gt",
                higher_is_better=True,
                note=f"keep spans vs {len(ref)} ref song span(s) on a {_GRID * 1000:.0f} ms grid",
            )
        )

    project = ctx.project
    dubbed = [
        s for s in project.segments
        if not project.keeps_original(s)
        and any(lo <= (s.start + s.end) / 2 < hi for lo, hi in ref)
    ]
    out.append(
        Metric(
            "songs.sung_lines_dubbed", len(dubbed), "count", "gt", higher_is_better=False,
            note="dubbed segments whose midpoint lies inside a ref song span",
        )
    )
    return out
