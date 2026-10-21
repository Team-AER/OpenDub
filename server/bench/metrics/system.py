"""System metrics: per-stage wall time, peak memory, and realtime factor.

Timing/memory windows are captured by the runner (see runner.py) and passed through
``MetricContext.stage_timing`` as
``{stage: {"seconds": float, "peak_vram_mib": float, "peak_mem_used_mib": float}}``.

Two memory numbers because they come from different sources: ``peak_vram`` is nvidia-smi's
``memory.used`` (reads N/A on unified-memory APUs such as the GB10, so it is omitted when 0) and
``peak_mem_used`` is ``MemTotal - MemAvailable`` from /proc/meminfo, which on an APU is the one
shared pool that both CPU and GPU allocate from and therefore the number that predicts an OOM.
"""
from __future__ import annotations

from app.models import STAGE_ORDER

from .base import Metric, MetricContext


async def score(ctx: MetricContext) -> list[Metric]:
    out: list[Metric] = []
    media_dur = ctx.project.media.duration if ctx.project.media else 0.0
    total = 0.0
    peak_vram = 0.0
    peak_mem = 0.0
    for stage in STAGE_ORDER:
        t = ctx.stage_timing.get(stage)
        if not t:
            continue
        secs = t.get("seconds", 0.0)
        vram = t.get("peak_vram_mib", 0.0)
        mem = t.get("peak_mem_used_mib", 0.0)
        total += secs
        peak_vram = max(peak_vram, vram)
        peak_mem = max(peak_mem, mem)
        parts = []
        if vram:
            parts.append(f"peak VRAM {vram:.0f} MiB")
        if mem:
            parts.append(f"peak mem used {mem / 1024:.1f} GiB")
        out.append(Metric(f"time.{stage}", round(secs, 1), "s", "free", higher_is_better=False,
                          note="; ".join(parts) or "wall time"))
    if total:
        out.append(Metric("time.total", round(total, 1), "s", "free", higher_is_better=False))
    if media_dur:
        out.append(Metric("time.realtime_factor", round(total / media_dur, 1), "x", "free",
                          higher_is_better=False,
                          note=f"{total:.0f}s to process {media_dur:.0f}s of media"))
    if peak_vram:
        out.append(Metric("system.peak_vram", round(peak_vram), "MiB", "free",
                          higher_is_better=False, note="nvidia-smi memory.used, max across stages"))
    if peak_mem:
        out.append(Metric("system.peak_mem_used", round(peak_mem), "MiB", "free",
                          higher_is_better=False,
                          note="MemTotal - MemAvailable, max across stages (unified CPU+GPU pool "
                               "on an APU; includes whatever else was resident, e.g. Ollama)"))
    return out
