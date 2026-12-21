"""Lip-sync metrics — INTERFACE ONLY (v1).

The scoring slot is defined so the harness reports lip-sync as a first-class stage, but nothing
is scored yet. Only live-action cases (``weekly_address_20161231``) can be scored this way:
LatentSync's face detector cannot process 2D anime.

When implemented, this will wrap LatentSync's own evaluator, ``eval/eval_sync_conf.py`` in the
LatentSync repository (SyncNet confidence + LSE-C/LSE-D), run against ``render/lipsync.mp4``.
Keep the ``score(ctx)`` signature identical.
"""
from __future__ import annotations


from .base import Metric, MetricContext, missing


async def score(ctx: MetricContext) -> list[Metric]:
    stage = ctx.project.stages.get("lipsync")
    status = stage.status if stage else "pending"
    if status == "skipped":
        return [missing("lipsync.sync_confidence", "lipsync provider is 'none' (stage skipped)",
                        provenance="free")]
    return [
        missing(
            "lipsync.sync_confidence",
            "not implemented in v1 — will wrap LatentSync eval_sync_conf.py (SyncNet)",
            provenance="free",
        )
    ]
