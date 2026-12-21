"""Translate-stage metrics.

Reference-free: time-budget compliance (reusing the app's own `max_chars_for`) and an LLM judge
(adequacy + fluency, 1-5). Ground truth (when ref_translation.jsonl exists): chrF via sacrebleu.

The judge endpoint is pinned independently of the translation provider under test via
``OPENDUB_BENCH_JUDGE_BASE_URL`` / ``OPENDUB_BENCH_JUDGE_MODEL`` (optional
``OPENDUB_BENCH_JUDGE_API_KEY``). Without them it falls back to the configured
``translation.openai_compatible`` endpoint, and the metric note says SELF-JUDGE when that is also
the model that produced the translations — those scores are fine for regression checks and
useless for comparing translation models.
"""
from __future__ import annotations

import json
import os

import httpx

from app import config
from app.providers.translation._llm import max_chars_for

from .base import Metric, MetricContext, load_jsonl, missing

_JUDGE_SYSTEM = (
    "You are a strict bilingual dubbing-translation judge. For each item you are given the source "
    "line and its {lang} translation. Score two axes from 1 (terrible) to 5 (perfect):\n"
    "- adequacy: does the translation preserve the source meaning?\n"
    "- fluency: is the {lang} natural, colloquial spoken dialogue?\n"
    "Return ONLY a JSON array of objects {{\"n\":<int>,\"adequacy\":<1-5>,\"fluency\":<1-5>}}, "
    "one per item, no prose."
)

_LANG_NAMES = {
    "en": "English", "hi": "Hindi", "ja": "Japanese", "zh": "Chinese", "ko": "Korean",
    "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian",
    "ru": "Russian", "ar": "Arabic", "id": "Indonesian", "ta": "Tamil", "te": "Telugu",
    "bn": "Bengali", "mr": "Marathi",
}


def _lang_name(code: str) -> str:
    return _LANG_NAMES.get(code.lower(), code)


def _judge_endpoint(ctx: MetricContext) -> tuple[str, str, str, str] | None:
    """(base_url, model, api_key, note) for the judge, or None when nothing is configured."""
    if os.environ.get("OPENDUB_BENCH_DISABLE_JUDGE") == "1":
        return None
    env_url = os.environ.get("OPENDUB_BENCH_JUDGE_BASE_URL", "").rstrip("/")
    env_model = os.environ.get("OPENDUB_BENCH_JUDGE_MODEL", "")
    if env_url and env_model:
        return env_url, env_model, os.environ.get("OPENDUB_BENCH_JUDGE_API_KEY", ""), "pinned judge"
    opts = config.provider_options("translation.openai_compatible")
    base_url = str(opts.get("base_url") or "").rstrip("/")
    model = str(opts.get("model") or "")
    if not base_url or not model:
        return None
    choice = ctx.project.pipeline.translation
    self_judge = (choice.provider_id == "translation.openai_compatible"
                  and str(choice.options.get("model") or model) == model)
    note = ("SELF-JUDGE: same model as the translation provider; set "
            "OPENDUB_BENCH_JUDGE_MODEL/_BASE_URL for a fair comparison" if self_judge
            else "judge = configured openai_compatible endpoint")
    return base_url, model, str(opts.get("api_key") or ""), note


async def score(ctx: MetricContext) -> list[Metric]:
    segs = [s for s in ctx.project.segments if s.translated_text.strip()]
    out: list[Metric] = []
    if not segs:
        return [missing("translate.budget_compliance", "no translated segments")]

    # --- reference-free: time-budget compliance ---
    within = 0
    overshoot = 0.0
    for s in segs:
        budget = max_chars_for(s.duration)
        length = len(s.translated_text)
        if length <= budget:
            within += 1
        else:
            overshoot += (length - budget) / budget
    out.append(
        Metric("translate.budget_compliance", round(within / len(segs), 3), "ratio", "free",
               higher_is_better=True,
               note=f"{within}/{len(segs)} lines within their ~18 char/s spoken-time budget")
    )
    out.append(
        Metric("translate.mean_overshoot", round(overshoot / len(segs), 3), "ratio", "free",
               higher_is_better=False, note="mean fractional overrun of over-budget lines")
    )

    # --- reference-free: LLM judge (pinned via env, else the configured endpoint) ---
    out.extend(await _judge(ctx, segs))

    # --- ground truth: chrF ---
    out.append(await _chrf(ctx, segs))
    return out


async def _judge(ctx: MetricContext, segs) -> list[Metric]:
    endpoint = _judge_endpoint(ctx)
    if endpoint is None:
        return [missing("translate.judge_adequacy", "no judge endpoint configured "
                        "(OPENDUB_BENCH_JUDGE_* or translation.openai_compatible)", unit="1-5")]
    base_url, model, api_key, how = endpoint
    items = [{"n": i, "source": s.source_text, "translation": s.translated_text}
             for i, s in enumerate(segs)]
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    system = _JUDGE_SYSTEM.format(lang=_lang_name(ctx.case.target_lang))
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json={
                    "model": model, "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
                    ],
                },
            )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        scores = _parse_scores(content)
    except Exception as e:  # noqa: BLE001 - network / parse: report as uncomputed, never crash
        return [missing("translate.judge_adequacy", f"judge call failed: {str(e)[:80]}", unit="1-5")]

    if not scores:
        return [missing("translate.judge_adequacy", "judge returned no parseable scores", unit="1-5")]
    adeq = [x["adequacy"] for x in scores if "adequacy" in x]
    flu = [x["fluency"] for x in scores if "fluency" in x]
    res = []
    if adeq:
        res.append(Metric("translate.judge_adequacy", round(sum(adeq) / len(adeq), 2), "1-5",
                          "free", higher_is_better=True,
                          note=f"LLM judge ({model}), n={len(adeq)}; {how}"))
    if flu:
        res.append(Metric("translate.judge_fluency", round(sum(flu) / len(flu), 2), "1-5",
                          "free", higher_is_better=True,
                          note=f"LLM judge ({model}), n={len(flu)}; {how}"))
    return res or [missing("translate.judge_adequacy", "judge scores empty", unit="1-5")]


def _parse_scores(content: str) -> list[dict]:
    content = content.strip()
    if content.startswith("```"):  # strip markdown fences
        content = content.split("```")[1] if "```" in content[3:] else content.strip("`")
        content = content.removeprefix("json").strip()
    start, end = content.find("["), content.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        data = json.loads(content[start : end + 1])
        return [x for x in data if isinstance(x, dict)]
    except json.JSONDecodeError:
        return []


async def _chrf(ctx: MetricContext, segs) -> Metric:
    if not ctx.case.has("ref_translation"):
        return missing("translate.chrf", "no ref_translation.jsonl", provenance="gt")
    try:
        import sacrebleu
    except ImportError:
        return missing("translate.chrf", "sacrebleu not installed (bench extra)", provenance="gt")
    refs = [r.get("text", "") for r in load_jsonl(ctx.case.ref_translation)]
    hyps = [s.translated_text for s in sorted(segs, key=lambda s: s.start)]
    if len(refs) != len(hyps):
        return missing("translate.chrf",
                       f"ref/hyp length mismatch ({len(refs)} vs {len(hyps)})", provenance="gt")
    chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    return Metric("translate.chrf", round(chrf, 2), "0-100", "gt", higher_is_better=True,
                  note="sacrebleu chrF vs ref_translation")
