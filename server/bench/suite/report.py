"""Category/language reports and paired cluster bootstrap comparisons."""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from .schema import Suite, atomic_json, digest
from .scoring import summarize


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * fraction
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def bootstrap(records: list[dict], task: str, keys: list[str], seed: int, draws: int) -> dict:
    clusters = defaultdict(list)
    for row in records:
        clusters[row["group"]].append(row)
    if len(clusters) < 2 or draws < 1:
        return {}
    groups, rng = list(clusters.values()), random.Random(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(draws):
        selected = [r for _ in groups for r in rng.choice(groups)]
        values = summarize(selected, task)
        for key in keys:
            value = values.get(key, {}).get("value")
            if value is not None:
                samples[key].append(value)
    return {key: [percentile(values, 0.025), percentile(values, 0.975)]
            for key, values in samples.items()}


def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def build_report(run: Path, draws: int = 200) -> dict:
    plan = json.loads((run / "plan.json").read_text())
    scored = json.loads((run / "scores.json").read_text())
    suite = Suite.model_validate(plan["suite"])
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for record in scored["records"]:
        key = (record["category"], record["dataset"], record["source_lang"],
               record["target_lang"], record["model"])
        buckets[key].append(record)
    summaries = []
    for (category, dataset, source, target, model), records in sorted(buckets.items()):
        spec = suite.categories[category]
        primary = list(spec.primary_metrics)
        if spec.task in ("asr", "ocr") and source in ("ja", "zh", "th", "km", "lo", "my"):
            primary = [name for name in primary if name != "wer"]
        valid = [r for r in records if r["status"] == "ok"]
        values = summarize(valid, spec.task)
        confidence = bootstrap(valid, spec.task, primary, suite.seed, draws)
        for key, interval in confidence.items():
            values[key]["ci95"] = interval
        missing = [name for name in primary if values.get(name, {}).get("value") is None]
        latency = [r["seconds"] for r in valid if "seconds" in r]
        later = [r["seconds"] for r in valid if "seconds" in r
                 and r.get("timing_kind") == "subsequent_call"]
        summary = {"category": category, "dataset": dataset, "source_lang": source,
                   "target_lang": target, "model": model, "metrics": values,
                   "observations": len(records), "successful": len(valid),
                   "examples": len({r["id"] for r in records}),
                   "failure_rate": 1 - len(valid) / len(records),
                   "missing_primary_metrics": missing,
                   "primary_metrics": primary,
                   "status": "complete" if not missing and len(valid) == len(records) else "incomplete",
                   "latency_p50_s": percentile(latency, 0.5),
                   "latency_p95_s": percentile(latency, 0.95),
                   "subsequent_latency_p50_s": percentile(later, 0.5),
                   "peak_process_rss_mib": max((r.get("peak_process_rss_mib", 0)
                                                 for r in records), default=0), "slices": {}}
        for tag in sorted({t for r in records for t in r["tags"]}):
            selected = [r for r in records if tag in r["tags"]]
            summary["slices"][tag] = {"observations": len(selected),
                "successful": sum(r["status"] == "ok" for r in selected),
                "metrics": summarize([r for r in selected if r["status"] == "ok"], spec.task)}
        summaries.append(summary)
    report = {"fingerprint": plan["fingerprint"], "tier": plan["tier"],
              "scoring_fingerprint": scored["scoring_fingerprint"],
              "bootstrap_draws": draws, "summary": summaries, "coverage": scored["jobs"],
              "notes": ["Quality scores are conditional on successful predictions; compare failure rates.",
                        "CI resamples recording/speaker groups; repeats remain within each cluster.",
                        "Language/condition scores are kept separate; there is no cross-category score.",
                        "Subsequent-call latency is not guaranteed warm: some upstream providers reload.",
                        "Host available memory measures the whole machine, including unified APU memory."]}
    atomic_json(run / "summary.json", report)
    with (run / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["category", "dataset", "source_lang", "target_lang", "model", "status",
                         "successful", "observations", "metric", "value", "ci_low", "ci_high"])
        for row in summaries:
            for key, value in row["metrics"].items():
                interval = value.get("ci95", [None, None])
                writer.writerow([row[k] for k in ("category", "dataset", "source_lang", "target_lang",
                                                   "model", "status", "successful", "observations")]
                                + [key, value["value"], *interval])
    lines = ["# OpenDub local model benchmark results", "", f"Tier: **{plan['tier']}**.", "",
             "| Category | Dataset | Languages | Model | Status | Completed | Primary metrics |",
             "|---|---|---|---|---|---|---|"]
    for row in summaries:
        cells = []
        for name in row["primary_metrics"]:
            item = row["metrics"].get(name, {})
            value = item.get("value")
            label = "not computed" if value is None else f"{value:.4f}"
            if "ci95" in item:
                label += f" [{item['ci95'][0]:.4f}, {item['ci95'][1]:.4f}]"
            cells.append(f"{name}: {label}")
        lines.append("| " + " | ".join(map(_cell, [row["category"], row["dataset"],
            f"{row['source_lang']} → {row['target_lang']}", row["model"], row["status"],
            f"{row['successful']}/{row['observations']}", "; ".join(cells)])) + " |")
    lines += ["", "## Coverage and blocked runs", "",
              "| Model | Dataset | Status | Reason |", "|---|---|---|---|"]
    for job in scored["jobs"]:
        lines.append("| " + " | ".join(map(_cell, [job["model"], job.get("dataset") or "—",
                     job["status"], job.get("reason", "")])) + " |")
    lines += ["", *[f"- {note}" for note in report["notes"]], ""]
    (run / "report.md").write_text("\n".join(lines))
    return report


def compare_models(run: Path, a: str, b: str, dataset: str, metric_name: str,
                   draws: int = 1000) -> dict:
    plan = json.loads((run / "plan.json").read_text())
    scored = json.loads((run / "scores.json").read_text())
    suite = Suite.model_validate(plan["suite"])
    spec = plan["datasets"][dataset]["spec"]
    task = suite.categories[spec["category"]].task
    rows = [r for r in scored["records"] if r["dataset"] == dataset]
    def select(model):
        return {(r["id"], r["repeat"]): r for r in rows if r["model"] == model and r["status"] == "ok"}
    left, right = select(a), select(b)
    shared = sorted(left.keys() & right.keys())
    if not shared:
        raise ValueError("no paired successful examples")
    # Do not average different language pairs into one comparison.
    pairs = {(left[k]["source_lang"], left[k]["target_lang"]) for k in shared}
    if len(pairs) != 1:
        raise ValueError("comparison requires a dataset containing one language pair")
    clusters = defaultdict(list)
    for key in shared:
        clusters[left[key]["group"]].append(key)
    def difference(keys):
        before = summarize([left[k] for k in keys], task).get(metric_name, {}).get("value")
        after = summarize([right[k] for k in keys], task).get(metric_name, {}).get("value")
        return after - before if before is not None and after is not None else None
    delta = difference(shared)
    if delta is None:
        raise ValueError(f"metric is not available: {metric_name}")
    groups, rng, samples = list(clusters.values()), random.Random(suite.seed), []
    if len(groups) >= 2:
        for _ in range(draws):
            value = difference([k for _ in groups for k in rng.choice(groups)])
            if value is not None:
                samples.append(value)
    result = {"a": a, "b": b, "dataset": dataset, "metric": metric_name, "delta_b_minus_a": delta,
              "paired_observations": len(shared), "a_successful": len(left), "b_successful": len(right),
              "ci95": [percentile(samples, 0.025), percentile(samples, 0.975)],
              "note": "Paired successful subset only; inspect failures and unmatched coverage separately."}
    atomic_json(run / f"comparison-{digest([a, b, dataset, metric_name])[:12]}.json", result)
    return result


def review_packet(run: Path, dest: Path, count: int = 100, raters: int = 3) -> None:
    if count < 1 or raters < 1:
        raise ValueError("count and raters must be positive")
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("review destination must be empty")
    dest.mkdir(parents=True, exist_ok=True)
    plan = json.loads((run / "plan.json").read_text())
    scored = json.loads((run / "scores.json").read_text())
    rng = random.Random(plan["suite"]["seed"])
    records = [r for r in scored["records"] if r["status"] == "ok" and r["repeat"] == 0]
    rng.shuffle(records)
    # Sample example IDs first, then include all models for the same examples.
    chosen = list(dict.fromkeys((r["dataset"], r["id"]) for r in records))[:count]
    records = [r for r in records if (r["dataset"], r["id"]) in chosen]
    key, rows = {}, []
    for i, record in enumerate(records):
        uid = f"sample-{i + 1:04d}"
        key[uid] = {k: record[k] for k in ("model", "dataset", "id", "category")}
        example = next(r for r in plan["datasets"][record["dataset"]]["examples"]
                       if r["id"] == record["id"])
        pred = record["prediction"]
        # Blind artifact filenames: original job paths may reveal the model.
        asset = pred.get("audio", pred.get("video"))
        target = ""
        if asset:
            import shutil
            path = dest / (uid + Path(asset).suffix)
            shutil.copyfile(asset, path)
            target = path.name
        references = {}
        for label, source in [("source_media", example["inputs"].get("audio",
                               example["inputs"].get("video"))),
                              ("speaker_reference", example["inputs"].get("speaker_reference"))]:
            if source:
                import shutil
                path = dest / (uid + "-" + label + Path(source).suffix)
                shutil.copyfile(source, path)
                references[label] = path.name
        for rater in range(1, raters + 1):
            rows.append([uid, f"rater-{rater}", example["source_lang"], example["target_lang"],
                         example["inputs"].get("text", ""), example["references"].get("text", ""),
                         pred.get("text", ""), target, references.get("source_media", ""),
                         references.get("speaker_reference", ""), "", "", "", "", ""])
    rng.shuffle(rows)
    with (dest / "ratings.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", "rater", "source_lang", "target_lang", "source_text",
                         "reference_text", "prediction_text", "media", "source_media",
                         "speaker_reference", "adequacy", "naturalness",
                         "speaker_similarity", "synchronization", "notes"])
        writer.writerows(rows)
    atomic_json(dest / "private-key.json", key)


def score_ratings(directory: Path, min_raters: int = 3) -> dict:
    """Import human scores, require distinct raters, and preserve unrated dimensions."""
    if min_raters < 1:
        raise ValueError("minimum raters must be positive")
    key = json.loads((directory / "private-key.json").read_text())
    buckets = defaultdict(list)
    seen = set()
    with (directory / "ratings.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            identity = (row["sample"], row["rater"])
            if row["sample"] not in key or identity in seen or not row["rater"].strip():
                raise ValueError("unknown sample or duplicate/empty human rater")
            seen.add(identity)
            for dimension in ("adequacy", "naturalness", "speaker_similarity", "synchronization"):
                if row[dimension].strip():
                    value = float(row[dimension])
                    if not 1 <= value <= 5:
                        raise ValueError("human ratings must be in [1, 5]")
                    buckets[(row["sample"], dimension)].append(value)
    sample_scores, summary = [], defaultdict(list)
    for sample, labels in key.items():
        for dimension in ("adequacy", "naturalness", "speaker_similarity", "synchronization"):
            values = buckets[(sample, dimension)]
            enough = len(values) >= min_raters
            item = {**labels, "sample": sample, "dimension": dimension, "raters": len(values),
                    "mean": sum(values) / len(values) if enough else None}
            sample_scores.append(item)
            if enough:
                summary[(labels["model"], labels["dataset"], dimension)].append(item["mean"])
    result = {"minimum_raters": min_raters, "samples": sample_scores, "summary": []}
    for (model, dataset, dimension), values in sorted(summary.items()):
        rng, estimates = random.Random(20261013), []
        if len(values) >= 2:
            estimates = [sum(rng.choices(values, k=len(values))) / len(values) for _ in range(1000)]
        result["summary"].append({"model": model, "dataset": dataset, "dimension": dimension,
            "mean": sum(values) / len(values), "n": len(values),
            "ci95": [percentile(estimates, 0.025), percentile(estimates, 0.975)]})
    atomic_json(directory / "human-scores.json", result)
    return result
