"""Rescore immutable predictions, with optional independently configured local evaluators."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from .adapters import Adapter
from .runner import _environment, process
from .schema import ModelSpec, Suite, assert_local_options, atomic_json, digest, file_hash
from .scoring import metric, parse_syncnet, score_example, text_metrics
from .worker import redact


class LocalEvaluators:
    def __init__(self, config: dict, hosts: list[str]):
        assert_local_options(config, hosts)
        self.config, self.hosts = config, hosts
        self.asr = self.encoder = self.comet = None

    def tts(self, row: dict, pred: dict) -> tuple[dict, dict]:
        scores, stats = {}, {}
        if "asr" in self.config:
            options = self.config["asr"]
            if self.asr is None:
                spec = ModelSpec.model_validate(options)
                if spec.adapter == "command":
                    raise ValueError("TTS ASR judge needs a built-in local ASR adapter")
                self.asr = Adapter(spec, "asr", self.hosts)
            inp = {**row, "inputs": {"audio": pred["audio"]}, "source_lang": row["target_lang"]}
            result = asyncio.run(self.asr.predict(inp, Path(pred["audio"]).parent))
            scores, stats = text_metrics(row["inputs"]["text"], result["text"])
            scores = {f"round_trip_{k}": v for k, v in scores.items()}
            stats["judge_transcript"] = result["text"]
        if "speaker" in self.config and row["inputs"].get("speaker_reference"):
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
            from bench.metrics.tts import _load_mono_16k

            options = self.config["speaker"]
            device = options.get("device", "cpu")
            if self.encoder is None:
                self.encoder = EncoderClassifier.from_hparams(source=options["model"],
                                                               run_opts={"device": device})
            with torch.inference_mode():
                a = self.encoder.encode_batch(_load_mono_16k(Path(pred["audio"])).to(device))
                b = self.encoder.encode_batch(_load_mono_16k(
                    Path(row["inputs"]["speaker_reference"])).to(device))
                value = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
            scores["speaker_similarity"] = metric(value, True, "cosine", options["model"])
        return scores, stats

    def translation(self, row: dict, pred: dict) -> dict:
        if "comet" not in self.config:
            return {}
        from comet import download_model, load_from_checkpoint

        options = self.config["comet"]
        languages = options.get("languages", [])
        if not {row["source_lang"], row["target_lang"]} <= set(languages):
            return {"comet": metric(None, True, "score", "language outside configured judge coverage")}
        if self.comet is None:
            checkpoint = options["model"]
            if not Path(checkpoint).is_file():
                checkpoint = download_model(checkpoint)
            self.comet = load_from_checkpoint(checkpoint)
        result = self.comet.predict([{"src": row["inputs"]["text"], "mt": pred["text"],
                                      "ref": row["references"]["text"]}], batch_size=1,
                                    gpus=int(options.get("gpus", 0)))
        return {"comet": metric(float(result.scores[0]), True, "score", options["model"])}


def external_scores(config: dict, row: dict, prediction: dict, directory: Path,
                    min_memory: float) -> dict:
    """Evaluate with a user-configured local command; no shell expansion or hosted judge."""
    directory.mkdir(parents=True, exist_ok=True)
    request, output = directory / "request.json", directory / "scores.json"
    atomic_json(request, {"example": row, "prediction": prediction})
    output.unlink(missing_ok=True)
    replacements = {"{request}": str(request), "{output}": str(output),
                    "{video}": prediction.get("video", ""), "{audio}": prediction.get("audio", ""),
                    "{workdir}": str(directory), "{python}": sys.executable}
    command = [replacements.get(token, token) for token in config["command"]]
    log = directory / "evaluator.log"
    info = process(command, Path(config.get("cwd", directory)), _environment(directory), log,
                   float(config.get("timeout", 600)), min_memory)
    if info["status"] != "ok":
        raise ValueError(f"evaluator {info['status']}; see {log}")
    if config.get("format", "json") == "syncnet":
        return parse_syncnet(log.read_text())
    scores = json.loads(output.read_text())
    if not isinstance(scores, dict):
        raise ValueError("evaluator must return a metric-name -> metric-object JSON map")
    normalized = {}
    for name, item in scores.items():
        if not isinstance(item, dict) or not isinstance(item.get("higher_is_better"), bool):
            raise ValueError(f"evaluator metric {name} requires value and higher_is_better")
        normalized[name] = metric(item["value"], item["higher_is_better"],
                                   item.get("unit", "score"), item.get("note", "local evaluator"))
    return normalized


def score_run(run: Path, ml: bool = False, scoring_config: Path | None = None) -> dict:
    plan = json.loads((run / "plan.json").read_text())
    index = json.loads((run / "index.json").read_text())
    suite = Suite.model_validate(plan["suite"])
    config = suite.scoring
    if scoring_config:
        import yaml
        config = yaml.safe_load(scoring_config.read_text()) or {}
    assert_local_options(config, suite.self_hosted_hosts)
    judges = LocalEvaluators(config, suite.self_hosted_hosts)
    from .runner import code_fingerprint
    output = {"fingerprint": plan["fingerprint"], "scoring": config, "ml": ml,
              "scoring_fingerprint": digest({"config": config, "ml": ml, "code": code_fingerprint()}),
              "records": [], "jobs": []}
    for job in index["jobs"]:
        path = Path(job["directory"]) / "predictions.jsonl"
        summary = dict(job)
        if not path.is_file() or not job.get("predictions_sha256"):
            output["jobs"].append(summary)
            continue
        if file_hash(path) != job["predictions_sha256"]:
            raise ValueError(f"predictions changed since inference: {path}")
        for name, expected in job.get("artifact_hashes", {}).items():
            if not Path(name).is_file() or file_hash(Path(name)) != expected:
                raise ValueError(f"prediction artifact changed since inference: {name}")
        dataset = plan["datasets"][job["dataset"]]
        examples = {r["id"]: r for r in dataset["examples"]}
        category = suite.categories[job["category"]]
        seen = set()
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record["id"] not in examples or record["id"] in seen:
                raise ValueError(f"duplicate/unexpected prediction ID in {path}")
            seen.add(record["id"])
            row = examples[record["id"]]
            record.update(model=job["model"], category=job["category"], dataset=job["dataset"],
                          repeat=job["repeat"], source_lang=row["source_lang"],
                          target_lang=row["target_lang"], group=row["group"] or row["id"],
                          tags=row["tags"], scores={}, stats={})
            if record["status"] == "ok":
                try:
                    scores, stats = score_example(category.task, row, record["prediction"])
                    record["scores"], record["stats"] = scores, stats
                    if ml and category.task == "tts":
                        additional, extra_stats = judges.tts(row, record["prediction"])
                        scores.update(additional)
                        stats.update(extra_stats)
                    elif ml and category.task == "translation":
                        scores.update(judges.translation(row, record["prediction"]))
                    external = config.get("external", {}).get(job["category"])
                    if external:
                        scores.update(external_scores(external, row, record["prediction"],
                                      Path(job["directory"]) / "evaluation" / digest(row["id"])[:16],
                                      plan["min_available_gib"]))
                    seconds = record.get("seconds")
                    duration = stats.get("generated_seconds") if category.task == "tts" \
                        else row["inputs"].get("duration")
                    if duration and seconds is not None:
                        scores["rtf"] = metric(seconds / duration, False,
                                               note="wall seconds / audio seconds")
                    if seconds is not None:
                        scores["latency"] = metric(seconds, False, "s", record.get("timing_kind", ""))
                    # Aggregate-only scores (EER etc.) are checked by the report, not per record.
                except Exception as exc:
                    record.update(status="score_failed", reason=redact(f"{type(exc).__name__}: {exc}"))
            output["records"].append(record)
        missing = set(examples) - seen - set(job.get("unsupported_ids", []))
        for uid in sorted(missing):
            row = examples[uid]
            output["records"].append({"id": uid, "model": job["model"], "category": job["category"],
                "dataset": job["dataset"], "repeat": job["repeat"], "status": "missing_prediction",
                "source_lang": row["source_lang"], "target_lang": row["target_lang"],
                "group": row["group"] or uid, "tags": row["tags"], "scores": {}, "stats": {}})
        output["jobs"].append(summary)
        atomic_json(run / "scores.json", output)
    atomic_json(run / "scores.json", output)
    return output
