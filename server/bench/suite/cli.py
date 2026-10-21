"""CLI for local category benchmarks; the legacy `bench run` command remains available."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from . import datasets
from .adapters import preflight
from .catalog import default_suite
from .evaluate import score_run
from .report import build_report, compare_models, review_packet, score_ratings
from .runner import _environment, build_plan, process, run_plan
from .schema import DEFAULT_MANIFEST, DatasetSpec, Suite, load_suite


def _suite(args) -> Suite:
    return load_suite(args.manifest)


def _init(args) -> int:
    if args.manifest.exists():
        raise ValueError(f"manifest already exists: {args.manifest}")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(yaml.safe_dump(default_suite().model_dump(), sort_keys=False,
                                           allow_unicode=True))
    print(args.manifest)
    return 0


def _inventory(args) -> int:
    suite = _suite(args)
    rows = []
    for model in suite.models:
        status, reason = preflight(model, suite.self_hosted_hosts)
        rows.append({"id": model.id, "name": model.name, "category": model.category,
                     "adapter": model.adapter, "status": status, "reason": reason,
                     "revision": model.revision, "languages": model.languages,
                     "baseline": model.baseline})
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for row in rows:
            print(f"{row['id']:<44} {row['category']:<24} {row['status']}: {row['reason']}")
        print(f"\n{len(rows)} entries in {len(suite.categories)} categories")
    return 0


def _register(args) -> int:
    suite = _suite(args)
    spec = DatasetSpec.model_validate_json(args.spec.read_text())
    if spec.id in {s.id for s in suite.datasets}:
        raise ValueError(f"dataset already registered: {spec.id}")
    path = Path(spec.path)
    if not path.is_absolute():
        spec.path = str((args.spec.parent / path).resolve())
    if spec.category not in suite.categories:
        raise ValueError(f"unknown category: {spec.category}")
    datasets.read_examples(Path(spec.path), suite.categories[spec.category].task)
    suite.datasets.append(spec)
    args.manifest.write_text(yaml.safe_dump(suite.model_dump(), sort_keys=False, allow_unicode=True))
    print(f"registered {spec.id}")
    return 0


def _prepare(args) -> int:
    if args.format not in ("hf-asr", "demo") and args.input is None:
        raise ValueError(f"{args.format} requires --input")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    spec = DatasetSpec(id=args.id, category=args.category, path="examples.jsonl",
                       revision=args.revision, split=args.split, license=args.license,
                       source=args.source)
    if args.out.exists() and (args.out / "examples.jsonl").exists():
        raise ValueError("prepared dataset already exists; choose a new versioned directory")
    if args.format == "jsonl":
        # Resolve media paths relative to the original JSONL before relocating the manifest.
        task = _suite(args).categories[args.category].task
        rows = [r.model_dump() for r in datasets.read_examples(args.input, task)]
    elif args.format == "librispeech":
        rows = datasets.librispeech_rows(args.input, args.source_lang)
    elif args.format == "parallel":
        if args.target is None:
            raise ValueError("parallel import needs --target")
        rows = datasets.parallel_rows(args.input, args.target, args.source_lang, args.target_lang)
    elif args.format == "musdb":
        rows = datasets.musdb_rows(args.input)
    elif args.format == "rttm":
        if args.target is None:
            raise ValueError("RTTM import needs --input AUDIO_DIRECTORY --target REFERENCE.rttm")
        rows = datasets.rttm_rows(args.input, args.target, args.source_lang)
    elif args.format == "hf-asr":
        if args.repo is None:
            raise ValueError("hf-asr requires --repo")
        if args.revision in ("main", "latest", "unresolved"):
            raise ValueError("use an immutable dataset revision, not a moving branch")
        rows = datasets.hf_asr_rows(args.repo, args.config, args.revision, args.split, args.out,
                                   args.source_lang, args.text_column, args.audio_column,
                                   args.speaker_column, args.limit)
    elif args.format == "mixtures":
        if args.target is None:
            raise ValueError("mixtures need --input SPEECH_DIRECTORY --target BACKGROUND_DIRECTORY")
        rows = datasets.synthetic_mixtures(args.input, args.target, args.out, args.snr, args.seed)
    elif args.format == "demo":
        import wave
        args.out.mkdir(parents=True, exist_ok=True)
        audio = args.out / "silence.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(b"\0\0" * 16000)
        rows = [{"id": "silent-negative", "source_lang": "en", "group": "fixture",
                 "tags": ["synthetic-plumbing-only"],
                 "inputs": {"audio": str(audio.resolve()), "duration": 1.0},
                 "references": {"text": ""}}]
    else:
        raise ValueError(f"unknown format: {args.format}")
    path = datasets.write_dataset(rows, args.out, spec)
    task = _suite(args).categories[args.category].task
    datasets.read_examples(path, task)
    print(f"prepared {path}\nregister with: python -m bench suite --manifest {args.manifest} "
          f"register {args.out / 'dataset.json'}")
    return 0


def _validate(args) -> int:
    suite = _suite(args)
    plan = build_plan(suite, args.manifest, "smoke", args.models, args.categories, 1, 600, 15,
                      args.strict)
    problems = [j for j in plan["jobs"] if j["status"] not in ("ready", "excluded_hosted")]
    print(json.dumps({"models": len(suite.models), "datasets": len(suite.datasets),
                      "jobs": len(plan["jobs"]), "issues": problems}, indent=2))
    return 2 if problems else 0


def _run(args) -> int:
    suite = _suite(args)
    plan = build_plan(suite, args.manifest, args.tier, args.models, args.categories,
                      args.repeats, args.timeout, args.min_available_gib, args.strict)
    if args.dry_run:
        print(json.dumps({"fingerprint": plan["fingerprint"], "jobs": plan["jobs"]}, indent=2))
        return 0
    result = run_plan(plan, args.out, args.resume, args.retry_failed)
    print(f"saved {args.out / 'index.json'}")
    return 2 if any(j["status"] not in ("ok", "excluded_hosted", "unsupported_language")
                    for j in result["jobs"]) else 0


def _score(args) -> int:
    if not args.worker:
        import fcntl
        run = args.run.resolve()
        plan = json.loads((run / "plan.json").read_text())
        command = [sys.executable, "-m", "bench.suite.cli", "score", str(run), "--worker"]
        if args.ml:
            command.append("--ml")
        if args.scoring_config:
            command += ["--scoring-config", str(args.scoring_config.resolve())]
        with (run / ".score.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("another scorer owns this run") from exc
            info = process(command, Path(__file__).resolve().parents[2], _environment(run),
                           run / "scoring.log", args.timeout, plan["min_available_gib"])
        print((run / "scoring.log").read_text())
        if info["status"] in ("timeout", "memory_guard"):
            print(f"scoring stopped: {info['status']}", file=sys.stderr)
            return 2
        return info["returncode"] if info["returncode"] in (0, 1, 2) else 1
    result = score_run(args.run.resolve(), args.ml, args.scoring_config)
    print(f"scored {len(result['records'])} predictions; saved {args.run / 'scores.json'}")
    incomplete = not result["records"] or any(r["status"] != "ok" for r in result["records"])
    return 2 if incomplete or any(j["status"] not in ("ok", "excluded_hosted", "unsupported_language")
                                  for j in result["jobs"]) else 0


def _report(args) -> int:
    report = build_report(args.run, args.bootstrap)
    print((args.run / "report.md").read_text())
    incomplete = any(r["status"] != "complete" for r in report["summary"])
    incomplete |= any(j["status"] not in ("ok", "excluded_hosted", "unsupported_language")
                       for j in report["coverage"])
    return 2 if incomplete or not report["summary"] else 0


def _compare(args) -> int:
    print(json.dumps(compare_models(args.run, args.a, args.b, args.dataset, args.metric,
                                     args.bootstrap), indent=2))
    return 0


def _review(args) -> int:
    review_packet(args.run, args.out, args.count, args.raters)
    print(args.out / "ratings.csv")
    return 0


def _ratings(args) -> int:
    result = score_ratings(args.directory, args.min_raters)
    print(json.dumps(result["summary"], indent=2))
    return 0 if result["summary"] else 2


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bench suite", description="Local model category benchmarks")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("init", help="create a complete shortlist manifest").set_defaults(func=_init)
    inventory = sub.add_parser("inventory", help="show model coverage without loading weights")
    inventory.add_argument("--json", action="store_true")
    inventory.set_defaults(func=_inventory)
    register = sub.add_parser("register", help="register a prepared dataset.json in the manifest")
    register.add_argument("spec", type=Path)
    register.set_defaults(func=_register)
    prepare = sub.add_parser("prepare", help="normalize a dataset into the portable JSONL contract")
    prepare.add_argument("format", choices=["jsonl", "librispeech", "parallel", "musdb", "rttm",
                                            "hf-asr", "mixtures", "demo"])
    prepare.add_argument("--input", type=Path)
    prepare.add_argument("--target", type=Path)
    prepare.add_argument("--out", type=Path, required=True)
    for name in ("id", "category", "revision", "license", "source"):
        prepare.add_argument(f"--{name}", required=True)
    prepare.add_argument("--split", default="test")
    prepare.add_argument("--source-lang", default="und")
    prepare.add_argument("--target-lang", default="und")
    prepare.add_argument("--repo")
    prepare.add_argument("--config")
    prepare.add_argument("--text-column", default="transcription")
    prepare.add_argument("--audio-column", default="audio")
    prepare.add_argument("--speaker-column")
    prepare.add_argument("--limit", type=int)
    prepare.add_argument("--snr", nargs="+", type=float, default=[-5, 0, 5, 10, 20])
    prepare.add_argument("--seed", type=int, default=20261013)
    prepare.set_defaults(func=_prepare)
    validate = sub.add_parser("validate", help="validate model and dataset readiness")
    validate.add_argument("--strict", action="store_true")
    validate.set_defaults(func=_validate)
    run = sub.add_parser("run", help="run a reproducible matrix in isolated processes")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--tier", choices=list(("smoke", "pilot", "full")), default="smoke")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--timeout", type=float, default=1800)
    run.add_argument("--min-available-gib", type=float, default=15)
    run.add_argument("--strict", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    run.set_defaults(func=_run)
    for cmd in (validate, run):
        cmd.add_argument("--models", nargs="+")
        cmd.add_argument("--categories", nargs="+")
    score = sub.add_parser("score", help="score saved predictions without repeating inference")
    score.add_argument("run", type=Path)
    score.add_argument("--ml", action="store_true", help="enable independently configured local ML judges")
    score.add_argument("--scoring-config", type=Path)
    score.add_argument("--timeout", type=float, default=86400)
    score.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    score.set_defaults(func=_score)
    report = sub.add_parser("report", help="write Markdown, JSON and CSV reports")
    report.add_argument("run", type=Path)
    report.add_argument("--bootstrap", type=int, default=200)
    report.set_defaults(func=_report)
    compare = sub.add_parser("compare", help="paired bootstrap of models on shared examples")
    compare.add_argument("run", type=Path)
    compare.add_argument("a")
    compare.add_argument("b")
    compare.add_argument("--dataset", required=True)
    compare.add_argument("--metric", required=True)
    compare.add_argument("--bootstrap", type=int, default=1000)
    compare.set_defaults(func=_compare)
    review = sub.add_parser("review", help="export blinded media and human-rating forms")
    review.add_argument("run", type=Path)
    review.add_argument("--out", type=Path, required=True)
    review.add_argument("--count", type=int, default=100)
    review.add_argument("--raters", type=int, default=3)
    review.set_defaults(func=_review)
    ratings = sub.add_parser("ratings", help="score completed human-rating CSV forms")
    ratings.add_argument("directory", type=Path)
    ratings.add_argument("--min-raters", type=int, default=3)
    ratings.set_defaults(func=_ratings)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
