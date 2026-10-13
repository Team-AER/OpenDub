"""Explicit separation-only comparisons, with isolated artifacts and optional speech ASR.

This command runs only named providers. Hosted providers require --allow-hosted; no default
model, API call, full dubbing pipeline or persistent project is created implicitly.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app import config
from app.media import ffmpeg
from app.providers.base import get_provider_class, load_all

from .cases import BenchCase
from .metrics.base import load_jsonl
from .metrics.dialogue import overlap_scores


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _redact(message: str) -> str:
    for key, value in os.environ.items():
        if len(value) >= 4 and any(tag in key.upper() for tag in ("TOKEN", "SECRET", "API_KEY")):
            message = message.replace(value, "[redacted]")
    return message[:2000]


def _component(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"invalid case/provider directory name: {value!r}")
    return value


def load_options(path: Path | None) -> dict:
    options = json.loads(path.read_text()) if path else {}
    if not isinstance(options, dict) or any(not isinstance(v, dict) for v in options.values()):
        raise ValueError("options JSON must map provider IDs to option objects")
    return options


async def compare_separation(
    cases: list[BenchCase], providers: list[str], output: Path,
    options: dict | None = None, *, allow_hosted: bool = False, asr_provider: str | None = None,
) -> dict:
    """Write one new directory per run; refuse to overwrite earlier outputs.

    Provider options use application settings/environment plus explicit JSON overrides. Only
    declared non-secret option fields are retained in the result. Audio references are never
    resampled to match a broken output: a mismatch produces null scores with an explanation.
    """
    if not cases or not providers or len(set(providers)) != len(providers):
        raise ValueError("select at least one case and distinct separation providers")
    if len({c.name for c in cases}) != len(cases):
        raise ValueError("case names must be distinct")
    load_all()
    classes = {}
    configured = {}
    secrets: list[str] = []
    selected = [(pid, "separation") for pid in providers]
    if asr_provider:
        selected.append((asr_provider, "asr"))
    for pid, kind in selected:
        _component(pid)
        cls = get_provider_class(pid)
        if cls.meta.kind != kind:
            raise ValueError(f"{pid} is not a {kind} provider")
        if cls.meta.runtime != "local" and not allow_hosted:
            raise ValueError(f"{pid} sends audio to a hosted service and may incur charges; "
                             "pass --allow-hosted to explicitly enable it")
        classes[pid] = cls
        configured[pid] = {**config.provider_options(pid), **(options or {}).get(pid, {})}
        secrets.extend(str(configured[pid][f.key]) for f in cls.meta.fields
                       if f.type == "secret" and configured[pid].get(f.key))
    for case in cases:
        _component(case.name)
        if not case.source.is_file():
            raise FileNotFoundError(case.source)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "kind": "dialogue-separation-comparison", "version": 1,
        "created": datetime.now(timezone.utc).isoformat(),
        "asr_provider": asr_provider, "results": [],
        "note": "Reference metrics cover annotated simultaneous speech/singing only. "
                "Missing ground truth is not a passing score. Listen to both output stems.",
    }

    def safe_error(exc):
        message = str(exc)
        for secret in secrets:
            message = message.replace(secret, "[redacted]")
        return _redact(message)

    for case in cases:
        case_dir = output / case.name
        case_dir.mkdir()
        mixture = case_dir / "mixture.wav"
        # WAV benchmark fixtures keep exact precision/rate/channels; video follows ingest.
        if case.source.suffix.lower() == ".wav":
            shutil.copyfile(case.source, mixture)
        else:
            await ffmpeg.extract_audio(case.source, mixture)
        references = {k: getattr(case, f"ref_{k}") for k in ("dialogue", "background", "singing")}
        for pid in providers:
            directory = case_dir / pid
            directory.mkdir()
            provider = classes[pid](configured[pid])
            result = {
                "case": case.name, "provider": pid, "runtime": provider.meta.runtime,
                "separation_target": getattr(provider.meta, "separation_target", None) or "vocals",
                "source": str(case.source), "source_sha256": file_hash(case.source),
                "mixture": str(mixture), "mixture_sha256": file_hash(mixture),
                "options": {f.key: provider.options.get(f.key) for f in provider.meta.fields
                            if f.type != "secret"},
                "references": {k: {"path": str(path), "sha256": file_hash(path)}
                               for k in ("dialogue", "background", "singing", "overlap", "speech")
                               if (path := getattr(case, f"ref_{k}")) and path.is_file()},
                "status": "running", "metrics": [],
            }
            try:
                ready, reason = provider.available(deep=False)
                if not ready:
                    raise RuntimeError(reason)
                vocals, background = directory / "vocals.wav", directory / "background.wav"
                start = time.perf_counter()
                await provider.separate(mixture, vocals, background, lambda _f, _m: None)
                result["separation_seconds"] = round(time.perf_counter() - start, 3)
                if not vocals.is_file() or not background.is_file():
                    raise RuntimeError("separator did not produce both required stems")
                result["artifacts"] = {"foreground": str(vocals), "background": str(background)}
                prediction = None
                if asr_provider:
                    try:
                        asr = classes[asr_provider](configured[asr_provider])
                        ready, reason = asr.available(deep=False)
                        if not ready:
                            raise RuntimeError(f"ASR unavailable: {reason}")
                        start = time.perf_counter()
                        segments = await asr.transcribe(vocals, case.source_lang, lambda _f, _m: None)
                        result["transcription_seconds"] = round(time.perf_counter() - start, 3)
                        prediction = [s.model_dump() for s in segments]
                        atomic_json(directory / "transcript.json", prediction)
                    except Exception as exc:
                        result["asr_error"] = safe_error(exc)
                spans = load_jsonl(case.ref_overlap) if case.has("ref_overlap") else None
                speech = load_jsonl(case.ref_speech) if case.has("ref_speech") else None
                result["metrics"] = [m.as_dict() for m in overlap_scores(
                    vocals, background, references, spans, speech, prediction,
                )]
                result["status"] = "partial" if result.get("asr_error") else "done"
            except Exception as exc:
                result["status"] = "error"
                result["error"] = safe_error(exc)
            atomic_json(directory / "result.json", result)
            report["results"].append(result)
            atomic_json(output / "results.json", report)
    return report


async def command(args) -> int:
    from .cases import load_cases

    output = Path(args.output) if args.output else Path(__file__).parent / "results" / (
        "separation-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
    )
    report = await compare_separation(
        load_cases(args.cases), args.provider, output,
        load_options(Path(args.options) if args.options else None),
        allow_hosted=args.allow_hosted, asr_provider=args.asr_provider,
    )
    for result in report["results"]:
        print(f"{result['case']} / {result['provider']}: {result['status']}")
        for metric in result["metrics"]:
            value = metric["value"] if metric["value"] is not None else "unavailable"
            print(f"  {metric['name']}: {value} {metric['unit']}")
        if result.get("error"):
            print(f"  {result['error']}")
        if result.get("asr_error"):
            print(f"  ASR: {result['asr_error']}")
    print(f"wrote {output.resolve() / 'results.json'}")
    return int(any(r["status"] != "done" for r in report["results"]))
