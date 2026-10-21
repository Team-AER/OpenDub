"""Content-addressed plans, sequential subprocess execution, and hard process-group timeouts."""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .adapters import preflight
from .datasets import media_hashes, read_examples, select_examples
from .schema import ROOT, Suite, atomic_json, digest, file_hash, supports
from .worker import redact

LIMITS = {"smoke": 10, "pilot": 200, "full": None}


def system_info() -> dict:
    result = {"python": sys.version, "platform": platform.platform(),
              "machine": platform.machine(), "packages": {}}
    for name in ("numpy", "scipy", "soundfile", "sacrebleu", "torch", "transformers",
                 "faster-whisper", "pyannote.audio", "qwen-asr", "qwen-tts"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        result["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        result["gpu"] = "unavailable"
    for name, cmd in [("git", ["git", "rev-parse", "HEAD"]),
                       ("git_status", ["git", "status", "--short"])]:
        result[name] = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return result


def available_memory_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def _group_rss_mib(pgid: int) -> float | None:
    """Sum RSS of this worker group, including upstream inference subprocesses (Linux)."""
    total = 0
    try:
        for directory in Path("/proc").iterdir():
            if not directory.name.isdigit():
                continue
            try:
                # comm can contain spaces and parentheses; split after its final ')'.
                fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) == pgid:  # field 5, process group ID
                    total += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")  # field 24, rss
            except (OSError, ValueError, IndexError):
                continue
        return total / 1024 ** 2
    except OSError:
        return None


def _gpu_memory() -> float | None:
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=2)
        values = [float(line) for line in result.stdout.splitlines()]
        return sum(values) if values else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def code_fingerprint() -> str:
    paths = []
    for base in (ROOT / "server/bench", ROOT / "server/app"):
        paths.extend(base.rglob("*.py"))
    paths.extend([ROOT / "server/pyproject.toml", ROOT / "server/uv.lock"])
    return digest({str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths) if p.is_file()})


def build_plan(suite: Suite, manifest: Path, tier: str, model_ids: list[str] | None,
               categories: list[str] | None, repeats: int, timeout: float,
               min_available_gib: float, strict: bool) -> dict:
    if repeats < 1 or timeout <= 0 or min_available_gib < 0:
        raise ValueError("repeats >= 1, timeout > 0 and min_available_gib >= 0 are required")
    models = [m for m in suite.models if (not model_ids or m.id in model_ids)
              and (not categories or m.category in categories)]
    if not models:
        raise ValueError("no models matched the selection")
    if model_ids and set(model_ids) - {m.id for m in suite.models}:
        raise ValueError("unknown model IDs: " + str(set(model_ids) - {m.id for m in suite.models}))
    if categories and set(categories) - set(suite.categories):
        raise ValueError("unknown category selection")
    datasets = {}
    hashes = {}
    for spec in suite.datasets:
        if spec.category not in {m.category for m in models}:
            continue
        path = Path(spec.path)
        path = path if path.is_absolute() else manifest.parent / path
        try:
            if strict and spec.split.lower() in ("train", "training", "dev", "validation"):
                raise ValueError("strict evaluation requires a held-out evaluation split")
            rows = read_examples(path, suite.categories[spec.category].task)
            selected = select_examples(rows, LIMITS[tier], suite.seed)
            for row in selected:
                # Hash the actual bytes once per unique asset, including reference files.
                for data in (row.inputs, row.references):
                    for name, checksum in media_hashes(data).items():
                        hashes[name] = checksum
            datasets[spec.id] = {"spec": spec.model_dump(), "sha256": file_hash(path),
                                 "status": "ready", "total": len(rows),
                                 "examples": [r.model_dump() for r in selected]}
        except (OSError, ValueError) as exc:
            datasets[spec.id] = {"spec": spec.model_dump(), "status": "missing_data",
                                 "reason": str(exc)}
    jobs = []
    for model in models:
        status, reason = preflight(model, suite.self_hosted_hosts)
        if (strict and status == "ready" and model.revision in ("", "unresolved", "main", "latest")
                and not model.baseline):
            status, reason = "unconfigured", "strict runs require a pinned model revision"
        assigned = [d for d in datasets.values() if d["spec"]["category"] == model.category]
        if not assigned:
            jobs.append({"model": model.id, "category": model.category, "dataset": None,
                         "status": status if status != "ready" else "missing_data",
                         "reason": reason if status != "ready" else "no dataset registered"})
        for dataset in assigned:
            for repeat in range(repeats):
                job_status, job_reason = status, reason
                if status == "ready" and dataset["status"] != "ready":
                    job_status, job_reason = dataset["status"], dataset["reason"]
                jobs.append({"model": model.id, "category": model.category,
                             "dataset": dataset["spec"]["id"], "repeat": repeat,
                             "seed": suite.seed + repeat, "status": job_status,
                             "reason": job_reason})
    plan = {"version": 1, "suite": suite.model_dump(), "tier": tier, "datasets": datasets,
            "media_hashes": hashes, "jobs": jobs, "timeout": timeout,
            "min_available_gib": min_available_gib, "code": code_fingerprint(),
            "strict": strict}
    # Readiness can change after installing packages; it must not invalidate cached predictions.
    identity = {**plan, "jobs": [{k: v for k, v in j.items() if k not in ("status", "reason")}
                                for j in jobs]}
    plan["fingerprint"] = digest(identity)
    return plan


def process(cmd: list[str], cwd: Path, env: dict, log: Path, timeout: float,
            min_available_gib: float) -> dict:
    """Terminate only this job's process group on timeout, interruption or low host memory."""
    started = time.perf_counter()
    minimum = available_memory_gib()
    reason = None
    peak_rss = 0.0
    peak_gpu = _gpu_memory()
    gpu_supported = peak_gpu is not None
    last_gpu = time.perf_counter()
    with log.open("w") as stream:
        child = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            while child.poll() is None:
                elapsed = time.perf_counter() - started
                available = available_memory_gib()
                peak_rss = max(peak_rss, _group_rss_mib(child.pid) or 0)
                if gpu_supported and time.perf_counter() - last_gpu > 2:
                    gpu = _gpu_memory()
                    if gpu is not None:
                        peak_gpu = max(peak_gpu, gpu)
                    last_gpu = time.perf_counter()
                if available is not None:
                    minimum = available if minimum is None else min(minimum, available)
                if elapsed > timeout:
                    reason = "timeout"
                elif available is not None and available < min_available_gib:
                    reason = "memory_guard"
                if reason:
                    break
                time.sleep(0.25)
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            # A worker can exit before its descendants. Always clean up its own
            # session's process group, including children that ignore SIGTERM.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
    return {"returncode": child.returncode, "seconds": time.perf_counter() - started,
            "status": reason or ("ok" if child.returncode == 0 else "failed"),
            "min_host_available_gib": minimum, "peak_process_group_rss_mib": peak_rss,
            "peak_device_used_mib": peak_gpu,
            "memory_note": "GPU figure is whole-device; null when unsupported (e.g. GB10). "
                           "Host available memory includes all workloads."}


def _environment(directory: Path) -> dict[str, str]:
    # Project defaults and cloud credentials must not silently affect a benchmark worker.
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENDUB_")}
    env.update(OPENDUB_DATA_DIR=str(directory / "app-data"),
               OPENDUB_CONFIGS_DIR=str(directory / "app-configs"),
               OPENDUB_BENCH_DISABLE_JUDGE="1", PYTHONPATH=str(ROOT / "server"),
               PYTHONHASHSEED="0")
    return env


def run_plan(plan: dict, output: Path, resume: bool = False, retry_failed: bool = False) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # flock is released even after SIGKILL, unlike a stale sentinel file.
    import fcntl

    with (output / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another runner owns {output}") from exc
        return _run_locked(plan, output, resume, retry_failed)


def _run_locked(plan: dict, output: Path, resume: bool, retry_failed: bool) -> dict:
    previous = output / "plan.json"
    if previous.exists():
        if not resume:
            raise ValueError("run exists; use --resume or a new output directory")
        if json.loads(previous.read_text())["fingerprint"] != plan["fingerprint"]:
            raise ValueError("run inputs/configuration/code changed; choose a new output directory")
    else:
        atomic_json(previous, plan)
        atomic_json(output / "environment.json", system_info())
    suite = Suite.model_validate(plan["suite"])
    models = {m.id: m for m in suite.models}
    index = {"fingerprint": plan["fingerprint"], "started": datetime.now(timezone.utc).isoformat(),
             "jobs": []}
    for job in plan["jobs"]:
        result = dict(job)
        key = digest({k: v for k, v in job.items() if k not in ("status", "reason")})[:20]
        directory = output / "jobs" / key
        result["directory"] = str(directory)
        saved = directory / "result.json"
        if resume and saved.exists():
            old = json.loads(saved.read_text())
            predictions = directory / "predictions.jsonl"
            intact = (old.get("predictions_sha256") and predictions.is_file()
                      and file_hash(predictions) == old["predictions_sha256"])
            intact = intact and all(Path(p).is_file() and file_hash(Path(p)) == checksum
                                    for p, checksum in old.get("artifact_hashes", {}).items())
            if old["status"] == "ok" and intact:
                result = old
                result["resumed"] = True
                index["jobs"].append(result)
                atomic_json(output / "index.json", index)
                continue
            if old["status"] not in ("ready", "running", "ok") and not retry_failed:
                index["jobs"].append(old)
                atomic_json(output / "index.json", index)
                continue
        directory.mkdir(parents=True, exist_ok=True)
        if job["status"] == "ready":
            model = models[job["model"]]
            dataset = plan["datasets"][job["dataset"]]
            from .schema import Example
            rows = [r for r in dataset["examples"] if supports(model, Example.model_validate(r))]
            result["unsupported_ids"] = [r["id"] for r in dataset["examples"] if r not in rows]
            if not rows:
                result.update(status="unsupported_language", reason="no compatible examples")
            elif (memory := available_memory_gib()) is not None and memory < plan["min_available_gib"]:
                result.update(status="memory_guard", reason=f"only {memory:.1f} GiB available")
            else:
                request = {"version": 1, "model": model.model_dump(), "seed": job["seed"],
                           "task": suite.categories[model.category].task,
                           "workdir": str(directory), "self_hosted_hosts": suite.self_hosted_hosts,
                           "examples": [{k: v for k, v in row.items() if k != "references"}
                                        for row in rows]}
                request_path, predictions = directory / "request.json", directory / "predictions.jsonl"
                atomic_json(request_path, request)
                if predictions.exists():
                    # Preserve previous partial attempts for diagnosis without reusing stale output.
                    predictions.replace(directory / f"predictions.previous-{time.time_ns()}.jsonl")
                cmd = [model.python or sys.executable, "-m", "bench.suite.worker",
                       str(request_path), str(predictions)]
                if model.adapter == "command":
                    replacements = {"{request}": str(request_path), "{output}": str(predictions),
                                    "{workdir}": str(directory)}
                    cmd = [replacements.get(token, token) for token in model.command]
                env = _environment(directory)
                if model.adapter == "pipeline":
                    config_dir = Path(env["OPENDUB_CONFIGS_DIR"])
                    config_dir.mkdir(parents=True, exist_ok=True)
                    settings = model.options.get("settings", {})
                    _validate_pipeline(settings, suite.self_hosted_hosts)
                    (config_dir / "settings.yaml").write_text(yaml.safe_dump(settings))
                result.update(status="running")
                result.pop("reason", None)
                atomic_json(saved, result)
                print(f"{model.id} / {job['dataset']} / repeat {job['repeat']}", flush=True)
                try:
                    info = process(cmd, Path(model.cwd) if model.cwd else ROOT / "server", env,
                                   directory / "worker.log", plan["timeout"], plan["min_available_gib"])
                    result.update(info)
                    if predictions.exists():
                        result["predictions_sha256"] = file_hash(predictions)
                        result["predictions"] = str(predictions)
                        _validate_rows(predictions, {r["id"] for r in rows}, result, request["task"])
                        result["artifact_hashes"] = {}
                        for line in predictions.read_text().splitlines():
                            row = json.loads(line)
                            if row.get("status") == "ok":
                                result["artifact_hashes"].update(media_hashes(row["prediction"]))
                    else:
                        result.update(status="failed" if info["status"] == "ok" else info["status"],
                                      reason="worker produced no predictions.jsonl")
                except Exception as exc:
                    result.update(status="failed", reason=redact(f"{type(exc).__name__}: {exc}"))
        atomic_json(saved, result)
        index["jobs"].append(result)
        atomic_json(output / "index.json", index)
    return index


def _validate_rows(path: Path, expected: set[str], result: dict, task: str) -> None:
    from .scoring import validate_prediction

    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("id") not in expected or row["id"] in seen:
            raise ValueError("worker returned unexpected/duplicate example ID")
        seen.add(row["id"])
        if row.get("status") == "ok":
            validate_prediction(task, row["prediction"])
        else:
            if result["status"] == "ok":
                result["status"] = "failed"
    result["missing_ids"] = sorted(expected - seen)
    if result["missing_ids"] and result["status"] == "ok":
        result.update(status="failed", reason="worker omitted requested examples")


def _validate_pipeline(settings: dict, hosts: list[str]) -> None:
    from app.providers.base import get_provider_class, load_all
    from .schema import assert_local_options

    load_all()
    for kind, provider_id in settings.get("defaults", {}).items():
        if kind == "song_mode":
            continue
        if get_provider_class(provider_id).meta.runtime != "local":
            raise ValueError(f"hosted pipeline provider excluded: {provider_id}")
    assert_local_options(settings.get("providers", {}), hosts)
