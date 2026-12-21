#!/usr/bin/env python3
"""Batch-dub the demo sources through a running OpenDub stack.

Usage: orchestrate.py <manifest.json> <workdir>

Runs the projects as an assembly line: each pipeline stage group has its own resource (the
server's GPU models, the translation proxy, the IndexTTS worker, ffmpeg) and at most one project uses a
resource at a time, so different projects sit in different stages concurrently and no model
ever serves two requests at once. A stage group is admitted only while system memory use stays
under CEILING (CPU and GPU share one pool on the GB10, so MemAvailable covers both).
State is kept in <workdir>/state.json, so the script can be restarted.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = os.environ.get("OPENDUB_API", "http://127.0.0.1:8000/api")
COMPOSE_DIR = Path(__file__).resolve().parents[2]
CEILING = 0.80  # fraction of MemTotal that may be in use
PRESSURE_GRACE = 60  # seconds over the ceiling before a running job is cancelled
POLL = 5
GB = 1024 * 1024  # kB per GiB

# (group, stages, resource, memory the group may newly allocate in GiB)
GROUPS = [
    ("separate", ["separate"], "server_gpu", 10),
    ("asr", ["transcribe", "songs"], "server_gpu", 8),
    ("translate", ["translate"], "translation", 0),
    ("synthesize", ["synthesize"], "tts", 12),
    ("finish", ["mix", "lipsync", "render"], "cpu", 4),
]
GROUP_INDEX = {g[0]: i for i, g in enumerate(GROUPS)}
MAX_ATTEMPTS = 2

manifest = json.loads(Path(sys.argv[1]).read_text())
work = Path(sys.argv[2])
out_dir = work / "out"
out_dir.mkdir(parents=True, exist_ok=True)
state_path = work / "state.json"
mem_log = work / "logs" / "mem.csv"
mem_log.parent.mkdir(exist_ok=True)
state: dict = json.loads(state_path.read_text()) if state_path.exists() else {}
ORDER = [e["slug"] for e in manifest]


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def save() -> None:
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False))
    tmp.replace(state_path)


def api(method: str, path: str, body: dict | None = None, timeout: int = 60):
    data = json.dumps(body).encode() if body is not None else None
    last: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(
            API + path, method=method, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                raise RuntimeError(f"{method} {path}: {exc.code} {exc.read().decode()[:300]}")
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{method} {path} failed after retries: {last}")


def meminfo() -> tuple[float, float]:
    """(fraction of memory in use, MemAvailable in GiB)."""
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        fields[key] = int(value.split()[0])
    total, avail = fields["MemTotal"], fields["MemAvailable"]
    return 1 - avail / total, avail / GB


MEM_TOTAL_GIB = int(
    next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemTotal"))
    .split()[1]
) / GB
FLOOR_GIB = MEM_TOTAL_GIB * (1 - CEILING)


def compose(*args: str, timeout: int = 180) -> str:
    proc = subprocess.run(
        ["docker", "compose", *args], cwd=COMPOSE_DIR, capture_output=True, text=True,
        timeout=timeout,
    )
    return (proc.stdout + proc.stderr).strip()


def healthy(timeout: int = 10) -> bool:
    try:
        with urllib.request.urlopen(API + "/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def gpu_idle() -> bool:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        ).stdout
        return int(out.strip().splitlines()[0]) < 10
    except Exception:
        return False


RESTARTS = 0
MAX_RESTARTS = 5
HANG_GRACE = 180  # seconds without an API answer, with an idle GPU, before a restart


def ensure_server(running: dict) -> None:
    """Wait for the API. A server that stays silent with an idle GPU is hung: restart it and
    requeue whatever was running."""
    global RESTARTS
    if healthy():
        return
    down_since = time.time()
    log("API is not answering; waiting")
    while not healthy(20):
        if time.time() - down_since > HANG_GRACE and gpu_idle():
            if RESTARTS >= MAX_RESTARTS:
                log(f"stopping: the server hung {RESTARTS + 1} times")
                raise SystemExit(1)
            RESTARTS += 1
            dump = work / "logs" / f"opendub-hang-{time.strftime('%H%M%S')}.log"
            dump.write_text(compose("logs", "--no-color", "--timestamps", "--tail", "20000",
                                    "opendub", timeout=120))
            log(f"server hung (restart {RESTARTS}); log saved to {dump.name}; restarting opendub")
            compose("restart", "opendub", timeout=600)
            for slug_group in [f"{r['slug']}:{r['group']}" for r in running.values()]:
                log(f"requeueing {slug_group}")
            running.clear()
            down_since = time.time()
        time.sleep(15)
    log("API is answering again")


def fetch_finished() -> bool:
    fetch_log = work / "logs" / "fetch.log"
    return fetch_log.exists() and "FETCH_DONE" in fetch_log.read_text(errors="replace")[-2000:]


def cut_source(entry: dict) -> Path | None:
    """The upload file for an entry, cut from its download once that has finished."""
    target = work / "clips" / f"{entry['slug']}.mp4"
    if target.exists():
        return target
    download = work / "src" / f"{entry['yt']}.mp4"
    if not download.exists():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    if entry["start"] is None:
        try:
            target.hardlink_to(download)
        except FileExistsError:
            pass
        return target
    tmp = target.with_suffix(".orch.tmp.mp4")
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", entry["start"],
         "-to", entry["end"], "-i", str(download), "-c:v", "libx264", "-crf", "17",
         "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", str(tmp)],
        capture_output=True, text=True, timeout=1800,
    )
    if proc.returncode != 0:
        log(f"{entry['slug']}: cut failed: {proc.stderr[-300:]}")
        return None
    tmp.replace(target)
    return target


def create_projects() -> None:
    done_fetching = fetch_finished()
    for entry in manifest:
        slug = entry["slug"]
        st = state.setdefault(slug, {"done": [], "status": "new", "attempts": {}, "timing": {}})
        if st.get("pid") or st["status"] != "new":
            continue
        source = cut_source(entry)
        if source is None:
            if done_fetching:
                st["status"] = "failed"
                st["error"] = "source video was not downloaded"
                log(f"{slug}: no source file, skipping")
            continue
        proc = subprocess.run(
            ["curl", "-sS", "--fail-with-body", "-F", f"file=@{source};filename={slug}.mp4",
             "-F", f"name={entry['name']}", "-F", "source_lang=ja", "-F", "target_lang=en",
             f"{API}/projects"],
            capture_output=True, text=True, timeout=1800,
        )
        if proc.returncode != 0:
            st["status"] = "failed"
            st["error"] = f"upload failed: {proc.stdout[:200]} {proc.stderr[:200]}"
            log(f"{slug}: {st['error']}")
            continue
        st["pid"] = json.loads(proc.stdout)["id"]
        st["status"] = "ingesting"
        log(f"{slug}: created {st['pid']}")
        save()
    save()


def check_ingest() -> None:
    for slug in ORDER:
        st = state.get(slug)
        if not st or st["status"] != "ingesting":
            continue
        ingest = api("GET", f"/projects/{st['pid']}")["stages"]["ingest"]
        if ingest["status"] == "done":
            st["status"] = "active"
            st["ingest"] = ingest["detail"]
            log(f"{slug}: ingested ({ingest['detail']})")
        elif ingest["status"] == "error":
            st["status"] = "failed"
            st["error"] = f"ingest: {ingest['detail']}"
            log(f"{slug}: ingest failed: {ingest['detail']}")
    save()


def next_group(st: dict):
    for group in GROUPS:
        if group[0] not in st["done"]:
            return group
    return None


def finish_project(slug: str, st: dict) -> None:
    project = api("GET", f"/projects/{st['pid']}")
    target = out_dir / f"{slug}.en-dub.mp4"
    proc = subprocess.run(
        ["curl", "-sS", "--fail", "-o", str(target), f"{API}/media/{st['pid']}/render/dubbed.mp4"],
        capture_output=True, text=True, timeout=1800,
    )
    st["status"] = "done"
    st["segments"] = len(project["segments"])
    st["speakers"] = len(project["speakers"])
    st["stage_detail"] = {k: v["detail"] for k, v in project["stages"].items()}
    st["output"] = str(target) if proc.returncode == 0 else f"export failed: {proc.stderr[:200]}"
    log(f"{slug}: DONE, {st['segments']} segments, {st['speakers']} speakers -> {st['output']}")


def main() -> None:
    log(f"memory: {MEM_TOTAL_GIB:.1f} GiB total, ceiling {CEILING:.0%}, "
        f"so MemAvailable must stay above {FLOOR_GIB:.1f} GiB")
    order = ORDER
    running: dict[str, dict] = {}  # resource -> {slug, group, job, started}
    group_ok = {g[0]: 0 for g in GROUPS}
    group_bad = {g[0]: 0 for g in GROUPS}
    over_since: float | None = None
    last_mem_log = 0.0
    peak = 0.0
    if not mem_log.exists():
        mem_log.write_text("time,used_fraction,available_gib,running\n")

    while True:
        ensure_server(running)
        try:
            create_projects()
            check_ingest()
            used, avail = meminfo()
            peak = max(peak, used)
            if time.time() - last_mem_log >= 30:
                last_mem_log = time.time()
                busy = " ".join(f"{r['slug']}:{r['group']}" for r in running.values())
                with mem_log.open("a") as fh:
                    fh.write(f"{time.strftime('%H:%M:%S')},{used:.3f},{avail:.1f},{busy}\n")

            # -- running groups -----------------------------------------------------------------
            jobs = {j["id"]: j for j in api("GET", "/jobs")} if running else {}
            for resource, run in list(running.items()):
                slug, group = run["slug"], run["group"]
                st = state[slug]
                stages = GROUPS[GROUP_INDEX[group]][1]
                project_stages = api("GET", f"/projects/{st['pid']}")["stages"]
                statuses = [project_stages[s]["status"] for s in stages]
                job = jobs.get(run["job"])
                job_status = job["status"] if job else None
                elapsed = time.time() - run["started"]
                if job_status in ("queued", "running") or (
                    job_status is None and any(s in ("queued", "running") for s in statuses)
                ):
                    continue
                if all(s in ("done", "skipped") for s in statuses) and job_status in (None, "done"):
                    del running[resource]
                    st["done"].append(group)
                    st["timing"][group] = round(elapsed)
                    group_ok[group] += 1
                    detail = "; ".join(project_stages[s]["detail"] for s in stages if
                                       project_stages[s]["detail"])
                    log(f"{slug}: {group} done in {elapsed:.0f}s ({detail[:160]})")
                    if group == "finish":
                        finish_project(slug, st)
                    save()
                else:
                    del running[resource]
                    err = (job or {}).get("error") or "; ".join(
                        f"{s}: {project_stages[s]['detail']}" for s in stages
                        if project_stages[s]["status"] == "error"
                    ) or f"job {job_status}, stages {statuses}"
                    if run.get("cancelled_for_memory"):
                        log(f"{slug}: {group} cancelled for memory, will retry")
                    else:
                        st["attempts"][group] = st["attempts"].get(group, 0) + 1
                        group_bad[group] += 1
                        log(f"{slug}: {group} FAILED (attempt {st['attempts'][group]}): {err[:400]}")
                        if st["attempts"][group] >= MAX_ATTEMPTS:
                            st["status"] = "failed"
                            st["error"] = f"{group}: {err[:600]}"
                    save()

            # -- memory pressure ----------------------------------------------------------------
            if used >= CEILING:
                if over_since is None:
                    over_since = time.time()
                    log(f"memory at {used:.0%}, over the ceiling; pausing admissions")
                elif time.time() - over_since > PRESSURE_GRACE and running:
                    resource, run = max(running.items(), key=lambda kv: kv[1]["started"])
                    if not run.get("cancelled_for_memory"):
                        log(f"memory still at {used:.0%}; cancelling {run['slug']}:{run['group']}")
                        run["cancelled_for_memory"] = True
                        try:
                            api("POST", f"/jobs/{run['job']}/cancel")
                        except RuntimeError as exc:
                            log(f"cancel failed: {exc}")
                    over_since = time.time()
            else:
                over_since = None

            # -- admissions -----------------------------------------------------------------------
            if over_since is None:
                busy_slugs = {r["slug"] for r in running.values()}
                reserved = 0.0
                for slug in order:
                    st = state.get(slug)
                    if not st or st["status"] != "active" or slug in busy_slugs:
                        continue
                    group = next_group(st)
                    if group is None:
                        continue
                    name, stages, resource, headroom = group
                    if resource in running:
                        continue
                    if group_bad[name] >= 3 and group_ok[name] == 0:
                        continue  # this stage group is broken for everyone; don't keep trying
                    if avail - reserved - headroom < FLOOR_GIB:
                        continue
                    try:
                        job = api("POST", f"/projects/{st['pid']}/pipeline/run", {"stages": stages})
                    except RuntimeError as exc:
                        st["attempts"][name] = st["attempts"].get(name, 0) + 1
                        log(f"{slug}: could not start {name}: {exc}")
                        if st["attempts"][name] >= MAX_ATTEMPTS:
                            st["status"] = "failed"
                            st["error"] = f"{name}: {exc}"
                        continue
                    running[resource] = {
                        "slug": slug, "group": name, "job": job["id"], "started": time.time(),
                    }
                    busy_slugs.add(slug)
                    reserved += headroom
                    log(f"{slug}: {name} started (mem {used:.0%} used, {avail:.0f} GiB free)")

            # -- release models nobody needs any more -------------------------------------------
            pending = [state[s] for s in order if state.get(s, {}).get("status") in
                       ("new", "active", "ingesting")]
            if not pending and not running:
                break
            blocked = [g for g in group_bad if group_bad[g] >= 3 and group_ok[g] == 0]
            if blocked and not running:
                log(f"stopping: stage group(s) {blocked} failed for every project that tried")
                break
            time.sleep(POLL)
        except RuntimeError as exc:
            log(f"API call failed, will re-check the server: {exc}")
            time.sleep(POLL)

    log("restarting the IndexTTS worker to release its model")
    compose("restart", "indextts", timeout=300)
    used, avail = meminfo()
    done = [s for s in order if state.get(s, {}).get("status") == "done"]
    failed = [s for s in order if state.get(s, {}).get("status") == "failed"]
    log(f"finished: {len(done)} dubbed, {len(failed)} failed; peak memory {peak:.0%}; "
        f"now {used:.0%} used")
    for slug in failed:
        log(f"  failed {slug}: {state[slug].get('error', '')[:300]}")
    state["_summary"] = {"peak_memory_fraction": round(peak, 3), "done": done, "failed": failed}
    save()
    log("ORCHESTRATOR_DONE")


if __name__ == "__main__":
    main()
