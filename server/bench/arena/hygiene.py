"""GPU and disk hygiene shared by ``arena run`` and ``arena smoke``.

A sweep over hundreds of models is bounded by two things on a 16 GB / ~120 GB-free box:
the GPU must be empty before each job (one worker process per job frees its memory on exit,
but a model server or Ollama left behind does not), and the disk must not fill with weights.
Everything here is observation plus deletion of what *this* job downloaded; nothing loads a
model.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path


def gpu_used_mib() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10, check=True).stdout
        return float(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def gpu_pids() -> dict[int, str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    pids = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",", 1)]
        if len(parts) == 2 and parts[0].isdigit():
            pids[int(parts[0])] = parts[1]
    return pids


def ollama_loaded() -> list[str]:
    try:
        import httpx

        r = httpx.get("http://127.0.0.1:11434/api/ps", timeout=2)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:  # noqa: BLE001 - no Ollama on this machine is the normal case
        return []


def dir_gb(p: Path) -> float:
    if not p.exists():
        return 0.0
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total / 2**30


def hf_cache() -> Path:
    """Where ``huggingface_hub`` puts snapshots (the workers inherit the same variables)."""
    return Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() /
                ".cache" / "huggingface")) / "hub")


def hf_repos() -> set[str]:
    hub = hf_cache()
    return {p.name for p in hub.iterdir() if p.is_dir()} if hub.exists() else set()


def free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def check_disk(path: Path, *, min_free_gb: float, need_gb: float = 0.0, label: str = "") -> None:
    """Refuse to start when the disk would drop under ``min_free_gb`` after ``need_gb`` more."""
    free = free_disk_gb(path)
    if free - need_gb < min_free_gb:
        raise RuntimeError(f"{label or 'job'}: {free:.0f} GB free on {path}, needs ~{need_gb:g} GB "
                           f"and must keep {min_free_gb:g} GB; evict weights "
                           f"(--evict-weights) or free space first")


@dataclass
class JobWatch:
    """Snapshot before a worker job; afterwards: what it downloaded, what it left on the GPU."""
    baseline_mib: float | None = None
    pids: set[int] = field(default_factory=set)
    ollama: set[str] = field(default_factory=set)
    repos: set[str] = field(default_factory=set)
    hf_gb: float = 0.0

    @classmethod
    def start(cls) -> JobWatch:
        return cls(baseline_mib=gpu_used_mib(), pids=set(gpu_pids()), ollama=set(ollama_loaded()),
                   repos=hf_repos(), hf_gb=dir_gb(hf_cache()))

    def new_repos(self) -> set[str]:
        return hf_repos() - self.repos

    def downloaded_gb(self) -> float:
        return round(max(0.0, dir_gb(hf_cache()) - self.hf_gb), 2)

    def evict_new_weights(self) -> list[str]:
        """Delete the HF snapshots this job pulled (repos cached beforehand are never touched),
        then the blobs nothing references any more."""
        gone = sorted(self.new_repos())
        for name in gone:
            shutil.rmtree(hf_cache() / name, ignore_errors=True)
        if gone:
            gc_hf_blobs()
        return gone

    def settle(self, settle_s: float = 20.0) -> float | None:
        """GPU memory still held above the baseline once the worker has exited (MiB), not
        counting what other people's processes (not descended from us) took meanwhile."""
        deadline = time.time() + settle_s
        while True:
            now = gpu_used_mib()
            residual = None if now is None or self.baseline_mib is None else max(
                0.0, now - self.baseline_mib - self.external_mib())
            if residual is None or residual < 64 or time.time() > deadline:
                return residual
            time.sleep(1)

    def new_gpu_procs(self) -> tuple[list[str], list[str]]:
        """(ours, theirs): GPU processes that appeared during the job — descendants of this
        process (a model server a worker forgot to stop) versus unrelated ones (the app, another
        session on a shared GPU), each as ``pid name mem cmdline``."""
        ours, theirs = [], []
        me = os.getpid()
        for pid, (name, mib) in gpu_procs().items():
            if pid in self.pids:
                continue
            desc = f"pid {pid} ({name}, {mib:.0f} MiB): {proc_cmdline(pid)[:80]}"
            (ours if is_descendant(pid, me) else theirs).append(desc)
        return ours, theirs

    def external_mib(self) -> float:
        return sum(mib for pid, (_n, mib) in gpu_procs().items()
                   if pid not in self.pids and not is_descendant(pid, os.getpid()))

    def leaks(self) -> list[str]:
        """What this job left resident: GPU processes descended from us, plus Ollama models
        that appeared meanwhile (the app's translator keeps gemma resident unless told not to)."""
        ours, _theirs = self.new_gpu_procs()
        leaked = [f"gpu {d}" for d in ours]
        leaked += [f"ollama {m}" for m in sorted(set(ollama_loaded()) - self.ollama)]
        return leaked


def gpu_procs() -> dict[int, tuple[str, float]]:
    """pid -> (name, used MiB) for every compute process on the GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    procs = {}
    for line in out.splitlines():
        head, _, mem = line.rpartition(",")          # process_name may itself contain commas
        pid_s, _, name = head.partition(",")
        if not pid_s.strip().isdigit():
            continue
        try:
            mib = float(mem.strip())
        except ValueError:
            mib = 0.0
        procs[int(pid_s)] = (name.strip(), mib)
    return procs


def proc_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(
            "utf-8", "replace").strip()
    except OSError:
        return "(exited)"


def is_descendant(pid: int, ancestor: int) -> bool:
    """Walk the parent chain in /proc; False if the process vanishes before reaching ancestor."""
    seen = 0
    while pid > 1 and seen < 64:
        if pid == ancestor:
            return True
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except OSError:
            return False
        ppid = next((int(line.split()[1]) for line in status.splitlines()
                     if line.startswith("PPid:")), 0)
        pid, seen = ppid, seen + 1
    return pid == ancestor


def gc_hf_blobs(hub: Path | None = None) -> tuple[int, float]:
    """Delete blobs in the HF cache that no snapshot links to; returns (files, GB) removed.

    huggingface_hub ≥ 1.0 keeps file contents in a shared ``hub/blobs/<xx>/<sha256>`` store and
    links ``models--*/snapshots/<rev>/<file>`` to it, so removing a ``models--*`` directory
    frees nothing (33 GB of orphans were found on 2026-10-13). Older repos keep blobs under
    ``models--*/blobs``; those go with the directory. Only call this between jobs: a download
    in progress is an unreferenced ``*.incomplete`` blob."""
    hub = hub or hf_cache()
    store = hub / "blobs"
    if not store.is_dir():
        return 0, 0.0
    referenced: set[Path] = set()
    for repo in hub.glob("*--*"):
        for link in (repo / "snapshots").rglob("*"):
            if link.is_symlink():
                try:
                    referenced.add(link.resolve(strict=False))
                except OSError:
                    continue
    n = 0
    freed = 0
    for blob in store.rglob("*"):
        if blob.is_file() and blob.resolve() not in referenced:
            try:
                size = blob.stat().st_size
                blob.unlink()
            except OSError:
                continue
            n += 1
            freed += size
    for d in sorted(store.glob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return n, freed / 2**30
