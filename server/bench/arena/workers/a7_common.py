"""Shared A7 scoring (not a worker): embed the test clip and every bank entry (cached per path
for the job, so a trial list re-uses embeddings), cosine-score, write the test embedding.

Payload: ``{scores: [cos per bank entry], match: argmax | None, embedding_file}``. ``match`` is
None only with ``params.abstain`` (a cosine threshold) and a best score below it.

Also small loading helpers for the A7 workers (stdlib only at import time; numpy / soundfile /
torch are imported inside the functions). They duplicate helpers of the G2 judge
(``judge_audio.load_mono``, ``judge_speaker_sim.check_sha256`` / ``_torch_load``) on purpose: an
``a*_`` worker may import only stdlib, ``_sdk`` and ``a*_`` siblings at module level
(tests/test_arena_a.py), and A7 rankings must not move when a judge helper changes.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

_CACHE: dict[str, object] = {}
SR = 16000


def bank_of(inputs: dict) -> list[str]:
    if inputs.get("bank"):
        return list(inputs["bank"])
    return [inputs[k] for k in sorted(k for k in inputs if k.startswith("bank_"))]


def crop(path: str, max_s: float | None, tmp_dir: Path) -> str:
    if not max_s:
        return path
    import soundfile as sf

    info = sf.info(path)
    if info.duration <= max_s:
        return path
    x, sr = sf.read(path, frames=int(max_s * info.samplerate), dtype="float32")
    dst = tmp_dir / f"crop_{abs(hash(path))}.wav"
    sf.write(str(dst), x, sr)
    return str(dst)


def score_item(embed, item: dict, out: Path, params: dict) -> dict:
    import numpy as np

    def get(path: str):
        if path not in _CACHE:
            e = np.asarray(embed(path), dtype=np.float32).reshape(-1)
            _CACHE[path] = e / (np.linalg.norm(e) + 1e-9)
        return _CACHE[path]

    test = get(item["inputs"]["audio"])
    scores = [float(np.dot(test, get(b))) for b in bank_of(item["inputs"])]
    match = int(np.argmax(scores)) if scores else None
    thr = params.get("abstain")
    if thr is not None and scores and max(scores) < float(thr):
        match = None
    emb_path = out.with_suffix(".npy")
    np.save(emb_path, test)
    return {"scores": scores, "match": match, "embedding_file": str(emb_path)}


# ------------------------------------------------------------------ loading helpers

def load_mono(path: str | Path, sr: int = SR):
    """Decode audio to mono float32 in [-1, 1] at ``sr`` without torchaudio's I/O (which needs
    torchcodec on torchaudio 2.11). soundfile when the file is already at ``sr``; otherwise
    ffmpeg, falling back to torchaudio's resampler. Same behaviour as judge_audio.load_mono."""
    import numpy as np

    path = str(path)
    mono = rate = None
    try:
        import soundfile as sf

        data, rate = sf.read(path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
    except Exception:  # noqa: BLE001 - containers soundfile cannot read (mp4, m4a) go to ffmpeg
        mono = None
    if mono is not None and rate == sr:
        return np.ascontiguousarray(mono, dtype=np.float32)
    if shutil.which("ffmpeg"):
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1",
                              "-ar", str(sr), "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()
    if mono is None:
        raise RuntimeError(f"cannot decode {path}: soundfile failed and ffmpeg is not on PATH")
    import torch
    import torchaudio.functional as F

    return F.resample(torch.from_numpy(mono), int(rate), sr).numpy().astype(np.float32)


def device_of(params: dict) -> str:
    dev = params.get("device")
    if dev:
        return dev
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def local_dir(name: str) -> Path | None:
    """``name`` as an existing local directory (``~`` expanded), else None (a hub id)."""
    p = Path(os.path.expanduser(str(name)))
    return p if p.is_dir() else None


def check_sha256(path, expected: str | None) -> None:
    """Raise unless ``path`` hashes to ``expected`` (no-op when ``expected`` is falsy)."""
    import hashlib

    if not expected:
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected.lower():
        raise RuntimeError(f"{path}: sha256 {h.hexdigest()} != expected {expected}")


def torch_load(path, tag: str = "a7"):
    """``torch.load`` tensors-only first (every pinned A7 checkpoint is a plain state dict); fall
    back to ``weights_only=False`` for other checkpoints, as WeSpeaker / 3D-Speaker do."""
    import pickle

    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        print(f"[{tag}] {Path(path).name}: weights_only load refused ({e}); retrying with "
              "weights_only=False", file=sys.stderr)
        return torch.load(path, map_location="cpu", weights_only=False)
