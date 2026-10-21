"""Bandit-v2 subprocess entry point; safe to import without optional ML packages.

Reproduces the official `StandardTensorChunkedInferenceHandler` (kwatcharasupat/bandit-v2,
revision d5563d9): 8 s chunks, reflect padding of twice the overlap before the audio (and as
much again plus an end pad after it), periodic-Hann overlap-add scaled by chunk / (2 · hop), and
every channel separated independently by the mono model. The official handler unfolds the whole
file on the GPU at once; here chunk batches are sent through the model and folded into host
arrays, so GPU memory is bounded by the batch rather than the episode length. Chunks that do not
overlap the output region are skipped; they contribute nothing after the final crop.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MODEL_RATE = 48000
CHUNK_SECONDS = 8.0
STEMS = ("speech", "music", "sfx")
MODEL_CONFIG = "configs/models/bandit-mus64.yaml"
MODEL_SOURCE = "src/models/bandit/bandit.py"


@dataclass(frozen=True)
class ChunkPlan:
    front_pad: int
    reflect_pad: tuple[int, int]
    constant_pad: tuple[int, int] | None
    padded: int
    starts: list[int]  # chunk offsets into the padded signal that reach the output region


def plan_chunks(n_samples: int, chunk: int, hop: int) -> ChunkPlan:
    """Padding and chunk offsets exactly as the official tensor handler computes them."""
    if n_samples <= 0:
        raise ValueError("Bandit-v2 expects nonempty audio")
    if hop <= 0 or chunk % hop or chunk // hop < 2:
        raise ValueError("the chunk length must be a multiple (at least 2x) of the hop")
    front_pad = 2 * (chunk - hop)
    n_chunks = math.ceil((n_samples + 2 * front_pad - chunk) / hop) + 1
    end_pad = (n_chunks - 1) * hop + chunk - n_samples
    constant_pad: tuple[int, int] | None
    # Reflection cannot extend past the signal, so short inputs continue with zeros.
    if front_pad >= n_samples:
        reflect_pad = (n_samples - 1, n_samples - 1)
        remaining = front_pad - (n_samples - 1)
        constant_pad = (remaining, remaining + end_pad)
    elif front_pad + end_pad >= n_samples:
        reflect_pad = (front_pad, n_samples - 1)
        constant_pad = (0, front_pad + end_pad - (n_samples - 1))
    else:
        reflect_pad = (front_pad, front_pad + end_pad)
        constant_pad = None
    padded = n_samples + 2 * front_pad + end_pad
    starts = [
        start for start in range(0, padded - chunk + 1, hop)
        if start + chunk > front_pad and start < front_pad + n_samples
    ]
    return ChunkPlan(front_pad, reflect_pad, constant_pad, padded, starts)


def separate_array(
    mixture,
    estimate: Callable,
    chunk: int,
    hop: int,
    batch_size: int,
    progress: Callable[[float, str], None],
):
    """Split (channels, samples) float32 audio into (dialogue, background) arrays.

    `estimate(chunks)` receives (n, chunk) mono chunks and returns their (dialogue, background)
    estimates with the same shape. Chunks are ordered channel-major within a batch, as in the
    official handler.
    """
    import numpy as np

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    mixture = np.asarray(mixture, dtype=np.float32)
    if mixture.ndim != 2 or not mixture.shape[0] or not np.isfinite(mixture).all():
        raise ValueError("Input audio must be finite (channels, samples) samples")
    channels, n_samples = mixture.shape
    plan = plan_chunks(n_samples, chunk, hop)
    padded = np.pad(mixture, ((0, 0), plan.reflect_pad), mode="reflect")
    if plan.constant_pad is not None:
        padded = np.pad(padded, ((0, 0), plan.constant_pad))
    assert padded.shape[1] == plan.padded
    # torch.hann_window is periodic; overlapping copies sum to chunk / (2 * hop).
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(chunk) / chunk)
    window = (window / (chunk / (2 * hop))).astype(np.float32)
    dialogue = np.zeros((channels, plan.padded), dtype=np.float32)
    background = np.zeros((channels, plan.padded), dtype=np.float32)
    total = len(plan.starts)
    for first in range(0, total, batch_size):
        starts = plan.starts[first:first + batch_size]
        batch = np.stack([padded[:, start:start + chunk] for start in starts], axis=1)
        speech, rest = estimate(batch.reshape(-1, chunk))
        expected = (channels * len(starts), chunk)
        for stem in (speech, rest):
            if np.shape(stem) != expected or not np.isfinite(stem).all():
                raise ValueError("Bandit-v2 returned invalid samples or the wrong shape")
        speech = np.asarray(speech, dtype=np.float32).reshape(channels, len(starts), chunk)
        rest = np.asarray(rest, dtype=np.float32).reshape(channels, len(starts), chunk)
        for index, start in enumerate(starts):
            dialogue[:, start:start + chunk] += speech[:, index] * window
            background[:, start:start + chunk] += rest[:, index] * window
        done = first + len(starts)
        progress(min(0.99, done / total), f"separating chunk {done}/{total}")
    region = slice(plan.front_pad, plan.front_pad + n_samples)
    return dialogue[:, region], background[:, region]


def _import_bandit(repo: Path):
    """Import the official model class; only its inference modules are loaded."""
    import torch

    try:
        import pytorch_lightning  # noqa: F401
    except ImportError:
        # The base class is the checkout's only Lightning use. Inference needs nothing from
        # LightningModule beyond nn.Module (the evaluation's compatibility patch did the same).
        shim = types.ModuleType("pytorch_lightning")
        shim.LightningModule = torch.nn.Module
        sys.modules["pytorch_lightning"] = shim
    sys.path.insert(0, str(repo))
    from src.models.bandit.bandit import Bandit

    return Bandit


def load_model(repo: Path, checkpoint: Path):
    import torch
    import yaml

    bandit = _import_bandit(repo)
    config = yaml.safe_load((repo / MODEL_CONFIG).read_text(encoding="utf-8"))
    model = bandit(fs=MODEL_RATE, stems=list(STEMS), **config["kwargs"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    weights = {key.removeprefix("model."): value for key, value in state.items()
               if key.startswith("model.")}
    model.load_state_dict(weights, strict=True)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("repo", "checkpoint", "source", "dialogue", "background", "manifest"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--hop-seconds", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as audio_functional

    def progress(fraction: float, message: str) -> None:
        print(f"OPENDUB_PROGRESS {fraction:.6f} {message}", flush=True)

    chunk = round(CHUNK_SECONDS * MODEL_RATE)
    hop = round(args.hop_seconds * MODEL_RATE)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # The settings the published evaluation used: float32 with TF32 matmuls/convolutions.
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

    progress(0.0, f"loading Bandit-v2 on {device}")
    model = load_model(Path(args.repo), Path(args.checkpoint)).to(device)

    audio, rate = sf.read(args.source, dtype="float32", always_2d=True)
    mixture = torch.from_numpy(np.ascontiguousarray(audio.T))
    if rate != MODEL_RATE:
        mixture = audio_functional.resample(mixture, rate, MODEL_RATE)

    def estimate(chunks):
        batch = torch.from_numpy(chunks).to(device)[:, None, :]
        with torch.inference_mode():
            stems = model({"mixture": {"audio": batch}})["estimates"]
            speech = stems["speech"]["audio"]
            rest = stems["music"]["audio"] + stems["sfx"]["audio"]
        return (speech.reshape(chunks.shape).float().cpu().numpy(),
                rest.reshape(chunks.shape).float().cpu().numpy())

    dialogue, background = separate_array(
        mixture.numpy(), estimate, chunk, hop, args.batch_size, progress,
    )
    for path, samples in ((args.dialogue, dialogue), (args.background, background)):
        sf.write(path, samples.T, MODEL_RATE, subtype="FLOAT")
    metadata = {"frames": int(dialogue.shape[1]), "sample_rate": MODEL_RATE,
                "channels": int(dialogue.shape[0])}
    Path(args.manifest).write_text(json.dumps(metadata), encoding="utf-8")
    progress(1.0, "separation complete")


if __name__ == "__main__":
    main()
