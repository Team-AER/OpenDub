#!/usr/bin/env python3
"""Run official Bandit-v2 multi checkpoint locally; no Hugging Face or API inference.

The only changes in the cloned official code remove unused training/streaming
dependencies. Numerical model and official overlap-add inference are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml

from prepare_inputs import local_case

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "models" / "bandit-v2"
CHECKPOINT = ROOT / "models" / "checkpoint-multi.ckpt"
EXPECTED_MD5 = "fea2868787551b0cff36cfcf7c3622a3"


def checksum(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "inputs" / "manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "bandit_v2")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.manual_seed(42)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    sys.path.insert(0, str(REPO))
    from src.models.bandit.bandit import Bandit
    from src.system.inference_handler import StandardTensorChunkedInferenceHandler

    assert CHECKPOINT.stat().st_size == 446680129, "Checkpoint download incomplete"
    assert checksum(CHECKPOINT, "md5") == EXPECTED_MD5, "Official MD5 mismatch"
    cfg = yaml.safe_load((REPO / "configs/models/bandit-mus64.yaml").read_text())
    model = Bandit(fs=48000, stems=["speech", "music", "sfx"], **cfg["kwargs"])
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    model_state = {key.removeprefix("model."): value for key, value in state.items()
                   if key.startswith("model.")}
    result = model.load_state_dict(model_state, strict=True)
    print(f"Loaded official model strictly: {len(model_state)} tensors, {result}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    patch = subprocess.check_output(["git", "-C", str(REPO), "diff"], text=True)
    (args.output_dir / "compatibility.patch").write_text(patch)
    run = {
        "model": "Bandit-v2 multilingual DnR",
        "repository": "https://github.com/kwatcharasupat/bandit-v2",
        "revision": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_source": "https://zenodo.org/records/12701995/files/checkpoint-multi.ckpt",
        "checkpoint_md5": EXPECTED_MD5,
        "checkpoint_sha256": checksum(CHECKPOINT),
        "checkpoint_license": "CC-BY-SA-4.0",
        "code_license": "Apache-2.0",
        "state_tensors_strictly_loaded": len(model_state),
        "ignored_non_model_state_keys": [key for key in state if not key.startswith("model.")],
        "parameters": sum(p.numel() for p in model.parameters()),
        "python": sys.version,
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "device": torch.cuda.get_device_name(),
        "dtype": "float32, TF32 enabled, matmul precision high",
        "inference": {"sample_rate": 48000, "chunk_seconds": 8.0,
                      "hop_seconds": 1.0, "batch_size": args.batch_size,
                      "stereo": "official handler independently processes each channel"},
        "command": [sys.executable, *sys.argv],
        "manifest": str(args.manifest),
        "results": [],
        "notes": ["No Hugging Face or API inference; all input audio stays local.",
                  "Official speech/music/sfx semantics are evaluated, not assumed to preserve singing.",
                  "background.wav sums music+sfx; residual_background.wav is mixture−speech.",
                  "compatibility.patch removes training/unused streaming dependency only.",
                  "Initial evaluation overlaps other GPU jobs; timings are descriptive only, "
                  "not a controlled performance comparison."]
    }
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    if args.validate_only:
        return
    cases = [local_case(case) for case in json.loads(args.manifest.read_text())["cases"]]
    if args.only:
        cases = [case for case in cases if case["name"] in args.only]
    model = model.eval().to("cuda")
    handler = StandardTensorChunkedInferenceHandler(
        chunk_size_seconds=8.0, hop_size_seconds=1.0,
        inference_batch_size=args.batch_size, fs=48000).to("cuda")
    for case in cases:
        source = Path(case["source"])
        audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
        mixture = torch.from_numpy(audio.T.copy())
        if sample_rate != 48000:
            mixture = torchaudio.functional.resample(mixture, sample_rate, 48000)
        duration = mixture.shape[-1] / 48000
        print(f"Running {case['name']}: {duration:.2f}s {mixture.shape[0]} channels", flush=True)
        mixture = mixture[None].to("cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            predictions = handler(mixture, model)["estimates"]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        output = args.output_dir / case["name"]
        output.mkdir(parents=True, exist_ok=True)
        stems = {stem: value["audio"][0].cpu().numpy().T
                 for stem, value in predictions.items()}
        stems["dialogue"] = stems.pop("speech")
        stems["background"] = stems["music"] + stems["sfx"]
        stems["residual_background"] = mixture[0].cpu().numpy().T - stems["dialogue"]
        for stem, samples in stems.items():
            assert samples.shape == (mixture.shape[-1], mixture.shape[1])
            assert np.isfinite(samples).all()
            sf.write(output / f"{stem}.wav", samples, 48000, subtype="FLOAT")
        record = {
            "case": case["name"], "input": str(source), "input_sha256": checksum(source),
            "duration_s": duration, "inference_seconds": elapsed,
            "real_time_factor": elapsed / duration,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            "outputs": {stem: str(output / f"{stem}.wav") for stem in stems},
            "peak_absolute": {stem: float(np.abs(samples).max()) for stem, samples in stems.items()},
            "native_reconstruction_rmse": float(np.sqrt(np.mean(
                (stems["background"] - stems["residual_background"]) ** 2))),
        }
        (output / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
        run["results"].append(record)
        (args.output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        print(f"Completed {case['name']} in {elapsed:.2f}s", flush=True)
        del predictions, mixture


if __name__ == "__main__":
    main()
