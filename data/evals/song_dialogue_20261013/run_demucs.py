"""Run the application's real Demucs provider on the fixed evaluation manifest."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "server"))
from app.providers.separation import demucs  # noqa: E402
from prepare_inputs import local_case  # noqa: E402

# Keep evaluation compatibility local: the committed application provider may use -m while
# another checkout uses its own -c runner. Both execute this identical seeded CLI entry point.
CLI_RUNNER = """
import random, numpy as np, torch
random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(4)
import sys, tempfile
import torch, torchaudio

def _sf_save(path, src, sample_rate, *args, encoding=None, bits_per_sample=None, **kwargs):
    import soundfile as sf
    subtype = "FLOAT" if encoding == "PCM_F" else f"PCM_{bits_per_sample or 16}"
    sf.write(str(path), src.detach().cpu().numpy().T, sample_rate, subtype=subtype)

with tempfile.NamedTemporaryFile(suffix=".wav") as probe:
    try:
        torchaudio.save(probe.name, torch.zeros(1, 160), 16000)
    except Exception:
        torchaudio.save = _sf_save

from demucs.separate import main
main(sys.argv[1:])
"""


def seeded_command(command: list[str]) -> list[str]:
    if command[1:3] == ["-m", "demucs.separate"]:
        return [command[0], "-c", CLI_RUNNER, *command[3:]]
    if len(command) >= 3 and command[1] == "-c" and "demucs.separate" in command[2]:
        return [command[0], "-c", CLI_RUNNER, *command[3:]]
    raise ValueError("Unrecognized Demucs provider command; review evaluation compatibility")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path(__file__).parent / "inputs/manifest.json")
    parser.add_argument("--model", default="htdemucs")
    parser.add_argument("--output-dir", type=Path,
                        help="Use a new directory to preserve the archived run")
    args = parser.parse_args()
    import importlib.metadata
    import soundfile as sf

    # The normal provider runs the official CLI. Seed its random time shift without changing
    # the application defaults or model architecture. No HF or hosted services are used.
    run_streaming = demucs._run_streaming

    async def seeded_run(command, progress, tail_len=20):
        return await run_streaming(seeded_command(command), progress, tail_len)

    demucs._run_streaming = seeded_run
    provider = demucs.DemucsSeparationProvider({"model": args.model, "device": "cuda"})
    destination = args.output_dir or Path(__file__).parent / "outputs" / f"demucs_{args.model}"
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model, "provider": provider.meta.id, "seed": 0, "device": "cuda",
        "demucs_version": importlib.metadata.version("demucs"),
        "torch_version": importlib.metadata.version("torch"),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": sha256(args.manifest),
        "source": "https://github.com/facebookresearch/demucs",
        "checkpoint_source": "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/",
        "output_semantics": "all vocals (speech and singing) / non-vocals",
        "timing_note": "Each case includes CLI startup and checkpoint loading; not a speed ranking.",
        "cases": [],
    }
    for recorded_case in json.loads(args.manifest.read_text())["cases"]:
        case = local_case(recorded_case)
        directory = destination / case["name"]
        directory.mkdir(exist_ok=True)
        source = Path(case["source"])
        metadata_file = directory / "metadata.json"
        if metadata_file.exists():
            old = json.loads(metadata_file.read_text())
            if (old.get("status") == "done" and old.get("input_sha256") == sha256(source)
                    and (directory / "dialogue.wav").exists()
                    and (directory / "background.wav").exists()):
                report["cases"].append(old)
                print("RESUME", case["name"], flush=True)
                continue
        record = {"name": case["name"], "input": str(source), "input_sha256": sha256(source)}
        started = time.perf_counter()
        log = []
        print("START", case["name"], flush=True)
        try:
            await provider.separate(source, directory / "dialogue.wav", directory / "background.wav",
                                    lambda fraction, message: log.append((fraction, message)))
            record["status"] = "done"
            record["outputs"] = {}
            for name in ("dialogue", "background"):
                path = directory / f"{name}.wav"
                info = sf.info(path)
                record["outputs"][name] = {"path": str(path), "sha256": sha256(path),
                    "frames": info.frames, "sample_rate": info.samplerate,
                    "channels": info.channels, "subtype": info.subtype}
        except Exception as exc:
            record.update(status="error", error=str(exc))
        record["wall_seconds"] = round(time.perf_counter() - started, 3)
        metadata_file.write_text(json.dumps(record, indent=2))
        (directory / "inference.log").write_text("\n".join(f"{f:.3f} {m}" for f, m in log))
        report["cases"].append(record)
        (destination / "run.json").write_text(json.dumps(report, indent=2))
        print(record["status"].upper(), case["name"], record["wall_seconds"], flush=True)
    checkpoints = Path.home() / ".cache/torch/hub/checkpoints"
    report["checkpoints"] = [{"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size}
                             for p in checkpoints.glob("*.th")]
    (destination / "run.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    asyncio.run(main())
