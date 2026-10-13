"""SAM Audio subprocess entry point; safe to import without optional ML packages.

SAM's processor averages channels and its generated residual is not mixture-consistent.
We extract each native channel independently, crossfade overlapping predictions, and subtract
the result from the original samples. This preserves the stereo container and exact sum, but
independent mono predictions can still change the perceived stereo image. No gain normalization
or clipping is applied. Only a chunk and its overlap tail are kept in memory.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Callable


def separate_file(
    source: Path,
    target: Path,
    background: Path,
    extract: Callable,
    chunk_seconds: float,
    overlap_seconds: float,
    progress: Callable[[float, str], None],
) -> dict[str, int]:
    """Stream native-rate/channel float stems, using extract(mono_samples, rate)."""
    import numpy as np
    import soundfile as sf

    if not math.isfinite(chunk_seconds) or not 1 <= chunk_seconds <= 60:
        raise ValueError("chunk_seconds must be between 1 and 60")
    if not math.isfinite(overlap_seconds) or not 0 < overlap_seconds < chunk_seconds / 2:
        raise ValueError("overlap_seconds must be positive and less than half chunk_seconds")

    with sf.SoundFile(source) as src:
        rate, channels, frames = src.samplerate, src.channels, len(src)
        if frames <= 0 or channels not in (1, 2):
            raise ValueError("SAM Audio expects nonempty mono or stereo audio")
        chunk_size = round(chunk_seconds * rate)
        overlap = max(1, round(overlap_seconds * rate))
        stride = chunk_size - overlap
        pending = np.empty((0, channels), dtype=np.float32)
        written = 0
        with (
            sf.SoundFile(target, "w", rate, channels, subtype="FLOAT", format="WAV") as voice,
            sf.SoundFile(background, "w", rate, channels, subtype="FLOAT", format="WAV") as bed,
        ):
            for start in range(0, frames, stride):
                src.seek(start)
                mixture = src.read(min(chunk_size, frames - start), dtype="float32", always_2d=True)
                if not np.isfinite(mixture).all():
                    raise ValueError("Input audio contains non-finite samples")
                predicted = np.empty_like(mixture)
                for channel in range(channels):
                    mono = np.asarray(extract(mixture[:, channel].copy(), rate), dtype=np.float32)
                    if mono.shape != (len(mixture),) or not np.isfinite(mono).all():
                        raise ValueError("SAM Audio returned invalid samples or the wrong duration")
                    predicted[:, channel] = mono
                    fraction = (start + len(mixture) * (channel + 1) / channels) / frames
                    progress(min(0.99, fraction), f"separating channel {channel + 1}/{channels}")

                if len(pending):
                    count = len(pending)
                    # Complementary linear fades sum to one, including short last chunks.
                    weight = np.linspace(0.0, 1.0, count, dtype=np.float32)[:, None]
                    predicted[:count] = pending * (1.0 - weight) + predicted[:count] * weight

                final = start + len(mixture) == frames
                count = len(mixture) if final else stride
                output = predicted[:count]
                voice.write(output)
                bed.write(mixture[:count] - output)
                written += count
                pending = predicted[count:].copy()
                if final:
                    break

        if written != frames:
            raise RuntimeError(f"Incorrect output duration: wrote {written} of {frames} samples")
    for path in (target, background):
        info = sf.info(path)
        if (info.frames, info.samplerate, info.channels) != (frames, rate, channels):
            raise RuntimeError(f"Invalid separated output: {path.name}")
    return {"frames": frames, "sample_rate": rate, "channels": channels}


def _target_tensor(result):
    """Current upstream returns a list; tolerate a batched tensor from older versions."""
    target = result.target
    if isinstance(target, (list, tuple)):
        if len(target) != 1:
            raise ValueError("SAM Audio returned an unexpected batch size")
        target = target[0]
    while target.ndim > 1 and target.shape[0] == 1:
        target = target[0]
    if target.ndim != 1:
        raise ValueError("SAM Audio returned an unexpected target shape")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("repo", "source", "target", "background", "manifest", "model", "prompt"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--chunk-seconds", type=float, default=10.0)
    parser.add_argument("--overlap-seconds", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--predict-spans", action="store_true")
    args = parser.parse_args()

    # Put the external checkout first: the neighbouring provider is also named sam_audio.py.
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import torch
    import torchaudio.functional as audio_functional
    from sam_audio import SAMAudio, SAMAudioProcessor

    def progress(fraction: float, message: str) -> None:
        print(f"OPENDUB_PROGRESS {fraction:.6f} {message}", flush=True)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    progress(0.0, f"loading {args.model} on {device}")
    model = SAMAudio.from_pretrained(args.model).eval().to(device)
    processor = SAMAudioProcessor.from_pretrained(args.model)
    rate = int(processor.audio_sampling_rate)
    hop = int(processor.audio_hop_length)

    def extract(samples, source_rate: int):
        wav = torch.from_numpy(samples).unsqueeze(0)
        if source_rate != rate:
            wav = audio_functional.resample(wav, source_rate, rate)
        valid_size = wav.shape[-1]
        # Codec frames are rounded up by upstream; pad explicitly, then remove only padding.
        padded_size = math.ceil(max(valid_size, rate) / hop) * hop
        wav = torch.nn.functional.pad(wav, (0, padded_size - valid_size))
        # Reusing the seed for channels reduces independent generative variation. It does not
        # turn the mono model into a spatially conditioned stereo separator.
        torch.manual_seed(args.seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        batch = processor(audios=[wav], descriptions=[args.prompt]).to(device)
        with torch.inference_mode():
            result = model.separate(batch, predict_spans=args.predict_spans, reranking_candidates=1)
        predicted = _target_tensor(result).detach().float().cpu()
        if predicted.shape[-1] < valid_size:
            raise ValueError("SAM Audio returned fewer samples than the input")
        predicted = predicted[:valid_size]
        if source_rate != rate:
            predicted = audio_functional.resample(predicted, rate, source_rate)
        if predicted.shape[-1] < len(samples):
            raise ValueError("Resampled SAM Audio output is shorter than the input")
        return predicted[:len(samples)].numpy()

    metadata = separate_file(
        Path(args.source), Path(args.target), Path(args.background), extract,
        args.chunk_seconds, args.overlap_seconds, progress,
    )
    Path(args.manifest).write_text(json.dumps(metadata), encoding="utf-8")
    progress(1.0, "separation complete")


if __name__ == "__main__":
    main()
