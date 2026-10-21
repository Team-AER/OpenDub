"""Bandit-v2 cinematic dialogue / music / effects separation, run locally.

Model: https://github.com/kwatcharasupat/bandit-v2 (code Apache-2.0), multilingual DnR checkpoint
https://zenodo.org/records/12701995 (weights CC BY-SA 4.0). The speech stem becomes vocals.wav;
music and effects, including singing, are summed into background.wav. Measured against htdemucs
in docs/SONG_DIALOGUE_EVALUATION.md: much cleaner dialogue and song preservation, but more of
the original speech is left in the background.

The server never imports torch or the checkout: `separate()` runs `_bandit_v2_runner.py` with the
server's own interpreter, which needs torch, torchaudio, librosa, numpy and soundfile.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

from ..base import ConfigField, ProgressFn, ProviderMeta, SeparationProvider, register
from ._bandit_v2_runner import CHUNK_SECONDS, MODEL_CONFIG, MODEL_SOURCE
from ._stems import publish_stems
from ._subprocess import run_streaming


@register
class BanditV2SeparationProvider(SeparationProvider):
    meta = ProviderMeta(
        id="separation.bandit_v2",
        kind="separation",
        name="Bandit-v2 (dialogue)",
        separation_target="dialogue",
        description=(
            "Separates spoken dialogue from music and effects with the Bandit-v2 multilingual "
            "cinematic model; singing stays in the background. Runs locally from the official "
            "checkout and Zenodo checkpoint (weights CC BY-SA 4.0). Leaves more of the original "
            "speech in the background than Demucs, so audition loud overlaps."
        ),
        runtime="local",
        fields=[
            ConfigField(key="repo_dir", label="Bandit-v2 repository", help=(
                "Clone of https://github.com/kwatcharasupat/bandit-v2 (evaluated at revision "
                "d5563d9). The official code is used as is; PyTorch Lightning is not needed."
            )),
            ConfigField(key="checkpoint", label="Checkpoint file", help=(
                "checkpoint-multi.ckpt from https://zenodo.org/records/12701995 "
                "(md5 fea2868787551b0cff36cfcf7c3622a3). CC BY-SA 4.0."
            )),
            ConfigField(key="device", label="Device", type="select", default="auto",
                        options=["auto", "cuda", "cpu"]),
            ConfigField(key="hop_seconds", label="Chunk hop (seconds)", type="select",
                        default="1", options=["1", "2", "4"], help=(
                "Step between the 8-second chunks. 1 matches the official inference and the "
                "evaluation; 2 or 4 run roughly 2x or 4x faster with fewer overlapping estimates."
            )),
            ConfigField(key="batch_size", label="Batch size", type="number", default=4, help=(
                "Chunk positions per forward pass (each channel is a separate item). Batch 4 "
                "peaked near 7.5 GiB of GPU memory on stereo audio."
            )),
        ],
    )

    def available(self, deep: bool = False) -> tuple[bool, str]:
        repo, checkpoint = self.opt("repo_dir"), self.opt("checkpoint")
        if not repo:
            return False, "repo_dir is not configured"
        repo_path = Path(str(repo)).expanduser()
        if not all((repo_path / name).is_file() for name in (MODEL_SOURCE, MODEL_CONFIG)):
            return False, "repo_dir must be a checkout of kwatcharasupat/bandit-v2"
        if not checkpoint:
            return False, "checkpoint is not configured"
        if not Path(str(checkpoint)).expanduser().is_file():
            return False, "checkpoint file not found"
        return self._can_import("torch", "torchaudio", "librosa", "numpy", "soundfile")

    async def separate(
        self, audio: Path, vocals_out: Path, background_out: Path, progress: ProgressFn
    ) -> None:
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(f"Bandit-v2 is not available: {reason}")
        hop = self.opt_float("hop_seconds", 1.0)
        batch = self.opt_float("batch_size", 4)
        if hop not in (1.0, 2.0, 4.0):
            raise ValueError("Invalid Bandit-v2 configuration: hop_seconds must be 1, 2 or 4")
        if not math.isfinite(batch) or not batch.is_integer() or not 1 <= batch <= 64:
            raise ValueError("Invalid Bandit-v2 configuration: batch_size must be 1-64")
        device = str(self.opt("device", "auto"))
        repo = Path(str(self.opt("repo_dir"))).expanduser().resolve()
        checkpoint = Path(str(self.opt("checkpoint"))).expanduser().resolve()
        runner = Path(__file__).with_name("_bandit_v2_runner.py")

        from ...media.ffmpeg import to_std_wav, wav_duration

        with tempfile.TemporaryDirectory(prefix="opendub-bandit-v2-") as temp:
            directory = Path(temp)
            dialogue, bed, manifest = (directory / name for name in (
                "dialogue.wav", "background.wav", "result.json",
            ))
            cmd = [
                sys.executable, "-u", str(runner), "--repo", str(repo),
                "--checkpoint", str(checkpoint), "--source", str(audio.resolve()),
                "--dialogue", str(dialogue), "--background", str(bed),
                "--manifest", str(manifest), "--device", device,
                "--hop-seconds", f"{hop:g}", "--batch-size", str(int(batch)),
            ]
            progress(0.0, f"starting Bandit-v2 ({CHUNK_SECONDS:g} s chunks, {hop:g} s hop)")
            code, tail = await run_streaming(cmd, repo, lambda f, m: progress(0.95 * f, m))
            if code:
                detail = "\n".join(tail) or "(no output captured)"
                raise RuntimeError(f"Bandit-v2 separation failed (exit {code}):\n{detail}")
            try:
                metadata = json.loads(manifest.read_text(encoding="utf-8"))
                frames, rate, channels = (metadata[key] for key in (
                    "frames", "sample_rate", "channels",
                ))
                if (any(type(value) is not int for value in (frames, rate, channels))
                        or frames <= 0 or rate <= 0 or channels <= 0):
                    raise ValueError("invalid output metadata")
                for path in (dialogue, bed):
                    if path.stat().st_size < frames * channels * 4 + 44:
                        raise ValueError(f"missing or truncated {path.name}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(f"Bandit-v2 did not produce valid separated outputs: {exc}") from exc

            progress(0.95, "converting outputs to standard wav")
            standard = [directory / "vocals.std.wav", directory / "background.std.wav"]
            await to_std_wav(dialogue, standard[0])
            await to_std_wav(bed, standard[1])
            expected = await wav_duration(audio)
            durations = [await wav_duration(path) for path in standard]
            # Non-48 kHz input is resampled once by the runner; allow that rounding.
            if expected <= 0 or any(abs(value - expected) > 0.005 for value in durations):
                raise RuntimeError("Bandit-v2 output duration does not match the input")
            publish_stems([(standard[0], vocals_out), (standard[1], background_out)])
        progress(1.0, "done")
