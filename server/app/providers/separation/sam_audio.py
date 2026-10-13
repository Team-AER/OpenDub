"""Experimental speech-versus-song separation in an isolated SAM Audio environment.

API reference: https://github.com/facebookresearch/sam-audio (processor.py, model/model.py).
The server neither imports SAM/torch nor downloads checkpoints during provider discovery.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import shutil
import tempfile
from pathlib import Path

from ..base import ConfigField, ProgressFn, ProviderMeta, SeparationProvider, register
from ._stems import publish_stems as _publish_stems


async def _run_streaming(cmd: list[str], cwd: Path, progress: ProgressFn) -> tuple[int, list[str]]:
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=str(cwd), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    tail: list[str] = []
    fraction = 0.0

    def consume(raw: bytes) -> None:
        nonlocal fraction
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            return
        tail.append(line[-2000:])
        del tail[:-20]
        if line.startswith("OPENDUB_PROGRESS "):
            _, _, remaining = line.partition(" ")
            value, _, message = remaining.partition(" ")
            try:
                number = float(value)
                if math.isfinite(number):
                    fraction = max(fraction, min(0.99, max(0.0, number)))
            except ValueError:
                pass
            progress(fraction, message)
        else:
            progress(fraction, line[-2000:])

    buffer = b""
    try:
        while block := await proc.stdout.read(4096):
            buffer += block
            while b"\n" in buffer or b"\r" in buffer:
                indexes = [i for i in (buffer.find(b"\n"), buffer.find(b"\r")) if i >= 0]
                end = min(indexes)
                consume(buffer[:end])
                buffer = buffer[end + 1:]
            # A verbose dependency must not grow memory without a newline.
            if len(buffer) > 8192:
                consume(buffer[:8192])
                buffer = buffer[8192:]
        consume(buffer)
        return await proc.wait(), tail
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()


@register
class SAMAudioSeparationProvider(SeparationProvider):
    meta = ProviderMeta(
        id="separation.sam_audio",
        kind="separation",
        name="SAM Audio (dialogue, experimental)",
        separation_target="dialogue",
        description=(
            "Extract spoken dialogue using a text prompt; keep song vocals, music and effects "
            "in the background. Requires a separate SAM Audio checkout/environment and gated "
            "weights. Processes stereo channels separately; stereo image and song preservation "
            "must be auditioned."
        ),
        runtime="local",
        fields=[
            ConfigField(key="repo_dir", label="SAM Audio repository", help=(
                "Path to a clone of https://github.com/facebookresearch/sam-audio."
            )),
            ConfigField(key="python_bin", label="SAM Audio Python", default="python3", help=(
                "Interpreter in the external environment with SAM Audio and soundfile installed."
            )),
            ConfigField(key="model", label="Model or local checkpoint directory",
                        default="facebook/sam-audio-base", help=(
                "Accept the SAM license/access request and authenticate Hugging Face first. "
                "The model downloads on first separation if absent from the local cache."
            )),
            ConfigField(key="prompt", label="Dialogue prompt", default="spoken dialogue", help=(
                "Describe speech to extract, e.g. 'spoken dialogue' or 'woman speaking'. "
                "The rest of the audio remains in the background."
            )),
            ConfigField(key="device", label="Device", type="select", default="auto",
                        options=["auto", "cuda", "cpu"]),
            ConfigField(key="chunk_seconds", label="Chunk duration (seconds)", type="number",
                        default=10, help="1–60 seconds; larger chunks need more GPU memory."),
            ConfigField(key="overlap_seconds", label="Chunk overlap (seconds)", type="number",
                        default=2, help="Positive and less than half the chunk duration."),
            ConfigField(key="predict_spans", label="Predict dialogue spans", type="boolean",
                        default=False, help="SAM's optional span predictor uses more compute."),
            ConfigField(key="seed", label="Random seed", type="number", default=0,
                        help="Shared across channels and chunks for reproducible comparisons."),
        ],
    )

    def available(self, deep: bool = False) -> tuple[bool, str]:
        repo = self.opt("repo_dir")
        if not repo:
            return False, "repo_dir is not configured"
        if not (Path(str(repo)).expanduser() / "sam_audio" / "__init__.py").is_file():
            return False, "repo_dir must contain the official sam_audio package"
        python = str(Path(str(self.opt("python_bin", "python3"))).expanduser())
        if not shutil.which(python):
            return False, "python_bin is not an executable Python interpreter"
        return True, "configured; dependencies and checkpoint access are checked when run"

    async def separate(
        self, audio: Path, vocals_out: Path, background_out: Path, progress: ProgressFn
    ) -> None:
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(f"SAM Audio is not available: {reason}")
        try:
            chunk = float(self.opt("chunk_seconds", 10))
            overlap = float(self.opt("overlap_seconds", 2))
            seed_number = float(self.opt("seed", 0))
            if not math.isfinite(chunk) or not 1 <= chunk <= 60:
                raise ValueError("chunk_seconds must be between 1 and 60")
            if not math.isfinite(overlap) or not 0 < overlap < chunk / 2:
                raise ValueError("overlap_seconds must be positive and less than half chunk_seconds")
            if not math.isfinite(seed_number) or not seed_number.is_integer():
                raise ValueError("seed must be an integer")
            seed = int(seed_number)
            if not 0 <= seed <= 2**32 - 1:
                raise ValueError("seed must be between 0 and 4294967295")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid SAM Audio configuration: {exc}") from exc
        prompt = str(self.opt("prompt", "spoken dialogue")).strip()
        if not prompt:
            raise ValueError("SAM Audio dialogue prompt must not be blank")
        repo = Path(str(self.opt("repo_dir"))).expanduser().resolve()
        python = shutil.which(str(Path(str(self.opt("python_bin", "python3"))).expanduser()))
        assert python is not None
        runner = Path(__file__).with_name("_sam_audio_runner.py")
        with tempfile.TemporaryDirectory(prefix="opendub-sam-audio-") as temp:
            directory = Path(temp)
            target, bed, manifest = (directory / name for name in (
                "dialogue.wav", "background.wav", "result.json",
            ))
            cmd = [
                python, "-u", str(runner), "--repo", str(repo),
                "--source", str(audio.resolve()), "--target", str(target),
                "--background", str(bed), "--manifest", str(manifest),
                "--model", str(self.opt("model", "facebook/sam-audio-base")),
                "--prompt", prompt, "--device", str(self.opt("device", "auto")),
                "--chunk-seconds", str(chunk), "--overlap-seconds", str(overlap),
                "--seed", str(seed),
            ]
            if self.opt_bool("predict_spans", False):
                cmd.append("--predict-spans")
            progress(0.0, "starting SAM Audio dialogue separation")
            code, tail = await _run_streaming(cmd, repo, progress)
            if code:
                detail = "\n".join(tail) or "(no output captured)"
                raise RuntimeError(f"SAM Audio separation failed (exit {code}):\n{detail}")
            try:
                metadata = json.loads(manifest.read_text(encoding="utf-8"))
                frames, rate, channels = (metadata[key] for key in (
                    "frames", "sample_rate", "channels",
                ))
                if (any(type(value) is not int for value in (frames, rate, channels))
                        or frames <= 0 or rate <= 0 or channels not in (1, 2)):
                    raise ValueError("invalid output metadata")
                for path in (target, bed):
                    if path.stat().st_size < frames * channels * 4 + 44:
                        raise ValueError(f"missing or truncated {path.name}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(f"SAM Audio did not produce valid separated outputs: {exc}") from exc

            from ...media.ffmpeg import wav_duration

            expected = await wav_duration(audio)
            durations = [await wav_duration(path) for path in (target, bed)]
            if expected <= 0 or any(abs(value - expected) > max(0.002, 1 / rate)
                                    for value in durations):
                raise RuntimeError("SAM Audio output duration does not match the input")
            _publish_stems([(target, vocals_out), (bed, background_out)])
        progress(1.0, "done")
