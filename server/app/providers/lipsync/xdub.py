"""Experimental single-shot anime previews using an isolated X-Dub process."""
from __future__ import annotations

from pathlib import Path
import json
import shutil
import tempfile

from ...media import ffmpeg
from ..base import ConfigField, LipSyncProvider, ProgressFn, ProviderMeta, register
from .latentsync import _run_streaming

REQUIRED_WEIGHTS = (
    "X-Dub_model.safetensors", "Wan2.2_VAE.safetensors",
    "models_t5_umt5-xxl-enc-bf16.safetensors", "whisper/large-v2.pt",
    "wav2vec2-base-960h/model.safetensors", "wav2vec2-base-960h/config.json",
    "wav2vec2-base-960h/preprocessor_config.json", "umt5-xxl/tokenizer.json",
    "umt5-xxl/tokenizer_config.json", "umt5-xxl/spiece.model", "anime_face.safetensors",
)


@register
class XDubProvider(LipSyncProvider):
    meta = ProviderMeta(
        id="lipsync.xdub", kind="lipsync", name="X-Dub (anime preview)", runtime="local",
        description=(
            "Experimental anime lip sync for clips up to 3 seconds. Tracks the first clear face; "
            "uncertain frames and later shots keep their original animation. Requires a CUDA GPU."
        ),
        fields=[
            ConfigField(key="repo_dir", label="Repo directory", type="string",
                        default="/opt/xdub"),
            ConfigField(key="model_dir", label="Models directory", type="string",
                        default="/models/lipsync/xdub"),
            ConfigField(key="python_bin", label="Python interpreter", type="string",
                        default="/opt/xdub-venv/bin/python"),
            ConfigField(key="inference_steps", label="Inference steps", type="number",
                        default=30, help="10–50 steps. More steps take longer."),
        ],
    )

    def available(self, deep: bool = False) -> tuple[bool, str]:
        repo = Path(self.opt("repo_dir", "/opt/xdub"))
        for relative in ("run-opendub.py", "diffsynth/pipelines/lip_sync.py"):
            if not (repo / relative).is_file():
                return False, f"{relative} not found in {repo}"
        models = Path(self.opt("model_dir", "/models/lipsync/xdub"))
        for relative in REQUIRED_WEIGHTS:
            if not (models / relative).is_file():
                return False, f"{relative} not found in {models}; install X-Dub weights (README)"
        if not shutil.which(str(self.opt("python_bin", "/opt/xdub-venv/bin/python"))):
            return False, "X-Dub Python interpreter not found"
        return True, "ready — experimental previews up to 3 seconds"

    async def sync(
        self, video: Path, audio: Path, out_video: Path, progress: ProgressFn
    ) -> str:
        info = await ffmpeg.probe(video)
        if not 0 < info.duration <= 3.0:
            raise RuntimeError(
                "X-Dub anime preview accepts clips up to 3 seconds. "
                "Upload a short clip showing the speaker."
            )
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(f"X-Dub is not available: {reason}")
        steps = int(float(self.opt("inference_steps", 30) or 30))
        if not 10 <= steps <= 50:
            raise ValueError("X-Dub inference steps must be between 10 and 50")
        repo = Path(self.opt("repo_dir", "/opt/xdub")).resolve()
        out_video.parent.mkdir(parents=True, exist_ok=True)
        # Each run owns its audio feature caches; never reuse caches beside the project mix.
        with tempfile.TemporaryDirectory(prefix="xdub-", dir=out_video.parent) as temp:
            work = Path(temp).resolve()
            progress(0.0, "Preparing a short anime preview")
            await ffmpeg.prepare_lipsync_preview(video, audio, work, info.duration)
            cmd = [
                str(self.opt("python_bin", "/opt/xdub-venv/bin/python")),
                str(repo / "run-opendub.py"), "--video", str(work / "source.mp4"),
                "--audio", str(work / "audio.wav"), "--output", str(work / "result.mp4"),
                "--models", str(Path(self.opt("model_dir", "/models/lipsync/xdub")).resolve()),
                "--steps", str(steps),
            ]
            code, tail = await _run_streaming(cmd, repo, progress)
            if code:
                for line in tail:
                    if line.startswith("OPENDUB_INPUT_ERROR: "):
                        raise RuntimeError("X-Dub preview: " + line.removeprefix("OPENDUB_INPUT_ERROR: "))
                raise RuntimeError("X-Dub preview failed: " + "\n".join(tail))
            result = work / "result.mp4"
            if not result.is_file():
                raise RuntimeError("X-Dub finished without producing a preview")
            report = json.loads(result.with_suffix(".json").read_text())
            total, processed = report["total_frames"], report["processed_frames"]
            if not isinstance(total, int) or not isinstance(processed, int) or not 0 < processed <= total <= 75:
                raise RuntimeError("X-Dub produced an invalid preview coverage report")
            preserved = total - processed
            summary = f"X-Dub preview: animated {processed}/{total} frames ({processed / 25:.2f}s)."
            if preserved:
                summary += (
                    f" Kept {preserved} frames ({preserved / 25:.2f}s) unchanged where tracking "
                    "was uncertain or the shot changed."
                )
            result.replace(out_video)
        progress(1.0, summary)
        return summary
