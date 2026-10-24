"""IndexTTS-2.5 worker process; safe to import without torch or the IndexTTS checkout.

Loading IndexTTS-2.5 means reading five networks (~7 GB of weights), far too slow to repeat per
line, so the provider starts this worker once per configuration and keeps it warm: requests are
JSON lines on stdin, one per take, and each reply names the written wav and how much of it is
speech. Replies go to a private copy of stdout; IndexTTS itself prints banners, progress bars and
timings, and those are redirected to stderr so they can never corrupt a reply. The worker exits
when stdin closes, which is also what happens when the server goes away.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

# synth(text, lang, spk_prompt, emo_prompt, emo_alpha, duration_factor, temperature, seed)
#   -> (sample_rate, int16 samples shaped [T] or [T, channels])
SynthFn = Callable[..., tuple[int, Any]]


def handle_request(req: dict[str, Any], synth: SynthFn) -> dict[str, Any]:
    """Run one take, write it as 16-bit PCM to req["out"] and measure it. Pure glue around
    `synth`, so it is testable without a model."""
    import numpy as np
    import soundfile as sf

    try:
        from ._takes import speech_span  # imported as part of the app package (tests)
    except ImportError:
        from _takes import speech_span  # run as a script: its own directory is sys.path[0]

    sr, pcm = synth(
        text=str(req["text"]), lang=str(req.get("lang") or "en"),
        spk_prompt=str(req["spk_prompt"]), emo_prompt=req.get("emo_prompt") or None,
        emo_alpha=float(req.get("emo_alpha", 1.0)),
        duration_factor=float(req.get("duration_factor", 1.0)),
        temperature=float(req.get("temperature", 0.8)), seed=int(req.get("seed", 0) or 0),
    )
    samples = np.asarray(pcm)
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError(f"IndexTTS returned audio of shape {samples.shape}")
    mono = samples.astype(np.float32).mean(axis=1) / 32768.0
    lead, speech = speech_span(mono, int(sr))
    out = Path(req["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), samples.astype(np.int16), int(sr), subtype="PCM_16")
    return {
        "id": req.get("id"), "ok": True, "path": str(out), "sample_rate": int(sr),
        "duration": round(samples.shape[0] / int(sr), 3), "lead": round(lead, 3),
        "speech": round(speech, 3),
    }


def _ensure_text_normalizer() -> None:
    """Upstream's Linux branch normalizes text with WeTextProcessing, whose pynini dependency has
    no aarch64 wheels. Its macOS/Windows branch uses the pure-python `wetext` instead; use that
    wherever WeTextProcessing is missing."""
    try:
        import tn.chinese.normalizer  # noqa: F401  (WeTextProcessing)
    except ImportError:
        pass
    else:
        return
    from indextts.utils import front

    def load(self: Any) -> None:
        if self.zh_normalizer is not None and self.en_normalizer is not None:
            return
        from wetext import Normalizer

        self.zh_normalizer = Normalizer(remove_erhua=False, lang="zh", operator="tn")
        self.en_normalizer = Normalizer(lang="en", operator="tn")

    front.TextNormalizer.load = load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()

    # Keep the protocol stream to ourselves: everything the model prints lands on stderr.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(message: dict[str, Any]) -> None:
        proto.write(json.dumps(message) + "\n")
        proto.flush()

    sys.path.insert(0, str(Path(args.repo).resolve()))
    import torch

    _ensure_text_normalizer()
    from indextts.infer_v2_5 import IndexTTS2

    model_dir = str(Path(args.model_dir).resolve())
    device = {"auto": None, "cuda": "cuda:0", "cpu": "cpu"}[args.device]
    # The fused BigVGAN CUDA kernel needs nvcc + ninja at run time; the torch path is fine.
    tts = IndexTTS2(
        cfg_path=os.path.join(model_dir, "config.yaml"), model_dir=model_dir,
        use_bf16=args.precision == "bf16", device=device, use_cuda_kernel=False,
    )

    def synth(
        text: str, lang: str, spk_prompt: str, emo_prompt: str | None, emo_alpha: float,
        duration_factor: float, temperature: float, seed: int,
    ) -> tuple[int, Any]:
        if seed:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        result = tts.infer(
            spk_audio_prompt=spk_prompt, text=text, lang=lang, output_path=None,
            emo_audio_prompt=emo_prompt, emo_alpha=emo_alpha if emo_prompt else 1.0,
            duration_factor=duration_factor, temperature=temperature, verbose=False,
        )
        if result is None:
            raise RuntimeError("IndexTTS produced no audio")
        sr, pcm = result
        return int(sr), pcm

    emit({"event": "ready", "version": str(getattr(tts, "model_version", "")),
          "device": str(tts.device)})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req: Any = None
        try:
            req = json.loads(line)
            reply = handle_request(req, synth)
        except Exception as exc:  # noqa: BLE001 - report to the server, keep serving
            req_id = req.get("id") if isinstance(req, dict) else None
            reply = {"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        emit(reply)


if __name__ == "__main__":
    main()
