"""IndexTTS-2.5 worker process; safe to import without torch or the IndexTTS checkout.

Loading IndexTTS-2.5 means reading five networks (~7 GB of weights), far too slow to repeat per
line, so the provider starts this worker once per configuration and keeps it warm: requests are
JSON lines on stdin, one per take, and each reply names the written wav and how much of it is
speech. Replies go to a private copy of stdout; IndexTTS itself prints banners, progress bars and
timings, and those are redirected to stderr so they can never corrupt a reply. The worker exits
when stdin closes, which is also what happens when the server goes away.

With `--listen HOST:PORT` the same protocol is served over TCP instead (the Docker `indextts`
service, configured as the provider's `endpoint`), one connection at a time. The model loads on
the first connection, so an idle worker holds no GPU memory, and stays loaded across reconnects,
such as a server restart.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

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
    """Use WeTextProcessing when available and wetext elsewhere, including aarch64."""
    try:
        import tn.chinese.normalizer  # noqa: F401
        import tn.english.normalizer  # noqa: F401
    except ImportError:
        pass
    else:
        return
    if importlib.util.find_spec("indextts25") is not None:
        from indextts25.utils import front
        original_load = front.TextNormalizer.load

        def load(self: Any) -> bool:
            if original_load(self):
                return True
            from wetext import Normalizer
            self.zh_normalizer = Normalizer(remove_erhua=False, lang="zh", operator="tn")
            self.en_normalizer = Normalizer(lang="en", operator="tn")
            self._zh_en_error = None
            return True
    else:
        from indextts.utils import front

        def load(self: Any) -> None:
            if self.zh_normalizer is not None and self.en_normalizer is not None:
                return
            from wetext import Normalizer
            self.zh_normalizer = Normalizer(remove_erhua=False, lang="zh", operator="tn")
            self.en_normalizer = Normalizer(lang="en", operator="tn")
    front.TextNormalizer.load = load


def serve(lines: Iterable[str], emit: Callable[[dict[str, Any]], None], synth: SynthFn) -> None:
    """Answer one JSON request per line until the input ends."""
    for line in lines:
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


def serve_tcp(server: socket.socket, load: Callable[[], tuple[SynthFn, dict[str, Any]]]) -> None:
    """Serve connections on `server` one at a time, loading the model on the first one. A failed
    load is reported to that client and retried on the next. Returns once `server` is closed."""
    loaded: tuple[SynthFn, dict[str, Any]] | None = None
    while True:
        try:
            conn, _ = server.accept()
        except OSError:
            return
        with conn, conn.makefile("r", encoding="utf-8") as reader, \
                conn.makefile("w", encoding="utf-8") as writer:

            def emit(message: dict[str, Any]) -> None:
                writer.write(json.dumps(message) + "\n")
                writer.flush()

            if loaded is None:
                try:
                    loaded = load()
                except Exception as exc:  # noqa: BLE001 - tell this client, retry on the next
                    print(f"IndexTTS failed to load: {exc}", file=sys.stderr, flush=True)
                    with contextlib.suppress(OSError):
                        emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
                    continue
            synth, ready = loaded
            with contextlib.suppress(OSError):  # the client went away mid-reply
                emit(ready)
                serve(reader, emit, synth)


def _load_model(args: argparse.Namespace) -> tuple[SynthFn, dict[str, Any]]:
    """Load IndexTTS-2.5; returns the synth function and the ready message."""
    repo = getattr(args, "repo", None)
    if repo:
        sys.path.insert(0, str(Path(repo).resolve()))
    import torch

    _ensure_text_normalizer()
    legacy = importlib.util.find_spec("indextts25") is None
    if legacy:
        from indextts.infer_v2_5 import IndexTTS2
    else:
        from indextts25.infer_v2_5 import IndexTTS2

    model_dir = str(Path(args.model_dir).resolve())
    device = {"auto": None, "cuda": "cuda:0", "cpu": "cpu"}[args.device]
    kwargs = dict(
        cfg_path=os.path.join(model_dir, "config.yaml"), model_dir=model_dir,
        use_bf16=args.precision == "bf16", device=device,
    )
    if legacy:
        kwargs["use_cuda_kernel"] = False
    tts = IndexTTS2(**kwargs)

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

    version = getattr(tts, "model_version", "")
    if not version:
        try:
            from importlib.metadata import version as package_version
            version = package_version("indextts25-inference")
        except Exception:
            pass
    return synth, {"event": "ready", "version": str(version), "device": str(tts.device)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=False, help="optional legacy index-tts checkout")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--listen", metavar="HOST:PORT",
                        help="serve the protocol over TCP instead of stdin/stdout")
    args = parser.parse_args()

    if args.listen:
        host, _, port = args.listen.rpartition(":")
        sys.stdout = sys.stderr  # model chatter goes to the log, replies to the socket
        with socket.create_server((host or "0.0.0.0", int(port))) as server:
            print(f"IndexTTS worker listening on {args.listen}", file=sys.stderr, flush=True)
            serve_tcp(server, lambda: _load_model(args))
        return

    # Keep the protocol stream to ourselves: everything the model prints lands on stderr.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(message: dict[str, Any]) -> None:
        proto.write(json.dumps(message) + "\n")
        proto.flush()

    synth, ready = _load_model(args)
    emit(ready)
    serve(sys.stdin, emit, synth)


if __name__ == "__main__":
    main()
