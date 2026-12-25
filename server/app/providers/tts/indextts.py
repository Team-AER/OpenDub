"""tts.indextts — IndexTTS-2.5 (bilibili, Model Use License) zero-shot cloning with split prompts.

IndexTTS-2.5 conditions on two clips: a timbre prompt that fixes *who* speaks and an emotion
prompt that sets *how*, blended in with `emo_alpha`. That maps onto a dub naturally: the
speaker's identity reference carries the timbre and the line's own source audio carries its
delivery, so a shout stays a shout without the voice drifting from line to line. The model also
takes a `duration_factor`, a 0.5–2.0× stretch applied inside its mel length regulator, which is
how each line is fitted to its slot: the first take speaks at the natural pace and, when it
misses the slot by more than `fit_tolerance`, the next candidate is regenerated with the factor
that would have landed it. The factor only scales the sample it is applied to, so a re-fit reuses
the first take's seed (the same GPT sample, stretched); a fresh sample is drawn when the take was
silent or ran away, or when it is so far off that no allowed stretch could land it. The candidate
closest to the slot wins (see `_takes.fit_score`), and the mix stage's bounded atempo still covers
whatever difference remains.

IndexTTS runs in its own environment so its torch and Transformers versions stay isolated from the
server: `synthesize` talks to `_indextts_runner.py`, a worker started
with the configured interpreter the first time a configuration is used and kept warm for later
lines. With `endpoint` set, the worker instead runs elsewhere (its own container, started with
`--listen`) and the same protocol goes over TCP; reference clips and takes are exchanged as
paths, so both sides must see the data directory at the same path. The server never imports
torch or the checkout.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import random
import shutil
import uuid
from pathlib import Path
from typing import Any

from ...media import ffmpeg
from ...models import TTSRequest
from ..base import ConfigField, ProgressFn, ProviderMeta, TTSProvider, register
from ._takes import MAX_TAKES, fit_score

log = logging.getLogger(__name__)

MODEL_FACTOR_RANGE = (0.5, 2.0)  # duration_factor limits documented by IndexTTS
_MIN_REFERENCE = 0.75  # short isolated lines can still provide a usable voice prompt
_READY_TIMEOUT = 900.0  # first load reads ~7 GB of weights
_TAKE_TIMEOUT = 600.0
_STDERR_TAIL = 30

_WORKERS: dict[tuple[str, ...], _Worker] = {}
_WORKERS_LOCK = asyncio.Lock()


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def stretch_range(max_stretch: float) -> tuple[float, float]:
    """Allowed duration factors: within ±`max_stretch` of natural pace and the model's 0.5–2.0."""
    stretch = max(1.0, max_stretch)
    return max(MODEL_FACTOR_RANGE[0], 1.0 / stretch), min(MODEL_FACTOR_RANGE[1], stretch)


def next_duration_factor(current: float, speech: float, target: float, max_stretch: float) -> float:
    """The duration_factor for the next candidate after a take spoke `speech` seconds for a
    `target` slot under `current`: the model stretches its output linearly, so aim straight at
    the slot, within `stretch_range`."""
    if target <= 0 or speech <= 0:
        return current
    return round(_clamp(current * target / speech, *stretch_range(max_stretch)), 3)


class _Worker:
    """One `_indextts_runner.py` worker: a serialized request/reply channel to a local process
    (plus a stderr tail for error reports) or, with `endpoint`, to a `--listen` worker over TCP.
    Callers hold `lock` for the whole candidate loop of a line because the model caches the
    current prompts."""

    def __init__(self, cmd: list[str], cwd: Path, endpoint: tuple[str, int] | None = None):
        self.cmd = cmd
        self.cwd = cwd
        self.endpoint = endpoint
        self.lock = asyncio.Lock()
        self.proc: asyncio.subprocess.Process | None = None
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.tail: list[str] = []
        self._drain: asyncio.Task[None] | None = None
        self.version = ""

    async def start(self) -> None:
        if self.endpoint is not None:
            host, port = self.endpoint
            try:
                self.reader, self.writer = await asyncio.open_connection(host, port, limit=1 << 20)
            except OSError as exc:
                raise RuntimeError(
                    f"cannot reach the IndexTTS worker at {host}:{port} ({exc}); is it running?"
                ) from None
        else:
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            self.proc = await asyncio.create_subprocess_exec(
                *self.cmd, cwd=str(self.cwd), env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=1 << 20,
            )
            self.reader, self.writer = self.proc.stdout, self.proc.stdin
            self._drain = asyncio.create_task(self._drain_stderr())
        ready = await self._read(_READY_TIMEOUT)
        if ready.get("event") != "ready":
            raise RuntimeError(f"IndexTTS worker did not start: {ready.get('error', ready)}")
        self.version = str(ready.get("version", ""))

    async def _drain_stderr(self) -> None:
        """Keep the worker's stderr flowing (a full pipe would block it) and remember its last
        lines. Read in blocks, not lines: progress bars redraw with bare carriage returns and
        can exceed any line limit."""
        assert self.proc is not None and self.proc.stderr is not None
        buffer = b""
        while block := await self.proc.stderr.read(4096):
            buffer += block
            *lines, buffer = buffer.replace(b"\r", b"\n").split(b"\n")
            if len(buffer) > 8192:
                lines.append(buffer)
                buffer = b""
            for raw in lines:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                self.tail.append(line[-500:])
                del self.tail[:-_STDERR_TAIL]
                log.debug("indextts worker: %s", line[-500:])

    async def _read(self, timeout: float) -> dict[str, Any]:
        assert self.reader is not None
        try:
            raw = await asyncio.wait_for(self.reader.readline(), timeout)
        except asyncio.TimeoutError:
            raise RuntimeError(f"IndexTTS worker gave no answer within {timeout:.0f}s") from None
        except ConnectionError:  # a reset TCP connection reads as the worker going away
            raw = b""
        if not raw and self.proc is None:
            host, port = self.endpoint or ("?", 0)
            raise RuntimeError(f"IndexTTS worker at {host}:{port} closed the connection "
                               "(see the worker's own log)")
        if not raw:
            assert self.proc is not None
            await self.proc.wait()
            detail = "\n".join(self.tail) or "(no output captured)"
            raise RuntimeError(
                f"IndexTTS worker exited (code {self.proc.returncode}):\n{detail}"
            )
        try:
            return json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            raise RuntimeError(f"IndexTTS worker sent an unreadable reply: {raw[:200]!r}") from None

    async def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.alive or self.writer is None:
            raise RuntimeError("IndexTTS worker is no longer running")
        try:
            self.writer.write(json.dumps(payload).encode("utf-8") + b"\n")
            await self.writer.drain()
        except ConnectionError as exc:
            raise RuntimeError(f"IndexTTS worker connection lost: {exc}") from None
        reply = await self._read(_TAKE_TIMEOUT)
        if not reply.get("ok"):
            raise RuntimeError(f"IndexTTS failed: {reply.get('error', 'unknown error')}")
        return reply

    @property
    def alive(self) -> bool:
        if self.proc is not None:
            return self.proc.returncode is None
        return (self.writer is not None and not self.writer.is_closing()
                and self.reader is not None and not self.reader.at_eof())

    async def close(self) -> None:
        if self.proc is None and self.writer is not None:
            self.writer.close()
            with contextlib.suppress(ConnectionError):
                await self.writer.wait_closed()
        if self.proc is not None and self.proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.proc.kill()
            await self.proc.wait()
        if self._drain is not None:
            self._drain.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._drain


async def _acquire_worker(
    key: tuple[str, ...], cmd: list[str], cwd: Path, progress: ProgressFn,
    endpoint: tuple[str, int] | None = None,
) -> _Worker:
    """The warm worker for this configuration, started (or connected to) on first use."""
    async with _WORKERS_LOCK:
        worker = _WORKERS.get(key)
        if worker is not None and worker.alive:
            return worker
        if worker is not None:
            await worker.close()
        progress(0.05, "loading IndexTTS-2.5 (first use reads ~7 GB of weights)")
        worker = _Worker(cmd, cwd, endpoint)
        try:
            await worker.start()
        except BaseException:
            await worker.close()
            raise
        _WORKERS[key] = worker
        return worker


async def _discard_worker(key: tuple[str, ...], worker: _Worker) -> None:
    async with _WORKERS_LOCK:
        if _WORKERS.get(key) is worker:
            del _WORKERS[key]
    await worker.close()


async def shutdown_workers() -> None:
    """Stop every warm worker (server shutdown, end of a script)."""
    async with _WORKERS_LOCK:
        workers = list(_WORKERS.values())
        _WORKERS.clear()
    for worker in workers:
        await worker.close()


@register
class IndexTTSProvider(TTSProvider):
    meta = ProviderMeta(
        id="tts.indextts",
        kind="tts",
        name="IndexTTS-2.5",
        description=(
            "Local voice cloning from a short clip (bilibili IndexTTS-2.5, bilibili Model Use "
            "License). The speaker reference sets the voice and each line's own source audio "
            "sets its delivery. A take that misses its slot is regenerated at the pace that "
            "fits. Speaks zh, en, ja, es and ar. Runs in its own Python environment (an index-tts checkout "
            "or indextts25-inference with its dependencies and ~7 GB of weights) as a worker that stays "
            "loaded between lines."
        ),
        runtime="local",
        fields=[
            ConfigField(key="endpoint", label="Worker endpoint", help=(
                "host:port of an IndexTTS worker already running elsewhere "
                "(`_indextts_runner.py --listen`, e.g. the Docker `indextts` service), which "
                "must see the data directory at the same path. The worker's own flags set the "
                "model directory, device and precision, so those fields are ignored here. "
                "Empty = start a local worker from repo_dir with python_bin."
            )),
            ConfigField(key="repo_dir", label="IndexTTS repository", help=(
                "Clone of https://github.com/index-tts/index-tts with IndexTTS-2.5 support "
                "(indextts/infer_v2_5.py)."
            )),
            ConfigField(key="python_bin", label="IndexTTS Python", help=(
                "Interpreter of the environment with IndexTTS's dependencies installed "
                "(torch, Transformers 4.52 or 5.x, wetext or WeTextProcessing, soundfile, ...). "
                "Empty = <repo_dir>/.venv/bin/python, what `uv sync` in the checkout creates."
            )),
            ConfigField(key="model_dir", label="Model directory", help=(
                "IndexTeam/IndexTTS-2.5 weights (config.yaml, gpt.pth, s2mel.pth, codec.pth, "
                "...) with the auxiliary models under hf_cache/ (w2v-bert-2.0, BigVGAN, "
                "CAMPPlus, MaskGCT codec). Empty = <repo_dir>/checkpoints."
            )),
            ConfigField(
                key="device", label="Device", type="select", default="auto",
                options=["auto", "cuda", "cpu"],
                help="auto picks cuda if a GPU is available, else cpu.",
            ),
            ConfigField(
                key="precision", label="Precision", type="select", default="bf16",
                options=["bf16", "fp32"],
                help="bf16 is faster and lighter with a small quality loss; fp32 is full "
                     "precision.",
            ),
            ConfigField(
                key="reference", label="Timbre from", type="select", default="speaker",
                options=["speaker", "segment"],
                help="speaker: the speaker's reference clip (IndexTTS reads its first 15 s); "
                     "segment: each line's own source audio (≥0.75 s, grown into neighbouring "
                     "lines), closer to that moment but less stable across lines.",
            ),
            ConfigField(
                key="segment_emotion", label="Emotion from the line", type="boolean", default=True,
                help="Use each line's own source audio as the emotion prompt so its delivery "
                     "carries over. Off: the timbre prompt sets the delivery.",
            ),
            ConfigField(
                key="emo_alpha", label="Emotion strength", type="number", default=0.8,
                help="How strongly the emotion prompt is blended in (0–1). Lower values are "
                     "calmer and steadier; 1.0 follows the line's delivery fully.",
            ),
            ConfigField(
                key="takes", label="Candidates per line", type="number", default=3,
                help="Sample up to this many takes and keep the one whose spoken length is "
                     "closest to the line's slot (1 = single take). 1–8.",
            ),
            ConfigField(
                key="fit_tolerance", label="Fit tolerance", type="number", default=0.15,
                help="Stop sampling once a take's spoken length is within this fraction of "
                     "the slot (0.15 = 85–115%).",
            ),
            ConfigField(
                key="max_stretch", label="Max pace change", type="number", default=1.5,
                help="Re-fitted takes may be slowed or sped up by at most this factor "
                     "(IndexTTS's duration factor; its own limit is 0.5–2.0).",
            ),
            ConfigField(
                key="temperature", label="Temperature", type="number", default=0.8,
                help="Sampling temperature; lower is steadier, higher more varied.",
            ),
            ConfigField(
                key="seed", label="Seed", type="number", default=0,
                help="Fixed random seed for reproducible takes (0 = random per line). Re-fitted "
                     "takes keep the line's seed so the duration factor stretches the same "
                     "sample; a new sample is drawn only when a take is silent, runs away or "
                     "is further off the slot than the pace change allows.",
            ),
        ],
    )

    # ---- configuration -------------------------------------------------------------------

    def _endpoint(self) -> tuple[str, int] | None:
        host, _, port = str(self.opt("endpoint") or "").strip().rpartition(":")
        return (host, int(port)) if host and port.isdigit() else None

    def _repo(self) -> Path | None:
        repo = self.opt("repo_dir")
        return Path(str(repo)).expanduser() if repo else None

    def _python(self) -> str | None:
        configured = self.opt("python_bin")
        if configured:
            return shutil.which(str(Path(str(configured)).expanduser()))
        repo = self._repo()
        if repo is None:
            return None
        return shutil.which(str(repo / ".venv" / "bin" / "python"))

    def _model_dir(self) -> Path | None:
        configured = self.opt("model_dir")
        if configured:
            return Path(str(configured)).expanduser()
        repo = self._repo()
        return repo / "checkpoints" if repo is not None else None

    def _local_worker(self) -> tuple[list[str], tuple[str, ...]]:
        """Build a local worker command and cache key, with an optional legacy checkout."""
        repo, python, model_dir = self._repo(), self._python(), self._model_dir()
        assert python is not None and model_dir is not None
        cwd = repo.resolve() if repo is not None else Path.cwd()
        device = str(self.opt("device", "auto") or "auto").lower()
        if device not in ("auto", "cuda", "cpu"):
            device = "auto"
        precision = "fp32" if str(self.opt("precision", "bf16")).lower() == "fp32" else "bf16"
        runner = Path(__file__).with_name("_indextts_runner.py")
        cmd = [python, "-u", str(runner)]
        if repo is not None:
            cmd += ["--repo", str(repo.resolve())]
        cmd += ["--model-dir", str(model_dir.resolve()), "--device", device,
                "--precision", precision]
        return cmd, (python, str(cwd), str(model_dir.resolve()), device, precision)

    def available(self, deep: bool = False) -> tuple[bool, str]:
        if self.opt("endpoint"):
            endpoint = self._endpoint()
            if endpoint is None:
                return False, "endpoint must be host:port"
            return True, f"uses the IndexTTS worker at {endpoint[0]}:{endpoint[1]}"
        repo = self._repo()
        if repo is None and not self.opt("python_bin"):
            return False, "repo_dir is not configured"
        if repo is not None and not (repo / "indextts" / "infer_v2_5.py").is_file():
            return False, "repo_dir must be an index-tts checkout with IndexTTS-2.5 support"
        if self._python() is None:
            return False, ("python_bin is not an executable Python interpreter "
                           "(empty = <repo_dir>/.venv/bin/python)")
        model_dir = self._model_dir()
        if model_dir is None:
            return False, "model_dir is not configured"
        if not all((model_dir / name).is_file() for name in ("config.yaml", "gpt.pth")):
            return False, "model_dir must contain the IndexTTS-2.5 weights (config.yaml, gpt.pth, ...)"
        return True, "configured; the IndexTTS environment is checked when run"

    # ---- synthesis -----------------------------------------------------------------------

    async def synthesize(self, req: TTSRequest, out_wav: Path, progress: ProgressFn) -> None:
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(f"IndexTTS is not available: {reason}")
        language = (req.language or "en").lower().split("-")[0]
        emo_alpha = _clamp(self.opt_float("emo_alpha", 0.8), 0.0, 1.0)
        takes = int(_clamp(self.opt_float("takes", 3), 1, MAX_TAKES))
        tolerance = _clamp(self.opt_float("fit_tolerance", 0.15), 0.0, 1.0)
        max_stretch = _clamp(self.opt_float("max_stretch", 1.5), 1.0, MODEL_FACTOR_RANGE[1])
        temperature = self.opt_float("temperature", 0.8)
        seed = int(self.opt_float("seed", 0)) or random.randrange(1, 2**31)
        text = req.text.strip() or " "
        target = max(0.0, req.target_duration)

        progress(0.0, "selecting reference audio")
        timbre = await self._pick_reference(req)
        emotion = await self._emotion_reference(req) if self.opt_bool("segment_emotion", True) else None

        endpoint = self._endpoint()
        if endpoint is not None:
            cmd, cwd = [], Path.cwd()
            key: tuple[str, ...] = ("endpoint", f"{endpoint[0]}:{endpoint[1]}")
        else:
            cmd, key = self._local_worker()
            cwd = Path(key[1])
        worker = await _acquire_worker(key, cmd, cwd, progress, endpoint)

        out_wav = out_wav.resolve()  # the worker runs in the checkout: never hand it a relative path
        tmp_paths: list[Path] = []
        best: tuple[float, Path, float] | None = None  # (score, path, speech)
        factor = 1.0
        take_seed = seed  # kept across re-fits so the duration factor stretches the same sample
        try:
            async with worker.lock:
                for n in range(takes):
                    # Unique per call: an abandoned take from a cancelled job must never share
                    # a tmp path with a later job's write.
                    tmp = out_wav.with_name(f"{out_wav.stem}.itts_raw.{uuid.uuid4().hex[:8]}.wav")
                    tmp_paths.append(tmp)
                    reply = await worker.request({
                        "id": tmp.stem, "text": text, "lang": language, "spk_prompt": timbre,
                        "emo_prompt": emotion, "emo_alpha": emo_alpha, "duration_factor": factor,
                        "temperature": temperature, "seed": take_seed, "out": str(tmp),
                    })
                    speech = float(reply.get("speech", 0.0))
                    score = fit_score(speech, target, text)
                    progress(
                        0.3 + 0.55 * (n + 1) / takes,
                        f"take {n + 1}/{takes}: {speech:.2f}s spoken for a {target:.2f}s slot "
                        f"(duration factor {factor:g})",
                    )
                    if best is None or score < best[0]:
                        best = (score, tmp, speech)
                    if score <= math.log1p(tolerance):
                        break
                    if math.isfinite(score):
                        wanted = factor * target / speech
                        lo, hi = stretch_range(max_stretch)
                        factor = next_duration_factor(factor, speech, target, max_stretch)
                        if not lo <= wanted <= hi:
                            # Stretching alone cannot land this sample (a hallucinated tail or
                            # a very different pace): draw a new one at the limit instead.
                            take_seed = seed + n + 1
                    else:  # a silent or runaway take says nothing about the pace: resample
                        factor = 1.0
                        take_seed = seed + n + 1
        except asyncio.CancelledError:
            # The worker is mid-take on the GPU; drop it rather than leave the job's work running.
            await _discard_worker(key, worker)
            raise
        except RuntimeError:
            if not worker.alive:
                await _discard_worker(key, worker)
            raise
        finally:
            if best is not None:
                tmp_paths = [p for p in tmp_paths if p != best[1]]
            for p in tmp_paths:
                p.unlink(missing_ok=True)
        if best is None:  # unreachable: takes >= 1
            raise RuntimeError("tts.indextts produced no candidate take")

        progress(0.9, "standardizing audio")
        try:
            await ffmpeg.to_std_wav(best[1], out_wav)
        finally:
            best[1].unlink(missing_ok=True)
        progress(1.0, "done")

    async def _usable_clip(self, clip: str | None) -> bool:
        if not clip or not Path(clip).exists():
            return False
        try:
            return await ffmpeg.wav_duration(Path(clip)) >= _MIN_REFERENCE
        except Exception:  # noqa: BLE001 - unreadable clip: not usable
            return False

    async def _pick_reference(self, req: TTSRequest) -> str:
        """The timbre prompt: the speaker's identity reference or the line's own audio, in the
        configured order, skipping clips too short to embed."""
        prefer_segment = str(self.opt("reference", "speaker")) == "segment"
        ordered = [req.speaker_reference, req.segment_reference]
        if prefer_segment:
            ordered.reverse()
        for clip in ordered:
            if await self._usable_clip(clip):
                assert clip is not None
                return clip
        raise RuntimeError(
            "tts.indextts needs a speaker_reference or segment_reference clip of at least "
            f"{_MIN_REFERENCE:g}s to clone a voice"
        )

    async def _emotion_reference(self, req: TTSRequest) -> str | None:
        """The line's own source audio as the emotion prompt, when there is enough of it; None
        lets the model take the delivery from the timbre prompt."""
        if await self._usable_clip(req.segment_reference):
            return req.segment_reference
        return None
