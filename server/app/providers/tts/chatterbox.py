"""tts.chatterbox — Chatterbox (Resemble AI, MIT) zero-shot voice cloning with delivery control.

Chatterbox clones from audio alone (no reference transcript) and exposes two generation knobs:
`exaggeration` (emotion intensity) and `cfg_weight` (classifier-free guidance; lower values give
slower, more deliberate delivery). The line's delivery hint — `TTSRequest.emotion`, i.e. the
"loud, animated" that pipeline/prosody.py reads off the source audio or a hand-typed "whispering"
— moves both knobs away from their configured base values (see `delivery_knobs`).

Pacing: the model has no speed control, but it follows the reference clip's tempo and samples
stochastically, so every line is sampled up to `takes` times and the candidate whose spoken
length (edges trimmed) lands closest to the slot wins; sampling stops as soon as one is within
`fit_tolerance`. Nothing is time-stretched or cut here — the mix stage still applies its bounded
atempo fit to whatever difference remains.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
import sysconfig
import threading
import uuid
from pathlib import Path
from typing import Any

from ...media import ffmpeg
from ...models import TTSRequest
from ..base import ConfigField, ProgressFn, ProviderMeta, TTSProvider, register

log = logging.getLogger(__name__)

_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_MODEL_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()  # the model object carries the current line's reference conditionals

EXAGGERATION_RANGE = (0.2, 1.0)  # Chatterbox gets unstable (stutters, run-ons) beyond ~1.0
CFG_RANGE = (0.2, 0.8)
MAX_TAKES = 8
_MIN_REFERENCE = 1.0  # seconds; the voice encoder needs at least this much to pin the timbre
_SPEECH_FLOOR_DB = -45.0  # edge threshold, same as the mix stage's silence trim
_RUNAWAY_FACTOR = 3.0  # speech this many times the slot (+3 s) is a hallucination loop
_PACE_NUDGE = 0.15  # exaggeration step between candidates when a take misses the slot
_PACE_NUDGE_MAX = 0.3  # never drift further than this from the hint's exaggeration

# (exaggeration delta, cfg_weight delta) per recognised hint word. Resemble's guidance: dramatic
# delivery wants high exaggeration with a low cfg_weight. Exaggeration is also the pace lever —
# on the JA→EN bench lines a lower value spoke measurably slower and a higher one quicker, while
# cfg_weight made no consistent difference — so the pace words move exaggeration a little.
_HINT_KNOBS: dict[str, tuple[float, float]] = {
    "shouting": (0.4, -0.2), "yelling": (0.4, -0.2), "screaming": (0.45, -0.2),
    "furious": (0.4, -0.2), "loud": (0.2, -0.1), "angry": (0.25, -0.1), "excited": (0.25, -0.1),
    "animated": (0.2, -0.1), "dramatic": (0.25, -0.15), "energetic": (0.2, -0.1),
    "cheerful": (0.15, -0.05), "happy": (0.15, -0.05), "laughing": (0.2, -0.1),
    "surprised": (0.2, -0.1), "panicked": (0.3, -0.1), "scared": (0.2, -0.1),
    "soft": (-0.15, 0.05), "gentle": (-0.15, 0.05), "calm": (-0.15, 0.1), "sad": (-0.1, 0.0),
    "tired": (-0.15, 0.0), "quiet": (-0.15, 0.05), "tender": (-0.15, 0.05),
    "serious": (-0.1, 0.05), "whispering": (-0.25, 0.1), "whisper": (-0.25, 0.1),
    "flat": (-0.2, 0.1), "monotone": (-0.2, 0.1), "bored": (-0.2, 0.1), "sleepy": (-0.2, 0.05),
    "fast": (0.1, 0.0), "hurried": (0.1, 0.0), "rushed": (0.1, 0.0),
    "slow": (-0.1, 0.0), "deliberate": (-0.1, 0.0),
}
_WORD_RE = re.compile(r"[a-z]+")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def delivery_knobs(hint: str, exaggeration: float, cfg_weight: float) -> tuple[float, float]:
    """(exaggeration, cfg_weight) for a line: the base values moved by every recognised word of
    `hint` ("loud, animated", "whispering, slow", ...) and clamped to the stable ranges. Words
    the table doesn't know are ignored, so a free-text hint can never break synthesis."""
    for word in _WORD_RE.findall(hint.lower()):
        d_ex, d_cfg = _HINT_KNOBS.get(word, (0.0, 0.0))
        exaggeration += d_ex
        cfg_weight += d_cfg
    return (
        round(_clamp(exaggeration, *EXAGGERATION_RANGE), 3),
        round(_clamp(cfg_weight, *CFG_RANGE), 3),
    )


def speech_span(wav: Any, sr: int, floor_db: float = _SPEECH_FLOOR_DB) -> tuple[float, float]:
    """(lead-in seconds, spoken seconds) of a mono float array: the stretch between the first
    and last sample above `floor_db` dBFS peak — what survives the mix stage's edge trim."""
    import numpy as np

    idx = np.flatnonzero(np.abs(wav) > 10 ** (floor_db / 20))
    if len(idx) == 0:
        return 0.0, 0.0
    return float(idx[0] / sr), float((idx[-1] - idx[0] + 1) / sr)


def fit_score(speech: float, target: float, text: str) -> float:
    """How far a candidate's spoken length is from the slot, as |ln(speech / target)|; inf for a
    near-silent take or a hallucination loop that ran far past the slot. No slot known → 0."""
    if speech < 0.15 and len(text.strip()) > 3:
        return math.inf
    if target <= 0:
        return 0.0
    if speech > _RUNAWAY_FACTOR * target + 3.0:
        return math.inf
    return abs(math.log(max(speech, 1e-3) / target))


def pace_nudge(current: float, base: float, ratio: float) -> float:
    """Next candidate's exaggeration after a take spoke `ratio` × its slot: a step up when it
    ran long (quicker speech), down when it came up short, kept within _PACE_NUDGE_MAX of the
    hint-derived `base` and the stable range."""
    step = _PACE_NUDGE if ratio > 1 else -_PACE_NUDGE
    lo = max(EXAGGERATION_RANGE[0], base - _PACE_NUDGE_MAX)
    hi = min(EXAGGERATION_RANGE[1], base + _PACE_NUDGE_MAX)
    return round(_clamp(current + step, lo, hi), 3)


def _disable_native_triton() -> None:
    """torch ≥ 2.13 routes some matmul shapes (the Llama rotary embedding's outer product among
    them) to Triton kernels it JIT-compiles with the system C compiler and the Python headers.
    Without the headers (a venv on a distro python with no -dev package) every T3 step would
    fail, so fall back to the regular aten kernels there."""
    if Path(sysconfig.get_paths()["include"], "Python.h").exists():
        return
    try:
        from torch._native import registry
    except ImportError:  # older torch: nothing to disable
        return
    try:
        registry.deregister_op_overrides(disable_dsl_names="triton")
    except Exception:  # noqa: BLE001 - best effort; the plain op may still work
        log.debug("could not deregister torch._native triton overrides", exc_info=True)


def _ensure_watermarker() -> None:
    """resemble-perth's implicit watermarker imports pkg_resources, which the installed
    setuptools no longer ships; `perth` then exports it as None and ChatterboxTTS() crashes.
    Fall back to its no-op watermarker (the dub is not watermarked in that case)."""
    import perth

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        log.info("perth implicit watermarker unavailable; Chatterbox output is not watermarked")
        perth.PerthImplicitWatermarker = perth.DummyWatermarker


def _load_model(variant: str, device: str) -> Any:
    """Load (or fetch cached) the Chatterbox model. Runs inside a worker thread."""
    key = (variant, device)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        _disable_native_triton()
        _ensure_watermarker()
        if variant == "multilingual":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS as model_cls
        else:
            from chatterbox.tts import ChatterboxTTS as model_cls
        model = model_cls.from_pretrained(device=device)
        _MODEL_CACHE[key] = model
        return model


def _prepare_conditionals(model: Any, reference: str, exaggeration: float) -> Any:
    """Embed the reference clip once per line (voice encoder, speech tokens, S3Gen prompt)."""
    with _GEN_LOCK:
        model.prepare_conditionals(reference, exaggeration=exaggeration)
        return model.conds


def _generate(
    model: Any, conds: Any, text: str, language: str | None, exaggeration: float,
    cfg_weight: float, temperature: float, seed: int,
) -> tuple[Any, int]:
    """One candidate: mono float32 numpy array at the model's sample rate."""
    import torch

    with _GEN_LOCK:
        if seed:
            torch.manual_seed(seed)
        model.conds = conds
        kwargs: dict[str, Any] = dict(
            exaggeration=exaggeration, cfg_weight=cfg_weight, temperature=temperature
        )
        if language is not None:
            kwargs["language_id"] = language
        wav = model.generate(text, **kwargs)
        return wav.squeeze(0).detach().cpu().numpy(), int(model.sr)


def _write_wav(path: Path, wav: Any, sr: int) -> None:
    import soundfile as sf

    sf.write(str(path), wav, sr)


@register
class ChatterboxProvider(TTSProvider):
    meta = ProviderMeta(
        id="tts.chatterbox",
        kind="tts",
        name="Chatterbox",
        description=(
            "Local zero-shot voice cloning (Resemble AI Chatterbox, MIT) with delivery control: "
            "the line's hint (loud, whispering, animated, slow, …) sets the model's emotion "
            "exaggeration and guidance weight, and each line is sampled a few times to pick the "
            "take whose spoken length best fits its slot. Clones from the line's own source audio "
            "by default. The English model is ~3 GB (first use downloads it); the multilingual "
            "one covers 23 languages. First call per model/device loads it; later calls reuse it."
        ),
        runtime="local",
        fields=[
            ConfigField(
                key="device", label="Device", type="select", default="auto",
                options=["auto", "cuda", "cpu"],
                help="auto picks cuda if a GPU is available, else cpu.",
            ),
            ConfigField(
                key="model", label="Model", type="select", default="english",
                options=["english", "multilingual"],
                help="english speaks English only. multilingual (extra ~2 GB download) also "
                     "speaks ar, de, es, fr, hi, it, ja, ko, pt, ru, zh and more.",
            ),
            ConfigField(
                key="reference", label="Clone from", type="select", default="segment",
                options=["segment", "speaker"],
                help="segment: each line's own source audio (≥1 s, grown into neighbouring lines) "
                     "so its delivery carries over; speaker: the 30 s identity reference.",
            ),
            ConfigField(
                key="exaggeration", label="Exaggeration", type="number", default=0.5,
                help="Base emotion intensity: 0.25 is flat narration, 0.5 natural, 0.7+ dramatic. "
                     "Delivery hints move it from here (clamped to 0.2–1.0).",
            ),
            ConfigField(
                key="cfg_weight", label="Guidance weight", type="number", default=0.5,
                help="Base classifier-free guidance: lower (0.3) is slower and more deliberate, "
                     "higher (0.7) quicker and closer to the text. Hints move it (0.2–0.8).",
            ),
            ConfigField(
                key="delivery_hints", label="Apply delivery hints", type="boolean", default=True,
                help="Let each line's emotion hint (detected from the source audio, or typed in "
                     "the editor) adjust exaggeration and guidance weight.",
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
                key="temperature", label="Temperature", type="number", default=0.8,
                help="Sampling temperature; lower is steadier, higher more varied.",
            ),
            ConfigField(
                key="seed", label="Seed", type="number", default=0,
                help="Fixed random seed for reproducible takes (0 = random).",
            ),
        ],
    )

    def available(self, deep: bool = False) -> tuple[bool, str]:
        ok, reason = self._can_import("chatterbox")
        if not ok:
            return False, f"{reason} (install the tts-chatterbox extra)"
        return True, "ready"

    async def synthesize(self, req: TTSRequest, out_wav: Path, progress: ProgressFn) -> None:
        variant = "multilingual" if str(self.opt("model", "english")) == "multilingual" else "english"
        language = (req.language or "en").lower().split("-")[0]
        if variant == "english" and language != "en":
            raise RuntimeError(
                f"tts.chatterbox's English model cannot speak '{req.language}'; set its Model "
                "option to multilingual"
            )

        progress(0.0, "selecting reference audio")
        reference = await self._pick_reference(req)
        device = self._resolve_device()
        progress(0.05, f"loading Chatterbox ({variant}, {device})")
        model = await asyncio.to_thread(_load_model, variant, device)

        exaggeration = self.opt_float("exaggeration", 0.5)
        cfg_weight = self.opt_float("cfg_weight", 0.5)
        if self.opt_bool("delivery_hints", True):
            exaggeration, cfg_weight = delivery_knobs(req.emotion, exaggeration, cfg_weight)
        else:
            exaggeration, cfg_weight = delivery_knobs("", exaggeration, cfg_weight)
        temperature = self.opt_float("temperature", 0.8)
        takes = int(_clamp(self.opt_float("takes", 3), 1, MAX_TAKES))
        tolerance = _clamp(self.opt_float("fit_tolerance", 0.15), 0.0, 1.0)
        seed = int(self.opt_float("seed", 0))
        text = req.text.strip() or " "
        target = max(0.0, req.target_duration)

        progress(0.2, "embedding reference")
        conds = await asyncio.to_thread(_prepare_conditionals, model, reference, exaggeration)

        best: tuple[float, Any, int, float] | None = None  # (score, wav, sr, ratio)
        exag = exaggeration
        for n in range(takes):
            wav, sr = await asyncio.to_thread(
                _generate, model, conds, text,
                language if variant == "multilingual" else None,
                exag, cfg_weight, temperature, seed + n if seed else 0,
            )
            _lead, speech = speech_span(wav, sr)
            score = fit_score(speech, target, text)
            ratio = speech / target if target > 0 else 1.0
            progress(
                0.3 + 0.55 * (n + 1) / takes,
                f"take {n + 1}/{takes}: {speech:.2f}s spoken for a {target:.2f}s slot",
            )
            if best is None or score < best[0]:
                best = (score, wav, sr, ratio)
            if score <= math.log1p(tolerance):
                break
            if math.isfinite(score):
                # Nudge the pace for the next sample: higher exaggeration speaks quicker, lower
                # slower — within a band around the hint so the delivery survives.
                exag = pace_nudge(exag, exaggeration, ratio)
        if best is None:  # unreachable: takes >= 1
            raise RuntimeError("tts.chatterbox produced no candidate take")
        _score, wav, sr, _ratio = best

        progress(0.9, "standardizing audio")
        # Unique per call: an abandoned synthesis thread from a cancelled job must never share
        # a tmp path with a later job's write.
        tmp_out = out_wav.with_name(f"{out_wav.stem}.cb_raw.{uuid.uuid4().hex[:8]}.wav")
        await asyncio.to_thread(_write_wav, tmp_out, wav, sr)
        try:
            await ffmpeg.to_std_wav(tmp_out, out_wav)
        finally:
            tmp_out.unlink(missing_ok=True)
        progress(1.0, "done")

    async def _pick_reference(self, req: TTSRequest) -> str:
        """The clip to clone from: the line's own audio (style and identity of that moment) or
        the speaker reference, in the configured order, skipping clips too short to embed."""
        prefer_segment = str(self.opt("reference", "segment")) != "speaker"
        ordered = [req.segment_reference, req.speaker_reference]
        if not prefer_segment:
            ordered.reverse()
        for clip in ordered:
            if not clip or not Path(clip).exists():
                continue
            try:
                duration = await ffmpeg.wav_duration(Path(clip))
            except Exception:  # noqa: BLE001 - unreadable clip: try the next one
                continue
            if duration >= _MIN_REFERENCE:
                return clip
        raise RuntimeError(
            "tts.chatterbox needs a speaker_reference or segment_reference clip of at least "
            f"{_MIN_REFERENCE:.0f}s to clone a voice"
        )

    def _resolve_device(self) -> str:
        device = str(self.opt("device", "auto") or "auto").lower()
        if device in ("cuda", "cpu"):
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
