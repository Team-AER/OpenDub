"""song_detection.ast — AudioSet AST classifier (local) for sung-vs-spoken detection.

Runs ``MIT/ast-finetuned-audioset-10-10-0.4593`` (an Audio Spectrogram Transformer fine-tuned on
AudioSet's 527 labels) over the separated vocals stem and compares the "singing" family of labels
against the "speech" family: ``score = p_sing / (p_sing + p_speech)``. Each transcribed segment is
scored from ≤10 s chunks of its own audio (length-weighted); independently, a sliding window pass
over the whole stem finds sung passages the transcript missed (intros, choruses without lyrics in
the ASR output), merged into regions.

Optional dependency (``transformers`` + ``torch``, the ``songs`` extra); everything heavy is
imported inside ``detect`` so the server boots without it. The model is loaded per call and
released afterwards — on an APU the GPU shares the host memory pool, so nothing stays resident.

Caveat (experimental on J-pop/anime material): on a separated vocals stem AudioSet-AST tends to
read melodic anime vocals as "Speech" (p_sing ≤ 0.1) and dialogue voiced over a chorus as speech
too. Measured on the Heroine PV clip the two ground-truth sung lines scored 0.09–0.11 while plain
dialogue lines reached 0.2–0.6, so no threshold separates them. Counting the "Music" label family
as sung evidence (``music_as_singing``) lifts the sung lines to 0.3–0.5 but lifts chant-like
dialogue lines to 0.9+, so it stays opt-in. The heuristic provider and manual overrides remain the
reliable path for such clips.
"""
from __future__ import annotations

import asyncio
import gc
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from ...media import ffmpeg
from ...models import SegmentSongScore, SongDetection, SongSegmentInput
from ..base import ConfigField, ProgressFn, ProviderMeta, SongDetectionProvider, register

DEFAULT_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SAMPLE_RATE = 16000  # the AST feature extractor's native rate
_MAX_CHUNK = 10.0  # AST sees 1024 frames of 10 ms: longer clips are truncated, so chunk them
_SEGMENT_PAD = 0.1  # seconds added around a transcribed line before scoring it
_MIN_CLIP = 0.05  # anything shorter can't be featurized meaningfully

# AudioSet display names (matched by name against the model's id2label; missing ones are skipped).
SINGING_LABELS = (
    "Singing",
    "Male singing",
    "Female singing",
    "Child singing",
    "Choir",
    "Chant",
    "Yodeling",
    "Synthetic singing",
    "Rapping",
    "Humming",
    "Vocal music",
)
SPEECH_LABELS = (
    "Speech",
    "Male speech, man speaking",
    "Female speech, woman speaking",
    "Child speech, kid speaking",
    "Conversation",
    "Narration, monologue",
    "Whispering",
    "Speech synthesizer",
)
# Opt-in extra sung evidence (`music_as_singing`): on a separated stem, melodic voice without
# accompaniment often fires these instead of "Singing".
MUSIC_LABELS = (
    "Music",
    "Song",
    "Vocal music",
    "Pop music",
    "A capella",
    "Music for children",
    "Jingle (music)",
)

_PREFETCH_HINT = (
    "pre-fetch it with: python -c \"from huggingface_hub import snapshot_download; "
    "snapshot_download('{model}', allow_patterns=['*.json','*.safetensors'])\" "
    "(see configs/providers.example.yaml for an IPv4-only variant)"
)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _offline() -> bool:
    return _env_truthy("HF_HUB_OFFLINE") or _env_truthy("TRANSFORMERS_OFFLINE")


def _cached_file(repo: str, filename: str) -> bool:
    """True when `filename` of `repo` is in the local Hugging Face cache (no network)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    try:
        found = try_to_load_from_cache(repo, filename)
    except Exception:  # noqa: BLE001 - e.g. HFValidationError for a malformed repo id
        return False
    return isinstance(found, str)


def _model_cached(model: str) -> bool:
    """Local directory with a config, or an HF repo whose config + weights are cached."""
    path = Path(model).expanduser()
    if path.is_dir():
        return (path / "config.json").exists()
    if not _cached_file(model, "config.json"):
        return False
    return _cached_file(model, "model.safetensors") or _cached_file(model, "pytorch_model.bin")


def _label_ids(id2label: dict[Any, str], names: tuple[str, ...]) -> list[int]:
    by_name = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
    return [by_name[n.lower()] for n in names if n.lower() in by_name]


def _merge_windows(
    sung: list[tuple[float, float]], merge_gap: float, min_region: float
) -> list[tuple[float, float]]:
    """Merge sung windows whose gap is ≤ `merge_gap`, then drop regions shorter than `min_region`."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(sung):
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [(s, e) for s, e in merged if e - s >= min_region]


@register
class ASTSongDetection(SongDetectionProvider):
    meta = ProviderMeta(
        id="song_detection.ast",
        kind="song_detection",
        name="AudioSet AST classifier",
        description=(
            "Local Audio Spectrogram Transformer fine-tuned on AudioSet (MIT/ast-finetuned-"
            "audioset-10-10-0.4593). Scores each line by singing-vs-speech probability on the "
            "separated vocals and scans the whole stem in sliding windows for sung passages "
            "outside the transcript. Needs the 'songs' extra (transformers + torch, ~350 MB "
            "model); runs on GPU or CPU, and releases the model after each run. Experimental on "
            "J-pop/anime material: melodic anime vocals on a separated stem often read as speech "
            "to AudioSet — prefer the heuristic provider plus manual overrides there."
        ),
        runtime="local",
        fields=[
            ConfigField(
                key="model", label="Model", type="string", default=DEFAULT_MODEL,
                help="Hugging Face repo id or local directory of an AudioSet-labelled audio "
                     "classifier (must expose the 'Singing'/'Speech' label names).",
            ),
            ConfigField(
                key="device", label="Device", type="select", default="auto",
                options=["auto", "cuda", "cpu"],
                help="auto picks cuda if a GPU is available, else cpu.",
            ),
            ConfigField(
                key="threshold", label="Sung score threshold", type="number", default=0.6,
                help="A line/window is sung when p_sing / (p_sing + p_speech) is at least this.",
            ),
            ConfigField(
                key="min_singing_prob", label="Min singing probability", type="number",
                default=0.2,
                help="Also require the raw 'Singing' probability to reach this, so near-silent "
                     "or non-vocal audio isn't flagged just because speech is absent.",
            ),
            ConfigField(
                key="music_as_singing", label="Count 'Music' labels as singing", type="boolean",
                default=False,
                help="Experimental: also take the AudioSet 'Music' label family as sung evidence "
                     "(p_sing = max(p_singing, music_weight × p_music)). Helps melodic vocals on a "
                     "separated stem that AudioSet calls 'Music' rather than 'Singing', but also "
                     "lifts chant-like dialogue; off by default.",
            ),
            ConfigField(
                key="music_weight", label="Music evidence weight", type="number", default=1.0,
                help="Multiplier on the 'Music' probability when the option above is on.",
            ),
            ConfigField(
                key="find_regions", label="Find sung regions outside the transcript",
                type="boolean", default=True,
                help="Scan the whole vocals stem in sliding windows; found passages keep the "
                     "original audio even when no transcribed line covers them.",
            ),
            ConfigField(
                key="window", label="Window (s)", type="number", default=2.0,
                help="Sliding-window length for the region scan.",
            ),
            ConfigField(
                key="hop", label="Hop (s)", type="number", default=1.0,
                help="Sliding-window step for the region scan.",
            ),
            ConfigField(
                key="min_region", label="Min region (s)", type="number", default=2.0,
                help="Sung regions shorter than this are dropped.",
            ),
            ConfigField(
                key="merge_gap", label="Merge gap (s)", type="number", default=1.0,
                help="Sung windows closer than this are merged into one region.",
            ),
            ConfigField(
                key="silence_db", label="Silence floor (dBFS)", type="number", default=-45.0,
                help="Windows whose RMS is below this are skipped in the region scan.",
            ),
            ConfigField(
                key="batch_size", label="Batch size", type="number", default=16,
                help="Clips classified per forward pass.",
            ),
        ],
    )

    def available(self, deep: bool = False) -> tuple[bool, str]:
        ok, reason = self._can_import(
            "transformers", "torch", "soundfile", "numpy", "huggingface_hub"
        )
        if not ok:
            return False, f"{reason} (install the 'songs' extra)"
        model = self._model_id()
        if _model_cached(model):
            return True, "ready"
        if Path(model).expanduser().is_dir():
            return False, f"model directory '{model}' has no config.json"
        hint = _PREFETCH_HINT.format(model=model)
        if _offline():
            return False, (
                f"model '{model}' is not in the Hugging Face cache and HF_HUB_OFFLINE is set; {hint}"
            )
        return True, f"ready (model downloads on first use; to pre-fetch, {hint})"

    def _model_id(self) -> str:
        return str(self.opt("model", DEFAULT_MODEL) or DEFAULT_MODEL).strip()

    def _resolve_device(self) -> str:
        device = str(self.opt("device", "auto") or "auto").lower()
        if device in ("cuda", "cpu"):
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    async def detect(
        self,
        vocals: Path,
        background: Path,
        segments: list[SongSegmentInput],
        duration: float,
        language: str,
        progress: ProgressFn,
    ) -> SongDetection:
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(f"song_detection.ast is not available: {reason}")
        if duration <= 0:
            duration = await ffmpeg.wav_duration(vocals)

        progress(0.0, "converting vocals to 16 kHz mono")
        fd, tmp_name = tempfile.mkstemp(prefix="opendub-ast-", suffix=".wav")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            await ffmpeg.slice_audio(
                vocals, tmp, 0.0, duration, sample_rate=SAMPLE_RATE, channels=1
            )
            return await asyncio.to_thread(self._run, tmp, segments, progress)
        finally:
            tmp.unlink(missing_ok=True)

    # ---- worker thread -------------------------------------------------------------------

    def _run(
        self, wav: Path, segments: list[SongSegmentInput], progress: ProgressFn
    ) -> SongDetection:
        import numpy as np
        import soundfile as sf

        threshold = self.opt_float("threshold", 0.6)
        min_singing = self.opt_float("min_singing_prob", 0.2)
        find_regions = self.opt_bool("find_regions", True)
        window = max(0.2, self.opt_float("window", 2.0))
        hop = max(0.1, self.opt_float("hop", 1.0))
        min_region = max(0.0, self.opt_float("min_region", 2.0))
        merge_gap = max(0.0, self.opt_float("merge_gap", 1.0))
        silence_db = self.opt_float("silence_db", -45.0)
        batch_size = max(1, int(self.opt_float("batch_size", 16)))

        audio, rate = sf.read(str(wav), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
        if rate != SAMPLE_RATE:  # ffmpeg wrote 16 kHz; guard anyway
            raise RuntimeError(f"expected {SAMPLE_RATE} Hz audio, got {rate}")
        total = len(audio) / rate

        # Build the list of clips to classify: segment chunks + sliding windows, one batch loop.
        clips: list[tuple[float, float]] = []
        chunk_owner: list[tuple[str, float]] = []  # (segment id, weight seconds) per segment chunk
        for seg in segments:
            start = max(0.0, seg.start - _SEGMENT_PAD)
            end = min(total, seg.end + _SEGMENT_PAD)
            if end - start < _MIN_CLIP:
                continue
            n_chunks = max(1, math.ceil((end - start) / _MAX_CHUNK))
            step = (end - start) / n_chunks
            for i in range(n_chunks):
                c_start = start + i * step
                c_end = end if i == n_chunks - 1 else c_start + step
                clips.append((c_start, c_end))
                chunk_owner.append((seg.id, c_end - c_start))
        n_segment_clips = len(clips)

        window_spans: list[tuple[float, float]] = []
        if find_regions and total >= _MIN_CLIP:
            starts: list[float] = []
            t = 0.0
            while t + window <= total + 1e-6:
                starts.append(t)
                t += hop
            if not starts:
                starts = [0.0]
            for w_start in starts:
                w_end = min(total, w_start + window)
                chunk = audio[int(w_start * rate):int(w_end * rate)]
                if len(chunk) == 0:
                    continue
                rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(chunk * chunk))) + 1e-9)
                if rms_db < silence_db:
                    continue  # silent window: nothing to classify (and no region)
                window_spans.append((w_start, w_end))
        clips.extend(window_spans)

        p_sing, p_speech = self._classify(audio, rate, clips, batch_size, progress)

        # Per-segment: length-weighted mean of the raw probabilities, then the ratio.
        acc: dict[str, list[float]] = {}
        for i, (seg_id, weight) in enumerate(chunk_owner):
            a = acc.setdefault(seg_id, [0.0, 0.0, 0.0])
            a[0] += p_sing[i] * weight
            a[1] += p_speech[i] * weight
            a[2] += weight
        scores: dict[str, SegmentSongScore] = {}
        for seg_id, (sing_w, speech_w, weight) in acc.items():
            sing = sing_w / weight
            speech = speech_w / weight
            score = sing / (sing + speech + 1e-6)
            sung = sing >= min_singing and score >= threshold
            scores[seg_id] = SegmentSongScore(sung=sung, score=round(score, 4))

        sung_windows: list[tuple[float, float]] = []
        for j, (w_start, w_end) in enumerate(window_spans):
            i = n_segment_clips + j
            score = p_sing[i] / (p_sing[i] + p_speech[i] + 1e-6)
            if p_sing[i] >= min_singing and score >= threshold:
                sung_windows.append((w_start, w_end))
        regions = _merge_windows(sung_windows, merge_gap, min_region)

        progress(1.0, "done")
        return SongDetection(segments=scores, regions=regions)

    def _classify(
        self,
        audio: Any,
        rate: int,
        clips: list[tuple[float, float]],
        batch_size: int,
        progress: ProgressFn,
    ) -> tuple[list[float], list[float]]:
        """Max sigmoid probability over the singing and the speech label sets, per clip.

        With `music_as_singing`, the singing evidence is max(p_singing, music_weight * p_music)."""
        if not clips:
            return [], []
        music_as_singing = self.opt_bool("music_as_singing", False)
        music_weight = max(0.0, self.opt_float("music_weight", 1.0))
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        model_id = self._model_id()
        device = self._resolve_device()
        local_only = _model_cached(model_id) or _offline()
        progress(0.05, f"loading {model_id} ({device})")

        model = extractor = None
        try:
            extractor = AutoFeatureExtractor.from_pretrained(model_id, local_files_only=local_only)
            model = AutoModelForAudioClassification.from_pretrained(
                model_id, local_files_only=local_only
            )
            model.to(device).eval()
            dtype = next(model.parameters()).dtype
            sing_ids = _label_ids(model.config.id2label, SINGING_LABELS)
            speech_ids = _label_ids(model.config.id2label, SPEECH_LABELS)
            music_ids = _label_ids(model.config.id2label, MUSIC_LABELS) if music_as_singing else []
            if not sing_ids or not speech_ids:
                raise RuntimeError(
                    f"model '{model_id}' has no AudioSet 'Singing'/'Speech' labels in id2label"
                )

            p_sing: list[float] = []
            p_speech: list[float] = []
            for b in range(0, len(clips), batch_size):
                batch = [
                    audio[int(s * rate):max(int(s * rate) + 1, int(e * rate))]
                    for s, e in clips[b:b + batch_size]
                ]
                feats = extractor(batch, sampling_rate=rate, return_tensors="pt")
                x = feats["input_values"].to(device=device, dtype=dtype)
                with torch.inference_mode():
                    probs = torch.sigmoid(model(x).logits.float()).cpu()
                sing_ev = probs[:, sing_ids].max(dim=1).values
                if music_ids:
                    music_ev = probs[:, music_ids].max(dim=1).values * music_weight
                    sing_ev = torch.maximum(sing_ev, music_ev)
                p_sing.extend(sing_ev.tolist())
                p_speech.extend(probs[:, speech_ids].max(dim=1).values.tolist())
                done = min(len(clips), b + batch_size)
                progress(0.1 + 0.85 * done / len(clips), f"classifying {done}/{len(clips)} clips")
            return p_sing, p_speech
        finally:
            del model, extractor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
