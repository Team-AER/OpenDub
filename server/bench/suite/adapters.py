"""Local inference adapters. Optional model imports happen only inside worker processes."""
from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

from .schema import ModelSpec, assert_local_options, resolve_env

LANGUAGES = {"en": "English", "ja": "Japanese", "hi": "Hindi", "zh": "Chinese",
             "ko": "Korean", "de": "German", "fr": "French", "es": "Spanish",
             "it": "Italian", "pt": "Portuguese", "ru": "Russian"}


def preflight(model: ModelSpec, allowed_hosts: list[str]) -> tuple[str, str]:
    if model.runtime == "hosted":
        return "excluded_hosted", "hosted inference is excluded"
    try:
        assert_local_options(model.options, allowed_hosts)
    except ValueError as exc:
        return "excluded_hosted", str(exc)
    if model.adapter == "command" and not model.command:
        return "unconfigured", "external inference command is not configured"
    if model.adapter == "recipe" and not model.options.get("predict"):
        return "unconfigured", "local SDK recipe is not configured"
    if model.provider == "translation.openai_compatible" and not model.options.get("model"):
        return "unconfigured", "set the installed local model name explicitly"
    if model.python and not Path(model.python).is_file():
        return "unavailable", f"worker interpreter does not exist: {model.python}"
    if model.adapter == "provider":
        from app.providers.base import get_provider_class, load_all

        load_all()
        try:
            cls = get_provider_class(model.provider or "")
        except KeyError as exc:
            return "unconfigured", str(exc)
        if cls.meta.runtime != "local":
            return "excluded_hosted", f"{model.provider} is a hosted provider"
        # Never consult application settings; only this run's explicit options are used.
        try:
            options = resolve_env(model.options)
            provider = cls(options)
            assert_local_options(provider.options, allowed_hosts)
            ok, reason = provider.available(deep=False)
        except (ValueError, ImportError) as exc:
            return "unavailable", str(exc)
        if not ok and not model.python:
            return "unavailable", reason
    return "ready", "configured; weights and runtime verified by the worker"


class Adapter:
    def __init__(self, model: ModelSpec, task: str, hosts: list[str]):
        if model.runtime != "local":
            raise ValueError("hosted models are excluded")
        self.spec, self.task = model, task
        self.options = resolve_env(model.options)
        assert_local_options(self.options, hosts)
        self.model = None
        self.hosts = hosts

    async def _recipe(self, row: dict, directory: Path) -> dict:
        from .recipe import Recipe

        if self.model is None:
            self.model = await asyncio.to_thread(Recipe, self.options)
        return await asyncio.to_thread(self.model.predict, row, directory)

    async def predict(self, row: dict, directory: Path) -> dict:
        method = getattr(self, f"_{self.spec.adapter}", None)
        if method is None:
            raise ValueError(f"adapter {self.spec.adapter} requires an external command")
        return await method(row, directory)

    async def _baseline(self, row: dict, directory: Path) -> dict:
        inputs = row["inputs"]
        if self.task in ("asr", "translation", "ocr"):
            return {"text": inputs.get("text", "")}
        if self.task in ("separation", "enhancement"):
            return {"audio": inputs["audio"]}
        if self.task == "detection":
            return {"spans": []}
        if self.task == "diarization":
            return {"segments": [{"start": 0, "end": inputs["duration"], "speaker": "S0"}]}
        if self.task == "classification":
            return {"label": self.options.get("label", "unknown")}
        raise ValueError(f"no baseline defined for {self.task}")

    async def _provider(self, row: dict, directory: Path) -> dict:
        from app.models import ASRSegment, SongSegmentInput, TranslationRequest, TTSRequest
        from app.providers.base import get_provider_class, load_all

        if self.model is None:
            load_all()
            cls = get_provider_class(self.spec.provider or "")
            if cls.meta.runtime != "local":
                raise ValueError("hosted provider is excluded")
            self.model = cls(self.options)
            assert_local_options(self.model.options, self.hosts)
            ok, reason = self.model.available()
            if not ok:
                raise RuntimeError(reason)
        data, model = row["inputs"], self.model

        def progress(_fraction, _message):
            pass

        if self.task == "asr":
            rows = await model.transcribe(Path(data["audio"]), row["source_lang"], progress)
            return {"text": " ".join(s.text for s in rows),
                    "segments": [s.model_dump() for s in rows]}
        if self.task == "translation":
            req = TranslationRequest(**{k: v for k, v in data.items()
                                        if k in TranslationRequest.model_fields})
            result = await model.translate([req], row["source_lang"], row["target_lang"], progress)
            if len(result) != 1:
                raise ValueError("translation provider returned the wrong number of results")
            return {"text": result[0]}
        if self.task == "tts":
            req = TTSRequest(language=row["target_lang"], **{
                k: v for k, v in data.items() if k in TTSRequest.model_fields and k != "language"})
            path = directory / "generated.wav"
            await model.synthesize(req, path, progress)
            return {"audio": str(path)}
        if self.task == "separation":
            vocals, background = directory / "vocals.wav", directory / "background.wav"
            await model.separate(Path(data["audio"]), vocals, background, progress)
            return {"audio": str(vocals), "background": str(background),
                    "separation_target": getattr(model.meta, "separation_target", None) or "vocals"}
        if self.task == "diarization":
            segments = [ASRSegment(**s) for s in data.get("segments", [])]
            if not segments:
                raise ValueError("provider diarization requires independent input segments; "
                                 "use the pyannote adapter for full diarization evaluation")
            labels = await model.diarize(Path(data["audio"]), segments, progress)
            if len(labels) != len(segments):
                raise ValueError("diarization label count mismatch")
            return {"segments": [{"start": s.start, "end": s.end, "speaker": label}
                                  for s, label in zip(segments, labels)]}
        if self.task == "detection":
            segments = [SongSegmentInput(**s) for s in data.get("segments", [])]
            detection = await model.detect(Path(data["audio"]), Path(data["background"]),
                                           segments, data["duration"], row["source_lang"], progress)
            spans = [{"start": start, "end": end} for start, end in detection.regions]
            spans.extend({"start": s.start, "end": s.end} for s in segments
                         if s.id in detection.segments and detection.segments[s.id].sung)
            return {"spans": spans}
        if self.task == "lipsync":
            path = directory / "lipsync.mp4"
            await model.sync(Path(data["video"]), Path(data["audio"]), path, progress)
            return {"video": str(path)}
        raise ValueError(f"provider adapter cannot execute {self.task}")

    async def _faster_whisper(self, row: dict, directory: Path) -> dict:
        from app.providers.asr.faster_whisper import _preload_cuda_libs
        from faster_whisper import WhisperModel

        if self.model is None:
            _preload_cuda_libs()
            self.model = WhisperModel(self.options.get("model", "large-v3-turbo"),
                                      device=self.options.get("device", "auto"),
                                      compute_type=self.options.get("compute_type", "auto"))
        segments, info = self.model.transcribe(
            row["inputs"]["audio"], language=None if row["source_lang"] in ("und", "auto")
            else row["source_lang"], beam_size=int(self.options.get("beam_size", 5)),
            vad_filter=bool(self.options.get("vad", True)), word_timestamps=True,
            condition_on_previous_text=False)
        segments = list(segments)
        return {"text": " ".join(s.text for s in segments), "language": info.language,
                "words": [{"text": w.word, "start": w.start, "end": w.end}
                          for s in segments for w in (s.words or [])],
                "segments": [{"text": s.text, "start": s.start, "end": s.end} for s in segments]}

    async def _hf_asr(self, row: dict, directory: Path) -> dict:
        from transformers import pipeline

        if self.model is None:
            kwargs = dict(self.options.get("load_kwargs", {}))
            if self.spec.revision != "unresolved":
                kwargs["revision"] = self.spec.revision
            self.model = pipeline("automatic-speech-recognition", model=self.options["model"],
                                  device=self.options.get("device", "cpu"), **kwargs)
        result = self.model(row["inputs"]["audio"], **self.options.get("inference_kwargs", {}))
        return {"text": result["text"]}

    async def _pyannote(self, row: dict, directory: Path) -> dict:
        import torch
        from pyannote.audio import Pipeline

        if self.model is None:
            kwargs = dict(self.options.get("load_kwargs", {}))
            token = self.options.get("hf_token")
            token_key = "token" if "token" in inspect.signature(
                Pipeline.from_pretrained).parameters else "use_auth_token"
            if token:
                kwargs[token_key] = token
            self.model = Pipeline.from_pretrained(self.options["model"], **kwargs)
            device = self.options.get("device", "cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(torch.device(device))
        result = self.model(row["inputs"]["audio"])
        annotation = getattr(result, "speaker_diarization", result)
        return {"segments": [{"start": turn.start, "end": turn.end, "speaker": str(speaker)}
                              for turn, _, speaker in annotation.itertracks(yield_label=True)]}

    def _qwen_load(self, cls):
        import torch

        kwargs = dict(self.options.get("load_kwargs", {}))
        kwargs.setdefault("device_map", self.options.get("device", "cuda:0"))
        kwargs.setdefault("dtype", getattr(torch, self.options.get("dtype", "bfloat16")))
        if self.spec.revision != "unresolved":
            kwargs["revision"] = self.spec.revision
        self.model = cls.from_pretrained(self.options["model"], **kwargs)

    async def _qwen_asr(self, row: dict, directory: Path) -> dict:
        from qwen_asr import Qwen3ASRModel

        if self.model is None:
            self._qwen_load(Qwen3ASRModel)
        result = self.model.transcribe(audio=row["inputs"]["audio"],
                                       language=LANGUAGES.get(row["source_lang"]))[0]
        return {"text": result.text, "language": result.language}

    async def _qwen_aligner(self, row: dict, directory: Path) -> dict:
        from qwen_asr import Qwen3ForcedAligner

        if self.model is None:
            self._qwen_load(Qwen3ForcedAligner)
        result = self.model.align(audio=row["inputs"]["audio"], text=row["inputs"]["text"],
                                  language=LANGUAGES.get(row["source_lang"], row["source_lang"]))[0]
        return {"words": [{"text": w.text, "start": w.start_time, "end": w.end_time}
                          for w in result]}

    async def _qwen_tts(self, row: dict, directory: Path) -> dict:
        import soundfile as sf
        from qwen_tts import Qwen3TTSModel

        if self.model is None:
            self._qwen_load(Qwen3TTSModel)
        data = row["inputs"]
        kwargs = {"text": data["text"], "language": LANGUAGES.get(row["target_lang"], "Auto")}
        if self.options.get("mode", "clone") == "custom_voice":
            wavs, sr = self.model.generate_custom_voice(
                **kwargs, speaker=self.options.get("speaker", "Ryan"),
                instruct=data.get("emotion", ""))
        else:
            wavs, sr = self.model.generate_voice_clone(
                **kwargs, ref_audio=data["speaker_reference"],
                ref_text=data.get("reference_text", ""),
                x_vector_only_mode=not bool(data.get("reference_text")))
        path = directory / "generated.wav"
        sf.write(path, wavs[0], sr)
        return {"audio": str(path)}

    async def _whisperx(self, row: dict, directory: Path) -> dict:
        import whisperx

        device = self.options.get("device", "cuda")
        if self.model is None:
            self.model = whisperx.load_model(self.options.get("model", "large-v3"), device,
                                             compute_type=self.options.get("compute_type", "float16"))
        audio = whisperx.load_audio(row["inputs"]["audio"])
        result = self.model.transcribe(audio, batch_size=int(self.options.get("batch_size", 8)),
                                       language=row["source_lang"])
        aligner, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
        result = whisperx.align(result["segments"], aligner, metadata, audio, device,
                                return_char_alignments=False)
        return {"text": " ".join(s["text"] for s in result["segments"]),
                "words": [{"text": w["word"], "start": w["start"], "end": w["end"]}
                          for w in result["word_segments"] if "start" in w and "end" in w]}

    async def _pipeline(self, row: dict, directory: Path) -> dict:
        # The worker's environment points the app at a run-private settings/data directory.
        from bench.metrics.base import BenchCase
        from bench.runner import run_case

        case = BenchCase(name=row["id"], source=Path(row["inputs"]["video"]),
                         source_lang=row["source_lang"], target_lang=row["target_lang"],
                         song_mode=self.options.get("song_mode", "dub"))
        result = await run_case(case, timeout=float(self.options.get("timeout", 1800)))
        if result.error:
            raise RuntimeError(result.error)
        return {"project_id": result.project_id,
                "metrics": {m.name: m.as_dict() for m in result.metrics}}


def execute(adapter: Adapter, row: dict, directory: Path) -> dict:
    return asyncio.run(adapter.predict(row, directory))
