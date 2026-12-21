"""A4 worker: Hugging Face transformers ASR models, one ``family`` switch per model API.

params: model (HF id), revision, family, dtype (bfloat16|float16), max_new_tokens, prompt
(vibevoice context), word_timestamps (whisper / granite-plus), chunk_s (whisper long-form),
base_model / base_revision (whisper fine-tunes with an incomplete generation config).

Families (APIs checked against the model cards 2026-09-28; transformers 5.x):

- ``whisper``: ``pipeline("automatic-speech-recognition")`` with ``return_timestamps="word"`` and
  ``generate_kwargs={"language", "task": "transcribe"}`` (openai/whisper-*, Hindi fine-tunes,
  kotoba-whisper, distil-whisper, CrisperWhisper on its transformers-4.37 fork, which still takes
  ``torch_dtype=``). Fine-tunes saved before transformers 4.30 ship a bare
  ``generation_config.json`` (no ``no_timestamps_token_id`` / ``alignment_heads`` / ``lang_to_id``);
  ``base_model`` (+ ``base_revision``) names the openai checkpoint whose Whisper fields fill the
  gaps. Without ``alignment_heads`` the worker returns segment-level times only and says so in
  ``timestamps_note``.
- ``cohere``: ``CohereAsrForConditionalGeneration`` + processor(…, language=lang); no timestamps.
- ``granite``: ``AutoModelForSpeechSeq2Seq`` with the ``<|audio|>`` chat prompt; the ``-plus``
  models emit ``[T:N]`` end-time tags (centiseconds mod 1000) when ``word_timestamps``.
- ``voxtral``: ``VoxtralForConditionalGeneration`` + ``apply_transcription_request(language=…)``.
- ``vibevoice``: ``VibeVoiceAsrForConditionalGeneration`` (microsoft/VibeVoice-ASR-HF), decoded
  with ``return_format="parsed"`` into speaker segments → also returns ``turns`` (A6). The model
  has no language switch; ``prompt`` carries the language as context ("Language: Hindi").
- ``mms``: ``Wav2Vec2ForCTC`` with per-language adapters (facebook/mms-1b-all; ISO 639-3).
"""
from __future__ import annotations

import re
from pathlib import Path

from _sdk import serve

LANG_NAMES = {"en": "english", "hi": "hindi", "ja": "japanese", "zh": "chinese",
              "ko": "korean", "de": "german", "fr": "french", "es": "spanish", "it": "italian",
              "pt": "portuguese", "ru": "russian", "nl": "dutch", "ar": "arabic",
              "ta": "tamil", "te": "telugu", "bn": "bengali"}
ISO3 = {"en": "eng", "hi": "hin", "ja": "jpn", "zh": "cmn", "ko": "kor", "de": "deu",
        "fr": "fra", "es": "spa", "ta": "tam", "te": "tel", "bn": "ben"}


# Whisper-specific generation-config fields that transformers' Whisper ``generate`` reads with
# ``hasattr`` (timestamps, word-level DTW, language/task forcing).
WHISPER_GEN_FIELDS = ("no_timestamps_token_id", "prev_sot_token_id", "is_multilingual",
                      "lang_to_id", "task_to_id", "alignment_heads", "max_initial_timestamp_index",
                      "begin_suppress_tokens", "suppress_tokens")


def widen_bnb_skip_modules(cfg) -> list[str]:
    """Make a pre-quantized checkpoint's ``llm_int8_skip_modules`` match under transformers 5.

    transformers ≥ 5 tests a skip entry with ``re.match(entry + r"\\.", full_name)`` /
    ``re.match(entry, full_name)`` / ``full_name.endswith(entry)``, i.e. anchored at the start of
    the *full* module name. The INT8 VibeVoice repo lists bare names such as
    ``acoustic_tokenizer_encoder`` whose modules live under ``model.…``, so its tokenizer linears
    were converted to Linear8bitLt while the checkpoint holds them in bf16 ("'Parameter' object
    has no attribute 'CB'", smoke 2026-10-13). Prefixing ``.*`` makes each entry match anywhere;
    a user-passed BitsAndBytesConfig cannot do this because it is ignored for pre-quantized
    models. Returns the widened list (empty when the config has no bnb skip list)."""
    q = getattr(cfg, "quantization_config", None)
    if not isinstance(q, dict) or not q.get("llm_int8_skip_modules"):
        return []
    entries = []
    for m in q["llm_int8_skip_modules"]:
        entries.append(m)
        if not m.startswith(".*"):
            entries.append(f".*{m}")
    q["llm_int8_skip_modules"] = entries
    return entries


def dtype_kwarg(version: str) -> str:
    """``dtype=`` from transformers 4.56 on; older releases (the CrisperWhisper fork is 4.37)
    only know ``torch_dtype=``."""
    nums = []
    for part in version.split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits or 0))
    return "dtype" if tuple(nums) >= (4, 56) else "torch_dtype"


def _missing(gc, key: str) -> bool:
    return getattr(gc, key, None) is None


def fill_whisper_generation_config(gc, base: dict) -> list[str]:
    """Copy the Whisper fields ``gc`` lacks (absent or None) from ``base`` (the base checkpoint's
    generation config as a dict); values the fine-tune sets are kept. Returns the filled keys."""
    filled = []
    for key in WHISPER_GEN_FIELDS:
        if _missing(gc, key) and base.get(key) is not None:
            setattr(gc, key, base[key])
            filled.append(key)
    return filled


def whisper_timestamps(gc, want_words: bool,
                       decoder_layers: int | None = None) -> tuple[str | bool, str | None]:
    """``return_timestamps`` value the generation config supports, plus a note when downgraded.
    Distilled checkpoints (kotoba-whisper v2.x: 2 decoder layers) often inherit large-v3's
    ``alignment_heads`` (layers up to 25), which would crash word-level DTW."""
    if _missing(gc, "no_timestamps_token_id"):
        return False, "generation config has no no_timestamps_token_id: text only, no timestamps"
    if not want_words:
        return True, None
    heads = getattr(gc, "alignment_heads", None)
    if not heads:
        return True, "generation config has no alignment_heads: segment-level timestamps only"
    if decoder_layers is not None and max(int(h[0]) for h in heads) >= decoder_layers:
        return True, (f"alignment_heads point past the model's {decoder_layers} decoder layers "
                      "(distilled checkpoint): segment-level timestamps only")
    return "word", None


def whisper_payload(res: dict, mode: str | bool, lang: str) -> dict:
    """Pipeline output → A4 payload. ``mode="word"``: chunks are words (one segment holding them);
    ``True``: chunks are segments (no words)."""
    text = res["text"].strip()
    chunks = [c for c in res.get("chunks", []) if c["timestamp"][0] is not None]
    spans = [{"start": float(c["timestamp"][0]),
              "end": float(c["timestamp"][1] if c["timestamp"][1] is not None
                           else c["timestamp"][0]),
              "text": c["text"]} for c in chunks]
    if mode == "word":
        words = [{"start": w["start"], "end": w["end"], "word": w["text"]} for w in spans]
        segs = [{"start": words[0]["start"], "end": words[-1]["end"], "text": text,
                 "words": words}] if words else []
    elif mode:
        segs = [{"start": s["start"], "end": s["end"], "text": s["text"].strip(), "words": []}
                for s in spans]
    else:
        segs = []
    return {"text": text, "segments": segs, "language": lang}


def _audio16k(path: str):
    import librosa

    y, _ = librosa.load(path, sr=16000, mono=True)
    return y


def load(params: dict, lang: str):
    import torch
    import transformers as tf

    fam = params.get("family", "whisper")
    mid, rev = params["model"], params.get("revision")
    dtype = getattr(torch, params.get("dtype", "bfloat16"))
    st = {"params": params, "lang": lang, "family": fam}
    common = {"revision": rev}
    if fam == "whisper":
        st["pipe"] = tf.pipeline("automatic-speech-recognition", model=mid, device="cuda:0",
                                 **{dtype_kwarg(tf.__version__): dtype}, **common)
        _prepare_whisper(st, tf, params, lang)
    elif fam == "cohere":
        st["proc"] = tf.AutoProcessor.from_pretrained(mid, **common)
        st["model"] = tf.CohereAsrForConditionalGeneration.from_pretrained(
            mid, dtype=dtype, device_map="cuda", **common)
    elif fam == "granite":
        st["proc"] = tf.AutoProcessor.from_pretrained(mid, **common)
        st["model"] = tf.AutoModelForSpeechSeq2Seq.from_pretrained(
            mid, dtype=dtype, device_map="cuda", **common)
    elif fam == "voxtral":
        st["proc"] = tf.AutoProcessor.from_pretrained(mid, **common)
        st["model"] = tf.VoxtralForConditionalGeneration.from_pretrained(
            mid, dtype=dtype, device_map="cuda", **common)
    elif fam == "vibevoice":
        st["proc"] = tf.AutoProcessor.from_pretrained(mid, **common)
        cfg = tf.AutoConfig.from_pretrained(mid, **common)
        widen_bnb_skip_modules(cfg)
        # Everything on the GPU (the 8-bit repo needs ~10 GB; the bf16 one is Spark-only by
        # its `requires`); device_map="auto" offloaded layers to the CPU through accelerate.
        st["model"] = tf.VibeVoiceAsrForConditionalGeneration.from_pretrained(
            mid, config=cfg, dtype=dtype, device_map="cuda", **common)
    elif fam == "mms":
        st["proc"] = tf.AutoProcessor.from_pretrained(mid, target_lang=ISO3[lang], **common)
        model = tf.Wav2Vec2ForCTC.from_pretrained(mid, target_lang=ISO3[lang],
                                                  ignore_mismatched_sizes=True, **common)
        st["model"] = model.to("cuda").eval()
    else:
        raise ValueError(f"unknown family {fam!r}")
    return st


def needs_base_generation_config(gc) -> bool:
    return any(_missing(gc, k) for k in ("no_timestamps_token_id", "alignment_heads", "lang_to_id"))


def prepare_whisper_generation(configs: list, base: dict | None, *, lang: str, want_words: bool,
                               decoder_layers: int | None) -> tuple[list[str], str | bool,
                                                                    str | None]:
    """Fill every generation config the pipeline will use (``configs[0]`` is the model's) from
    the base checkpoint's, re-enable the KV cache that fine-tunes saved from gradient-checkpointed
    training switch off, and pick the timestamp mode. Returns (filled keys, mode, note)."""
    gc, filled = configs[0], []
    for i, c in enumerate(configs):
        keys = fill_whisper_generation_config(c, base) if base else []
        if getattr(c, "use_cache", True) is False:
            c.use_cache = True
            keys.append("use_cache")
        if i == 0:
            filled = keys
    if lang and _missing(gc, "lang_to_id"):
        raise ValueError("generation config has no lang_to_id, so the language cannot be forced; "
                         "set params.base_model to the openai checkpoint it was fine-tuned from")
    mode, note = whisper_timestamps(gc, want_words, decoder_layers)
    return filled, mode, note


def _prepare_whisper(st: dict, tf, params: dict, lang: str) -> None:
    pipe = st["pipe"]
    configs = [pipe.model.generation_config]
    if getattr(pipe, "generation_config", None) is not None \
            and pipe.generation_config is not pipe.model.generation_config:
        configs.append(pipe.generation_config)  # transformers 5 pipelines keep their own copy
    base = None
    if params.get("base_model") and needs_base_generation_config(configs[0]):
        base = tf.GenerationConfig.from_pretrained(
            params["base_model"], revision=params.get("base_revision")).to_dict()
    try:
        st["gen_filled"], st["ts_mode"], st["ts_note"] = prepare_whisper_generation(
            configs, base, lang=lang, want_words=bool(params.get("word_timestamps", True)),
            decoder_layers=getattr(pipe.model.config, "decoder_layers", None))
    except ValueError as exc:
        raise ValueError(f"{params['model']}: {exc}") from exc


def _new_tokens(ids, inputs):
    n = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
    return ids[:, n:] if n and ids.shape[1] > n else ids


def _granite_words(text: str) -> tuple[str, list[dict]]:
    """``hello [T:45] world [T:82]`` → words with end times; start = previous end."""
    words, prev_end, offset, last_raw = [], 0.0, 0.0, -1
    for m in re.finditer(r"(.*?)\[T:(\d+)\]", text):
        raw = int(m.group(2))
        if raw < last_raw:  # counter wraps every 10 s
            offset += 10.0
        last_raw = raw
        end = offset + raw / 100.0
        w = m.group(1).strip()
        if w:
            words.append({"start": prev_end, "end": end, "word": w})
        prev_end = end
    return " ".join(w["word"] for w in words), words


def run(state: dict, item: dict, out: Path) -> dict:
    import torch

    p, lang, fam = state["params"], state["lang"], state["family"]
    path = item["inputs"]["audio"]
    max_new = int(p.get("max_new_tokens", 448))
    if fam == "whisper":
        audio = {"raw": _audio16k(path), "sampling_rate": 16000}
        gen = {"task": "transcribe"}
        if lang:
            gen["language"] = LANG_NAMES.get(lang, lang)
        mode = state["ts_mode"]
        res = state["pipe"](audio, return_timestamps=mode, generate_kwargs=gen,
                            chunk_length_s=float(p.get("chunk_s", 30)))
        payload = whisper_payload(res, mode, lang)
        if state["ts_note"]:
            payload["timestamps_note"] = state["ts_note"]
        return payload

    proc, model = state["proc"], state["model"]
    with torch.inference_mode():
        if fam == "cohere":
            inputs = proc(_audio16k(path), sampling_rate=16000, return_tensors="pt",
                          language=lang).to(model.device, model.dtype)
            ids = model.generate(**inputs, max_new_tokens=max_new)
            text = proc.batch_decode(_new_tokens(ids, inputs), skip_special_tokens=True)[0]
            return {"text": text.strip(), "segments": [], "language": lang}
        if fam == "granite":
            instr = ("Timestamps: Transcribe the speech. After each word, add a timestamp tag "
                     "showing the end time in centiseconds, e.g. hello [T:45] world [T:82]"
                     if p.get("word_timestamps") else "Transcribe the speech into written text.")
            chat = [{"role": "user", "content": f"<|audio|> {instr}"}]
            prompt = proc.tokenizer.apply_chat_template(chat, tokenize=False,
                                                        add_generation_prompt=True)
            inputs = proc(prompt, _audio16k(path), return_tensors="pt").to(model.device)
            ids = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            text = proc.tokenizer.batch_decode(_new_tokens(ids, inputs),
                                               skip_special_tokens=True)[0].strip()
            if p.get("word_timestamps"):
                text, words = _granite_words(text)
                segs = [{"start": words[0]["start"], "end": words[-1]["end"], "text": text,
                         "words": words}] if words else []
                return {"text": text, "segments": segs, "language": lang}
            return {"text": text, "segments": [], "language": lang}
        if fam == "voxtral":
            inputs = proc.apply_transcription_request(language=lang, audio=path,
                                                      model_id=p["model"])
            inputs = inputs.to(model.device, dtype=model.dtype)
            ids = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            text = proc.batch_decode(_new_tokens(ids, inputs), skip_special_tokens=True)[0]
            return {"text": text.strip(), "segments": [], "language": lang}
        if fam == "vibevoice":
            prompt = p.get("prompt") or (f"Language: {LANG_NAMES.get(lang, lang).title()}"
                                         if lang else None)
            inputs = proc.apply_transcription_request(audio=path, prompt=prompt)
            inputs = inputs.to(model.device, model.dtype)
            gen = {"max_new_tokens": int(p.get("max_new_tokens", 8192))}
            if p.get("acoustic_tokenizer_chunk_size"):
                gen["acoustic_tokenizer_chunk_size"] = int(p["acoustic_tokenizer_chunk_size"])
            ids = model.generate(**inputs, **gen)
            parsed = proc.decode(_new_tokens(ids, inputs), return_format="parsed")[0]
            segs, turns = [], []
            for s in parsed or []:
                start, end = float(s.get("Start", 0)), float(s.get("End", 0))
                txt = str(s.get("Content", "")).strip()
                segs.append({"start": start, "end": end, "text": txt, "words": []})
                if s.get("Speaker") is not None:
                    turns.append({"start": start, "end": end, "speaker": str(s["Speaker"])})
            return {"text": " ".join(s["text"] for s in segs).strip(), "segments": segs,
                    "turns": turns, "language": lang}
        if fam == "mms":
            inputs = proc(_audio16k(path), sampling_rate=16000, return_tensors="pt").to("cuda")
            logits = model(**inputs).logits
            text = proc.decode(torch.argmax(logits, dim=-1)[0])
            return {"text": text.strip(), "segments": [], "language": lang}
    raise ValueError(fam)


def describe(state: dict) -> dict:
    import transformers

    p = state["params"]
    info = {"model": p.get("model"), "revision": p.get("revision"), "family": p.get("family"),
            "transformers": transformers.__version__}
    if state.get("family") == "whisper":
        info.update(timestamps=state.get("ts_mode"), timestamps_note=state.get("ts_note"),
                    generation_config_filled_from=p.get("base_model"),
                    generation_config_filled=state.get("gen_filled"))
    return info


if __name__ == "__main__":
    serve(load, run, describe)
