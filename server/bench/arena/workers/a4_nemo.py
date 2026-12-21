"""A4 worker: NVIDIA NeMo ASR (Parakeet TDT / TDT-CTC, Canary, Nemotron ASR, Canary-Qwen SALM).

params: model (HF id), family (asr | canary | salm), timestamps (bool, default true),
max_new_tokens and dtype (salm, default bfloat16 as in NeMo's ``examples/speechlm2/
salm_generate.py``), lang_keys (prompt models: ``{iso: locale}`` overrides). Language is forced
for Canary (source_lang = target_lang = lang) and for language-prompted models (Nemotron 3.5 ASR:
the checkpoint carries ``model_defaults.prompt_dictionary``); the monolingual/EU Parakeet models
have no language switch, so the worker refuses languages the candidate does not declare
(``params.languages``) rather than letting them guess.

Verified 2026-09-28 (model cards): ``ASRModel.from_pretrained(id).transcribe([wav],
timestamps=True)`` → ``out[0].text`` and ``out[0].timestamp['word']`` (dicts with start/end in
seconds and ``word``); Canary takes ``source_lang``/``target_lang``; Canary-Qwen is
``nemo.collections.speechlm2.models.SALM`` with ``generate(prompts=…)`` and has no timestamps
(its import needs ``peft``, which ``nemo-toolkit[asr]`` does not pull).

Prompted models (checked 2026-10-12 against nemo-toolkit 3.0.0 and the nemotron-3.5 card): the
transcribe dataloader builds the language prompt from each manifest row's ``lang`` and, unless the
row says ``prompt_mode: langID``, swaps in the auto-detect prompt half of the time; the
``target_lang=`` kwarg is ignored on that path. So the worker writes a one-row manifest with
``lang`` = the model's locale key and ``prompt_mode: langID``, and strips the ``<xx-XX>`` language
tag the model may append.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from _sdk import Unsupported, serve

# ISO 639-1 → Nemotron 3.5 ASR prompt key, for the 32 locales its card calls transcription-ready
# or broad-coverage (2026-10-12). Adaptation-ready locales (el, lt, lv, mt, sl, he, th, nn) are
# left out on purpose: the card says they need fine-tuning before they transcribe.
PROMPT_LOCALES = {
    "en": "en-US", "es": "es-ES", "fr": "fr-FR", "it": "it-IT", "pt": "pt-BR", "nl": "nl-NL",
    "de": "de-DE", "tr": "tr-TR", "ru": "ru-RU", "ar": "ar-AR", "hi": "hi-IN", "ja": "ja-JP",
    "ko": "ko-KR", "vi": "vi-VN", "uk": "uk-UA", "pl": "pl-PL", "sv": "sv-SE", "cs": "cs-CZ",
    "nb": "nb-NO", "no": "nb-NO", "da": "da-DK", "bg": "bg-BG", "fi": "fi-FI", "hr": "hr-HR",
    "sk": "sk-SK", "zh": "zh-CN", "hu": "hu-HU", "ro": "ro-RO", "et": "et-EE",
}
LANG_TAG_RE = re.compile(r"\s*<[a-z]{2,3}(?:-[A-Za-z]{2,4})?>")


def prompt_key(lang: str, prompt_dict: dict, overrides: dict | None = None) -> str | None:
    """The prompt-dictionary key that forces ``lang`` (``hi`` → ``hi-IN``), or None when the model
    has no production locale for it. Never returns ``auto``: the arena forces the language."""
    if not lang or not prompt_dict:
        return None
    base, ov = lang.split("-")[0].lower(), overrides or {}
    for key in (ov.get(lang), ov.get(base)):
        if key and key != "auto" and key in prompt_dict:
            return key
    if base not in PROMPT_LOCALES:
        return None
    # preferred locale, then the bare code, then any other spelling of the same language
    # ("ja-JA"), in case a checkpoint's dictionary differs from the card's
    same = sorted(k for k in prompt_dict if k.split("-")[0].lower() == base and k != base)
    for key in (lang if "-" in lang else None, PROMPT_LOCALES[base], base, *same):
        if key and key in prompt_dict:
            return key
    return None


def strip_lang_tags(text: str) -> str:
    return LANG_TAG_RE.sub("", text or "").strip()


def _prompt_dict(model) -> dict:
    defaults = getattr(getattr(model, "cfg", None), "model_defaults", None)
    pd = defaults.get("prompt_dictionary") if defaults is not None else None
    return dict(pd) if pd else {}


def load(params: dict, lang: str):
    family = params.get("family", "asr")
    state = {"params": params, "lang": lang, "family": family, "unsupported": None}
    langs = params.get("languages")
    if langs and lang and lang not in langs:  # every item is Unsupported: skip the model load
        state["unsupported"] = f"{params.get('model')} does not declare language {lang!r}"
        return state
    if family == "salm":
        import torch
        from nemo.collections.speechlm2.models import SALM

        model = SALM.from_pretrained(params["model"])
        model = model.to(getattr(torch, params.get("dtype", "bfloat16")))
    else:
        import nemo.collections.asr as nemo_asr

        model = nemo_asr.models.ASRModel.from_pretrained(params["model"])
    model = model.cuda().eval() if params.get("device", "cuda") == "cuda" else model.eval()
    state["model"] = model
    pd = _prompt_dict(model) if family in ("asr", "prompt") else {}
    if pd:
        state["family"] = "prompt"
        state["prompt_key"] = prompt_key(lang, pd, params.get("lang_keys"))
        if state["prompt_key"] is None and not state["unsupported"]:
            state["unsupported"] = (f"{params.get('model')} has no production prompt locale "
                                    f"for {lang!r}")
    return state


def _mono16k(path: str, tmp: Path) -> str:
    """NeMo expects 16 kHz mono files; convert anything else next to the output."""
    import soundfile as sf

    info = sf.info(path)
    if info.samplerate == 16000 and info.channels == 1:
        return path
    import librosa

    y, _ = librosa.load(path, sr=16000, mono=True)
    sf.write(str(tmp), y, 16000)
    return str(tmp)


def prompt_manifest(wav: str, duration: float, key: str, path: Path) -> str:
    """One-row NeMo manifest that pins the language prompt (see module docstring)."""
    row = {"audio_filepath": str(wav), "duration": round(float(duration), 3), "text": "",
           "lang": key, "prompt_mode": "langID"}
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n")
    return str(path)


def run(state: dict, item: dict, out: Path) -> dict:
    p, lang = state["params"], state["lang"]
    if state["unsupported"]:
        raise Unsupported(state["unsupported"])
    wav = _mono16k(item["inputs"]["audio"], out.with_suffix(".16k.wav"))
    if state["family"] == "salm":
        m = state["model"]
        prompt = [[{"role": "user", "content": f"Transcribe the following: {m.audio_locator_tag}",
                    "audio": [wav]}]]
        ids = m.generate(prompts=prompt, max_new_tokens=int(p.get("max_new_tokens", 256)))
        text = m.tokenizer.ids_to_text(ids[0].cpu())
        return {"text": text.strip(), "segments": [], "language": lang}
    kwargs = {"timestamps": bool(p.get("timestamps", True))}
    audio_in = [wav]
    if state["family"] == "canary":
        if not lang:
            raise Unsupported("canary needs a language")
        kwargs.update(source_lang=lang, target_lang=lang)
    elif state["family"] == "prompt":
        import soundfile as sf

        key = state["prompt_key"]
        audio_in = [prompt_manifest(wav, sf.info(wav).duration, key,
                                    out.with_suffix(".manifest.json"))]
        kwargs["target_lang"] = key
    hyp = state["model"].transcribe(audio_in, **kwargs)
    hyp = hyp[0] if isinstance(hyp, list) else hyp
    if isinstance(hyp, tuple):  # older RNNT API: (best, all)
        hyp = hyp[0][0] if isinstance(hyp[0], list) else hyp[0]
    text = strip_lang_tags(getattr(hyp, "text", str(hyp)))
    words = []
    ts = getattr(hyp, "timestamp", None) or {}
    for w in ts.get("word", []) if isinstance(ts, dict) else []:
        word = strip_lang_tags(w.get("word") or w.get("segment", ""))
        if word:
            words.append({"start": float(w["start"]), "end": float(w["end"]), "word": word})
    segs = [{"start": words[0]["start"], "end": words[-1]["end"], "text": text,
             "words": words}] if words else []
    out_ = {"text": text, "segments": segs, "language": lang}
    if state["family"] == "prompt":
        out_["prompt_key"] = state["prompt_key"]
    return out_


def describe(state: dict) -> dict:
    import nemo

    info = {"model": state["params"].get("model"), "nemo": nemo.__version__,
            "family": state["family"]}
    if state.get("prompt_key"):
        info["prompt_key"] = state["prompt_key"]
    return info


if __name__ == "__main__":
    import faulthandler

    faulthandler.enable()  # a native crash (exit -11) leaves a Python stack in worker.log
    serve(load, run, describe)
