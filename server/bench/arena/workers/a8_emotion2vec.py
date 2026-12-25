"""A8 worker: emotion2vec+ (SJTU / Alibaba; FunASR). Loaded through
``judge_emotion.load_emotion2vec`` (Hugging Face snapshot at a pinned revision, FunASR builds from
the local directory, so ModelScope is never contacted; ``hub: ms`` opts back into it);
``generate(path, granularity="utterance", extract_embedding=False)`` → ``[{key, labels,
scores}]`` over 9 classes (angry, disgusted, fearful, happy, neutral, other, sad, surprised,
unknown; labels may be bilingual "生气/angry"). 16 kHz. Checked against the HF card / GitHub
README 2026-09-28. Licence: code MIT, weights "model-license" (read before shipping).
params: model (emotion2vec/emotion2vec_plus_large | _base | _seed), revision, hub, device.
"""
from __future__ import annotations

from pathlib import Path

from _sdk import serve
from a8_llm import duration


def load(params: dict, lang: str):
    from judge_emotion import load_emotion2vec  # sibling worker module, stdlib-only at import

    model, ident = load_emotion2vec(params.get("model", "emotion2vec/emotion2vec_plus_large"),
                                    revision=params.get("revision"), hub=params.get("hub", "hf"),
                                    device=params.get("device", "cuda:0"))
    return {"model": model, "params": params, "ident": ident}


def run(state: dict, item: dict, out: Path) -> dict:
    audio = item["inputs"]["audio"]
    res = state["model"].generate(audio, granularity="utterance", extract_embedding=False)
    row = res[0] if res else {}
    dur = duration(audio)
    labels = [str(lab).split("/")[-1] for lab in row.get("labels", [])]
    scores = [float(s) for s in row.get("scores", [])]
    ranked = sorted(zip(labels, scores), key=lambda t: -t[1])
    return {"segments": [{"start": 0.0, "end": dur, "label": lab, "score": s}
                         for lab, s in ranked],
            "emotion": ranked[0][0] if ranked else None}


def describe(state: dict) -> dict:
    return {"model": state["ident"]["repo"], **state["ident"]}


if __name__ == "__main__":
    serve(load, run, describe)
