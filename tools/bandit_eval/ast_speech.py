"""AudioSet AST speech probability (max sigmoid over the speech labels used by
song_detection.ast) on each background stem during every Demucs-transcript line, and on gaps
of at least 1.5 s between lines (the background's own false-positive level)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio.functional as F  # noqa: E402
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification  # noqa: E402

from app.providers.song_detection.ast import SINGING_LABELS, SPEECH_LABELS, _label_ids  # noqa: E402

OUT = Path(sys.argv[1])
NAMES = ["demucs", "demucs_project", "bandit_v2"]
MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"


def main() -> None:
    lines = json.loads((OUT / "demucs" / "asr_dialogue.json").read_text())
    spans = [(max(0.0, s["start"] - 0.1), s["end"] + 0.1) for s in lines]
    gaps = [(a["end"] + 0.3, b["start"] - 0.3) for a, b in zip(lines, lines[1:])
            if b["start"] - a["end"] >= 1.5]
    extractor = AutoFeatureExtractor.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForAudioClassification.from_pretrained(MODEL, local_files_only=True)
    model.to("cuda").eval()
    speech_ids = _label_ids(model.config.id2label, SPEECH_LABELS)
    sing_ids = _label_ids(model.config.id2label, SINGING_LABELS)

    def classify(audio: np.ndarray, windows: list[tuple[float, float]]) -> np.ndarray:
        out = []
        for i in range(0, len(windows), 16):
            batch = [audio[int(s * 16000):max(int(s * 16000) + 1600, int(e * 16000))]
                     for s, e in windows[i:i + 16]]
            feats = extractor(batch, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                probs = torch.sigmoid(model(feats["input_values"].to("cuda")).logits.float())
            out += torch.stack([probs[:, speech_ids].max(dim=1).values,
                                probs[:, sing_ids].max(dim=1).values], dim=1).cpu().tolist()
        return np.array(out)

    result = {}
    for name in NAMES:
        stems = {}
        for stem in ("background", "vocals"):
            audio, rate = sf.read(OUT / name / f"{stem}.wav", dtype="float32", always_2d=True)
            stems[stem] = F.resample(torch.from_numpy(audio.mean(axis=1)), rate, 16000).numpy()
        lines_p = classify(stems["background"], spans)
        gaps_p = classify(stems["background"], gaps)
        dialogue_p = classify(stems["vocals"], spans)
        gap_p95 = float(np.percentile(gaps_p[:, 0], 95))
        flagged = [i for i, p in enumerate(lines_p[:, 0]) if p >= 0.5]
        result[name] = {
            "median_p_speech_bg_lines": round(float(np.median(lines_p[:, 0])), 3),
            "median_p_speech_bg_gaps": round(float(np.median(gaps_p[:, 0])), 3),
            "p95_p_speech_bg_gaps": round(gap_p95, 3),
            "bg_lines_p_speech_ge_0.5": len(flagged),
            "bg_lines_above_gap_p95": int((lines_p[:, 0] > gap_p95).sum()),
            "median_p_speech_dialogue_lines": round(float(np.median(dialogue_p[:, 0])), 3),
            "dialogue_lines_p_speech_ge_0.5": int((dialogue_p[:, 0] >= 0.5).sum()),
            "median_p_singing_bg_lines": round(float(np.median(lines_p[:, 1])), 3),
            "lines": [{"start": s["start"], "end": s["end"], "text": s["text"],
                       "p_speech_bg": round(float(p[0]), 3), "p_singing_bg": round(float(p[1]), 3),
                       "p_speech_dialogue": round(float(q[0]), 3)}
                      for s, p, q in zip(lines, lines_p, dialogue_p)],
        }
        print(name, json.dumps({k: v for k, v in result[name].items() if k != "lines"}),
              flush=True)
    (OUT / "ast_speech.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
