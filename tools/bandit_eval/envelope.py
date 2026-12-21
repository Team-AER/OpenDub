"""Per-line leakage of the original speech into each background stem, without references.

Leaked speech is the same voice as the dialogue stem, so the background's speech-band
(300-3400 Hz) energy follows the dialogue's syllables; music and effects do not. Per line:
r = Pearson correlation of the two log band-energy trajectories (10 ms frames), and a leak level
= 10*log10(a) from the least-squares fit P_bg(t) = a * P_dialogue(t) + c. The null r comes from
pairing each line's dialogue with the background 7 s later. Lines use the Demucs transcript
timings for both separators so the same spans are compared.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft

OUT = Path(sys.argv[1])
NAMES = ["demucs", "demucs_project", "bandit_v2"]
HOP = 480  # 10 ms at 48 kHz
SHIFT = 7.0


def band_power(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    assert rate == 48000
    freqs, _, spec = stft(audio.mean(axis=1), fs=rate, nperseg=1024, noverlap=1024 - HOP,
                          boundary=None, padded=False)
    band = (freqs >= 300) & (freqs <= 3400)
    return (np.abs(spec[band]) ** 2).sum(axis=0)


def line_stats(dialogue: np.ndarray, background: np.ndarray, start: float, end: float,
               shift: float = 0.0) -> tuple[float, float] | None:
    a, b = int(start * 100), int(end * 100)
    sa = int((start + shift) * 100)
    sb = sa + (b - a)
    if b - a < 30 or sb > len(background):
        return None
    d, g = dialogue[a:b], background[sa:sb]
    if d.max() <= 0:
        return None
    r = float(np.corrcoef(np.log10(d + 1e-10), np.log10(g + 1e-10))[0, 1])
    slope, _ = np.polyfit(d, g, 1)
    leak_db = float(10 * np.log10(slope)) if slope > 0 else -60.0
    return r, max(-60.0, leak_db)


def main() -> None:
    lines = json.loads((OUT / "demucs" / "asr_dialogue.json").read_text())
    result = {}
    for name in NAMES:
        dialogue = band_power(OUT / name / "vocals.wav")
        background = band_power(OUT / name / "background.wav")
        rows, null = [], []
        for s in lines:
            stats = line_stats(dialogue, background, s["start"], s["end"])
            shifted = line_stats(dialogue, background, s["start"], s["end"], SHIFT)
            if shifted:
                null.append(shifted[0])
            if stats:
                rows.append({"start": s["start"], "end": s["end"], "text": s["text"],
                             "r": round(stats[0], 3), "leak_db": round(stats[1], 1)})
        threshold = float(np.percentile(null, 95))
        flagged = [x for x in rows if x["r"] > threshold and x["leak_db"] > -30]
        rs = np.array([x["r"] for x in rows])
        leaks = np.array([x["leak_db"] for x in rows])
        result[name] = {
            "lines": rows, "null_r_p95": round(threshold, 3),
            "median_r": round(float(np.median(rs)), 3),
            "median_leak_db": round(float(np.median(leaks)), 1),
            "lines_r_above_null_p95": int((rs > threshold).sum()),
            "flagged": len(flagged),
            "flagged_seconds": round(sum(x["end"] - x["start"] for x in flagged), 1),
        }
        summary = {k: v for k, v in result[name].items() if k != "lines"}
        print(name, len(rows), json.dumps(summary))
    (OUT / "envelope.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
