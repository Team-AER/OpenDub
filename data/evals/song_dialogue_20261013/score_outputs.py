"""Score actual model outputs against recorded-source references, with no alignment fitting."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[2] / "server"))
from bench.metrics.dialogue import _gains, _sdr, overlap_scores  # noqa: E402
from prepare_inputs import local_case  # noqa: E402

MODELS = {
    "demucs_htdemucs": ("dialogue.wav", "background.wav"),
    "mrx": ("vocals.wav", "background.wav"),
    "bandit_v2": ("dialogue.wav", "background.wav"),
}


def read(path, shape=None):
    value, rate = sf.read(path, dtype="float64", always_2d=True)
    assert rate == 48000 and np.isfinite(value).all(), f"Invalid waveform: {path}"
    if shape is not None:
        assert value.shape == shape, f"Shape mismatch: {path}: {value.shape} != {shape}"
    return value


def safe_sdr(reference, estimate):
    try:
        return _sdr(reference.reshape(-1), estimate.reshape(-1))
    except ValueError:
        return None


def diagnostics(case, mixture, dialogue, background):
    metrics = {
        "mixture_consistency_sdr_db": safe_sdr(mixture, dialogue + background),
        "extracted_energy_vs_input_db": 10 * math.log10(max(float(np.sum(dialogue ** 2)), 1e-18)
                                                       / float(np.sum(mixture ** 2))),
        "dialogue_peak": float(np.abs(dialogue).max()),
        "background_peak": float(np.abs(background).max()),
    }
    refs = case["refs"]
    if not refs:
        return metrics
    speech = read(refs["dialogue"], mixture.shape)
    bed = read(refs["background"], mixture.shape)
    singing = read(refs["singing"], mixture.shape)
    metrics["full_dialogue_sdr_db"] = safe_sdr(speech, dialogue)
    metrics["full_background_sdr_db"] = safe_sdr(bed, background)
    components = [singing.reshape(-1)]
    others = bed - singing
    if float(np.mean(speech ** 2)) > 1e-12:
        components.append(speech.reshape(-1))
    if float(np.mean(others ** 2)) > 1e-12:
        components.append(others.reshape(-1))
    gain = float(_gains(background.reshape(-1), components)[0])
    metrics["full_singing_gain"] = gain
    metrics["full_singing_gain_error"] = abs(1 - gain)
    metrics["full_singing_gain_db"] = 20 * math.log10(max(abs(gain), 1e-6))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BASE / "inputs/manifest.json")
    parser.add_argument("--outputs-dir", type=Path, default=BASE / "outputs")
    parser.add_argument("--output", type=Path, default=BASE / "scores.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = []
    for recorded_case in manifest["cases"]:
        case = local_case(recorded_case)
        mixture = read(case["source"])
        for model, (foreground_file, background_file) in MODELS.items():
            directory = args.outputs_dir / model / case["name"]
            foreground = directory / foreground_file
            background = directory / background_file
            if not foreground.exists() or not background.exists():
                rows.append({"case": case["name"], "kind": case["kind"], "model": model,
                             "status": "missing_outputs"})
                continue
            variants = [(model, background)]
            for residual in ("background_residual.wav", "residual_background.wav"):
                if (directory / residual).exists():
                    variants.append((model + "_residual", directory / residual))
            for label, bed_file in variants:
                speech_output = read(foreground, mixture.shape)
                bed_output = read(bed_file, mixture.shape)
                record = {"case": case["name"], "kind": case["kind"], "model": label,
                          "status": "done", "duration_s": case["duration_s"],
                          "artifacts": {"dialogue": str(foreground), "background": str(bed_file)},
                          "metrics": diagnostics(case, mixture, speech_output, bed_output)}
                if case["kind"] == "controlled_overlap":
                    refs = case["refs"]
                    spans = [json.loads(line) for line in Path(refs["overlap"]).read_text().splitlines()]
                    metrics = overlap_scores(foreground, bed_file,
                        {name: Path(refs[name]) for name in ("dialogue", "background", "singing")},
                        spans, [json.loads(line) for line in Path(refs["speech"]).read_text().splitlines()])
                    record["overlap_metric_details"] = [metric.as_dict() for metric in metrics]
                    record["metrics"].update({metric.name: metric.value for metric in metrics})
                rows.append(record)
        for model, speech_output, bed_output in (
            ("no_separation", mixture, np.zeros_like(mixture)),
            ("keep_entire_mix", np.zeros_like(mixture), mixture),
        ):
            rows.append({"case": case["name"], "kind": case["kind"], "model": model,
                         "status": "done", "metrics": diagnostics(case, mixture, speech_output, bed_output)})
    summary = {}
    for model in sorted({row["model"] for row in rows}):
        valid = [r for r in rows if r["model"] == model and r["status"] == "done"]
        summary[model] = {"completed_cases": len(valid)}
        for kind in sorted({r["kind"] for r in valid}):
            group = [r for r in valid if r["kind"] == kind]
            values = {}
            for key in sorted({key for r in group for key in r["metrics"]}):
                numbers = [r["metrics"][key] for r in group if r["metrics"].get(key) is not None]
                if numbers:
                    values[key] = {"median": float(np.median(numbers)), "min": min(numbers),
                                   "max": max(numbers), "n": len(numbers)}
            summary[model][kind] = values
    result = {"protocol": manifest["protocol"], "summary": summary, "cases": rows,
              "notes": ["Scores use actual model inference on real recorded audio; no sine fixtures.",
                        "Six mixtures are correlated conditions from two songs and one speech speaker.",
                        "No reference gain fitting, delay alignment, cropping or stem normalization.",
                        "Singing gain is a linear projection diagnostic, not a perceptual quality score.",
                        "Original anime has no ground truth and no asserted quality ranking.",
                        "HF/API models excluded by user request. No ASR evaluation was run."]}
    output = args.output
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    for model, entry in summary.items():
        group = entry.get("controlled_overlap", {})
        def median(key):
            return round(group.get(key, {}).get("median", float("nan")), 3)
        print(model, "cases", entry["completed_cases"],
              "speech SDR", median("separation.overlap_dialogue_sdr"),
              "background SDR", median("separation.overlap_background_sdr"),
              "singing gain error", median("separation.overlap_singing_gain_error"))
    print("SAVED", output)


if __name__ == "__main__":
    main()
