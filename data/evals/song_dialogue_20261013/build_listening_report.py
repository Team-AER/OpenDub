"""Create a local listening comparison with unchanged levels and measured summary scores."""
from __future__ import annotations

import asyncio
import argparse
import html
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[2] / "server"))
from app.media import ffmpeg  # noqa: E402
from prepare_inputs import local_case, local_path  # noqa: E402

LABELS = {"demucs_htdemucs": "Demucs htdemucs", "mrx": "MERL MRX", "bandit_v2": "Bandit-v2"}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BASE / "inputs/manifest.json")
    parser.add_argument("--scores", type=Path, default=BASE / "scores.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    scores = json.loads(args.scores.read_text())
    output = BASE / "listening"
    output.mkdir(exist_ok=True)
    jobs = []
    sections = []
    for recorded_case in manifest["cases"]:
        case = local_case(recorded_case)
        name = case["name"]
        cards = []

        def add_audio(label, path, filename):
            destination = output / name / (filename + ".wav")
            jobs.append((local_path(path), destination))
            relative = destination.relative_to(BASE).as_posix()
            return (f'<label>{html.escape(label)}</label><audio controls preload="none" '
                    f'aria-label="{html.escape(name + " " + label)}" src="{relative}"></audio>')

        source = add_audio("Original mixture", case["source"], "source")
        if case["refs"]:
            source += add_audio("Reference dialogue", case["refs"]["dialogue"], "reference_dialogue")
            source += add_audio("Reference song", case["refs"]["background"], "reference_background")
        cards.append(f'<article><h3>Input and references</h3>{source}</article>')
        for model, title in LABELS.items():
            record = next(r for r in scores["cases"] if r["case"] == name and r["model"] == model)
            assert record["status"] == "done", f"Incomplete {name}/{model}"
            body = add_audio("Extracted dialogue", record["artifacts"]["dialogue"], model + "_dialogue")
            body += add_audio("Retained background", record["artifacts"]["background"], model + "_background")
            cards.append(f'<article><h3>{title}</h3>{body}</article>')
        description = ("Original anime; no ground truth and no objective quality ranking."
                       if case["kind"] == "original_anime" else
                       "No speech present; the complete song should remain in the background."
                       if case["kind"] == "song_only" else
                       "Controlled mixture of real recordings with exact independent reference stems.")
        sections.append(f'<details {"open" if case["kind"] == "original_anime" else ""}>'
                        f'<summary>{html.escape(name)} · {case["duration_s"]} s</summary>'
                        f'<p>{description}</p><div class="grid">{"".join(cards)}</div></details>')
    semaphore = asyncio.Semaphore(4)

    async def encode(source, destination):
        if destination.exists():
            return
        async with semaphore:
            destination.parent.mkdir(parents=True, exist_ok=True)
            await ffmpeg.to_std_wav(source, destination)

    await asyncio.gather(*(encode(*job) for job in jobs))
    rows = []
    for model, label in LABELS.items():
        metrics = scores["summary"][model]["controlled_overlap"]
        keys = ["dialogue_sdr", "background_sdr", "background_dialogue_leakage", "singing_gain_error"]
        values = [metrics["separation.overlap_" + key]["median"] for key in keys]
        rows.append(f'<tr><th>{label}</th><td>{values[0]:.2f}</td><td>{values[1]:.2f}</td>'
                    f'<td>{values[2]:.2f}</td><td>{values[3]:.3f}</td></tr>')
    document = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Song and spoken dialogue separation evaluation</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;background:#f5f6f8;color:#17202e;margin:0;padding:28px}
main{max-width:1400px;margin:auto}h1{font-size:32px}h3{margin:0 0 12px;font-size:17px}
table{border-collapse:collapse;background:white;width:100%;margin:22px 0}
td,th{text-align:left;padding:12px;border-bottom:1px solid #ddd}td{font-variant-numeric:tabular-nums}
details{background:white;border:1px solid #d7dce4;border-radius:8px;margin:18px 0;padding:16px}
summary{font-weight:650;cursor:pointer;overflow-wrap:anywhere}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}
article{background:#f6f7f9;border-radius:6px;padding:12px;min-width:0}
label{font-size:13px;display:block;margin:12px 0 3px}audio{width:100%;height:36px}
.note{max-width:1040px}a{color:#1758b4}.scroll{overflow-x:auto}
</style></head><body><main><h1>Song and spoken dialogue separation evaluation</h1>
<p>Real inference · 13 October 2026 · 10 clips · 74.4 seconds per model · no Hugging Face or hosted inference</p>
<p class="note"><strong>Bandit-v2 reconstructed dialogue and songs better than Demucs in all six controlled mixtures,
but left more original speech in the retained background.</strong> MRX also preserved singing substantially better.
The original anime excerpts below are available for listening; their quality has not been established by reference scores.</p>
<div class="scroll"><table><caption>Medians over six mixtures from two songs and one English speaker</caption>
<thead><tr><th>Model</th><th>Dialogue SDR ↑ dB</th><th>Background SDR ↑ dB</th><th>Speech leakage ↓ dB</th><th>Singing gain error ↓</th></tr></thead><tbody>'''
    document += "".join(rows) + '''</tbody></table></div>
<p class="note">Speech leakage: more negative is better; 0 dB means the original speech level.
Singing gain error: 0 is ideal; 1 corresponds to deletion. It measures projected amplitude, not perceptual fidelity.
Scores use the original WAV outputs; no gain/delay fitting or reference-informed correction.
These clips do not establish Japanese-anime generalization, intelligibility, or listening quality.</p>
<p class="note">Preview audio is PCM16 WAV for browser playback, with no loudness matching or additional gain.
Each player starts independently; playing one pauses the others. No human listening test has been performed.
Primary backgrounds are the model's music and effects outputs; residual alternatives are in the raw results.</p>
<p><a href="scores.json">Full scores</a> · <a href="inputs/manifest.json">Inputs and provenance</a></p>'''
    document += "".join(sections)
    document += '''<script>
document.addEventListener('play', function(e) {
  if (e.target.tagName === 'AUDIO') document.querySelectorAll('audio').forEach(function(a) {
    if (a !== e.target) a.pause()
  })
}, true)
</script></main></body></html>'''
    report = BASE / "listening.html"
    report.write_text(document)
    print(f"Wrote {report}; {len(jobs)} previews")


if __name__ == "__main__":
    asyncio.run(main())
