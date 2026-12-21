"""Second pass over compare.py outputs: run-to-run Demucs variance, ECAPA cohesion, per-line
leakage of intelligible original speech into each background stem, and listening-window lines."""
from __future__ import annotations

import asyncio
import difflib
import json
import re
import shutil

import compare  # noqa: E402  (sys.argv[1] is the output directory)

OUT = compare.OUT
NAMES = ["demucs", "demucs_project", "bandit_v2"]
CHECK_TIMES = [38.24, 51.98, 39.98, 47.36, 43.28]  # memory: same/same/male lines on this clip
LEAK_RECALL = 0.5
_PUNCT = re.compile(r"[\s、。！？!?…「」『』（）()・,.〜~ー―-]+")


def norm(text: str) -> str:
    return _PUNCT.sub("", text)


def recall(ref: str, hyp: str) -> float:
    ref, hyp = norm(ref), norm(hyp)
    if not ref or not hyp:
        return 0.0
    blocks = difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(ref)


def overlap(a: dict, b: dict) -> float:
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


async def project_baseline() -> None:
    directory = OUT / "demucs_project"
    directory.mkdir(exist_ok=True)
    for stem in ("vocals.wav", "background.wav"):
        if not (directory / stem).exists():
            shutil.copyfile(compare.PROJECT / "audio" / stem, directory / stem)
    segments = await compare.transcribe(directory / "vocals.wav", directory / "asr_dialogue.json")
    await compare.diarize(directory / "vocals.wav", segments, directory / "ecapa.json")


def cohesion(name: str) -> dict:
    """Mean cosine similarity of each line's ECAPA embedding to its speaker's centroid."""
    import numpy as np
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    from app.models import ASRSegment
    from app.providers.diarization import ecapa_cluster as ec

    segments = json.loads((OUT / name / "asr_dialogue.json").read_text())
    labels = json.loads((OUT / name / "ecapa.json").read_text())["labels"]
    wav = ec._load_mono_16k(OUT / name / "vocals.wav")
    encoder = EncoderClassifier.from_hparams(source=ec._DEFAULT_SOURCE,
                                             run_opts={"device": "cuda:0"})
    segs = [ASRSegment(**s) for s in segments]
    embeddings, keep = [], []
    for i in range(len(segs)):
        clip = ec._slice(wav, segs, i)
        if clip.size < int(ec._MIN_EMBED_SECONDS * ec._SR):
            continue
        with torch.no_grad():
            emb = encoder.encode_batch(torch.from_numpy(clip)[None, :].to("cuda:0"))
        embeddings.append(emb.reshape(-1).float().cpu().numpy())
        keep.append(i)
    x = ec._unit(np.stack(embeddings))
    sims = []
    for label in set(labels):
        rows = [r for r, i in enumerate(keep) if labels[i] == label]
        if not rows:
            continue
        centroid = ec._unit(x[rows].mean(axis=0))
        sims += list(x[rows] @ centroid)
    checks = {}
    for t in CHECK_TIMES:
        hit = [i for i, s in enumerate(segments) if s["start"] - 0.3 <= t <= s["end"]]
        checks[str(t)] = labels[hit[0]] if hit else None
    return {"mean_line_to_centroid_cosine": round(float(np.mean(sims)), 4),
            "embedded_lines": len(keep), "check_lines": checks}


def leakage(windows: list[dict], references: dict[str, list[dict]]) -> dict:
    """Transcribe each line window of every background stem with VAD off; a line leaks when the
    background transcript recovers at least half of the line's characters."""
    import numpy as np
    import soundfile as sf
    import torchaudio.functional as F
    import torch
    from faster_whisper import WhisperModel

    from app.providers.asr.faster_whisper import _preload_cuda_libs

    _preload_cuda_libs()
    model = WhisperModel("large-v3", device="cuda", compute_type="auto")
    result = {}
    for name in NAMES:
        audio, rate = sf.read(OUT / name / "background.wav", dtype="float32", always_2d=True)
        mono = F.resample(torch.from_numpy(audio.mean(axis=1)), rate, 16000).numpy()
        rows = []
        for w in windows:
            a, b = int(max(0.0, w["start"] - 0.15) * 16000), int((w["end"] + 0.15) * 16000)
            clip = np.ascontiguousarray(mono[a:b])
            segs, _ = model.transcribe(clip, language="ja", vad_filter=False, beam_size=5,
                                       condition_on_previous_text=False, without_timestamps=True)
            hyp = "".join(s.text for s in segs).strip()
            refs = [w["text"]] + [
                " ".join(s["text"] for s in refs_ if overlap(s, w) > 0)
                for refs_ in references.values()
            ]
            score = max(recall(ref, hyp) for ref in refs)
            rows.append({"start": w["start"], "end": w["end"], "line": w["text"],
                         "background_asr": hyp, "recall": round(score, 3),
                         "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(clip**2)) + 1e-9)), 1)})
        leaked = [r for r in rows if r["recall"] >= LEAK_RECALL and len(norm(r["line"])) >= 3]
        result[name] = {"lines": rows, "leaked": len(leaked),
                        "leaked_seconds": round(sum(r["end"] - r["start"] for r in leaked), 1)}
        compare.log(f"leakage {name}: {len(leaked)} of {len(rows)} lines")
    return result


def unmatched(a: list[dict], b: list[dict]) -> list[dict]:
    """Lines of `a` with less than half their length covered by any line of `b`."""
    return [s for s in a
            if sum(overlap(s, t) for t in b) < 0.5 * (s["end"] - s["start"])]


async def main() -> None:
    compare.load_all()
    await project_baseline()
    transcripts = {n: json.loads((OUT / n / "asr_dialogue.json").read_text()) for n in NAMES}
    compare.ensure_idle()
    report = {"cohesion": {n: cohesion(n) for n in NAMES}}
    compare.log(f"cohesion {json.dumps(report['cohesion'])}")
    report["leakage"] = leakage(transcripts["demucs"], {
        "bandit_v2": transcripts["bandit_v2"], "demucs_project": transcripts["demucs_project"],
    })
    report["only_in"] = {
        "demucs": unmatched(transcripts["demucs"], transcripts["bandit_v2"]),
        "bandit_v2": unmatched(transcripts["bandit_v2"], transcripts["demucs"]),
        "demucs_vs_demucs_project": unmatched(transcripts["demucs"], transcripts["demucs_project"]),
    }
    report["windows"] = {}
    for start, end in compare.WINDOWS:
        key = f"{start:g}-{end:g}"
        report["windows"][key] = {}
        for n in NAMES:
            labels = json.loads((OUT / n / "ecapa.json").read_text())["labels"]
            report["windows"][key][n] = [
                {**s, "speaker": labels[i]} for i, s in enumerate(transcripts[n])
                if s["end"] > start and s["start"] < end
            ]
    (OUT / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    compare.log("analysis written")


if __name__ == "__main__":
    asyncio.run(main())
