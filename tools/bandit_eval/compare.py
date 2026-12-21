"""Compare separation.demucs (htdemucs) and separation.bandit_v2 on an OpenDub project.

Works on a copy of the project's original.wav; the project directory is only read.
Per separator: separate -> faster-whisper large-v3 on the dialogue stem (pipeline cleaning) ->
ECAPA cluster (threshold 0.55, min_lines 4); faster-whisper on the background stem as a leakage
proxy; listening clips at 43.5-51.5 s and 65-77 s.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "server"))

from app.config import provider_options  # noqa: E402
from app.models import ASRSegment  # noqa: E402
from app.providers.base import REGISTRY, load_all  # noqa: E402

PROJECT = Path(os.environ["OPENDUB_EVAL_PROJECT"]).resolve()
OUT = Path(sys.argv[1])
MODELS = Path.home() / ".local/share/opendub/models/bandit_v2"
SEPARATORS = {
    "demucs": ("separation.demucs", {"model": "htdemucs", "device": "auto"}),
    "bandit_v2": ("separation.bandit_v2", {
        "repo_dir": str(MODELS / "repo"), "checkpoint": str(MODELS / "checkpoint-multi.ckpt"),
        "device": "auto", "hop_seconds": "1", "batch_size": 4,
    }),
}
WINDOWS = [(43.5, 51.5), (65.0, 77.0)]
MIN_SLOT = 0.01  # app/pipeline/stages.py _MIN_SLOT


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def busy_jobs() -> list[str]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/jobs", timeout=5) as response:
            jobs = json.load(response)
    except OSError:
        return []
    return [j["id"] for j in jobs if j["status"] in ("queued", "running", "pending")]


def ensure_idle() -> None:
    while busy := busy_jobs():
        log(f"waiting: OpenDub jobs active {busy}")
        time.sleep(30)


def throttled(prefix: str):
    last = [0.0]

    def progress(fraction: float, message: str) -> None:
        if time.time() - last[0] > 20 or fraction >= 1.0:
            last[0] = time.time()
            log(f"  {prefix} {fraction:.0%} {message[:120]}")

    return progress


async def separate(name: str, original: Path) -> dict:
    directory = OUT / name
    vocals, background = directory / "vocals.wav", directory / "background.wav"
    record_path = directory / "separation.json"
    if record_path.exists():
        return json.loads(record_path.read_text())
    directory.mkdir(parents=True, exist_ok=True)
    provider_id, options = SEPARATORS[name]
    provider = REGISTRY[provider_id](options)
    ok, reason = provider.available()
    assert ok, f"{provider_id}: {reason}"
    ensure_idle()
    log(f"separating with {provider_id}")
    started = time.perf_counter()
    await provider.separate(original, vocals, background, throttled(name))
    record = {"provider": provider_id, "options": options,
              "seconds": round(time.perf_counter() - started, 1)}
    record_path.write_text(json.dumps(record, indent=2))
    return record


async def transcribe(audio: Path, cache: Path) -> list[dict]:
    if cache.exists():
        return json.loads(cache.read_text())
    options = {**provider_options("asr.faster_whisper"), "model": "large-v3"}
    asr = REGISTRY["asr.faster_whisper"](options)
    ensure_idle()
    log(f"transcribing {audio.relative_to(OUT)} with large-v3")
    raw = await asr.transcribe(audio, "ja", throttled("asr"))
    cleaned = [
        {"start": max(0.0, s.start), "end": s.end, "text": s.text.strip()}
        for s in raw if s.text.strip() and (s.end - s.start) > MIN_SLOT
    ]
    cache.write_text(json.dumps(cleaned, ensure_ascii=False, indent=1))
    return cleaned


async def diarize(audio: Path, segments: list[dict], cache: Path) -> dict:
    if cache.exists():
        return json.loads(cache.read_text())
    from app.providers.diarization import ecapa_cluster

    captured = {}
    original_assign = ecapa_cluster.assign_speaker_labels

    def capture(embeddings, durations, threshold, num_speakers=0, min_lines=0, **kwargs):
        captured["raw"] = original_assign(embeddings, durations, threshold, num_speakers,
                                          min_lines=0, **kwargs)
        return original_assign(embeddings, durations, threshold, num_speakers,
                               min_lines=min_lines, **kwargs)

    ecapa_cluster.assign_speaker_labels = capture
    try:
        diarizer = REGISTRY["diarization.ecapa_cluster"]({"threshold": 0.55, "min_lines": 4})
        ensure_idle()
        log(f"diarizing {audio.relative_to(OUT)}")
        labels = await diarizer.diarize(
            audio, [ASRSegment(**s) for s in segments], throttled("ecapa"),
        )
    finally:
        ecapa_cluster.assign_speaker_labels = original_assign
    raw = captured["raw"]
    sizes = sorted((raw.count(label) for label in set(raw)), reverse=True)
    result = {
        "labels": labels,
        "speakers": len(set(labels)),
        "lines_per_speaker": sorted((labels.count(x) for x in set(labels)), reverse=True),
        "raw_clusters": len(sizes),
        "raw_clusters_with_4plus_lines": sum(size >= 4 for size in sizes),
        "lines_in_small_raw_clusters": sum(size for size in sizes if size < 4),
    }
    cache.write_text(json.dumps(result, indent=1))
    return result


def clips(name: str) -> None:
    import soundfile as sf

    listening = OUT / "listening"
    listening.mkdir(exist_ok=True)
    sources = {"original": OUT / "original.wav"} if name == "original" else {
        f"{name}_dialogue": OUT / name / "vocals.wav",
        f"{name}_background": OUT / name / "background.wav",
    }
    for label, path in sources.items():
        info = sf.info(path)
        for start, end in WINDOWS:
            data, rate = sf.read(path, start=round(start * info.samplerate),
                                 stop=round(end * info.samplerate), dtype="int16")
            tag = f"{start:g}-{end:g}".replace(".", "p")
            sf.write(listening / f"{tag}_{label}.wav", data, rate, subtype="PCM_16")


async def main() -> None:
    load_all()
    OUT.mkdir(parents=True, exist_ok=True)
    original = OUT / "original.wav"
    if not original.exists():
        shutil.copyfile(PROJECT / "audio/original.wav", original)
    clips("original")
    summary = {}
    for name in SEPARATORS:
        record = await separate(name, original)
        dialogue = await transcribe(OUT / name / "vocals.wav", OUT / name / "asr_dialogue.json")
        speakers = await diarize(OUT / name / "vocals.wav", dialogue,
                                 OUT / name / "ecapa.json")
        leaked = await transcribe(OUT / name / "background.wav",
                                  OUT / name / "asr_background.json")
        clips(name)
        summary[name] = {
            "separation_seconds": record["seconds"],
            "dialogue_segments": len(dialogue),
            "dialogue_seconds": round(sum(s["end"] - s["start"] for s in dialogue), 1),
            "dialogue_chars": sum(len(s["text"]) for s in dialogue),
            "speakers": speakers["speakers"],
            "lines_per_speaker": speakers["lines_per_speaker"],
            "raw_clusters": speakers["raw_clusters"],
            "lines_in_small_raw_clusters": speakers["lines_in_small_raw_clusters"],
            "background_asr_segments": len(leaked),
            "background_asr_chars": sum(len(s["text"]) for s in leaked),
        }
        log(f"{name}: {json.dumps(summary[name], ensure_ascii=False)}")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
