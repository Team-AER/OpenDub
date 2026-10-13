"""Build real-recording dialogue/song evaluation inputs without any inference.

Run from the repository root with server/.venv/bin/python. Downloads only the official
MUSDB seven-second STEMS sample archive; no Hugging Face or inference APIs are used.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "server"))

from app.media import ffmpeg  # noqa: E402

BASE = Path(__file__).resolve().parent / "inputs"
BENCH = ROOT / "data/benchmarks"
RATE = 48000
# The upstream archive is labelled "7-STEMS" but these containers have 6.800s duration.
SECONDS = 6.8
ARCHIVE_URL = (
    "https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/"
    "MUSDB18-7-STEMS.zip"
)
ARCHIVE_SHA256 = "365f66acffc57282e474a4c24b32afec3678258c50b8d45646ac849b0a287df3"
SPEECH_URLS = {
    "weekly_address_20161231": "https://obamawhitehouse.archives.gov/videos/2016/December/"
                               "20161231_Weekly_Address_HD.mp4",
    "weekly_address_20160702": "https://obamawhitehouse.archives.gov/videos/2016/July/"
                               "20160702_Weekly_Address_w_B_roll_HD.mp4",
}
# Preserve the selected existing reference sentences so reproducing this fixture does not
# depend on unrelated, uncommitted benchmark JSONL files. Timing provenance is in the manifest.
SPEECH_ROWS = {
    "weekly_address_20161231": [dict(
        start=13.54, end=19.2,
        text="Just 8 years ago, as I prepared to take office, our economy teetered on the "
             "brink of depression.",
    )],
    "weekly_address_20160702": [dict(
        start=3.74, end=9.86,
        text="On Monday, Michelle, Malia, Sasha, and I will celebrate the Fourth just like "
             "most of you: in the backyard.",
    )],
}
SONGS = [
    ("cristina_vane_so_easy", "Cristina Vane - So Easy", "weekly_address_20161231", 13.0),
    ("louis_cressy_good_time", "Louis Cressy Band - Good Time", "weekly_address_20160702", 3.3),
]


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def local_path(recorded: str | Path) -> Path:
    """Resolve archived absolute paths against this checkout without changing run records."""
    path = Path(recorded)
    parts = path.parts
    for i in range(len(parts) - 2):
        if parts[i:i + 3] == ("data", "evals", BASE.parent.name):
            return BASE.parent.joinpath(*parts[i + 3:])
    return path if path.is_absolute() else ROOT / path


def local_case(value: dict) -> dict:
    """Copy path-bearing inputs only; leave their recorded provenance untouched."""
    return {**value, "source": str(local_path(value["source"])),
            "refs": {key: str(local_path(path)) for key, path in value["refs"].items()}}


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def write_audio(path: Path, data: np.ndarray) -> None:
    # IEEE float avoids independent PCM quantization breaking source = dialogue + background.
    sf.write(path, data, RATE, subtype="FLOAT")


def rms(data: np.ndarray) -> float:
    return float(np.sqrt(np.mean(data ** 2)))


def overlap_windows(speech: np.ndarray, singing: np.ndarray) -> list[dict]:
    """20 ms blocks where both isolated sources exceed -35 dB of their own peak RMS."""
    frame = RATE // 50
    n = len(speech) // frame
    energies = [np.sqrt(np.mean(x[:n * frame].reshape(n, frame, 2) ** 2, axis=(1, 2)))
                for x in (speech, singing)]
    mask = np.logical_and(*(x > x.max() * 10 ** (-35 / 20) for x in energies))
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [dict(start=round(s / 50, 3), end=round(e / 50, 3))
            for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def case(name: str, kind: str, directory: Path, duration: float, refs: dict,
         provenance: dict) -> dict:
    source = directory / "source.wav"
    return dict(name=name, kind=kind, source=str(source), duration_s=duration,
                refs={k: str(v) for k, v in refs.items()}, provenance=provenance,
                sha256={"source": sha256(source), **{k: sha256(v) for k, v in refs.items()}})


async def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    cases = []
    protocol = {
        "sample_rate": RATE, "channels": 2, "output_encoding": "IEEE float32 WAV",
        "construction": "Source is exact sum of independently recorded dialogue and song stems; "
                        "no model-derived or synthesized ground truth. Resample all to 48 kHz.",
        "music": "MUSDB18 seven-second TEST excerpt release (actual containers 6.8s), "
                 "streams 1+2+3+4 sum to background; stream 4 is singing reference. "
                 "Do not use separately AAC-encoded mixture stream.",
        "dialogue": "Two clean speech recordings of Barack Obama from existing benchmark sources, "
                    "including source recording noise. They are the same speaker on two dates.",
        "ratios": "20*log10(RMS(dialogue)/RMS(full song)) = -6, 0, +6 dB across all stereo samples. "
                  "Set dialogue gain, then apply one common gain to source and every reference "
                  "so mixture peak is 0.95. No independent per-stem normalization.",
        "overlap": "Reference-energy mask, not human annotation: nonoverlapping 20 ms frames "
                   "where dialogue AND isolated singing RMS exceed -35 dB relative to each "
                   "stem's maximum frame RMS. No VAD, ASR, or learned model is run.",
        "speech_text": "Existing official human transcripts. Existing sentence timestamps were "
                       "previously aligned with ASR, not newly inferred or human verified. "
                       "Each selected excerpt contains one complete transcript sentence.",
        "song_only": "Zero dialogue reference and no overlap reference. Score background "
                     "preservation and unwanted extracted-foreground energy; overlap SDR is undefined.",
        "anime": "Original mixed scenes for manual comparison only. No independent ground truth; "
                 "song-region hints are NOT used as speech/singing-overlap truth.",
        "limitations": ["Two songs and one English male speaker do not establish Japanese anime "
                        "generalization.", "AAC-origin stems and source videos are not lossless "
                        "original recordings; generated WAV references are lossless copies of "
                        "decoded signals.", "No listening-based quality claim is made by this script.",
                        "MUSDB material has dataset-specific academic-use terms; local evaluation "
                        "artifacts are not licensed for general redistribution by this script."],
    }

    def save_manifest() -> None:
        dump(BASE / "manifest.json", {"protocol": protocol, "cases": cases,
                                       "total_duration_s": sum(x["duration_s"] for x in cases)})

    for name, start, end in (("anime_heroine_43p5_51p5", 43.5, 51.5),
                             ("anime_heroine_65_77", 65.0, 77.0)):
        directory = BASE / name
        directory.mkdir(exist_ok=True)
        source = BENCH / "heroine_tarumono_pv/source.mp4"
        await ffmpeg.slice_audio(source, directory / "source.wav", start, end)
        provenance = dict(original_path=str(source), original_sha256=sha256(source),
                          source_document=str(source.parent / "SOURCE.md"),
                          source_url="https://www.youtube.com/watch?v=6EcRLo7zTNo",
                          interval_seconds=[start, end], source_original_trim_offset=8.5,
                          license="CC BY 3.0 (see existing source document)",
                          attribution="TVアニメ「ヒロインたるもの！」第2弾PV © HoneyWorks / "
                                      "ヒロインたるもの！製作委員会, via HoneyWorks OFFICIAL",
                          references="None; original mixed scene only")
        cases.append(case(name, "original_anime", directory, end - start, {}, provenance))
    save_manifest()
    print(f"Anime inputs ready: {BASE / 'manifest.json'}", flush=True)

    downloads = BASE / "downloads"
    downloads.mkdir(exist_ok=True)
    archive = downloads / "MUSDB18-7-STEMS.zip"
    if not archive.exists():
        await asyncio.to_thread(urllib.request.urlretrieve, ARCHIVE_URL, archive)
    archive_hash = sha256(archive)
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError("Downloaded archive does not match the recorded evaluation release")
    with zipfile.ZipFile(archive) as z:
        for song_id, song_title, speech_id, speech_start in SONGS:
            member = f"test/{song_title}.stem.mp4"
            stem_file = downloads / f"{song_id}.stem.mp4"
            stem_file.write_bytes(z.read(member))
            stems = []
            for stream in range(1, 5):
                decoded = downloads / f"{song_id}_stream{stream}.wav"
                await ffmpeg._ffmpeg("-i", str(stem_file), "-map", f"0:a:{stream}",
                                     "-t", str(SECONDS), "-ar", str(RATE), "-ac", "2",
                                     "-c:a", "pcm_f32le", str(decoded))
                data, rate = sf.read(decoded, always_2d=True, dtype="float64")
                if rate != RATE or len(data) != RATE * SECONDS:
                    raise ValueError(f"Unexpected stem shape: {decoded} {data.shape} {rate}")
                stems.append(data)
            song = sum(stems)
            singing = stems[3]
            speech_source = BENCH / speech_id / "source.mp4"
            speech_path = downloads / f"{speech_id}_excerpt.wav"
            await ffmpeg.slice_audio(speech_source, speech_path, speech_start,
                                     speech_start + SECONDS)
            speech, rate = sf.read(speech_path, always_2d=True, dtype="float64")
            if rate != RATE or len(speech) != len(song):
                raise ValueError("Speech and music must be exactly aligned and equal length")
            original_rows = SPEECH_ROWS[speech_id]
            text_rows = [dict(start=round(row["start"] - speech_start, 3),
                              end=round(row["end"] - speech_start, 3), text=row["text"])
                         for row in original_rows
                         if speech_start <= row["start"] < row["end"] <= speech_start + SECONDS]
            if len(text_rows) != 1:
                raise ValueError("Expected exactly one complete official transcript sentence")
            provenance = {
                "song_title": song_title, "song_archive_url": ARCHIVE_URL,
                "song_archive_sha256": archive_hash, "song_archive_member": member,
                "song_stems_sha256": sha256(stem_file), "song_excerpt_seconds": [0, SECONDS],
                "song_subset": "MUSDB18 test", "song_license_url":
                    "https://sigsep.github.io/datasets/musdb.html",
                "song_tracklist_url": "https://raw.githubusercontent.com/sigsep/website/master/"
                                      "content/datasets/assets/tracklist.csv",
                "song_tracklist_terms": "DSD; Restricted (per upstream tracklist)",
                "song_original_recording_offset": "Chosen by upstream 7s excerpt release; "
                                                   "not inferred from the full track",
                "singing_ground_truth": "Recorded dataset vocal source (stream 4), no separation",
                "speech_source_path": str(speech_source),
                "speech_source_url": SPEECH_URLS[speech_id],
                "speech_source_sha256": sha256(speech_source),
                "speech_source_document": str(speech_source.parent / "SOURCE.md"),
                "speech_source_interval_seconds": [speech_start, speech_start + SECONDS],
                "speech_original_trim_offset_seconds": 10,
                "speech_attribution": "The White House (Obama administration), via National Archives",
                "speech_license": "Public domain (see existing source document)",
                "construction": "Decoded recorded song stems summed in float64; source=dialogue+song; "
                                "shared final gain; serialized as float32 WAV",
            }
            for ratio_db in (-6, 0, 6):
                name = f"{song_id}_speech_{ratio_db:+d}db".replace("+", "plus").replace("-", "minus")
                directory = BASE / name
                directory.mkdir(exist_ok=True)
                speech_gain = rms(song) / rms(speech) * 10 ** (ratio_db / 20)
                raw_dialogue = speech * speech_gain
                common_gain = 0.95 / float(np.max(np.abs(raw_dialogue + song)))
                dialogue, background, vocals = [x * common_gain for x in
                                                (raw_dialogue, song, singing)]
                refs = {}
                for key, data in (("dialogue", dialogue), ("background", background),
                                  ("singing", vocals)):
                    refs[key] = directory / f"ref_{key}.wav"
                    write_audio(refs[key], data)
                write_audio(directory / "source.wav", dialogue + background)
                spans = overlap_windows(dialogue, vocals)
                refs["overlap"] = directory / "ref_overlap.jsonl"
                refs["speech"] = directory / "ref_speech.jsonl"
                jsonl(refs["overlap"], spans)
                jsonl(refs["speech"], text_rows)
                details = {**provenance, "dialogue_song_ratio_db": ratio_db,
                           "raw_speech_gain": speech_gain, "shared_gain": common_gain,
                           "overlap_seconds": sum(row["end"] - row["start"] for row in spans)}
                cases.append(case(name, "controlled_overlap", directory, SECONDS, refs, details))
            directory = BASE / f"{song_id}_song_only"
            directory.mkdir(exist_ok=True)
            common_gain = 0.95 / float(np.max(np.abs(song)))
            refs = {}
            for key, data in (("dialogue", np.zeros_like(song)), ("background", song * common_gain),
                              ("singing", singing * common_gain)):
                refs[key] = directory / f"ref_{key}.wav"
                write_audio(refs[key], data)
            write_audio(directory / "source.wav", song * common_gain)
            cases.append(case(directory.name, "song_only", directory, SECONDS, refs,
                              {**provenance, "speech_source_interval_seconds": None,
                               "speech_present": False, "shared_gain": common_gain}))
            save_manifest()
            print(f"Prepared {song_title}: three overlap ratios + song-only control", flush=True)
    save_manifest()
    print(f"Ready: {len(cases)} cases, {sum(x['duration_s'] for x in cases)} seconds", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
