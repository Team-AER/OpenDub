"""Dataset preparation and validation. Preparation never invokes an inference API."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Iterable

from .schema import PATH_KEYS, DatasetSpec, Example, atomic_json, digest, file_hash

REQUIRED = {
    "text": ({"text"}, {"text"}),
    "asr": ({"audio"}, {"text"}),
    "translation": ({"text"}, {"text"}),
    "tts": ({"text"}, set()),
    "separation": ({"audio"}, {"audio"}),
    "diarization": ({"audio"}, {"segments"}),
    "detection": ({"audio", "duration"}, {"spans"}),
    "alignment": ({"audio", "text"}, {"words"}),
    "classification": (set(), {"label"}),
    "regression": (set(), {"score"}),
    "verification": ({"audio", "reference_audio"}, {"same_speaker"}),
    "enhancement": ({"audio"}, {"audio"}),
    "ocr": ({"image"}, {"text"}),
    "boundary": (set(), {"boundaries"}),
    "lipsync": ({"video", "audio"}, set()),
    "video": ({"video"}, set()),
    "watermark": ({"audio"}, {"bits"}),
    "pipeline": ({"video"}, set()),
}


def _paths(value: Any, parent: Path) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, child in value.items():
            if key in PATH_KEYS and isinstance(child, str):
                path = Path(child).expanduser()
                path = path if path.is_absolute() else parent / path
                if not path.is_file():
                    raise ValueError(f"missing media: {path}")
                out[key] = str(path.resolve())
            else:
                out[key] = _paths(child, parent)
        return out
    if isinstance(value, list):
        return [_paths(child, parent) for child in value]
    return value


def media_hashes(value: Any) -> dict[str, str]:
    out = {}
    if isinstance(value, dict):
        for key, child in value.items():
            if key in PATH_KEYS and isinstance(child, str):
                out[child] = file_hash(Path(child))
            else:
                out.update(media_hashes(child))
    elif isinstance(value, list):
        for child in value:
            out.update(media_hashes(child))
    return out


def read_examples(path: Path, task: str) -> list[Example]:
    examples = []
    seen: set[str] = set()
    required_inputs, required_refs = REQUIRED[task]
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = Example.model_validate(_paths(json.loads(line), path.parent))
            if not row.id or row.id in seen:
                raise ValueError(f"empty or duplicate example ID: {row.id}")
            for label, required, actual in [("inputs", required_inputs, row.inputs),
                                             ("references", required_refs, row.references)]:
                if task == "separation" and label == "references" and "dialogue" in actual:
                    required = {"dialogue"}
                if not required <= actual.keys():
                    raise ValueError(f"missing {label}: {sorted(required - actual.keys())}")
            if "duration" in row.inputs and row.inputs["duration"] <= 0:
                raise ValueError("duration must be positive")
            seen.add(row.id)
            examples.append(row)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not examples:
        raise ValueError(f"empty dataset: {path}")
    return examples


def select_examples(rows: list[Example], limit: int | None, seed: int) -> list[Example]:
    """Stable round-robin across languages and conditions; independent of model eligibility."""
    strata: dict[tuple, list[Example]] = {}
    for row in rows:
        key = (row.source_lang, row.target_lang, tuple(sorted(row.tags)))
        strata.setdefault(key, []).append(row)
    for bucket in strata.values():
        bucket.sort(key=lambda row: digest([seed, row.id]))
    out = []
    while strata and (limit is None or len(out) < limit):
        for key in sorted(list(strata)):
            out.append(strata[key].pop(0))
            if not strata[key]:
                del strata[key]
            if limit is not None and len(out) >= limit:
                break
    return out


def write_dataset(rows: Iterable[dict], dest: Path, spec: DatasetSpec) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "examples.jsonl"
    if path.exists():
        raise ValueError(f"dataset already exists: {path}; use a new versioned directory")
    tmp = dest / "examples.jsonl.tmp"
    with tmp.open("w") as stream:
        for raw in rows:
            row = Example.model_validate(raw)
            stream.write(row.model_dump_json() + "\n")
    tmp.replace(path)
    spec = spec.model_copy(update={"path": str(path.resolve())})
    atomic_json(dest / "dataset.json", spec.model_dump())
    return path


def librispeech_rows(root: Path, language: str = "en") -> Iterable[dict]:
    """Read an already extracted official LibriSpeech split, including all chapters."""
    transcripts = sorted(root.rglob("*.trans.txt"))
    if not transcripts:
        raise ValueError(f"no LibriSpeech .trans.txt files in {root}")
    for transcript in transcripts:
        for line in transcript.read_text().splitlines():
            uid, text = line.split(" ", 1)
            audio = transcript.parent / f"{uid}.flac"
            if not audio.is_file():
                raise ValueError(f"missing {audio}")
            yield {"id": uid, "source_lang": language, "group": uid.split("-")[0],
                   "inputs": {"audio": str(audio.resolve())}, "references": {"text": text}}


def parallel_rows(source: Path, target: Path, source_lang: str, target_lang: str):
    a, b = source.read_text().splitlines(), target.read_text().splitlines()
    if len(a) != len(b) or not a:
        raise ValueError("parallel files must have the same nonzero number of lines")
    for i, (src, ref) in enumerate(zip(a, b)):
        if not src.strip() or not ref.strip():
            raise ValueError(f"empty parallel sentence at line {i + 1}")
        yield {"id": str(i + 1), "source_lang": source_lang, "target_lang": target_lang,
               "inputs": {"text": src}, "references": {"text": ref}}


def musdb_rows(root: Path):
    """MUSDB18-HQ test directory; no truncated/resampled reference stems."""
    tracks = sorted(root.glob("*/mixture.wav"))
    if not tracks:
        raise ValueError(f"no MUSDB18-HQ tracks in {root}")
    for mix in tracks:
        vocals = mix.parent / "vocals.wav"
        if not vocals.is_file():
            raise ValueError(f"missing {vocals}")
        yield {"id": mix.parent.name, "group": mix.parent.name, "tags": ["music"],
               "inputs": {"audio": str(mix.resolve())},
               "references": {"audio": str(vocals.resolve())}}


def rttm_rows(root: Path, rttm: Path, language: str):
    """Import RTTM references and corresponding <recording>.wav files."""
    import soundfile as sf

    recordings: dict[str, list[dict]] = {}
    for line in rttm.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 9 or fields[0] != "SPEAKER":
            raise ValueError(f"invalid RTTM row: {line}")
        start, duration = float(fields[3]), float(fields[4])
        recordings.setdefault(fields[1], []).append(
            {"start": start, "end": start + duration, "speaker": fields[7]})
    for uid, segments in recordings.items():
        path = (root / f"{uid}.wav").resolve()
        info = sf.info(path)
        yield {"id": uid, "group": uid, "source_lang": language,
               "inputs": {"audio": str(path), "duration": info.duration},
               "references": {"segments": segments}}


def hf_asr_rows(repo: str, config: str | None, revision: str, split: str, dest: Path,
                language: str, text_column: str, audio_column: str, speaker_column: str | None,
                limit: int | None):
    """Export pinned Hub audio without the torchcodec decoder or remote dataset scripts."""
    import soundfile as sf
    from datasets import Audio, load_dataset

    ds = load_dataset(repo, name=config, revision=revision, split=split, streaming=True)
    ds = ds.cast_column(audio_column, Audio(decode=False))
    media = dest / "audio"
    media.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        raw = row[audio_column]
        src = io.BytesIO(raw["bytes"]) if raw.get("bytes") is not None else raw["path"]
        samples, sr = sf.read(src, always_2d=True)
        path = media / f"{i:08d}.wav"
        sf.write(path, samples, sr, subtype="PCM_16")
        yield {"id": str(row.get("id", i)), "source_lang": language,
               "group": str(row.get(speaker_column, "")) if speaker_column else "",
               "inputs": {"audio": str(path.resolve()), "duration": len(samples) / sr},
               "references": {"text": str(row[text_column])}}


def synthetic_mixtures(speech: Path, backgrounds: Path, dest: Path, snrs: list[float], seed: int):
    """Reproducible, clean-reference speech mixtures; preserve the input sample rate."""
    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(seed)
    voices = sorted(p for p in speech.rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    beds = sorted(p for p in backgrounds.rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    if not voices or not beds:
        raise ValueError("mixtures need nonempty speech and background directories")
    media = dest / "audio"
    media.mkdir(parents=True, exist_ok=True)
    for i, voice in enumerate(voices):
        clean, sr = sf.read(voice, always_2d=True)
        clean = clean.mean(axis=1)
        bed, br = sf.read(beds[int(rng.integers(len(beds)))], always_2d=True)
        bed = bed.mean(axis=1)
        if br != sr:
            raise ValueError("resample mixture source pools to the same rate before preparing")
        if not len(clean) or not len(bed) or np.mean(clean ** 2) < 1e-12:
            raise ValueError(f"empty/silent mixture source: {voice}")
        bed = np.resize(bed, len(clean))
        if np.mean(bed ** 2) < 1e-12:
            raise ValueError("silent background source")
        for snr in snrs:
            gain = np.sqrt(np.mean(clean ** 2) / np.mean(bed ** 2)) / 10 ** (snr / 20)
            mix = clean + gain * bed
            scale = 0.95 / max(0.95, float(np.max(np.abs(mix))), float(np.max(np.abs(clean))))
            uid = f"{i:06d}-{snr:g}db"
            wav, ref = media / f"{uid}.wav", media / f"{uid}-clean.wav"
            sf.write(wav, mix * scale, sr, subtype="FLOAT")
            sf.write(ref, clean * scale, sr, subtype="FLOAT")
            yield {"id": uid, "group": str(voice.resolve()), "tags": [f"snr_{snr:g}"],
                   "inputs": {"audio": str(wav.resolve()), "duration": len(clean) / sr},
                   "references": {"audio": str(ref.resolve())}}
