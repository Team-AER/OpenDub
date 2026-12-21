"""G6 pack: multimodal reviewers on an injected-defect set (wrong speaker, off-sync, clipping,
untranslated line), built with numpy + ffmpeg from FLEURS (parallel across languages), a
speaker-labelled corpus for the voice-identity classes, and, for off-sync, the user's
talking-face clips.

Each item is one dubbed line: inputs {audio: the take, ref_audio?: a clip of the intended voice,
text: the target-language line, src_text: the source line, video?: the take in picture}.
refs.defects lists the injected defects ([] = clean); refs.has_ref says whether a voice
reference exists (the wrong_speaker question is only scored when it does); refs.weight balances
the classes so the weighted mean of per-item correctness is the macro recall over {clean, each
defect}. meta.evidence = controlled_alteration (labels by construction).

Speaker identity: FLEURS has no speaker ids, and a shared sentence id or gender never
establishes who is speaking. A voice reference is therefore always a *different take* of the
*same speaker id*, or (wrong_speaker) a take of a *different speaker id*, and both come only
from rows that carry a real speaker id: ``speaker_dir=<root/<speaker id>/<utt>.wav|flac (+
transcripts.tsv)>`` in the pack language (e.g. a licensed multi-speaker corpus). Without it
wrong_speaker is skipped (the reason is logged and written to LICENSE.md) and FLEURS items carry
no reference — never a slice of the take itself, which would make "same voice" trivially
detectable.

- clean: an unaltered take (FLEURS reading, or a speaker-corpus take with a same-speaker
  reference from another of that speaker's takes).
- wrong_speaker (speaker ids only): the take, ref_audio = the first 3 s of a take by a
  *different* speaker id (half the cases the same gender when genders are known).
- clipping: the take boosted +18 dB and hard-clipped at half scale (same-speaker reference when
  the row has a speaker id and a second take).
- untranslated (FLEURS): the source-language FLEURS reading of the *same* FLoRes sentence (so
  the content is right but the language is not), with the target-language text as the intended
  line; no voice reference (the source reader's identity is unknown).
- off_sync (needs ``video_src``): a talking-face clip with its audio shifted ±240–400 ms; clean
  video items (0 ms) are added in equal number so the picture itself is not a tell. No voice
  reference (the only one available would be the clip's own audio).
"""
from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

from ..packs import pack_dir
from . import builder
from ._gcommon import (
    SR,
    class_weights,
    cut_clip,
    fleurs_extract,
    fleurs_rows,
    hard_clip,
    media_duration,
    merge_pack,
    mux,
    read_audio,
    shift_audio,
    speaker_corpus,
    write_audio,
)
from .g5_offsets import VIDEO_EXT

SOURCE_LANG = {"en": "ja", "hi": "en", "ja": "en"}
LICENSE = """# G6 injected-defect pack ({lang})

Audio: FLEURS test ({lang} takes, {src} source lines), https://huggingface.co/datasets/google/fleurs,
CC BY 4.0. Speaker-labelled takes: {speakers}. Video: {video}.
Defects injected with numpy/ffmpeg: {counts}.{skipped}
Labels by construction (refs.defects; meta.evidence controlled_alteration). Voice references are
other takes of the same speaker id (or of a different id for wrong_speaker), never the take.
Groups: FLoRes sentence id (speaker-corpus items: speaker id; video items: source clip).
"""


def _item(uid: str, group: str, take: str, ref: str | None, text: str, src_text: str,
          defects: list[str], **extra) -> dict:
    inputs = {"audio": take, "text": text, "src_text": src_text}
    if ref:
        inputs["ref_audio"] = ref
    if extra.get("video"):
        inputs["video"] = extra.pop("video")
    return {"id": uid, "group": group, "split": "test", "inputs": inputs,
            "refs": {"defects": defects, "has_video": "video" in inputs, "has_ref": bool(ref)},
            "meta": {"evidence": "controlled_alteration",
                     **{k: v for k, v in extra.items() if v is not None}}}


def audio_items(tgt: list[dict], src_by_sid: dict[str, dict], tgt_dir: Path, src_dir: Path,
                out: Path, n: int, seed: int = 0, log: Callable[[str], None] = print,
                skipped: dict[str, str] | None = None) -> list[dict]:
    """Clean / wrong_speaker / clipping / untranslated items.

    Rows: ``{file, text, sid?, gender?, speaker?, uid?}`` (``file`` relative to ``tgt_dir`` or
    absolute). Rows with a ``speaker`` id rotate over clean / wrong_speaker / clipping with
    voice references from other takes; rows without one rotate over clean / clipping /
    untranslated with no reference (see the module docstring). Both pools are interleaved so
    neither crowds the other out. A defect that no row can support is not generated: the
    reason is logged and, when ``skipped`` is given, recorded there as {defect: reason}."""
    rng = random.Random(seed)
    by_spk: dict[str, list[dict]] = {}
    for r in tgt:
        if r.get("speaker"):
            by_spk.setdefault(str(r["speaker"]), []).append(r)
    spk_rows = [r for r in tgt if r.get("speaker")]
    plain = [r for r in tgt if not r.get("speaker")]
    rng.shuffle(spk_rows)
    rng.shuffle(plain)
    skipped = {} if skipped is None else skipped
    if len(by_spk) < 2:
        skipped["wrong_speaker"] = (
            ("only one speaker id among the takes" if by_spk else
             "no take carries a speaker id (FLEURS has none)")
            + "; pass speaker_dir=<root/<speaker>/<utt>.wav> with ≥ 2 real speaker ids")
    if not any(r.get("sid") in src_by_sid for r in plain):
        skipped["untranslated"] = "no take has a parallel source-language reading"
    for k, why in skipped.items():
        log(f"g6_defects: {k} not generated — {why}")
    spk_kinds = ["clean", "clipping"] + ([] if "wrong_speaker" in skipped else ["wrong_speaker"])
    plain_kinds = ["clean", "clipping"] + ([] if "untranslated" in skipped else ["untranslated"])
    order: list[dict] = []
    for k in range(max(len(spk_rows), len(plain))):
        order += spk_rows[k:k + 1] + plain[k:k + 1]
    heads: dict[str, str] = {}

    def head(path: Path, uid: str) -> str:
        if uid not in heads:
            heads[uid] = str(write_audio(out / "ref" / f"{uid}_head.wav",
                                         read_audio(path)[: 3 * SR]))
        return heads[uid]

    def uid_of(r: dict) -> str:
        return str(r.get("uid") or Path(r["file"]).stem)

    items: list[dict] = []
    turn = {"spk": 0, "plain": 0}
    for r in order:
        if len(items) >= n:
            break
        spk = str(r["speaker"]) if r.get("speaker") else None
        pool = "spk" if spk else "plain"
        kinds = spk_kinds if spk else plain_kinds
        kind = kinds[turn[pool] % len(kinds)]
        if kind == "untranslated" and r.get("sid") not in src_by_sid:
            kind = "clean" if turn[pool] % 2 == 0 else "clipping"
        turn[pool] += 1
        x = read_audio(tgt_dir / r["file"])
        uid = uid_of(r)
        take: Path = tgt_dir / r["file"]
        ref = ref_spk = None
        text = r.get("text") or ""
        src_text = src_by_sid[r["sid"]]["text"] if r.get("sid") in src_by_sid else ""
        if spk and kind == "wrong_speaker":
            gender = r.get("gender")
            same_gender = len(items) % 8 < 4
            others = [o for o in spk_rows if str(o["speaker"]) != spk]
            if gender:
                matched = [o for o in others if (o.get("gender") == gender) == same_gender]
                others = matched or others
            o = rng.choice(others)
            ref, ref_spk = head(tgt_dir / o["file"], uid_of(o)), str(o["speaker"])
        elif spk:
            mates = [o for o in by_spk[spk] if o["file"] != r["file"]]
            if mates:
                o = rng.choice(mates)
                ref, ref_spk = head(tgt_dir / o["file"], uid_of(o)), spk
        # Every take lives inside the pack (relative paths; the pack can move) and
        # ``duration_s`` is the length of the audio the judge actually receives.
        if kind == "clipping":
            take = write_audio(out / "audio" / f"{uid}_clipped.wav", hard_clip(x))
        elif kind == "untranslated":
            x = read_audio(src_dir / src_by_sid[r["sid"]]["file"])
            take = write_audio(out / "audio" / f"{uid}_untranslated.wav", x)
        else:
            take = write_audio(out / "audio" / f"{uid}_clean.wav", x)
        items.append(_item(f"g6-{kind}-{uid}", spk or str(r.get("sid") or uid), str(take), ref,
                           text, src_text, [] if kind == "clean" else [kind], kind=kind,
                           duration_s=round(len(x) / SR, 3), speaker=spk, ref_speaker=ref_spk,
                           ref_kind=None if ref is None else
                           ("other_speaker" if kind == "wrong_speaker" else
                            "same_speaker_other_take")))
    return items


def video_items(clips: list[Path], out: Path, n: int, seed: int = 0, clip_s: float = 6.0
                ) -> list[dict]:
    """Off-sync and clean video items from talking-face clips (half each)."""
    rng = random.Random(seed)
    items, used = [], 0
    for v in clips:
        if used >= n:
            break
        if media_duration(v) < clip_s + 0.5:
            continue
        cid = f"vid{used:03d}"
        video, wav = out / "src" / f"{cid}.mp4", out / "src" / f"{cid}.wav"
        cut_clip(v, video, wav, 0.5, clip_s)
        x = read_audio(wav)
        off = 0 if used % 2 == 0 else rng.choice([-1, 1]) * rng.randrange(240, 401, 40)
        shifted = write_audio(out / "audio" / f"{cid}_off{off:+d}.wav", shift_audio(x, off))
        muxed = mux(video, shifted, out / "video" / f"{cid}_off{off:+d}.mp4")
        items.append(_item(f"g6-video-{cid}", cid, str(shifted), None, "", "",
                           ["off_sync"] if off else [], video=str(muxed),
                           kind="off_sync" if off else "clean_video", offset_ms=off))
        used += 1
    return items


def add_weights(items: list[dict]) -> list[dict]:
    labels = [(it["refs"]["defects"] or ["clean"])[0] for it in items]
    w = class_weights(labels)
    for it, lab in zip(items, labels):
        it["refs"]["weight"] = round(w[lab], 6)
    return items


@builder("g6_defects", capabilities=["G6"], langs=["en", "hi", "ja"],
         license="CC BY 4.0 (FLEURS) + user corpora/clips")
def g6_defects(lang: str, n: int | None = 200, seed: int = 0, src_lang: str | None = None,
               video_src: str | None = None, n_video: int = 40,
               speaker_dir: str | None = None) -> Path:
    """G6 pack: FLEURS lines with injected clipping / untranslated defects, wrong-speaker items
    from a speaker-labelled corpus (``speaker_dir``), plus off-sync talking-face clips when
    ``video_src`` is given."""
    src_lang = src_lang or SOURCE_LANG[lang]
    tgt, src = fleurs_rows(lang), fleurs_rows(src_lang)
    src_by_sid: dict[str, dict] = {}
    for s in src:
        src_by_sid.setdefault(s["sid"], s)
    rng = random.Random(seed)
    tgt = [r for r in tgt if r["sid"] in src_by_sid]
    rng.shuffle(tgt)
    tgt = tgt[: (n or 200) * 2]
    tgt_dir = fleurs_extract(lang, {r["file"] for r in tgt})
    src_dir = fleurs_extract(src_lang, {src_by_sid[r["sid"]]["file"] for r in tgt})
    speakers_note = ("none — wrong_speaker not covered and FLEURS items carry no voice "
                     "reference (pass speaker_dir=)")
    if speaker_dir:
        spk_rows = speaker_corpus(speaker_dir)
        tgt = tgt + spk_rows
        speakers_note = (f"user-supplied {lang} corpus {speaker_dir} "
                         f"({len({r['speaker'] for r in spk_rows})} speaker ids, "
                         f"{len(spk_rows)} takes; its own terms apply)")
    out = pack_dir("G6", lang)
    skipped: dict[str, str] = {}
    items = audio_items(tgt, src_by_sid, tgt_dir, src_dir, out, n or 200, seed,
                        skipped=skipped)
    video_note = "none (off_sync not covered: pass video_src=)"
    if video_src:
        folder = Path(video_src).expanduser()
        clips = sorted(p for p in folder.glob("**/*") if p.suffix.lower() in VIDEO_EXT)
        items += video_items(clips, out, n_video, seed)
        video_note = f"user-supplied talking-face clips from {folder}"
    add_weights(items)
    counts: dict[str, int] = {}
    for it in items:
        k = (it["refs"]["defects"] or ["clean"])[0]
        counts[k] = counts.get(k, 0) + 1
        for key, val in it["inputs"].items():  # media written under the pack: relative paths
            if isinstance(val, str) and Path(val).is_absolute() and Path(val).is_relative_to(out):
                it["inputs"][key] = str(Path(val).relative_to(out))
    return merge_pack("G6", lang, items, "defects", LICENSE.format(
        lang=lang, src=src_lang, video=video_note, speakers=speakers_note,
        counts=", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
        skipped="".join(f"\nNot generated: {k} — {why}." for k, why in sorted(skipped.items()))))
