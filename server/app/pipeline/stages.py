"""Pipeline stage implementations.

One ``async def run_<stage>(project, job, progress) -> str`` per stage. Each mutates the in-memory
``Project`` (the orchestrator persists + publishes it around stage boundaries), reads/writes media
files strictly through ``app.media.ffmpeg`` / ``app.media.waveform`` / ``app.pipeline.audio``, and
reports progress 0..1 through the given callback. Stages raise:

- ``StageError``  — clear, user-facing failure message; the orchestrator marks the stage ``error``.
- ``StageSkipped`` — the stage intentionally did nothing; marked ``skipped``.
"""
from __future__ import annotations

import asyncio
import re
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

from .. import config, store
from ..jobs import engine
from ..media import ffmpeg, waveform
from ..models import (
    SPEAKER_PALETTE,
    ASRSegment,
    Job,
    Project,
    ProviderKind,
    Segment,
    SongRegion,
    SongSegmentInput,
    Speaker,
    StageKey,
    Take,
    TranslationRequest,
    TTSRequest,
)
from ..providers.base import (
    ASRProvider,
    DiarizationProvider,
    LipSyncProvider,
    ProgressFn,
    Provider,
    SeparationProvider,
    SongDetectionProvider,
    TranslationProvider,
    TTSProvider,
    get_provider_class,
)
from . import audio as audio_utils
from . import glossary as glossary_utils
from . import prosody
from .subtitle_mapping import apply_subtitles, skip_translation, validate_subtitle_duration

StageRunner = Callable[[Project, Job, ProgressFn], Awaitable[str]]

_P = TypeVar("_P", bound=Provider)

# speaker reference construction (transcribe stage)
_REF_MIN_SEGMENT = 1.0  # only use segments at least this long (seconds)
_REF_MAX_TOTAL = 30.0  # total reference length cap (seconds)
_REF_PAD = 0.05  # padding around each slice (seconds)

_MIN_SLOT = 0.01  # segments shorter than this are considered degenerate
_RUN_ON_GAP = 0.1  # a take running past its slot stops this long before the next line (seconds)

# style reference (synthesize stage): the clip of the line itself that conditions its delivery
_STYLE_REF_MIN = 1.5  # seconds a zero-shot TTS needs before it accepts the clip as a reference
_STYLE_REF_MAX = 6.0  # never grow it beyond this
_STYLE_REF_GAP = 1.0  # a neighbouring line further away than this isn't the same moment


class StageError(RuntimeError):
    """A stage failed with a clear, user-facing message."""


class StageSkipped(Exception):
    """A stage intentionally did nothing (e.g. lipsync provider set to 'none')."""


# ---- shared helpers ------------------------------------------------------------------------


def resolve_provider(project: Project, kind: ProviderKind) -> Provider:
    """Instantiate the provider chosen for `kind`: stored settings (with env overrides) overlaid
    with the project's per-choice options. Raises StageError with the reason when unusable."""
    if kind == "translation" and project.script_source == "english_srt":
        raise StageError("English SRT mode skips translation; edit the English text directly")
    choice = project.pipeline.choice(kind)
    try:
        cls = get_provider_class(choice.provider_id)
    except KeyError:
        raise StageError(
            f"unknown provider '{choice.provider_id}' configured for '{kind}'"
        ) from None
    options = dict(config.provider_options(choice.provider_id))
    options.update(choice.options or {})
    provider = cls(options)
    ok, reason = provider.available()
    if not ok:
        raise StageError(f"provider '{choice.provider_id}' is not available: {reason}")
    return provider


def _typed_provider(project: Project, kind: ProviderKind, abc: type[_P]) -> _P:
    provider = resolve_provider(project, kind)
    if not isinstance(provider, abc):
        raise StageError(
            f"provider '{provider.meta.id}' does not implement {abc.__name__} (wrong kind?)"
        )
    return provider


def _require(project: Project, rel: str, hint: str) -> Path:
    path = store.resolve(project, rel)
    if not path.exists():
        raise StageError(f"missing {rel} — {hint}")
    return path


def _out(project: Project, rel: str) -> Path:
    """Absolute path for an output artifact, with its parent directory created."""
    path = store.resolve(project, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _sub(progress: ProgressFn, lo: float, hi: float) -> ProgressFn:
    """Rescale a 0..1 progress callback into the [lo, hi] slice of the stage."""
    span = hi - lo

    def scaled(fraction: float, message: str = "") -> None:
        try:
            f = float(fraction)
        except (TypeError, ValueError):
            f = 0.0
        if f != f:  # NaN
            f = 0.0
        progress(lo + span * min(1.0, max(0.0, f)), message)

    return scaled


async def _checkpoint(project: Project) -> None:
    """Persist + broadcast the project mid-stage (e.g. after each synthesized segment).
    Uses store.save_merged so user edits made on disk while the stage ran are preserved."""
    async with store.lock(project.id):
        await asyncio.to_thread(store.save_merged, project)
    engine.bus.publish_project(project)


# ---- ingest --------------------------------------------------------------------------------


async def run_ingest(project: Project, job: Job, progress: ProgressFn) -> str:
    source: Path | None = None
    if project.source_filename:
        candidate = store.resolve(project, project.source_filename)
        if candidate.exists():
            source = candidate
    if source is None:
        project_dir = store.project_dir(project.id)
        matches = sorted(p for p in project_dir.glob("source.*") if p.is_file())
        if not matches:
            raise StageError(
                "no source file found — expected the upload to be saved as source.<ext> "
                "in the project directory"
            )
        if len(matches) > 1:
            raise StageError(
                f"found {len(matches)} source.* files in the project directory; "
                "cannot determine which one to ingest"
            )
        source = matches[0]
        project.source_filename = source.name

    progress(0.02, "probing source media")
    info = await ffmpeg.probe(source)
    project.media = info
    if not info.has_audio:
        raise StageError(f"'{project.source_filename}' has no audio track; nothing to dub")
    if info.duration <= 0:
        raise StageError(f"could not determine the duration of '{project.source_filename}'")
    try:
        validate_subtitle_duration(project)
    except ValueError as exc:
        raise StageError(str(exc)) from exc

    progress(0.05, "encoding playback video")
    await ffmpeg.make_playback(source, _out(project, "playback.mp4"))

    progress(0.65, "extracting original audio")
    original = _out(project, "audio/original.wav")
    await ffmpeg.extract_audio(source, original)

    progress(0.85, "computing waveform")
    await waveform.generate_peaks(original, _out(project, "waveforms/original.json"))

    project.mark_downstream_dirty("ingest")
    progress(1.0, "ingest complete")
    return f"{info.duration:.1f}s, {info.width}x{info.height} @ {info.fps:.4g} fps"


# ---- separate ------------------------------------------------------------------------------


async def run_separate(project: Project, job: Job, progress: ProgressFn) -> str:
    provider = _typed_provider(project, "separation", SeparationProvider)
    original = _require(project, "audio/original.wav", "run ingest first")
    vocals = _out(project, "audio/vocals.wav")
    background = _out(project, "audio/background.wav")

    target = provider.meta.separation_target or "vocals"
    progress(0.0, f"separating {target} with {provider.meta.id}")
    await provider.separate(original, vocals, background, _sub(progress, 0.0, 0.9))
    if not vocals.exists() or not background.exists():
        raise StageError(f"separation provider '{provider.meta.id}' did not produce output files")

    # The files already have these semantics even if preview generation subsequently fails.
    project.separation_target = target
    project.mark_downstream_dirty("separate")
    progress(0.9, "computing vocals waveform")
    await waveform.generate_peaks(vocals, _out(project, "waveforms/vocals.json"))

    progress(1.0, "separation complete")
    return f"separated {target} with {provider.meta.id}"


# ---- transcribe ----------------------------------------------------------------------------


async def run_transcribe(project: Project, job: Job, progress: ProgressFn) -> str:
    try:
        validate_subtitle_duration(project)
    except ValueError as exc:
        raise StageError(str(exc)) from exc
    asr = _typed_provider(project, "asr", ASRProvider)
    vocals = _require(project, "audio/vocals.wav", "run separate first")

    progress(0.0, f"transcribing with {asr.meta.id}")
    raw = await asr.transcribe(vocals, project.source_lang, _sub(progress, 0.0, 0.55))
    cleaned = [
        ASRSegment(start=max(0.0, s.start), end=s.end, text=s.text.strip())
        for s in raw
        if s.text.strip() and (s.end - s.start) > _MIN_SLOT
    ]
    if not cleaned and (project.separation_target != "dialogue" or raw):
        raise StageError(f"ASR ({asr.meta.id}) produced no usable segments")

    labels: list[str] = []
    diarization_detail = "no dialogue to diarize"
    if cleaned:
        diarizer = _typed_provider(project, "diarization", DiarizationProvider)
        diarization_detail = f"diarization: {diarizer.meta.id}"
        progress(0.55, f"diarizing with {diarizer.meta.id}")
        labels = await diarizer.diarize(vocals, cleaned, _sub(progress, 0.55, 0.75))
        if len(labels) != len(cleaned):
            raise StageError(
                f"diarization ({diarizer.meta.id}) returned {len(labels)} labels "
                f"for {len(cleaned)} segments"
            )

    # Speakers named in label order of first appearance, colors from the palette.
    speakers: list[Speaker] = []
    by_label: dict[str, Speaker] = {}
    for label in labels:
        if label not in by_label:
            speaker = Speaker(
                name=f"Speaker {len(speakers) + 1}",
                color=SPEAKER_PALETTE[len(speakers) % len(SPEAKER_PALETTE)],
            )
            by_label[label] = speaker
            speakers.append(speaker)

    segments = [
        Segment(start=a.start, end=a.end, source_text=a.text, speaker_id=by_label[label].id)
        for a, label in zip(cleaned, labels)
    ]
    segments.sort(key=lambda s: (s.start, s.end))

    # Segments are replaced wholesale — clear stale per-segment/per-speaker artifacts.
    for rel in ("speakers", "audio/segments"):
        stale = store.resolve(project, rel)
        if stale.exists():
            await asyncio.to_thread(shutil.rmtree, stale, True)

    project.segments = segments
    project.speakers = speakers

    progress(0.75, "building speaker references")
    for i, speaker in enumerate(speakers):
        await _build_speaker_reference(project, speaker, vocals)
        progress(0.75 + 0.25 * (i + 1) / len(speakers), f"reference for {speaker.name}")

    project.mark_downstream_dirty("transcribe")
    # Build speaker references from the original diarized ASR lines first. Imported
    # cues may consolidate lines, but the references remain tied to the real speaker.
    if project.script_source == "english_srt":
        apply_subtitles(project, transcribed=True)
    return f"{len(segments)} segments, {len(speakers)} speaker(s); {diarization_detail}"


async def _build_speaker_reference(project: Project, speaker: Speaker, vocals: Path) -> None:
    """Concat the speaker's longest segments (each ≥1 s, sliced from vocals.wav with a small pad)
    up to ~30 s total into speakers/<id>/reference.wav.

    Sung lines are excluded (singing is a poor identity reference for spoken TTS) unless the
    speaker only sings, in which case all of their lines are used."""
    segs = [s for s in project.segments if s.speaker_id == speaker.id]
    if not segs:
        return
    spoken = [s for s in segs if project.separation_target == "dialogue" or not s.is_song]
    if spoken:
        segs = spoken
    candidates = sorted(
        (s for s in segs if s.duration >= _REF_MIN_SEGMENT),
        key=lambda s: s.duration,
        reverse=True,
    )
    if not candidates:  # nothing ≥1 s — fall back to the single longest utterance
        candidates = [max(segs, key=lambda s: s.duration)]
    picked: list[Segment] = []
    total = 0.0
    for s in candidates:
        if picked and total + s.duration > _REF_MAX_TOTAL:
            continue  # too big for the remaining budget; a shorter one may still fit
        picked.append(s)
        total += s.duration
        if total >= _REF_MAX_TOTAL:
            break
    picked.sort(key=lambda s: s.start)  # chronological order sounds most natural

    ref_rel = f"speakers/{speaker.id}/reference.wav"
    ref = _out(project, ref_rel)
    parts: list[Path] = []
    try:
        for i, s in enumerate(picked):
            part = ref.parent / f"part_{i}.wav"
            await ffmpeg.slice_audio(vocals, part, s.start, s.end, pad=_REF_PAD)
            parts.append(part)
        await ffmpeg.concat_audio(parts, ref)
        speaker.reference_path = ref_rel
    finally:
        for part in parts:
            part.unlink(missing_ok=True)


# ---- translate -----------------------------------------------------------------------------


def _translation_request(
    project: Project, ordered: list[Segment], pos: dict[str, int], seg: Segment
) -> TranslationRequest:
    i = pos[seg.id]
    speaker = project.speaker(seg.speaker_id)
    return TranslationRequest(
        text=seg.source_text,
        emotion=seg.delivery(),
        speaker_name=speaker.name if speaker else "",
        duration=seg.duration,
        context_before=[s.source_text for s in ordered[max(0, i - 2) : i]],
        context_after=[s.source_text for s in ordered[i + 1 : i + 3]],
    )


async def ensure_glossary(
    project: Project, provider: TranslationProvider, progress: ProgressFn
) -> bool:
    """Run the provider's glossary pass over every dubbed source line when the project has no
    glossary yet. Once a glossary exists it belongs to the user (edited via PATCH /projects) and
    is never rebuilt here: clear it to get a fresh pass. A failed pass is reported through
    ``progress`` and translation goes on without a glossary - an inconsistent name is better than
    no dub. Returns whether the project now has entries."""
    if project.script_source == "english_srt":
        return False
    if project.glossary:
        return True
    ordered = sorted(
        (s for s in project.segments if not project.keeps_original(s)),
        key=lambda s: (s.start, s.end),
    )
    lines = [s.source_text.strip() for s in ordered if s.source_text.strip()]
    if not lines:
        return False
    progress(0.0, f"building the glossary from {len(lines)} line(s)")
    try:
        entries = await provider.build_glossary(
            lines, project.source_lang, project.target_lang, progress
        )
    except Exception as exc:  # the glossary is an aid, never a blocker
        progress(1.0, f"glossary pass failed ({str(exc)[:200]}); translating without one")
        return False
    project.glossary = glossary_utils.normalize_entries(entries)
    progress(1.0, f"glossary: {len(project.glossary)} term(s)")
    return bool(project.glossary)


async def run_translate(project: Project, job: Job, progress: ProgressFn) -> str:
    if project.script_source == "english_srt":
        skip_translation(project)
        raise StageSkipped("English SRT script supplied; translation is skipped")
    # Kept song lines are never translated (their dirty flags are left as is: harmless while
    # kept, and un-keeping re-translates them automatically); they also stay out of the context
    # window so lyrics don't bleed into neighbouring dialogue.
    dubbed = [s for s in project.segments if not project.keeps_original(s)]
    targets = [s for s in dubbed if s.translate_dirty or not s.translated_text.strip()]
    for s in [t for t in targets if not t.source_text.strip()]:
        s.translate_dirty = False  # nothing to translate for empty lines
    targets = [s for s in targets if s.source_text.strip()]
    if not targets:
        return "nothing to translate"

    provider = _typed_provider(project, "translation", TranslationProvider)
    ordered = sorted(dubbed, key=lambda s: (s.start, s.end))
    pos = {s.id: i for i, s in enumerate(ordered)}

    # How each line was delivered (relative to its speaker) rides along as the `emotion` hint
    # unless the user typed one. Measured over every dubbed line, so the speaker norm is stable.
    await detect_delivery(project, ordered, targets, progress)

    await ensure_glossary(project, provider, _sub(progress, 0.02, 0.1))
    requests = [_translation_request(project, ordered, pos, s) for s in targets]

    progress(0.1, f"translating {len(requests)} segment(s) with {provider.meta.id}")
    results = await provider.translate(
        requests,
        project.source_lang,
        project.target_lang,
        _sub(progress, 0.1, 0.95),
        glossary=project.glossary,
    )
    if len(results) != len(requests):
        raise StageError(
            f"translation provider '{provider.meta.id}' returned {len(results)} results "
            f"for {len(requests)} requests"
        )

    changed = 0
    for seg, text in zip(targets, results):
        new = (text or "").strip()
        if new != seg.translated_text:
            seg.translated_text = new
            seg.synth_dirty = True  # a new line must be re-voiced
            changed += 1
        seg.translate_dirty = False
    if changed:
        project.mark_downstream_dirty("translate")
    progress(1.0, "translation complete")
    return f"translated {len(targets)} segment(s)"


async def translate_one(
    project: Project, provider: Provider, segment: Segment, progress: ProgressFn
) -> None:
    """Force-translate a single segment (per-segment regeneration)."""
    if project.script_source == "english_srt":
        raise StageError("English SRT mode skips translation; edit the English text directly")
    if not isinstance(provider, TranslationProvider):
        raise StageError(f"provider '{provider.meta.id}' is not a translation provider")
    if project.keeps_original(segment):
        raise StageError("segment keeps its original audio (song); nothing to translate")
    if not segment.source_text.strip():
        raise StageError("segment has no source text to translate")
    ordered = sorted(
        (s for s in project.segments if not project.keeps_original(s)),
        key=lambda s: (s.start, s.end),
    )
    pos = {s.id: i for i, s in enumerate(ordered)}
    await ensure_glossary(project, provider, _sub(progress, 0.0, 0.3))
    request = _translation_request(project, ordered, pos, segment)
    results = await provider.translate(
        [request],
        project.source_lang,
        project.target_lang,
        _sub(progress, 0.3, 1.0),
        glossary=project.glossary,
    )
    if not results:
        raise StageError(f"translation provider '{provider.meta.id}' returned no result")
    new = (results[0] or "").strip()
    if new != segment.translated_text:
        segment.translated_text = new
        segment.synth_dirty = True
    segment.translate_dirty = False


# ---- synthesize ----------------------------------------------------------------------------


async def detect_delivery(
    project: Project, ordered: list[Segment], targets: list[Segment], progress: ProgressFn
) -> None:
    """Fill `emotion_detected` from the source audio when a target line has none yet. Called by
    translate and synthesize, so subtitle-script projects (no translate stage) get hints too."""
    vocals = store.resolve(project, "audio/vocals.wav")
    if vocals.exists() and any(not s.emotion_detected for s in targets):
        progress(0.01, "reading delivery from the source audio")
        hints = await prosody.detect_delivery(vocals, ordered)
        for s in ordered:
            s.emotion_detected = hints.get(s.id, "")


def require_english_text(project: Project, segments: list[Segment]) -> None:
    """Subtitle-script mode only: refuse to synthesize while a dubbed line in `segments` has no
    English text or no speaker, or any two dubbed lines of the project overlap."""
    if project.script_source != "english_srt":
        return
    missing = [s for s in segments if not project.keeps_original(s)
               and not s.translated_text.strip()]
    if missing:
        first = missing[0]
        raise StageError(
            f"Enter English text for {len(missing)} segment(s) before synthesis "
            f"(first: {first.id}, {first.start:.3f}–{first.end:.3f}s). "
            "Review the subtitle warnings and fill the blank English text in the editor."
        )
    unassigned = [s for s in segments if not project.keeps_original(s)
                  and project.speaker(s.speaker_id) is None]
    if unassigned:
        first = unassigned[0]
        if not project.speakers:
            raise StageError(
                "No source speakers were detected for the English script; "
                "rerun Transcribe and check the diarization provider before synthesis. "
                "Then assign a detected speaker to each unmatched English segment."
            )
        raise StageError(
            f"Choose a speaker for {len(unassigned)} English segment(s) before synthesis "
            f"(first: {first.id}, {first.start:.3f}–{first.end:.3f}s). "
            "Review the subtitle warnings and assign the correct source speaker in the editor."
        )
    # Check the complete placement, including during a single-line regeneration:
    # overlapping English slots would otherwise be serialized/truncated by mixing.
    ordered = sorted((s for s in project.segments if not project.keeps_original(s)),
                     key=lambda s: (s.start, s.end))
    for left, right in zip(ordered, ordered[1:]):
        if left.end > right.start + 0.001:
            raise StageError(
                f"English segments {left.id} and {right.id} overlap at {right.start:.3f}s; "
                "adjust their start and end times in the editor before synthesis."
            )


def _next_take_number(seg_dir: Path) -> int:
    highest = 0
    if seg_dir.exists():
        for p in seg_dir.glob("take_*.wav"):
            m = re.fullmatch(r"take_(\d+)\.wav", p.name)
            if m:
                highest = max(highest, int(m.group(1)))
    return highest + 1


def style_reference_span(project: Project, seg: Segment) -> tuple[float, float, str]:
    """[start, end] and transcript of the clip that conditions this line's delivery: the line
    itself, grown into adjacent lines of the same speaker (each within _STYLE_REF_GAP, nearest
    first) until it is _STYLE_REF_MIN long — so a short exclamation keeps the delivery of its
    moment instead of falling back to the neutral speaker reference."""
    same = sorted(
        (s for s in project.segments if s.speaker_id == seg.speaker_id and not project.keeps_original(s)),
        key=lambda s: (s.start, s.end),
    )
    i = next((k for k, s in enumerate(same) if s.id == seg.id), None)
    if i is None:
        return seg.start, seg.end, seg.source_text
    lo = hi = i
    while same[hi].end - same[lo].start < _STYLE_REF_MIN:
        gap_before = same[lo].start - same[lo - 1].end if lo > 0 else None
        gap_after = same[hi + 1].start - same[hi].end if hi + 1 < len(same) else None
        before_ok = gap_before is not None and gap_before <= _STYLE_REF_GAP
        after_ok = gap_after is not None and gap_after <= _STYLE_REF_GAP
        if before_ok and (not after_ok or gap_before <= gap_after):
            if same[hi].end - same[lo - 1].start > _STYLE_REF_MAX:
                break
            lo -= 1
        elif after_ok:
            if same[hi + 1].end - same[lo].start > _STYLE_REF_MAX:
                break
            hi += 1
        else:
            break
    span = same[lo : hi + 1]
    # A partial transcript does not describe the reference clip. Leave it unknown
    # so providers can transcribe it, especially for an SRT cue the ASR missed.
    text = (" ".join(s.source_text.strip() for s in span)
            if all(s.source_text.strip() for s in span) else "")
    return same[lo].start, same[hi].end, text


async def _synthesize_segment(
    project: Project, provider: TTSProvider, seg: Segment, vocals: Path, progress: ProgressFn
) -> Take:
    require_english_text(project, [seg])
    if not seg.translated_text.strip():
        raise StageError("segment has no translated text; run translate first")
    if seg.duration <= _MIN_SLOT:
        raise StageError("segment has zero duration")

    rel_dir = f"audio/segments/{seg.id}"
    seg_dir = store.resolve(project, rel_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)

    # The line's own source audio doubles as the emotion/prosody style reference.
    ref_start, ref_end, ref_text = style_reference_span(project, seg)
    source_ref = seg_dir / "source.wav"
    await ffmpeg.slice_audio(vocals, source_ref, ref_start, ref_end)

    n = _next_take_number(seg_dir)
    out_wav = seg_dir / f"take_{n}.wav"

    speaker = project.speaker(seg.speaker_id)
    speaker_ref: str | None = None
    if speaker and speaker.reference_path:
        ref = store.resolve(project, speaker.reference_path)
        if ref.exists():
            speaker_ref = str(ref)

    request = TTSRequest(
        # Glossary pronunciations replace the written name with how it should be said.
        text=glossary_utils.apply_pronunciations(seg.translated_text, project.glossary),
        language=project.target_lang,
        emotion=seg.delivery(),
        target_duration=seg.duration,
        speaker_reference=speaker_ref,
        segment_reference=str(source_ref),
        segment_reference_text=ref_text,
    )
    await provider.synthesize(request, out_wav, progress)
    if not out_wav.exists():
        raise StageError(f"TTS provider '{provider.meta.id}' produced no output file")

    duration = await ffmpeg.wav_duration(out_wav)
    take = Take(path=f"{rel_dir}/take_{n}.wav", duration=duration, provider_id=provider.meta.id)
    seg.takes.append(take)
    seg.active_take_id = take.id
    seg.synth_dirty = False
    return take


async def run_synthesize(project: Project, job: Job, progress: ProgressFn) -> str:
    require_english_text(project, project.segments)
    targets = [
        s
        for s in project.segments
        if not project.keeps_original(s) and (s.synth_dirty or not s.takes)
    ]
    if not targets:
        return "nothing to synthesize"

    provider = _typed_provider(project, "tts", TTSProvider)
    vocals = _require(project, "audio/vocals.wav", "run separate first")
    ordered = sorted((s for s in project.segments if not project.keeps_original(s)),
                     key=lambda s: (s.start, s.end))
    await detect_delivery(project, ordered, targets, progress)
    total = len(targets)
    errors: list[str] = []
    done = 0
    for i, seg in enumerate(targets):
        progress(i / total, f"synthesizing segment {i + 1}/{total}")
        try:
            await _synthesize_segment(
                project, provider, seg, vocals, _sub(progress, i / total, (i + 1) / total)
            )
            done += 1
            await _checkpoint(project)  # persist per segment so the UI updates live
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            errors.append(f"{seg.id}: {str(exc) or type(exc).__name__}")
    if done == 0:
        raise StageError(errors[0] if errors else "no segments to synthesize")

    project.mark_downstream_dirty("synthesize")
    progress(1.0, f"synthesized {done}/{total}")
    detail = f"synthesized {done}/{total} segment(s)"
    if errors:
        detail += f"; {len(errors)} failed (first: {errors[0]})"
    return detail


async def synthesize_one(
    project: Project, provider: Provider, segment: Segment, progress: ProgressFn
) -> Take:
    """Force-synthesize a single segment (per-segment regeneration)."""
    require_english_text(project, [segment])
    if not isinstance(provider, TTSProvider):
        raise StageError(f"provider '{provider.meta.id}' is not a TTS provider")
    if project.keeps_original(segment):
        raise StageError("segment keeps its original audio (song); nothing to synthesize")
    vocals = _require(project, "audio/vocals.wav", "run separate first")
    ordered = sorted((s for s in project.segments if not project.keeps_original(s)),
                     key=lambda s: (s.start, s.end))
    await detect_delivery(project, ordered, [segment], progress)
    return await _synthesize_segment(project, provider, segment, vocals, progress)


# ---- mix -----------------------------------------------------------------------------------


async def run_mix(project: Project, job: Job, progress: ProgressFn) -> str:
    if project.media is None or project.media.duration <= 0:
        raise StageError("project media info is missing; run ingest first")
    background = _require(project, "audio/background.wav", "run separate first")
    duration = project.media.duration

    # Kept song lines play the original vocals (see song_keep_spans) instead of a take — even a
    # stale take left over from before the line was marked as a song is ignored.
    keep_spans = audio_utils.song_keep_spans(project)
    entries = [
        (seg, take)
        for seg in sorted(project.segments, key=lambda s: (s.start, s.end))
        if not project.keeps_original(seg) and (take := seg.active_take()) is not None
    ]
    # A dialogue separator can legitimately leave a song-only clip with no speech. Require a
    # completed transcription so missing/unrun ASR cannot silently produce a background-only dub.
    background_only = (
        project.separation_target == "dialogue"
        and not project.segments
        and project.stage("transcribe").status == "done"
    )
    if not entries and not keep_spans and not background_only:
        raise StageError("no segments have an active take; run synthesize first")

    placements: list[tuple[float, Path]] = []
    duck_spans: list[tuple[float, float]] = []
    skipped = 0
    for i, (seg, take) in enumerate(entries):
        take_path = store.resolve(project, take.path)
        if not take_path.exists() or seg.duration <= _MIN_SLOT:
            skipped += 1
            continue
        # A take longer than its slot may run on (rather than be sped up or cut) until just
        # before the next dubbed line or kept song span, or the end of the media.
        room = duration - seg.start
        for later, _ in entries[i + 1:]:
            if later.start > seg.start:
                room = min(room, later.start - _RUN_ON_GAP - seg.start)
                break
        for keep_start, _ in keep_spans:
            if keep_start > seg.start:
                room = min(room, keep_start - _RUN_ON_GAP - seg.start)
                break
        fitted = _out(project, f"audio/segments/{seg.id}/fitted.wav")
        rate, fitted_duration = await audio_utils.fit_to_duration(
            take_path, fitted, seg.duration, max_target=room
        )
        take.rate_factor = rate
        placements.append((seg.start, fitted))
        duck_spans.append((seg.start, seg.start + fitted_duration))
        progress(0.6 * (i + 1) / len(entries), f"fitting take {i + 1}/{len(entries)}")
    if not placements and not keep_spans and not background_only:
        raise StageError("no usable take files found on disk; re-run synthesize")

    progress(0.62, "assembling dub vocal track")
    dub_vocals = _out(project, "audio/dub_vocals.wav")
    # An all-song project has no placements: the dub track is simply silent.
    await audio_utils.assemble_track(placements, duration, dub_vocals)

    # Original vocals the ASR never segmented (singing, laughs, shouts — or missed lines) would
    # otherwise vanish from the dub: keep them like kept songs, clear of every dubbed line.
    orphan_spans: list[tuple[float, float]] = []
    if project.keep_untranscribed_vocals and project.separation_target != "dialogue":
        progress(0.66, "finding untranscribed vocals")
        vocals = _require(project, "audio/vocals.wav", "run separate first")
        voiced = await audio_utils.voiced_spans(vocals, duration)
        orphan_spans = audio_utils.untranscribed_spans(voiced, duck_spans + keep_spans, duration)
    project.untranscribed_vocal_spans = orphan_spans
    kept_spans = audio_utils.merge_spans(keep_spans + orphan_spans, hi=duration)

    song_vocals = _out(project, "audio/song_vocals.wav")
    if kept_spans:
        progress(0.72, "extracting kept original vocals")
        vocals = _require(project, "audio/vocals.wav", "run separate first")
        await audio_utils.build_song_track(vocals, kept_spans, duck_spans, duration, song_vocals)
    else:
        song_vocals.unlink(missing_ok=True)  # stale from an earlier run

    progress(0.85, "mixing with background")
    dub_mix = _out(project, "audio/dub_mix.wav")
    # The separated source voice sets the bed's level and the original soundtrack the master
    # loudness (see audio.background_gain / audio.master_target).
    source_vocals = store.resolve(project, "audio/vocals.wav")
    source_mix = store.resolve(project, "audio/original.wav")
    bed_gain = await audio_utils.mix_tracks(
        dub_vocals,
        background,
        dub_mix,
        song_vocals=song_vocals if kept_spans else None,
        source_vocals=source_vocals if source_vocals.exists() else None,
        source_mix=source_mix if source_mix.exists() else None,
    )

    progress(0.91, "encoding preview")
    # AAC preview for the editor's <audio> element — browsers (Safari especially) stream m4a
    # far more reliably than a multi-MB PCM WAV. The wav stays the render/mixing source.
    await ffmpeg.to_m4a(dub_mix, _out(project, "audio/dub_mix.m4a"))

    progress(0.93, "computing waveform")
    await waveform.generate_peaks(dub_mix, _out(project, "waveforms/dub_mix.json"))

    project.mark_downstream_dirty("mix")
    progress(1.0, "mix complete")
    detail = f"mixed {len(placements)} take(s) over {duration:.1f}s; bed at {bed_gain:+.1f} dB"
    if project.separation_target == "dialogue":
        detail += "; singing retained in background"
    if keep_spans:
        kept = sum(e - s for s, e in keep_spans)
        detail += f"; kept original vocals in {len(keep_spans)} span(s) ({kept:.1f}s)"
    if orphan_spans:
        kept = sum(e - s for s, e in orphan_spans)
        detail += f"; kept untranscribed vocals in {len(orphan_spans)} span(s) ({kept:.1f}s)"
    if skipped:
        detail += f"; {skipped} skipped (missing take file or zero-length slot)"
    return detail


# ---- songs ---------------------------------------------------------------------------------


def _song_sets(project: Project) -> dict[str, frozenset[str]]:
    """Per speaker, the ids of their lines currently classified as sung."""
    return {
        spk.id: frozenset(
            s.id for s in project.segments if s.speaker_id == spk.id and s.is_song
        )
        for spk in project.speakers
    }


async def run_songs(project: Project, job: Job, progress: ProgressFn) -> str:
    if project.separation_target == "dialogue":
        # Singing already lives in background.wav. Gating vocals.wav here would reinsert
        # original dialogue, including speech that overlaps music. Retain user overrides for
        # a later switch back to vocal separation, but clear stale automatic classifications.
        for seg in project.segments:
            seg.song_detected = False
            seg.song_score = None
        project.song_regions = [r for r in project.song_regions if r.source == "manual"]
        raise StageSkipped("dialogue separation keeps singing in the background automatically")
    if project.song_mode == "dub":
        raise StageSkipped("song mode is 'dub' (songs are treated as dialogue)")
    provider = _typed_provider(project, "song_detection", SongDetectionProvider)
    vocals = _require(project, "audio/vocals.wav", "run separate first")
    background = _require(project, "audio/background.wav", "run separate first")
    if project.media is not None and project.media.duration > 0:
        duration = project.media.duration
    else:
        duration = await ffmpeg.wav_duration(vocals)

    before = _song_sets(project)
    ordered = sorted(project.segments, key=lambda s: (s.start, s.end))
    inputs = [
        SongSegmentInput(id=s.id, start=s.start, end=s.end, text=s.source_text) for s in ordered
    ]
    progress(0.0, f"detecting songs with {provider.meta.id}")
    result = await provider.detect(
        vocals, background, inputs, duration, project.source_lang, _sub(progress, 0.0, 0.8)
    )

    # Job-owned fields only: `song_override` is the user's and is never touched here.
    changed = False
    for seg in project.segments:
        score = result.segments.get(seg.id)
        detected = bool(score.sung) if score is not None else False
        value = None
        if score is not None and score.score is not None:
            value = round(max(0.0, min(1.0, score.score)), 3)
        if seg.song_detected != detected or seg.song_score != value:
            changed = True
        seg.song_detected = detected
        seg.song_score = value

    manual = [r for r in project.song_regions if r.source == "manual"]
    auto: list[SongRegion] = []
    for start, end in result.regions:
        s = round(max(0.0, start), 3)
        e = round(min(duration, end), 3) if duration > 0 else round(end, 3)
        if e > s:
            auto.append(SongRegion(start=s, end=e, source="auto"))
    auto.sort(key=lambda r: (r.start, r.end))
    regions = manual + auto
    if [r.model_dump() for r in regions] != [r.model_dump() for r in project.song_regions]:
        changed = True
    project.song_regions = regions

    # Speaker references exclude sung lines, so rebuild them where the sung set moved.
    after = _song_sets(project)
    rebuilt = 0
    for i, speaker in enumerate(project.speakers):
        if after.get(speaker.id) != before.get(speaker.id):
            await _build_speaker_reference(project, speaker, vocals)
            rebuilt += 1
            changed = True
        progress(0.8 + 0.2 * (i + 1) / len(project.speakers), f"reference for {speaker.name}")

    if changed:
        project.mark_downstream_dirty("songs")
    progress(1.0, "song detection complete")
    sung = sum(1 for s in project.segments if s.is_song)
    detail = f"{sung}/{len(project.segments)} sung line(s), {len(auto)} auto region(s)"
    if manual:
        detail += f", {len(manual)} manual"
    if rebuilt:
        detail += f"; rebuilt {rebuilt} speaker reference(s)"
    return detail


# ---- lipsync -------------------------------------------------------------------------------


async def run_lipsync(project: Project, job: Job, progress: ProgressFn) -> str:
    if project.pipeline.choice("lipsync").provider_id == "lipsync.none":
        raise StageSkipped("lipsync provider is set to 'none'")
    provider = _typed_provider(project, "lipsync", LipSyncProvider)
    playback = _require(project, "playback.mp4", "run ingest first")
    dub_mix = _require(project, "audio/dub_mix.wav", "run mix first")
    out_video = _out(project, "render/lipsync.mp4")

    progress(0.0, f"lip-syncing with {provider.meta.id}")
    summary = await provider.sync(playback, dub_mix, out_video, _sub(progress, 0.0, 1.0))
    if not out_video.exists():
        raise StageError(f"lipsync provider '{provider.meta.id}' produced no output file")
    return summary or f"lip-synced with {provider.meta.id}"


# ---- render --------------------------------------------------------------------------------


async def run_render(project: Project, job: Job, progress: ProgressFn) -> str:
    dub_mix = _require(project, "audio/dub_mix.wav", "run mix first")
    lipsync_video = store.resolve(project, "render/lipsync.mp4")
    use_lipsync = project.stage("lipsync").status == "done" and lipsync_video.exists()
    video = lipsync_video if use_lipsync else _require(project, "playback.mp4", "run ingest first")

    progress(0.05, "muxing final video")
    await ffmpeg.mux(video, dub_mix, _out(project, "render/dubbed.mp4"))
    progress(1.0, "render complete")
    return f"render/dubbed.mp4 (video: {'lipsync' if use_lipsync else 'playback'})"


STAGE_RUNNERS: dict[StageKey, StageRunner] = {
    "ingest": run_ingest,
    "separate": run_separate,
    "transcribe": run_transcribe,
    "songs": run_songs,
    "translate": run_translate,
    "synthesize": run_synthesize,
    "mix": run_mix,
    "lipsync": run_lipsync,
    "render": run_render,
}
