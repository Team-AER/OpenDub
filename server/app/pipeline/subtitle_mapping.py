"""Conservative temporal alignment of an imported English script to diarized ASR.

Cue numbers are labels, never ASR positions. Connected overlap groups with a single
speaker are consolidated so each cue is spoken once; groups crossing speakers need
manual English text instead of guessing who should say which words.
"""
from __future__ import annotations

from ..models import Project, Segment, now
from ..subtitles import validate_subtitle_duration as validate_cue_duration

SUBTITLE_STAGE_DETAIL = "English SRT script supplied; translation is skipped"


def validate_subtitle_duration(project: Project) -> None:
    """Check the stored cues against the video length. A no-op until ingest has measured it."""
    if project.script_source != "english_srt" or not project.media:
        return
    duration = project.media.duration
    if duration <= 0:
        return
    validate_cue_duration(project.subtitle_cues, duration)


def skip_translation(project: Project) -> None:
    state = project.stage("translate")
    state.status = "skipped"
    state.detail = SUBTITLE_STAGE_DETAIL
    state.updated_at = now()
    for segment in project.segments:
        segment.translate_dirty = False


def apply_subtitles(project: Project, *, transcribed: bool = False) -> None:
    """Rebuild `project.segments` from the original ASR lines and the stored cues, matched by
    time overlap. Source text and speakers are kept; takes and English edits are dropped.

    So call it only after transcription or an SRT (re)import. The stored cues are not modified.
    """
    if project.script_source != "english_srt":
        return
    validate_subtitle_duration(project)
    if transcribed or (not project.subtitle_source_segments and project.segments):
        # Keep the original diarized boundaries even when a previous import joined
        # several ASR lines. Cue-only editable segments are never source ASR.
        project.subtitle_source_segments = [
            Segment(id=s.id, start=s.start, end=s.end, speaker_id=s.speaker_id,
                    source_text=s.source_text, notes=s.notes, emotion=s.emotion,
                    song_override=s.song_override, song_detected=s.song_detected,
                    song_score=s.song_score)
            for s in project.segments if s.source_text.strip()
        ]
    if (not project.subtitle_source_segments and not project.segments and not transcribed
            and project.stage("transcribe").status != "done"):
        project.subtitle_warnings = []
        skip_translation(project)
        return
    segments = sorted((s.model_copy(deep=True) for s in project.subtitle_source_segments),
                      key=lambda s: (s.start, s.end))
    cues = sorted(project.subtitle_cues, key=lambda c: (c.start, c.end))
    # Union-find over the bipartite temporal-overlap graph. A sweep avoids comparing
    # every ASR line with every cue for long recordings.
    count = len(segments)
    parents = list(range(count + len(cues)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a: int, b: int) -> None:
        parents[find(b)] = find(a)

    matched_cues: set[int] = set()
    first = 0
    for ci, cue in enumerate(cues):
        while first < count and segments[first].end <= cue.start:
            first += 1
        for si in range(first, count):
            seg = segments[si]
            if seg.start >= cue.end:
                break
            if min(seg.end, cue.end) > max(seg.start, cue.start):
                union(si, count + ci)
                matched_cues.add(ci)

    groups: dict[int, list[int]] = {}
    grouped_cues: dict[int, list[int]] = {}
    for si in range(count):
        groups.setdefault(find(si), []).append(si)
    for ci in matched_cues:
        grouped_cues.setdefault(find(count + ci), []).append(ci)

    warnings: list[str] = []
    mapped = []
    for root, indices in groups.items():
        lines = [segments[i] for i in indices]
        cue_indices = sorted(grouped_cues.get(root, []))
        speakers = {s.speaker_id for s in lines}
        mixed_keep = len({project.keeps_original(s) for s in lines}) > 1
        lo, hi = lines[0].start, max(s.end for s in lines)
        # Consolidation must not introduce a new span covering another speaker's
        # line that happens to fall between disconnected cue intervals.
        crosses_speaker = len(lines) > 1 and any(
            si not in indices and s.speaker_id not in speakers
            and min(hi, s.end) > max(lo, s.start)
            for si, s in enumerate(segments)
        )
        for seg in lines:
            seg.translated_text = ""
            seg.translate_dirty = False
            seg.synth_dirty = True
            seg.takes = []
            seg.active_take_id = None
            seg.emotion_detected = ""
        if not cue_indices:
            warnings.append(
                f"No English SRT cue overlaps {lines[0].start:.3f}–{lines[-1].end:.3f}s; "
                "enter English text for this segment before synthesis"
            )
            mapped.extend(lines)
        elif mixed_keep:
            numbers = ", ".join(str(cues[i].index) for i in cue_indices)
            warnings.append(
                f"English SRT cue(s) {numbers} span both kept song audio and dubbed speech; "
                "review the song overrides and enter English text for the dubbed segments"
            )
            mapped.extend(lines)
        elif len(speakers) != 1 or not next(iter(speakers)) or crosses_speaker:
            numbers = ", ".join(str(cues[i].index) for i in cue_indices)
            warnings.append(
                f"English SRT cue(s) {numbers} overlap multiple or unknown speakers; "
                "review the speaker assignment and enter English text for each segment"
            )
            mapped.extend(lines)
        else:
            merged = lines[0]
            merged.end = max(s.end for s in lines)
            merged.source_text = " ".join(s.source_text.strip() for s in lines
                                          if s.source_text.strip())
            merged.translated_text = " ".join(cues[i].text.strip() for i in cue_indices)
            # Classification cannot be trusted after consolidating different ASR lines.
            if len(lines) > 1:
                merged.song_detected = all(s.song_detected for s in lines)
                merged.song_score = None
                merged.emotion_detected = ""
            mapped.append(merged)

    for ci, cue in enumerate(cues):
        if ci not in matched_cues:
            # Retain every imported line in the editable script. ASR can miss real
            # speech; do not silently omit its supplied English from the dub.
            mapped.append(Segment(start=cue.start, end=cue.end, source_text="",
                                  translated_text=cue.text, speaker_id="", synth_dirty=True))
            warnings.append(
                f"English SRT cue {cue.index} ({cue.start:.3f}–{cue.end:.3f}s) has no "
                "overlapping source speech; choose a speaker for its English segment "
                "and review the timing before synthesis"
            )
    project.segments = sorted(mapped, key=lambda s: (s.start, s.end))
    project.subtitle_warnings = warnings
    # Alignment changes line boundaries. Song detection must reassess those spans
    # before keep_original decides which English lines need voices.
    project.mark_downstream_dirty("transcribe")
    skip_translation(project)
