"""An imported English script must never enter the translation/provider path."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from app import store
from app.api.segments import RegenerateBody, SegmentPatchBody, regenerate_segment, update_segment
from app.models import ASRSegment, Job, MediaInfo, Project, Segment, Speaker, SubtitleCue
from app.pipeline import orchestrator, stages
from app.pipeline.subtitle_mapping import apply_subtitles
from app.providers.base import ASRProvider, DiarizationProvider, ProviderMeta, TTSProvider


def noop(*args, **kwargs):
    pass


def unexpected(*args, **kwargs):
    pytest.fail("English SRT mode must not load or call a translation provider/glossary")


def project_with_script():
    speaker = Speaker(name="Speaker", color="#123456", reference_path="speakers/ref.wav")
    project = Project(name="English script", script_source="english_srt",
                      media=MediaInfo(duration=20), speakers=[speaker])
    project.segments = [Segment(start=0, end=2, source_text="original", speaker_id=speaker.id)]
    project.subtitle_cues = [SubtitleCue(index=71, start=0.1, end=1.9, text="English line")]
    return project


def job(project, stage="translate"):
    return Job(project_id=project.id, kind="pipeline", stages=[stage])


def test_mapping_uses_times_not_cue_numbers_and_consolidates_same_speaker():
    project = project_with_script()
    speaker = project.speakers[0]
    project.segments.append(Segment(start=2, end=4, source_text="second",
                                    speaker_id=speaker.id))
    project.subtitle_cues = [SubtitleCue(index=900, start=0.1, end=3.9, text="One whole line")]
    original_cues = project.subtitle_cues.copy()
    apply_subtitles(project)
    assert len(project.segments) == 1
    line = project.segments[0]
    assert (line.start, line.end, line.source_text) == (0, 4, "original second")
    assert line.translated_text == "One whole line"
    assert line.speaker_id == speaker.id and speaker.reference_path == "speakers/ref.wav"
    assert project.subtitle_cues == original_cues
    assert not project.subtitle_warnings and not line.translate_dirty and line.synth_dirty
    assert project.stage("translate").status == "skipped"


def test_replacement_restores_original_asr_boundaries_and_missing_english():
    project = project_with_script()
    speaker = project.speakers[0]
    project.segments = [Segment(start=0, end=1, source_text="first", speaker_id=speaker.id),
                        Segment(start=2, end=3, source_text="second", speaker_id=speaker.id)]
    project.segments[0].translated_text = "old English"
    project.segments[0].translate_dirty = True
    project.subtitle_cues = [SubtitleCue(index=4, start=0, end=3, text="Merged English")]
    apply_subtitles(project)
    assert len(project.segments) == 1
    assert project.segments[0].source_text == "first second"
    assert [(s.start, s.end, s.source_text) for s in project.subtitle_source_segments] == [
        (0, 1, "first"), (2, 3, "second")]
    assert all(not s.translated_text and not s.takes and not s.translate_dirty
               and not s.synth_dirty for s in project.subtitle_source_segments)
    # Persist/reload to prove replacement does not depend on process-local data.
    store.save(project)
    project = store.load(project.id)
    project.subtitle_cues = [SubtitleCue(index=2, start=0, end=1, text="Only first")]
    apply_subtitles(project)
    assert [(s.start, s.end, s.source_text, s.translated_text) for s in project.segments] == [
        (0, 1, "first", "Only first"), (2, 3, "second", "")]
    assert any("2.000–3.000" in warning and "enter English text" in warning
               for warning in project.subtitle_warnings)
    with pytest.raises(stages.StageError, match="Enter English text"):
        stages.require_english_text(project, project.segments)


@pytest.mark.parametrize("override", [None, True, False])
def test_import_retains_song_and_emotion_annotations_and_requeues_song_detection(
    monkeypatch, override
):
    project = project_with_script()
    project.song_mode = "keep_original"
    line = project.segments[0]
    line.song_detected = True
    line.song_score = 0.91
    line.song_override = override
    line.emotion = "softly"
    project.stage("songs").status = "done"
    project.stage("synthesize").status = "done"
    apply_subtitles(project)
    line = project.segments[0]
    assert line.song_detected and line.song_score == 0.91
    assert line.song_override == override and line.emotion == "softly"
    assert project.keeps_original(line) == (override is not False)
    assert project.subtitle_source_segments[0].song_detected
    assert project.subtitle_source_segments[0].song_score == 0.91
    assert project.subtitle_source_segments[0].song_override == override
    assert project.subtitle_source_segments[0].emotion == "softly"
    assert project.stage("songs").status == "dirty"
    assert project.stage("synthesize").status == "dirty"
    assert project.stage("translate").status == "skipped"
    store.save(project)
    monkeypatch.setattr(orchestrator.engine, "submit", noop)
    selected = orchestrator.start_pipeline_job(project.id).stages
    assert "songs" in selected and "translate" not in selected


def test_cue_crossing_kept_song_and_spoken_line_does_not_merge_manual_song_override():
    project = project_with_script()
    project.song_mode = "keep_original"
    kept = project.segments[0]
    kept.song_override = True
    spoken = Segment(start=2, end=4, source_text="spoken", speaker_id=kept.speaker_id,
                     song_override=False)
    project.segments.append(spoken)
    project.subtitle_cues = [SubtitleCue(index=9, start=0, end=4, text="Mixed script")]
    apply_subtitles(project)
    assert len(project.segments) == 2
    assert [line.song_override for line in project.segments] == [True, False]
    assert project.keeps_original(project.segments[0])
    assert not project.keeps_original(project.segments[1])
    assert any("kept song audio" in warning for warning in project.subtitle_warnings)
    with pytest.raises(stages.StageError, match="Enter English text"):
        stages.require_english_text(project, project.segments)


def test_multiple_cues_in_one_asr_line_are_spoken_once_in_time_order():
    project = project_with_script()
    project.subtitle_cues = [SubtitleCue(index=2, start=1, end=2, text="second"),
                             SubtitleCue(index=90, start=0, end=1, text="first")]
    apply_subtitles(project)
    assert len(project.segments) == 1
    assert project.segments[0].translated_text == "first second"


def test_multi_speaker_and_unmatched_cues_require_manual_review():
    project = project_with_script()
    speaker = Speaker(name="Other", color="#abcdef")
    project.speakers.append(speaker)
    project.segments.append(Segment(start=2, end=4, source_text="other", speaker_id=speaker.id))
    project.subtitle_cues = [SubtitleCue(index=10, start=0, end=4, text="Who says this?"),
                             SubtitleCue(index=11, start=8, end=9, text="Missed speech")]
    apply_subtitles(project)
    assert len(project.segments) == 3
    assert all(not line.translated_text for line in project.segments[:2])
    unmatched = project.segments[-1]
    assert (unmatched.start, unmatched.end, unmatched.translated_text) == (8, 9, "Missed speech")
    assert unmatched.source_text == unmatched.speaker_id == "" and unmatched.synth_dirty
    assert any("multiple" in warning for warning in project.subtitle_warnings)
    assert any("cue 11" in warning and "no overlapping" in warning
               for warning in project.subtitle_warnings)


def test_grouping_never_creates_new_span_across_another_speaker():
    project = project_with_script()
    speaker = project.speakers[0]
    other = Speaker(name="Other", color="#abcdef")
    project.speakers.append(other)
    project.segments = [Segment(start=0, end=4, source_text="first", speaker_id=speaker.id),
                        Segment(start=1, end=2, source_text="interjection", speaker_id=other.id),
                        Segment(start=8, end=12, source_text="last", speaker_id=speaker.id)]
    project.subtitle_cues = [SubtitleCue(index=4, start=3, end=9, text="Connected line")]
    apply_subtitles(project)
    assert len(project.segments) == 3
    assert all(not line.translated_text for line in project.segments)
    assert any("multiple" in warning for warning in project.subtitle_warnings)


def test_unmatched_asr_is_blank_and_initial_upload_has_no_premature_warnings():
    project = project_with_script()
    project.subtitle_cues[0].start = 8
    project.subtitle_cues[0].end = 9
    apply_subtitles(project)
    assert not project.segments[0].translated_text
    assert any("enter English text" in warning for warning in project.subtitle_warnings)
    project = project_with_script()
    project.segments = []
    apply_subtitles(project)
    assert project.subtitle_warnings == []
    apply_subtitles(project, transcribed=True)
    assert any("no overlapping" in warning for warning in project.subtitle_warnings)


@pytest.mark.parametrize("dirty", [False, True])
async def test_translation_stage_never_resolves_provider_or_builds_glossary(monkeypatch, dirty):
    project = project_with_script()
    line = project.segments[0]
    line.translate_dirty = dirty
    line.translated_text = "Manually edited English"
    monkeypatch.setattr(stages, "resolve_provider", unexpected)
    monkeypatch.setattr(stages, "ensure_glossary", unexpected)
    with pytest.raises(stages.StageSkipped, match="translation is skipped"):
        await stages.run_translate(project, job(project), noop)
    assert line.translated_text == "Manually edited English"
    assert not line.translate_dirty
    with pytest.raises(stages.StageError, match="edit the English text"):
        await stages.translate_one(project, object(), line, noop)


async def test_glossary_and_provider_resolution_defenses(monkeypatch):
    project = project_with_script()
    monkeypatch.setattr(stages, "get_provider_class", unexpected)
    with pytest.raises(stages.StageError, match="English SRT"):
        stages.resolve_provider(project, "translation")
    assert not await stages.ensure_glossary(project, object(), noop)


async def test_synthesis_preflight_happens_before_any_provider_or_partial_audio(monkeypatch):
    project = project_with_script()
    project.segments[0].translated_text = "Ready to say"
    missing = Segment(start=3, end=4, source_text="unmatched")
    project.segments.append(missing)
    monkeypatch.setattr(stages, "resolve_provider", unexpected)
    monkeypatch.setattr(stages, "_synthesize_segment", unexpected)
    with pytest.raises(stages.StageError, match="Enter English text"):
        await stages.run_synthesize(project, job(project, "synthesize"), noop)
    with pytest.raises(stages.StageError, match="Enter English text"):
        await stages.synthesize_one(project, object(), missing, noop)


async def test_unmatched_cue_requires_valid_speaker_before_any_synthesis(monkeypatch):
    project = project_with_script()
    project.segments = []
    apply_subtitles(project, transcribed=True)
    line = project.segments[0]
    assert line.translated_text == "English line" and not line.source_text
    assert project.subtitle_source_segments == []
    monkeypatch.setattr(stages, "resolve_provider", unexpected)
    with pytest.raises(stages.StageError, match="Choose a speaker"):
        await stages.run_synthesize(project, job(project, "synthesize"), noop)
    line.speaker_id = "nonexistent"
    with pytest.raises(stages.StageError, match="Choose a speaker"):
        stages.require_english_text(project, project.segments)
    line.speaker_id = project.speakers[0].id
    stages.require_english_text(project, project.segments)
    # Re-import must not mistake the editable cue for original source ASR.
    apply_subtitles(project)
    assert project.subtitle_source_segments == []
    assert len(project.segments) == 1 and project.segments[0].speaker_id == ""


async def test_no_detected_speakers_gives_actionable_transcription_recovery(monkeypatch):
    project = project_with_script()
    project.speakers = []
    project.segments = []
    apply_subtitles(project, transcribed=True)
    monkeypatch.setattr(stages, "resolve_provider", unexpected)
    with pytest.raises(stages.StageError, match="rerun Transcribe.*diarization provider"):
        await stages.run_synthesize(project, job(project, "synthesize"), noop)


async def test_overlap_preflight_blocks_before_tts_and_can_be_fixed_by_retiming(monkeypatch):
    project = project_with_script()
    first = project.segments[0]
    first.translated_text = "First"
    second = Segment(start=1, end=3, source_text="", translated_text="Second",
                     speaker_id=first.speaker_id)
    project.segments.append(second)
    monkeypatch.setattr(stages, "resolve_provider", unexpected)
    with pytest.raises(stages.StageError, match="overlap.*adjust"):
        await stages.run_synthesize(project, job(project, "synthesize"), noop)
    with pytest.raises(stages.StageError, match="overlap.*adjust"):
        await stages.synthesize_one(project, object(), second, noop)
    second.start = 2
    stages.require_english_text(project, project.segments)


def test_reference_span_with_unknown_source_text_does_not_invent_a_transcript():
    project = project_with_script()
    first = project.segments[0]
    first.start, first.end = 0, 0.5
    unknown = Segment(start=0.6, end=1.5, source_text="", translated_text="Supplied English",
                      speaker_id=first.speaker_id)
    project.segments.append(unknown)
    # Either line can expand across the untranslated source gap; neither can use
    # a partial transcript or the English subtitle as the source reference text.
    assert stages.style_reference_span(project, unknown) == (0, 1.5, "")
    assert stages.style_reference_span(project, first) == (0, 1.5, "")


async def test_source_and_english_edits_do_not_create_translation_work():
    project = project_with_script()
    apply_subtitles(project)
    store.save(project)
    sid = project.segments[0].id
    updated = await update_segment(project.id, sid, SegmentPatchBody(source_text="corrected"))
    assert updated.translated_text == "English line" and not updated.translate_dirty
    project = store.load(project.id)
    project.segments[0].translate_dirty = True  # stale legacy dirty state
    store.save(project)
    updated = await update_segment(project.id, sid,
                                   SegmentPatchBody(translated_text="Edited English"))
    assert not updated.translate_dirty and updated.synth_dirty


async def test_segment_translate_api_rejects_and_auto_pipeline_excludes_translate(monkeypatch):
    project = project_with_script()
    store.save(project)
    monkeypatch.setattr(orchestrator.engine, "submit", noop)
    monkeypatch.setattr(orchestrator, "resolve_provider", unexpected)
    with pytest.raises(HTTPException, match="English SRT") as exc:
        await regenerate_segment(project.id, project.segments[0].id,
                                 RegenerateBody(stages=["translate", "synthesize"]))
    assert exc.value.status_code == 400
    assert "translate" not in orchestrator.start_pipeline_job(project.id).stages


async def test_explicit_translation_pipeline_skips_without_loading_provider(monkeypatch):
    project = project_with_script()
    store.save(project)
    monkeypatch.setattr(stages, "resolve_provider", unexpected)
    monkeypatch.setattr(stages, "ensure_glossary", unexpected)
    run = orchestrator._pipeline_runner(project.id, {"translate": "pending"})
    await run(job(project))
    assert store.load(project.id).stage("translate").status == "skipped"


async def test_previously_queued_segment_translate_is_guarded_before_resolution(monkeypatch):
    project = project_with_script()
    store.save(project)
    monkeypatch.setattr(orchestrator, "resolve_provider", unexpected)
    segment = project.segments[0]
    queued = Job(project_id=project.id, kind="segment", segment_id=segment.id,
                 stages=["translate", "synthesize"])
    with pytest.raises(ValueError, match="edit the English text"):
        await orchestrator._segment_runner(project.id, segment.id)(queued)


async def test_queued_segment_synthesis_preflights_before_provider_resolution(monkeypatch):
    project = project_with_script()
    store.save(project)
    monkeypatch.setattr(orchestrator, "resolve_provider", unexpected)
    segment = project.segments[0]
    queued = Job(project_id=project.id, kind="segment", segment_id=segment.id,
                 stages=["synthesize"])
    with pytest.raises(stages.StageError, match="Enter English text"):
        await orchestrator._segment_runner(project.id, segment.id)(queued)


async def test_retranscription_reapplies_original_cues_and_runs_asr_and_diarization(monkeypatch):
    project = project_with_script()
    vocals = store.resolve(project, "audio/vocals.wav")
    vocals.parent.mkdir(parents=True, exist_ok=True)
    vocals.touch()
    calls = []

    class ASR(ASRProvider):
        meta = ProviderMeta(id="test.asr", name="test", kind="asr")

        async def transcribe(self, audio, language, progress):
            calls.append("asr")
            return [ASRSegment(start=0, end=1, text="fresh"),
                    ASRSegment(start=1, end=2, text="transcript")]

    class Diarizer(DiarizationProvider):
        meta = ProviderMeta(id="test.diarization", name="test", kind="diarization")

        async def diarize(self, audio, segments, progress):
            calls.append("diarization")
            return ["speaker"] * len(segments)

    def resolve(project, kind):
        assert kind in ("asr", "diarization")
        return ASR() if kind == "asr" else Diarizer()

    async def reference(project, speaker, vocals):
        speaker.reference_path = f"speakers/{speaker.id}/reference.wav"

    monkeypatch.setattr(stages, "resolve_provider", resolve)
    monkeypatch.setattr(stages, "_build_speaker_reference", reference)
    original_cues = project.subtitle_cues.copy()
    for _ in range(2):
        await stages.run_transcribe(project, job(project, "transcribe"), noop)
        assert len(project.segments) == 1
        assert project.segments[0].source_text == "fresh transcript"
        assert project.segments[0].translated_text == "English line"
        assert project.subtitle_cues == original_cues
        assert project.speakers[0].reference_path
        assert len(project.subtitle_source_segments) == 2
        assert [s.source_text for s in project.subtitle_source_segments] == ["fresh", "transcript"]
        assert all(s.speaker_id == project.speakers[0].id
                   for s in project.subtitle_source_segments)
        assert project.stage("translate").status == "skipped"
        project.segments[0].translated_text = "old manual override"
    assert calls == ["asr", "diarization", "asr", "diarization"]


async def test_delivery_analysis_is_available_without_translation(monkeypatch):
    project = project_with_script()
    apply_subtitles(project)
    vocals = store.resolve(project, "audio/vocals.wav")
    vocals.parent.mkdir(parents=True, exist_ok=True)
    vocals.touch()
    seen = []

    class TTS(TTSProvider):
        meta = ProviderMeta(id="test.tts", name="test", kind="tts")

        async def synthesize(self, request, output, progress):
            raise AssertionError("synthesis is replaced by a capture helper")

    async def detect(audio, lines):
        return {line.id: "animated" for line in lines}

    async def synthesize(project, provider, line, vocals, progress):
        seen.append((line.translated_text, line.delivery()))

    async def checkpoint(project):
        pass

    monkeypatch.setattr(stages, "resolve_provider", lambda *args: TTS())
    monkeypatch.setattr(stages.prosody, "detect_delivery", detect)
    monkeypatch.setattr(stages, "_synthesize_segment", synthesize)
    monkeypatch.setattr(stages, "_checkpoint", checkpoint)
    await stages.run_synthesize(project, job(project, "synthesize"), noop)
    assert seen == [("English line", "animated")]


async def test_deferred_duration_validation_precedes_asr(monkeypatch):
    project = project_with_script()
    project.media.duration = 1
    monkeypatch.setattr(stages, "resolve_provider", unexpected)
    with pytest.raises(stages.StageError, match="beyond the video duration"):
        await stages.run_transcribe(project, job(project, "transcribe"), noop)
