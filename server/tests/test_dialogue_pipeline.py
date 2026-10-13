"""Dialogue stems must never use the legacy song-vocal reinsertion path.

Synthetic tones test routing during overlap, not the quality of an ML separator.
"""
from __future__ import annotations

import shutil

import pytest

from app import store
from app.models import ASRSegment, Job, Project, ProviderChoice, Segment, SongRegion, Speaker
from app.pipeline import stages
from app.pipeline.audio import song_keep_spans
from app.providers.base import ASRProvider, ProviderMeta, SeparationProvider
from tests.test_songs import add_take, band_db, make_project, noop, wav_seconds, write_sine


def job(project):
    return Job(project_id=project.id, kind="pipeline")


def test_legacy_migration_and_produced_stem_provenance():
    legacy = Project.model_validate({"name": "legacy", "song_mode": "keep_original"})
    line = Segment(start=0, end=1, song_override=True)
    assert legacy.separation_target == "vocals"
    assert legacy.keeps_original(line)
    # Selecting a new provider does not change the meaning of existing artifacts.
    legacy.pipeline.separation = ProviderChoice(provider_id="separation.sam_audio")
    assert legacy.keeps_original(line)
    legacy.separation_target = "dialogue"
    legacy.pipeline.separation = ProviderChoice(provider_id="separation.demucs")
    assert not legacy.keeps_original(line)
    assert Project.model_validate_json(legacy.model_dump_json()).separation_target == "dialogue"


@pytest.mark.parametrize("fail", [False, True])
async def test_separate_records_target_only_after_success(monkeypatch, fail):
    project = make_project("provenance", 1)
    write_sine(store.resolve(project, "audio/original.wav"), 440, 1)
    project.stage("transcribe").status = "done"

    class Separator(SeparationProvider):
        meta = ProviderMeta(id="test.dialogue", kind="separation", name="test",
                            separation_target="dialogue")

        async def separate(self, audio, vocals_out, background_out, progress):
            if fail:
                raise RuntimeError("model failed")
            shutil.copyfile(audio, vocals_out)
            shutil.copyfile(audio, background_out)

    monkeypatch.setattr(stages, "resolve_provider", lambda *_: Separator())
    if fail:
        with pytest.raises(RuntimeError, match="model failed"):
            await stages.run_separate(project, job(project), noop)
        assert project.separation_target == "vocals"
        assert project.stage("transcribe").status == "done"
    else:
        await stages.run_separate(project, job(project), noop)
        assert project.separation_target == "dialogue"
        assert project.stage("transcribe").status == "dirty"


async def test_songs_skips_detector_and_keeps_user_annotations(monkeypatch):
    project = make_project("dialogue songs", 1)
    project.separation_target = "dialogue"
    line = Segment(start=0, end=1, song_detected=True, song_score=0.9, song_override=True)
    project.segments = [line]
    project.song_regions = [SongRegion(start=0, end=1), SongRegion(start=0, end=1, source="manual")]

    def unexpected(*_):
        pytest.fail("song detection must not load for dialogue stems")

    monkeypatch.setattr(stages, "resolve_provider", unexpected)
    with pytest.raises(stages.StageSkipped, match="keeps singing in the background"):
        await stages.run_songs(project, job(project), noop)
    assert not line.song_detected and line.song_score is None
    assert line.song_override is True
    assert [r.source for r in project.song_regions] == ["manual"]
    assert not project.keeps_original(line)
    assert song_keep_spans(project) == []


async def test_waveform_failure_cannot_leave_wrong_stem_semantics(monkeypatch):
    project = make_project("preview failure", 1)
    write_sine(store.resolve(project, "audio/original.wav"), 440, 1)
    project.stage("transcribe").status = "done"

    class Separator(SeparationProvider):
        meta = ProviderMeta(id="test.dialogue", kind="separation", name="test",
                            separation_target="dialogue")

        async def separate(self, audio, vocals_out, background_out, progress):
            shutil.copyfile(audio, vocals_out)
            shutil.copyfile(audio, background_out)

    async def fail_preview(*_):
        raise RuntimeError("preview failed")

    monkeypatch.setattr(stages, "resolve_provider", lambda *_: Separator())
    monkeypatch.setattr(stages.waveform, "generate_peaks", fail_preview)
    with pytest.raises(RuntimeError, match="preview failed"):
        await stages.run_separate(project, job(project), noop)
    assert project.separation_target == "dialogue"
    assert project.stage("transcribe").status == "dirty"


async def test_mix_preserves_singing_during_dialogue_without_reinserting_speech():
    project = make_project("overlap", 2)
    project.separation_target = "dialogue"
    # Background singing overlaps every dubbed line. Old song annotations are deliberately
    # left in place to catch either the take being skipped or source dialogue being reinserted.
    write_sine(store.resolve(project, "audio/vocals.wav"), 440, 2)
    write_sine(store.resolve(project, "audio/background.wav"), 660, 2)
    write_sine(store.resolve(project, "audio/song_vocals.wav"), 440, 2)
    line = Segment(start=0.5, end=1.5, song_override=True)
    project.segments = [line]
    project.song_regions = [SongRegion(start=0, end=2, source="manual")]
    add_take(project, line, 880)
    detail = await stages.run_mix(project, job(project), noop)
    output = store.resolve(project, "audio/dub_mix.wav")
    assert "singing retained in background" in detail
    assert not store.resolve(project, "audio/song_vocals.wav").exists()
    assert band_db(output, 440, 0.7, 1.3) < -75  # original dialogue absent
    assert band_db(output, 880, 0.7, 1.3) > -40  # replacement speech audible
    sung_during = band_db(output, 660, 0.7, 1.3)
    sung_alone = band_db(output, 660, 0.1, 0.4)
    assert sung_during > -45
    assert sung_during == pytest.approx(sung_alone, abs=0.5)
    assert wav_seconds(output) == pytest.approx(2, abs=0.002)


@pytest.mark.parametrize("raw,valid", [([], True), ([ASRSegment(start=0, end=1, text=" ")], False)])
async def test_empty_dialogue_transcription_and_song_only_mix(monkeypatch, raw, valid):
    project = make_project("song only", 1)
    project.separation_target = "dialogue"
    project.segments = [Segment(start=0, end=1, source_text="old lyrics")]
    project.speakers = [Speaker(name="old singer", color="#abcdef")]
    write_sine(store.resolve(project, "audio/vocals.wav"), 440, 1, amp=0)
    write_sine(store.resolve(project, "audio/background.wav"), 660, 1)
    stale = store.resolve(project, "audio/segments/old/take.wav")
    write_sine(stale, 440, 1)

    class EmptyASR(ASRProvider):
        meta = ProviderMeta(id="test.asr", kind="asr", name="test")

        async def transcribe(self, audio, language, progress):
            return raw

    def resolve(_, kind):
        assert kind == "asr", "empty ASR must not require diarization, translation, or TTS"
        return EmptyASR()

    monkeypatch.setattr(stages, "resolve_provider", resolve)
    if not valid:
        with pytest.raises(stages.StageError, match="no usable segments"):
            await stages.run_transcribe(project, job(project), noop)
        assert project.segments[0].source_text == "old lyrics"
        return

    await stages.run_transcribe(project, job(project), noop)
    assert project.segments == [] and project.speakers == []
    assert not stale.exists()
    project.stage("transcribe").status = "done"
    assert await stages.run_translate(project, job(project), noop) == "nothing to translate"
    assert await stages.run_synthesize(project, job(project), noop) == "nothing to synthesize"
    await stages.run_mix(project, job(project), noop)
    output = store.resolve(project, "audio/dub_mix.wav")
    assert band_db(output, 660, 0.1, 0.9) > -35
    assert band_db(output, 440, 0.1, 0.9) < -75


@pytest.mark.parametrize("has_segment,transcribed", [(False, False), (True, True)])
async def test_background_only_mix_does_not_hide_missing_work(has_segment, transcribed):
    project = make_project("unfinished dialogue", 1)
    project.separation_target = "dialogue"
    write_sine(store.resolve(project, "audio/background.wav"), 660, 1)
    if has_segment:
        project.segments = [Segment(start=0, end=1, source_text="needs a take")]
    if transcribed:
        project.stage("transcribe").status = "done"
    with pytest.raises(stages.StageError, match="no segments have an active take"):
        await stages.run_mix(project, job(project), noop)
