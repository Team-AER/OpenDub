"""Dependency scheduling regressions, without model loading or media subprocesses."""
from __future__ import annotations

import asyncio

import pytest

from app import config, store
from app.models import STAGE_ORDER, Project, Segment, StageState
from app.pipeline import orchestrator, stages


@pytest.fixture
def queued_job(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    submitted = {}

    def submit(job, runner, *, cleanup):
        submitted.update(job=job, runner=runner, cleanup=cleanup)

    monkeypatch.setattr(orchestrator.engine, "submit", submit)
    return submitted


def completed_project() -> Project:
    project = Project(name="Previously rendered")
    project.segments = [Segment(start=0, end=1, source_text="hello", translated_text="bonjour",
                                translate_dirty=False, synth_dirty=False)]
    project.stages = {key: StageState(status="done") for key in STAGE_ORDER}
    project.stage("songs").status = "skipped"
    project.stage("lipsync").status = "skipped"
    return project


@pytest.mark.parametrize("changed", ["separate", "transcribe", "translate", "synthesize", "mix"])
def test_automatic_run_includes_completed_dependants(queued_job, changed):
    project = completed_project()
    project.stage(changed).status = "dirty"
    store.save(project)

    job = orchestrator.start_pipeline_job(project.id)

    assert job.stages == STAGE_ORDER[STAGE_ORDER.index(changed):]
    assert "mix" in job.stages and "render" in job.stages


@pytest.mark.parametrize("field,first", [("translate_dirty", "translate"),
                                        ("synth_dirty", "synthesize")])
def test_segment_dirty_flags_rebuild_completed_mix(queued_job, field, first):
    project = completed_project()
    setattr(project.segments[0], field, True)
    store.save(project)

    assert orchestrator.start_pipeline_job(project.id).stages == STAGE_ORDER[
        STAGE_ORDER.index(first):
    ]


def test_intentionally_skipped_stages_do_not_rerun_completed_pipeline(queued_job):
    project = completed_project()
    store.save(project)

    with pytest.raises(ValueError, match="all stages are already done"):
        orchestrator.start_pipeline_job(project.id)


def test_skipped_song_detection_runs_when_enabled(queued_job):
    project = completed_project()
    project.song_mode = "keep_original"
    store.save(project)

    assert orchestrator.start_pipeline_job(project.id).stages[0] == "songs"


def test_empty_legacy_transcript_is_recovered(queued_job):
    project = completed_project()
    project.segments = []
    store.save(project)

    assert orchestrator.start_pipeline_job(project.id).stages == STAGE_ORDER[STAGE_ORDER.index("transcribe"):]


def test_imported_english_script_excludes_translation(queued_job):
    project = completed_project()
    project.script_source = "english_srt"
    project.stage("separate").status = "dirty"
    store.save(project)

    assert orchestrator.start_pipeline_job(project.id).stages == [
        key for key in STAGE_ORDER[1:] if key != "translate"
    ]


@pytest.mark.asyncio
async def test_render_uses_mix_built_after_new_synthesis(queued_job, monkeypatch):
    project = completed_project()
    project.stage("separate").status = "dirty"
    store.save(project)
    # Model the stale-output failure: an old mix still exists when new voices are generated.
    artifacts = {"voice": "old", "mix": "old", "render": "old"}
    ran = []

    def runner(key):
        async def run(project, job, progress):
            ran.append(key)
            if key == "synthesize":
                artifacts["voice"] = "new"
            elif key == "mix":
                artifacts["mix"] = artifacts["voice"]
            elif key == "render":
                artifacts["render"] = artifacts["mix"]
            project.mark_downstream_dirty(key)
            return "completed"
        return run

    monkeypatch.setattr(stages, "STAGE_RUNNERS", {key: runner(key) for key in STAGE_ORDER})
    job = orchestrator.start_pipeline_job(project.id)
    await queued_job["runner"](job)

    assert artifacts["render"] == "new"
    assert ran.index("synthesize") < ran.index("mix") < ran.index("render")
    assert store.load(project.id).stage("mix").status == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_rerun_does_not_restore_stale_downstream_success(
    queued_job, monkeypatch, cancel
):
    project = completed_project()
    project.stage("separate").status = "dirty"
    store.save(project)

    async def separate(project, job, progress):
        project.mark_downstream_dirty("separate")
        return "new stems"

    async def transcribe(project, job, progress):
        if cancel:
            raise asyncio.CancelledError
        raise RuntimeError("ASR unavailable")

    monkeypatch.setitem(stages.STAGE_RUNNERS, "separate", separate)
    monkeypatch.setitem(stages.STAGE_RUNNERS, "transcribe", transcribe)
    job = orchestrator.start_pipeline_job(project.id)
    with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
        await queued_job["runner"](job)

    saved = store.load(project.id)
    assert saved.stage("separate").status == "done"
    assert saved.stage("transcribe").status == "error"
    for key in ("translate", "synthesize", "mix", "render"):
        assert saved.stage(key).status == "dirty", key
    assert all(state.status not in ("running", "queued") for state in saved.stages.values())


@pytest.mark.asyncio
async def test_explicit_failed_stage_invalidates_unselected_dependants(queued_job, monkeypatch):
    project = completed_project()
    store.save(project)

    async def synthesize(project, job, progress):
        raise RuntimeError("voice generation failed after replacing a take")

    monkeypatch.setitem(stages.STAGE_RUNNERS, "synthesize", synthesize)
    job = orchestrator.start_pipeline_job(project.id, ["synthesize"])
    assert job.stages == ["synthesize"]
    with pytest.raises(RuntimeError, match="voice generation failed"):
        await queued_job["runner"](job)

    saved = store.load(project.id)
    assert saved.stage("mix").status == "dirty"
    assert saved.stage("render").status == "dirty"
    assert saved.stage("translate").status == "done"


def test_cancel_before_start_preserves_completed_outputs(queued_job):
    project = completed_project()
    project.stage("separate").status = "dirty"
    before = {key: project.stage(key).status for key in STAGE_ORDER}
    store.save(project)

    job = orchestrator.start_pipeline_job(project.id)
    queued_job["cleanup"](job)

    saved = store.load(project.id)
    assert {key: saved.stage(key).status for key in STAGE_ORDER} == before
