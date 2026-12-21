"""Project CRUD + pipeline-run routes.

Mounted under /api by main.py. See ARCHITECTURE.md "HTTP API".
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, get_args

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .. import config, store
from ..jobs import engine
from ..models import (
    GlossaryEntry,
    Job,
    Project,
    ProjectSummary,
    ProviderChoice,
    ProviderKind,
    ScriptSource,
    SongMode,
    StageKey,
    now,
)
from ..pipeline import glossary as glossary_utils
from ..pipeline import orchestrator
from ..pipeline.subtitle_mapping import apply_subtitles
from ..subtitles import MAX_SUBTITLE_BYTES, parse_srt, validate_subtitle_duration

router = APIRouter()

ALLOWED_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}

# kind -> stage that consumes that provider kind (ARCHITECTURE.md pipeline table)
KIND_STAGE: dict[str, StageKey] = {
    "separation": "separate",
    "asr": "transcribe",
    "diarization": "transcribe",
    "song_detection": "songs",
    "translation": "translate",
    "tts": "synthesize",
    "lipsync": "lipsync",
}

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


class ProjectPatchBody(BaseModel):
    name: str | None = None
    source_lang: str | None = None
    target_lang: str | None = None
    pipeline: dict[ProviderKind, ProviderChoice] | None = None
    song_mode: SongMode | None = None
    keep_untranscribed_vocals: bool | None = None
    # The whole glossary, replacing the current one (see pipeline.glossary.update_glossary).
    glossary: list[GlossaryEntry] | None = None


class PipelineRunBody(BaseModel):
    stages: list[StageKey] | None = None


def _load_or_404(pid: str) -> Project:
    project = store.load(pid)
    if project is None:
        raise HTTPException(404, f"project '{pid}' not found")
    return project


@router.get("/projects")
async def list_projects() -> list[ProjectSummary]:
    return store.list_summaries()


@router.post("/projects")
async def create_project(
    file: UploadFile = File(...),
    name: str | None = Form(None),
    source_lang: str = Form("ja"),
    target_lang: str = Form("en"),
    script_source: ScriptSource = Form("translation"),
    subtitle_file: UploadFile | None = File(None),
) -> Project:
    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"unsupported file extension '{ext or '(none)'}'; expected one of "
            f"{sorted(ALLOWED_EXTENSIONS)}",
        )

    if script_source == "english_srt" and target_lang != "en":
        raise HTTPException(400, "English SRT projects require target_lang 'en'")
    if script_source == "english_srt" and subtitle_file is None:
        raise HTTPException(400, "English SRT mode requires a subtitle_file (.srt)")
    if script_source != "english_srt" and subtitle_file is not None:
        raise HTTPException(400, "subtitle_file requires script_source 'english_srt'")
    subtitle_payload = await _read_subtitle(subtitle_file) if subtitle_file is not None else None
    try:
        cues = parse_srt(subtitle_payload) if subtitle_payload is not None else []
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    stem = Path(filename).stem
    project_name = (name or "").strip() or stem or "Untitled"
    project = Project(
        name=project_name, source_lang=source_lang, target_lang=target_lang,
        script_source=script_source,
        subtitle_filename=Path(subtitle_file.filename or "subtitles.srt").name
        if subtitle_file else "",
        subtitle_cues=cues,
    )
    if script_source == "english_srt":
        apply_subtitles(project)

    # Apply any global default pipeline (configs/settings.yaml -> defaults: {kind: provider_id}).
    defaults: dict[str, Any] = config.load_settings().get("defaults") or {}
    if translation := os.getenv("OPENDUB_DEFAULT_TRANSLATION"):
        defaults = {**defaults, "translation": translation}
    for kind, provider_id in defaults.items():
        if hasattr(project.pipeline, kind) and isinstance(provider_id, str) and provider_id:
            setattr(project.pipeline, kind, ProviderChoice(provider_id=provider_id))
    # `defaults: song_mode: keep_original` makes new projects keep sung passages.
    song_mode = defaults.get("song_mode")
    if isinstance(song_mode, str) and song_mode in get_args(SongMode):
        project.song_mode = song_mode  # type: ignore[assignment]

    dest_dir = store.project_dir(project.id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"source{ext}"
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
    finally:
        await file.close()

    project.source_filename = filename
    if subtitle_payload is not None:
        (dest_dir / "subtitles.srt").write_bytes(subtitle_payload)

    store.save(project)
    orchestrator.start_pipeline_job(project.id, ["ingest"])
    return project


@router.get("/projects/{pid}")
async def get_project(pid: str) -> Project:
    return _load_or_404(pid)


async def _read_subtitle(upload: UploadFile) -> bytes:
    try:
        if Path(upload.filename or "").suffix.lower() != ".srt":
            raise HTTPException(400, "subtitle_file must have a .srt extension")
        payload = await upload.read(MAX_SUBTITLE_BYTES + 1)
        if len(payload) > MAX_SUBTITLE_BYTES:
            raise HTTPException(400, "subtitle file exceeds the 2 MiB limit")
        return payload
    finally:
        await upload.close()


@router.put("/projects/{pid}/subtitles")
async def import_subtitles(pid: str, subtitle_file: UploadFile = File(...)) -> Project:
    _load_or_404(pid)
    payload = await _read_subtitle(subtitle_file)
    try:
        cues = parse_srt(payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    async with store.lock(pid):
        project = _load_or_404(pid)
        if any(job.status in ("queued", "running") for job in engine.list(pid)):
            raise HTTPException(409, "wait for active jobs to finish before importing subtitles")
        try:
            validate_subtitle_duration(cues, project.media.duration if project.media else 0)
            project.script_source = "english_srt"
            project.target_lang = "en"
            project.subtitle_filename = Path(subtitle_file.filename or "subtitles.srt").name
            project.subtitle_cues = cues
            project.subtitle_warnings = []
            apply_subtitles(project)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        dest = store.resolve(project, "subtitles.srt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_suffix(".srt.tmp")
        try:
            temporary.write_bytes(payload)
            temporary.replace(dest)
        finally:
            temporary.unlink(missing_ok=True)
        store.save(project)
    engine.bus.publish_project(project)
    return project


@router.delete("/projects/{pid}")
async def delete_project(pid: str) -> dict[str, bool]:
    _load_or_404(pid)
    for job in engine.list(pid):
        if job.status in ("queued", "running"):
            await engine.cancel(job.id)
    ok = store.delete(pid)
    return {"ok": ok}


@router.patch("/projects/{pid}")
async def update_project(pid: str, body: ProjectPatchBody) -> Project:
    async with store.lock(pid):
        project = _load_or_404(pid)

        if (
            project.script_source == "english_srt"
            and body.target_lang is not None
            and body.target_lang != "en"
        ):
            raise HTTPException(400, "English SRT projects require target_lang 'en'")
        if body.name is not None:
            project.name = body.name
        if body.source_lang is not None:
            project.source_lang = body.source_lang
        if body.target_lang is not None:
            project.target_lang = body.target_lang

        if body.song_mode is not None and body.song_mode != project.song_mode:
            project.song_mode = body.song_mode
            # The songs stage must re-run (it is "skipped" in dub mode, so "done" alone would
            # not catch it), and every stage after it depends on which lines are kept.
            stage = project.stage("songs")
            if stage.status in ("done", "skipped", "error"):
                stage.status = "dirty"
                stage.updated_at = now()
            project.mark_downstream_dirty("songs")

        if (
            body.keep_untranscribed_vocals is not None
            and body.keep_untranscribed_vocals != project.keep_untranscribed_vocals
        ):
            project.keep_untranscribed_vocals = body.keep_untranscribed_vocals
            project.mark_downstream_dirty("synthesize")  # the mix must be rebuilt

        if body.glossary is not None:
            glossary_utils.update_glossary(project, body.glossary)

        if body.pipeline:
            for kind, choice in body.pipeline.items():
                current = project.pipeline.choice(kind)
                if current.provider_id == choice.provider_id and current.options == choice.options:
                    continue
                setattr(project.pipeline, kind, choice)
                if kind == "translation" and project.script_source == "english_srt":
                    continue
                stage_key = KIND_STAGE[kind]
                stage = project.stage(stage_key)
                if stage.status == "done":
                    stage.status = "dirty"
                    stage.updated_at = now()
                project.mark_downstream_dirty(stage_key)
                # translate/synthesize only process segments carrying their dirty flag, so a
                # provider change must also flag every segment — otherwise the re-run is a no-op
                # that flips the stage back to "done" without re-processing anything.
                if kind == "translation":
                    for seg in project.segments:
                        seg.translate_dirty = True
                elif kind == "tts":
                    for seg in project.segments:
                        seg.synth_dirty = True

        store.save(project)
    engine.bus.publish_project(project)
    return project


@router.post("/projects/{pid}/pipeline/run")
async def run_pipeline(pid: str, body: PipelineRunBody) -> Job:
    _load_or_404(pid)
    try:
        return orchestrator.start_pipeline_job(pid, body.stages)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
