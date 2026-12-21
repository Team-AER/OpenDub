"""SRT validation and public upload boundaries; no models or provider services are needed."""
from __future__ import annotations

import httpx
import pytest

from app import config, store
from app.api import projects
from app.main import app
from app.models import Job, MediaInfo, Project, Segment, StageState
from app.subtitles import MAX_SUBTITLE_BYTES, parse_srt, validate_subtitle_duration

SRT = b"1\n00:00:00,500 --> 00:00:01,750\nHello there!\n"


def test_parser_normalizes_bom_line_endings_styles_and_sorts():
    cues = parse_srt(
        "\ufeff2\r\n00:00:02.000 --> 00:00:03.000\r\n{\\an8}<i>Good</i>\r\n"
        "<font color=\"red\">morning</font> &amp; welcome.<br/>Again!\r\n\r\n"
        "1\r\n00:00:00,500 --> 00:00:02,000\r\nHello.\r\n"
    )
    assert [(c.index, c.start, c.end, c.text) for c in cues] == [
        (1, 0.5, 2.0, "Hello."),
        (2, 2.0, 3.0, "Good morning & welcome. Again!"),
    ]


@pytest.mark.parametrize("separator", ["\n\n", "\n\n\n", "\n\n\n\n", "\n \n\t\n\n"])
def test_parser_accepts_extra_blank_separator_lines(separator):
    cues = parse_srt(
        SRT.decode().rstrip() + separator
        + "2\n00:00:02,000 --> 00:00:03,000\nSecond cue.\n"
    )
    assert [(cue.index, cue.text) for cue in cues] == [(1, "Hello there!"), (2, "Second cue.")]


@pytest.mark.parametrize("payload", [
    b"", b"\xff", b"1\n00:00:00,500 --> 00:00:01,000\n<i></i>",
    b"text without a numbered cue", b"0\n00:00:00,000 --> 00:00:01,000\nHello",
    b"1\n-00:00:00,500 --> 00:00:01,000\nHello",
    b"1\n00:60:00,000 --> 00:60:01,000\nHello",
    b"1\n00:00:01,000 --> 00:00:01,000\nHello",
    b"1\n00:00:02,000 --> 00:00:01,000\nHello",
    b"1\nnan --> inf\nHello", SRT + b"\n1\n00:00:02,000 --> 00:00:03,000\nDuplicate",
    SRT + b"2\n00:00:02,000 --> 00:00:03,000\nMissing separator",
    SRT + b"\n2\n00:00:01,000 --> 00:00:02,000\nOverlap",
    b"a" * (MAX_SUBTITLE_BYTES + 1),
])
def test_parser_rejects_invalid_subtitles(payload):
    with pytest.raises(ValueError):
        parse_srt(payload)


def test_duration_validation():
    cues = parse_srt(SRT)
    validate_subtitle_duration(cues, 0)
    validate_subtitle_duration(cues, 1.75)
    with pytest.raises(ValueError, match="beyond the video duration"):
        validate_subtitle_duration(cues, 1.5)


@pytest.fixture
def isolated_projects(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(config, "load_settings", lambda: {})
    monkeypatch.setattr(projects.engine, "list", lambda pid=None: [])
    submitted = []

    def start(pid, stages):
        submitted.append((pid, stages))
        return Job(project_id=pid, kind="ingest", stages=stages)

    monkeypatch.setattr(projects.orchestrator, "start_pipeline_job", start)
    return submitted


@pytest.fixture
async def client(isolated_projects):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as instance:
        yield instance


def upload_files(payload=SRT, filename="English.srt"):
    return {
        "file": ("episode.mp4", b"video bytes", "video/mp4"),
        "subtitle_file": (filename, payload, "application/x-subrip"),
    }


async def test_create_english_srt_persists_cues_and_original(client, isolated_projects):
    response = await client.post(
        "/api/projects", files=upload_files(), data={"script_source": "english_srt"}
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["script_source"] == "english_srt"
    assert result["target_lang"] == "en"
    assert result["subtitle_filename"] == "English.srt"
    assert result["subtitle_cues"] == [
        {"index": 1, "start": 0.5, "end": 1.75, "text": "Hello there!"}
    ]
    assert result["stages"]["translate"]["status"] == "skipped"
    assert result["segments"] == []  # ASR still provides speaker/reference information later.
    assert store.resolve(result["id"], "subtitles.srt").read_bytes() == SRT
    assert isolated_projects == [(result["id"], ["ingest"])]


@pytest.mark.parametrize("data,files", [
    ({"script_source": "english_srt"}, {"file": ("x.mp4", b"video")}),
    ({"script_source": "english_srt", "target_lang": "fr"}, upload_files()),
    ({"script_source": "english_srt"}, upload_files(b"invalid")),
    ({"script_source": "english_srt"}, upload_files(filename="English.txt")),
    ({"script_source": "english_srt"}, upload_files(b"x" * (MAX_SUBTITLE_BYTES + 1))),
    ({}, upload_files()),
])
async def test_create_invalid_import_leaves_no_project(client, data, files, isolated_projects):
    response = await client.post("/api/projects", files=files, data=data)
    assert response.status_code == 400, response.text
    assert store.list_summaries() == []
    assert isolated_projects == []
    assert not config.PROJECTS_DIR.exists()


async def test_legacy_upload_defaults_to_translation(client):
    response = await client.post("/api/projects", files={"file": ("x.mp4", b"video")})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["script_source"] == "translation"
    assert result["subtitle_cues"] == [] and result["subtitle_filename"] == ""


async def test_import_replaces_script_preserves_asr_and_invalidates_audio(client):
    project = Project(
        name="Existing", media=MediaInfo(duration=4),
        segments=[Segment(start=0.5, end=1.75, source_text="こんにちは", speaker_id="spk_1",
                          translated_text="Old translation")],
        stages={key: StageState(status="done")
                for key in ("transcribe", "translate", "synthesize", "mix", "render")},
    )
    store.save(project)
    response = await client.put(
        f"/api/projects/{project.id}/subtitles", files={"subtitle_file": ("new.srt", SRT)}
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["script_source"] == "english_srt"
    assert result["segments"][0]["translated_text"] == "Hello there!"
    assert result["segments"][0]["source_text"] == "こんにちは"
    assert result["segments"][0]["translate_dirty"] is False
    assert result["segments"][0]["synth_dirty"] is True
    assert result["stages"]["translate"]["status"] == "skipped"
    assert result["stages"]["mix"]["status"] == "dirty"
    assert store.resolve(project, "subtitles.srt").read_bytes() == SRT


async def test_replacement_remaps_original_asr_boundaries_after_prior_consolidation(client):
    project = Project(
        name="Remapping", media=MediaInfo(duration=4),
        segments=[
            Segment(start=0, end=1, speaker_id="spk_1", source_text="first source",
                    translated_text="old first English"),
            Segment(start=2, end=3, speaker_id="spk_1", source_text="second source",
                    translated_text="old second English"),
        ],
    )
    store.save(project)
    response = await client.put(
        f"/api/projects/{project.id}/subtitles",
        files={"subtitle_file": ("wide.srt", b"1\n00:00:00,000 --> 00:00:03,000\nWide line\n")},
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["segments"]) == 1
    snapshot = response.json()["subtitle_source_segments"]
    assert [(line["start"], line["end"]) for line in snapshot] == [(0, 1), (2, 3)]
    assert all(not line["translated_text"] and not line["takes"] for line in snapshot)

    response = await client.put(
        f"/api/projects/{project.id}/subtitles",
        files={"subtitle_file": ("narrow.srt", b"1\n00:00:00,000 --> 00:00:01,000\nFirst only\n")},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert [(line["start"], line["end"], line["source_text"], line["translated_text"])
            for line in result["segments"]] == [
        (0, 1, "first source", "First only"),
        (2, 3, "second source", ""),
    ]
    assert any("2.000" in warning and "enter English text" in warning
               for warning in result["subtitle_warnings"])
    assert store.load(project.id).subtitle_source_segments[1].source_text == "second source"


@pytest.mark.parametrize("failure", ["invalid", "duration", "queued", "running"])
async def test_failed_replacement_preserves_manifest_and_source(client, monkeypatch, failure):
    original = b"1\n00:00:00,100 --> 00:00:00,400\nOriginal script.\n"
    project = Project(
        name="Original", media=MediaInfo(duration=1 if failure == "duration" else 4),
        script_source="english_srt", subtitle_filename="original.srt",
        subtitle_cues=parse_srt(original),
    )
    store.save(project)
    source = store.resolve(project, "subtitles.srt")
    source.write_bytes(original)
    before = store.resolve(project, "manifest.json").read_bytes()
    if failure in ("queued", "running"):
        monkeypatch.setattr(projects.engine, "list", lambda pid: [
            Job(project_id=pid, kind="pipeline", status=failure)
        ])
    response = await client.put(
        f"/api/projects/{project.id}/subtitles",
        files={"subtitle_file": ("replacement.srt", b"bad" if failure == "invalid" else SRT)},
    )
    assert response.status_code == (409 if failure in ("queued", "running") else 400)
    assert store.resolve(project, "manifest.json").read_bytes() == before
    assert source.read_bytes() == original


async def test_english_srt_rejects_other_language_without_partial_update(client):
    project = Project(name="Original", script_source="english_srt")
    store.save(project)
    response = await client.patch(
        f"/api/projects/{project.id}", json={"name": "Changed", "target_lang": "fr"}
    )
    assert response.status_code == 400
    assert store.load(project.id).name == "Original"
    assert store.load(project.id).target_lang == "en"


async def test_translation_provider_change_leaves_imported_script_clean(client):
    project = Project(
        name="Imported", script_source="english_srt",
        segments=[Segment(start=0, end=1, translated_text="Keep this")],
        stages={"translate": StageState(status="skipped"),
                "synthesize": StageState(status="done"), "mix": StageState(status="done")},
    )
    store.save(project)
    response = await client.patch(f"/api/projects/{project.id}", json={
        "pipeline": {"translation": {"provider_id": "translation.mock", "options": {"x": 1}}}
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["segments"][0]["translated_text"] == "Keep this"
    assert result["segments"][0]["translate_dirty"] is False
    assert result["stages"]["translate"]["status"] == "skipped"
    assert result["stages"]["synthesize"]["status"] == "done"
    assert result["stages"]["mix"]["status"] == "done"


def test_downstream_dirty_keeps_imported_translation_skipped():
    project = Project(name="Imported", script_source="english_srt")
    project.stage("translate").status = "done"
    project.stage("synthesize").status = "done"
    project.mark_downstream_dirty("transcribe")
    assert project.stage("translate").status == "skipped"
    assert project.stage("synthesize").status == "dirty"
