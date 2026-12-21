"""Provider selection and separate voice references survive the short-clip pipeline."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from app import config, store
from app.main import app
from app.models import ASRSegment, Job, MediaInfo, Project, ProviderChoice
from app.pipeline import orchestrator, stages
from app.providers.base import ASRProvider, ProviderMeta, TTSProvider
from app.providers.diarization.ecapa_cluster import EcapaClusterDiarization, assign_speaker_labels


async def test_new_upload_uses_saved_diarization_default(monkeypatch):
    monkeypatch.setattr(config, "load_settings", lambda: {
        "defaults": {"diarization": "diarization.ecapa_cluster"},
    })
    # Ingest is unrelated to provider selection and would require a real video.
    monkeypatch.setattr(orchestrator, "start_pipeline_job", lambda *_: None)
    monkeypatch.setattr(EcapaClusterDiarization, "available", lambda *_: (True, "ready"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
    ) as client:
        response = await client.post("/api/projects", files={
            "file": ("voices.mp4", b"ingest-is-stubbed", "video/mp4"),
        })
    assert response.status_code == 200
    project = store.load(response.json()["id"])
    assert project.pipeline.diarization.provider_id == "diarization.ecapa_cluster"
    assert isinstance(stages.resolve_provider(project, "diarization"), EcapaClusterDiarization)


def test_unavailable_diarizer_does_not_fall_back_to_single_speaker(monkeypatch):
    project = Project(name="missing model")
    project.pipeline.diarization = ProviderChoice(provider_id="diarization.ecapa_cluster")
    monkeypatch.setattr(EcapaClusterDiarization, "available", lambda *_: (False, "unavailable"))
    with pytest.raises(stages.StageError, match="diarization.ecapa_cluster.*unavailable"):
        stages.resolve_provider(project, "diarization")


async def test_rare_speakers_get_separate_references_and_tts_prompts(monkeypatch):
    project = Project(name="four brief voices", media=MediaInfo(duration=8))
    project.pipeline.diarization = ProviderChoice(provider_id="diarization.ecapa_cluster")
    vocals = store.resolve(project, "audio/vocals.wav")
    vocals.parent.mkdir(parents=True, exist_ok=True)
    rate = 48000
    t = np.arange(rate * 2) / rate
    samples = np.concatenate([0.1 * np.sin(2 * np.pi * f * t) for f in (220, 330, 440, 550)])
    sf.write(vocals, np.column_stack([samples, samples]), rate, subtype="PCM_16")

    class ASR(ASRProvider):
        meta = ProviderMeta(id="test.asr", kind="asr", name="test")

        async def transcribe(self, audio, language, progress):
            return [ASRSegment(start=i * 2, end=(i + 1) * 2, text=f"Line {i}") for i in range(4)]

    class Diarizer(EcapaClusterDiarization):
        async def diarize(self, audio, segments, progress):
            # Exercise the real cleanup with controlled embeddings, without model downloads.
            return assign_speaker_labels(np.eye(4), [2.0] * 4, 0.55, min_lines=4)

    prompts = []

    class TTS(TTSProvider):
        meta = ProviderMeta(id="test.tts", kind="tts", name="test")

        async def synthesize(self, request, output, progress):
            prompts.append(request.speaker_reference)
            shutil.copyfile(request.segment_reference, output)

    providers = {"asr": ASR(), "diarization": Diarizer(), "tts": TTS()}
    monkeypatch.setattr(stages, "resolve_provider", lambda _, kind: providers[kind])
    job = Job(project_id=project.id, kind="pipeline")
    detail = await stages.run_transcribe(project, job, lambda *_: None)
    assert "4 speaker(s); diarization: diarization.ecapa_cluster" in detail
    assert len(project.speakers) == 4
    references = [store.resolve(project, speaker.reference_path) for speaker in project.speakers]
    assert len(set(references)) == 4
    assert len({hashlib.sha256(path.read_bytes()).hexdigest() for path in references}) == 4
    for segment in project.segments:
        segment.translated_text = segment.source_text
    store.save(project)
    await stages.run_synthesize(project, job, lambda *_: None)
    assert [Path(prompt) for prompt in prompts] == references
    assert all(segment.active_take() is not None for segment in project.segments)
