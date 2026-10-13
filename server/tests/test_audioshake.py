"""Exercise the documented AudioShake Tasks API without uploading audio or spending credits."""
from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path

import httpx
import pytest

from app.media import ffmpeg
from app.providers.separation import audioshake


def _write_wav(path, *, duration=1.0, rate=48000, channels=2, width=2, payload=b""):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(payload.ljust(round(duration * rate) * channels * width, b"\x00"))


def _pcm(path):
    with wave.open(str(path), "rb") as wav:
        return wav.readframes(wav.getnframes())


def _task(dialogue="processing", music_fx="processing"):
    return {
        "id": "task_123",
        "assetId": "asset_123",
        "targets": [
            {
                "id": f"target_{model}", "model": model, "status": status,
                "formats": ["wav"], "error": None,
                "output": [{"name": f"{model}.wav", "format": "wav",
                            "link": f"https://storage.example/{model}.wav"}]
                if status == "completed" else [],
            }
            for model, status in (("music_fx", music_fx), ("dialogue", dialogue))
        ],
    }


@pytest.fixture
def setup_provider(monkeypatch, tmp_path):
    audio = tmp_path / "original.wav"
    audio.write_bytes(b"input audio")
    vocals = tmp_path / "vocals.wav"
    background = tmp_path / "background.wav"
    events = []
    requests = []
    real_client = httpx.AsyncClient

    def install(handler, **options):
        async def record(request):
            requests.append(request)
            return await handler(request)

        monkeypatch.setattr(
            audioshake.httpx, "AsyncClient",
            lambda **kwargs: real_client(transport=httpx.MockTransport(record), **kwargs),
        )
        return audioshake.AudioShakeSeparationProvider(
            {"api_key": "test-secret-key", "poll_interval": 0.001, **options}
        )

    async def standardize(src, dst):
        _write_wav(dst, payload=src.read_bytes())

    async def duration(path):
        return 1.0

    monkeypatch.setattr(ffmpeg, "to_std_wav", standardize)
    monkeypatch.setattr(ffmpeg, "wav_duration", duration)
    return install, audio, vocals, background, events, requests


def _upload_response():
    return httpx.Response(200, json={"id": "asset_123", "format": "wav", "name": "original.wav"})


def test_provider_metadata_and_cheap_availability():
    cls = audioshake.AudioShakeSeparationProvider
    assert cls.meta.separation_target == "dialogue"
    assert cls.meta.runtime == "cloud"
    assert cls({}).available() == (False, "api_key not configured")
    assert cls({"api_key": "  "}).available()[0] is False
    assert cls({"api_key": "configured"}).available() == (True, "ready")
    assert next(f for f in cls.meta.fields if f.key == "api_key").type == "secret"


async def test_documented_upload_poll_download_contract(setup_provider):
    install, audio, vocals, background, events, requests = setup_provider
    responses = iter([_task("completed"), _task("completed", "completed")])

    async def handler(request):
        if request.url.host == "api.audioshake.ai":
            assert request.headers["x-api-key"] == "test-secret-key"
            if request.url.path == "/assets":
                assert request.method == "POST"
                assert request.headers["content-type"].startswith("multipart/form-data;")
                body = await request.aread()
                assert b'name="file"; filename="original.wav"' in body
                assert b"Content-Type: audio/wav" in body
                assert b"input audio" in body
                return _upload_response()
            if request.url.path == "/tasks":
                assert request.method == "POST"
                assert json.loads(await request.aread()) == {
                    "assetId": "asset_123",
                    "targets": [{"model": "dialogue", "formats": ["wav"]},
                                {"model": "music_fx", "formats": ["wav"]}],
                }
                return httpx.Response(200, json=_task())
            assert request.method == "GET"
            assert request.url.path == "/tasks/task_123"
            return httpx.Response(200, json=next(responses))
        assert "x-api-key" not in request.headers
        assert request.method == "GET"
        if request.url.host == "storage.example":
            return httpx.Response(302, headers={"Location": f"https://cdn.example{request.url.path}"})
        assert request.url.host == "cdn.example"
        return httpx.Response(200, content=request.url.path.encode())

    provider = install(handler)
    await provider.separate(audio, vocals, background, lambda f, m: events.append((f, m)))
    assert _pcm(vocals).startswith(b"/dialogue.wav")
    assert _pcm(background).startswith(b"/music_fx.wav")
    assert events[-1] == (1.0, "done")
    assert [f for f, _ in events] == sorted(f for f, _ in events)
    assert any("1/2 targets" in m for _, m in events)
    assert len(requests) == 8
    assert not list(audio.parent.glob(".audioshake-*"))


@pytest.mark.parametrize("operation,status", [("upload", 401), ("task", 402), ("poll", 500)])
async def test_http_failures_are_reported(setup_provider, operation, status):
    install, audio, vocals, background, events, _ = setup_provider

    async def handler(request):
        actual = {"/assets": "upload", "/tasks": "task"}.get(request.url.path, "poll")
        if actual == operation:
            return httpx.Response(status, text="private error response")
        if actual == "upload":
            return _upload_response()
        return httpx.Response(200, json=_task())

    provider = install(handler)
    with pytest.raises(RuntimeError, match=f"HTTP error {status}"):
        await provider.separate(audio, vocals, background, lambda f, m: events.append((f, m)))
    assert not vocals.exists() and not background.exists()
    assert all(f < 1 for f, _ in events)


@pytest.mark.parametrize("bad_body,match", [
    ({"error": {"message": "failed"}}, "create task failed"),
    ({"status": "failed"}, "create task failed"),
    ([], "invalid response"),
    ({}, "missing a valid id"),
    ({"id": "task_123", "targets": []}, "both dialogue and music_fx"),
    ({"id": "task_123", "targets": None}, "missing targets"),
])
async def test_malformed_or_failed_tasks(setup_provider, bad_body, match):
    install, audio, vocals, background, _, _ = setup_provider

    async def handler(request):
        return _upload_response() if request.url.path == "/assets" else httpx.Response(
            200, json=bad_body,
        )

    with pytest.raises(RuntimeError, match=match):
        await install(handler).separate(audio, vocals, background, lambda *_: None)


@pytest.mark.parametrize("mutation,match", [
    (lambda t: t["targets"][0].update(status="error", error={"code": 7, "message": "no credits"}),
     "music_fx target failed: no credits"),
    (lambda t: t["targets"][0].update(status="unknown"), "invalid status"),
    (lambda t: t["targets"].append(t["targets"][0]), "duplicate music_fx"),
    (lambda t: t["targets"][0].update(output=[]), "exactly one WAV"),
    (lambda t: t["targets"][0].update(output=None), "missing output files"),
    (lambda t: t["targets"][0].update(output=[None]), "invalid output files"),
    (lambda t: t["targets"][0]["output"][0].update(format="mp3"), "exactly one WAV"),
    (lambda t: t["targets"][0]["output"][0].update(link=None), "missing a download link"),
    (lambda t: t["targets"][0]["output"][0].update(link="file:///etc/passwd"),
     "invalid download link"),
])
async def test_target_failures_and_missing_results(setup_provider, mutation, match):
    install, audio, vocals, background, _, requests = setup_provider
    task = _task("completed", "completed")
    mutation(task)

    async def handler(request):
        return _upload_response() if request.url.path == "/assets" else httpx.Response(200, json=task)

    with pytest.raises(RuntimeError, match=match):
        await install(handler).separate(audio, vocals, background, lambda *_: None)
    assert all(r.url.host == "api.audioshake.ai" for r in requests)
    assert not vocals.exists() and not background.exists()


@pytest.mark.parametrize("failure", ["download", "empty", "conversion", "cancel", "publish"])
async def test_failure_preserves_outputs_and_cleans_temporary_files(
    setup_provider, monkeypatch, failure,
):
    install, audio, vocals, background, _, _ = setup_provider
    vocals.write_bytes(b"old dialogue")
    background.write_bytes(b"old background")

    async def handler(request):
        if request.url.path == "/assets":
            return _upload_response()
        if request.url.path == "/tasks":
            return httpx.Response(200, json=_task("completed", "completed"))
        if request.url.path == "/music_fx.wav":
            if failure == "cancel":
                raise asyncio.CancelledError
            if failure == "download":
                return httpx.Response(503)
            if failure == "empty":
                return httpx.Response(200, content=b"")
        return httpx.Response(200, content=b"stem data")

    if failure == "conversion":
        conversions = 0

        async def failing_conversion(src, dst):
            nonlocal conversions
            conversions += 1
            dst.write_bytes(b"partial conversion")
            if conversions == 2:
                raise RuntimeError("conversion failed")

        monkeypatch.setattr(ffmpeg, "to_std_wav", failing_conversion)

    if failure == "publish":
        original_replace = Path.replace

        def fail_second_replace(source, destination):
            if destination == background and source.name == "ready.wav":
                raise OSError("publication failed")
            return original_replace(source, destination)

        monkeypatch.setattr(Path, "replace", fail_second_replace)

    expected = {"cancel": asyncio.CancelledError, "publish": OSError}.get(failure, RuntimeError)
    with pytest.raises(expected):
        await install(handler).separate(audio, vocals, background, lambda *_: None)
    assert vocals.read_bytes() == b"old dialogue"
    assert background.read_bytes() == b"old background"
    assert not list(audio.parent.glob(".audioshake-*"))
    assert sorted(p.name for p in audio.parent.iterdir()) == sorted(
        [audio.name, vocals.name, background.name]
    )


async def test_total_timeout_bounds_in_flight_requests(setup_provider):
    install, audio, vocals, background, _, _ = setup_provider

    async def handler(request):
        await asyncio.sleep(10)
        raise AssertionError("request should have been cancelled")

    with pytest.raises(TimeoutError, match="AudioShake separation exceeded"):
        await install(handler, timeout=0.01).separate(audio, vocals, background, lambda *_: None)


@pytest.mark.parametrize("option", [0, -1, "nan", "inf", "not a number"])
async def test_invalid_timeout_fails_before_upload(setup_provider, option):
    install, audio, vocals, background, _, requests = setup_provider

    async def handler(request):
        raise AssertionError("invalid configuration should not make any request")

    with pytest.raises(ValueError, match="positive finite number"):
        await install(handler, timeout=option).separate(audio, vocals, background, lambda *_: None)
    assert requests == []


async def test_malformed_upload_response(setup_provider):
    install, audio, vocals, background, _, _ = setup_provider

    async def handler(request):
        return httpx.Response(200, text="not json")

    with pytest.raises(RuntimeError, match="upload returned invalid JSON"):
        await install(handler).separate(audio, vocals, background, lambda *_: None)


async def test_transport_error_reports_operation_without_secret_url(setup_provider):
    install, audio, vocals, background, _, _ = setup_provider

    async def handler(request):
        raise httpx.ConnectError("secret response", request=request)

    with pytest.raises(RuntimeError, match=r"AudioShake HTTP request failed \(ConnectError\)"):
        await install(handler).separate(audio, vocals, background, lambda *_: None)


@pytest.mark.parametrize("bad_output,match", [
    ({"duration": 0.5}, "duration .* does not match input"),
    ({"duration": 1.2}, "duration .* does not match input"),
    ({"duration": 0}, "duration .* does not match input"),
    ({"channels": 1}, "not 48 kHz stereo PCM16"),
    ({"rate": 44100}, "not 48 kHz stereo PCM16"),
    ({"width": 1}, "not 48 kHz stereo PCM16"),
])
async def test_invalid_output_audio_is_not_published(setup_provider, monkeypatch, bad_output, match):
    install, audio, vocals, background, _, _ = setup_provider
    vocals.write_bytes(b"old dialogue")
    background.write_bytes(b"old background")
    converted = 0

    async def standardize(src, dst):
        nonlocal converted
        converted += 1
        _write_wav(dst, **(bad_output if converted == 2 else {}))

    async def handler(request):
        if request.url.path == "/assets":
            return _upload_response()
        if request.url.path == "/tasks":
            return httpx.Response(200, json=_task("completed", "completed"))
        return httpx.Response(200, content=b"raw audio")

    monkeypatch.setattr(ffmpeg, "to_std_wav", standardize)
    with pytest.raises(RuntimeError, match=match):
        await install(handler).separate(audio, vocals, background, lambda *_: None)
    assert vocals.read_bytes() == b"old dialogue"
    assert background.read_bytes() == b"old background"
    assert not list(audio.parent.glob(".audioshake-*"))


def test_validation_allows_small_resampling_boundary_rounding(tmp_path):
    dialogue = tmp_path / "dialogue.wav"
    background = tmp_path / "background.wav"
    _write_wav(dialogue, duration=1 - 1 / 48000)
    _write_wav(background, duration=1 + 1 / 48000)
    audioshake._validate_stems(dialogue, background, 1.0)


def test_validation_rejects_mismatched_stems(tmp_path):
    dialogue = tmp_path / "dialogue.wav"
    background = tmp_path / "background.wav"
    _write_wav(dialogue, duration=0.96)
    _write_wav(background, duration=1.04)
    with pytest.raises(RuntimeError, match="stem durations do not match"):
        audioshake._validate_stems(dialogue, background, 1.0)
