"""IndexTTS provider contracts without the model: availability probes, slot fitting with the
duration factor, worker protocol glue."""
from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from app.models import TTSRequest
from app.providers.base import REGISTRY, load_all
from app.providers.tts import _indextts_runner as runner
from app.providers.tts import indextts


@pytest.fixture
def configured(tmp_path):
    repo = tmp_path / "index-tts"
    (repo / "indextts").mkdir(parents=True)
    (repo / "indextts" / "infer_v2_5.py").write_text("", encoding="utf-8")
    model_dir = tmp_path / "checkpoints"
    model_dir.mkdir()
    for name in ("config.yaml", "gpt.pth"):
        (model_dir / name).write_bytes(b"")
    return indextts.IndexTTSProvider({
        "repo_dir": str(repo), "python_bin": sys.executable, "model_dir": str(model_dir),
    })


def test_registered_with_cheap_availability_probe():
    load_all()
    cls = REGISTRY["tts.indextts"]
    assert cls.meta.kind == "tts" and cls.meta.runtime == "local"
    assert cls().available() == (False, "repo_dir is not configured")


def test_availability_reports_each_missing_piece(configured, tmp_path):
    assert configured.available()[0]
    configured.options["model_dir"] = str(tmp_path / "missing")
    assert configured.available() == (
        False, "model_dir must contain the IndexTTS-2.5 weights (config.yaml, gpt.pth, ...)",
    )
    configured.options["python_bin"] = "/definitely/missing/python"
    assert "python_bin" in configured.available()[1]
    configured.options["repo_dir"] = str(tmp_path / "not-a-checkout")
    assert configured.available() == (
        False, "repo_dir must be an index-tts checkout with IndexTTS-2.5 support",
    )


def test_defaults_derive_from_the_checkout(tmp_path):
    repo = tmp_path / "index-tts"
    (repo / "indextts").mkdir(parents=True)
    (repo / "indextts" / "infer_v2_5.py").write_text("", encoding="utf-8")
    provider = indextts.IndexTTSProvider({"repo_dir": str(repo)})
    assert provider._model_dir() == repo / "checkpoints"
    assert "python_bin" in provider.available()[1]  # no .venv in the fake checkout
    venv_python = repo / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")
    venv_python.chmod(0o755)
    assert provider._python() == str(venv_python)


def test_short_isolated_reference_is_accepted(configured, tmp_path, monkeypatch):
    speaker = tmp_path / "speaker.wav"
    segment = tmp_path / "segment.wav"
    speaker.write_bytes(b"RIFF")
    segment.write_bytes(b"RIFF")

    async def wav_duration(path: Path) -> float:
        return 0.92 if path == speaker else 0.82

    monkeypatch.setattr(indextts.ffmpeg, "wav_duration", wav_duration)
    req = TTSRequest(text="Thank you for watching", speaker_reference=str(speaker),
                     segment_reference=str(segment))
    assert asyncio.run(configured._pick_reference(req)) == str(speaker)
    assert asyncio.run(configured._emotion_reference(req)) == str(segment)


def test_next_duration_factor_aims_at_the_slot_within_limits():
    # spoke 2.0 s for a 2.5 s slot at natural pace: slow down to land it exactly
    assert indextts.next_duration_factor(1.0, 2.0, 2.5, 1.5) == 1.25
    # the factor compounds on the previous candidate's factor
    assert indextts.next_duration_factor(1.25, 3.0, 2.5, 1.5) == round(1.25 * 2.5 / 3.0, 3)
    # clamped to the configured stretch and to the model's own range
    assert indextts.next_duration_factor(1.0, 1.0, 4.0, 1.5) == 1.5
    assert indextts.next_duration_factor(1.0, 4.0, 1.0, 1.5) == round(1 / 1.5, 3)
    assert indextts.next_duration_factor(1.0, 1.0, 9.0, 3.0) == indextts.MODEL_FACTOR_RANGE[1]
    assert indextts.next_duration_factor(1.0, 9.0, 1.0, 3.0) == indextts.MODEL_FACTOR_RANGE[0]
    # no slot or no speech: keep the pace
    assert indextts.next_duration_factor(1.2, 2.0, 0.0, 1.5) == 1.2
    assert indextts.next_duration_factor(1.2, 0.0, 2.0, 1.5) == 1.2


class _StubWorker:
    """Scripted replies: the n-th request speaks `speech[n]` seconds."""

    def __init__(self, speech: list[float]):
        self.speech = speech
        self.requests: list[dict] = []
        self.lock = asyncio.Lock()
        self.alive = True

    async def request(self, payload: dict) -> dict:
        self.requests.append(payload)
        Path(payload["out"]).write_bytes(b"RIFF")
        spoken = self.speech[len(self.requests) - 1]
        return {"id": payload["id"], "ok": True, "path": payload["out"], "sample_rate": 22050,
                "duration": spoken + 0.1, "lead": 0.05, "speech": spoken}


def _wire(monkeypatch, configured, tmp_path, speech):
    worker = _StubWorker(speech)

    async def acquire(key, cmd, cwd, progress, endpoint=None):
        worker.cmd, worker.key, worker.endpoint = cmd, key, endpoint
        return worker

    async def to_std_wav(src: Path, out: Path) -> None:
        out.write_bytes(b"STD" + src.read_bytes())

    async def wav_duration(path: Path) -> float:
        return 12.0

    monkeypatch.setattr(indextts, "_acquire_worker", acquire)
    monkeypatch.setattr(indextts.ffmpeg, "to_std_wav", to_std_wav)
    monkeypatch.setattr(indextts.ffmpeg, "wav_duration", wav_duration)
    for name in ("speaker.wav", "line.wav"):
        (tmp_path / name).write_bytes(b"RIFF")
    return worker


def test_refits_an_off_slot_take_with_the_duration_factor(configured, tmp_path, monkeypatch):
    worker = _wire(monkeypatch, configured, tmp_path, speech=[1.8, 2.45, 2.6])
    out = tmp_path / "take_1.wav"
    req = TTSRequest(text="Kinda cute, isn't it?", language="en-US", target_duration=2.5,
                     speaker_reference=str(tmp_path / "speaker.wav"),
                     segment_reference=str(tmp_path / "line.wav"))
    messages: list[str] = []
    asyncio.run(configured.synthesize(req, out, lambda f, m: messages.append(m)))

    assert len(worker.requests) == 2  # the second take landed within tolerance
    first, second = worker.requests
    assert first["duration_factor"] == 1.0
    assert second["duration_factor"] == indextts.next_duration_factor(1.0, 1.8, 2.5, 1.5)
    assert first["lang"] == "en" and first["text"] == "Kinda cute, isn't it?"
    assert first["seed"] and first["seed"] == second["seed"]  # same sample, stretched
    # default: timbre from the speaker reference, emotion from the line's own audio
    assert first["spk_prompt"] == str(tmp_path / "speaker.wav")
    assert first["emo_prompt"] == str(tmp_path / "line.wav")
    assert first["emo_alpha"] == 0.8
    assert out.read_bytes().startswith(b"STD")
    assert not list(tmp_path.glob("*.itts_raw.*"))  # every candidate cleaned up
    assert any("duration factor" in m for m in messages)
    assert "--precision" in worker.cmd and "bf16" in worker.cmd


def test_keeps_the_closest_take_and_resets_after_a_runaway(configured, tmp_path, monkeypatch):
    worker = _wire(monkeypatch, configured, tmp_path, speech=[30.0, 1.9, 1.5])
    configured.options.update({"takes": 3, "fit_tolerance": 0.02, "reference": "segment",
                               "segment_emotion": "false", "emo_alpha": "0.5", "seed": 11})
    out = tmp_path / "take_1.wav"
    req = TTSRequest(text="Run!", target_duration=2.0,
                     speaker_reference=str(tmp_path / "speaker.wav"),
                     segment_reference=str(tmp_path / "line.wav"))
    asyncio.run(configured.synthesize(req, out, lambda f, m: None))

    assert len(worker.requests) == 3
    factors = [r["duration_factor"] for r in worker.requests]
    assert factors[0] == 1.0 and factors[1] == 1.0  # a runaway take says nothing about pace
    assert factors[2] == indextts.next_duration_factor(1.0, 1.9, 2.0, 1.5)
    seeds = [r["seed"] for r in worker.requests]
    assert seeds == [11, 12, 12]  # resampled once after the runaway, then stretched
    assert worker.requests[0]["spk_prompt"] == str(tmp_path / "line.wav")
    assert worker.requests[0]["emo_prompt"] is None
    assert worker.requests[0]["emo_alpha"] == 0.5
    # the 1.9 s take (closest to 2.0 s) survives: the raw file kept was the second one
    assert out.exists() and not list(tmp_path.glob("*.itts_raw.*"))


def test_resamples_when_no_allowed_stretch_could_land_the_take(configured, tmp_path, monkeypatch):
    worker = _wire(monkeypatch, configured, tmp_path, speech=[4.0, 2.2])
    configured.options["seed"] = 5
    req = TTSRequest(text="Short line.", target_duration=2.0,
                     speaker_reference=str(tmp_path / "speaker.wav"),
                     segment_reference=str(tmp_path / "line.wav"))
    asyncio.run(configured.synthesize(req, tmp_path / "take_1.wav", lambda f, m: None))
    assert len(worker.requests) == 2
    first, second = worker.requests
    # 4.0 s for a 2.0 s slot needs 0.5x, beyond the 1.5x pace change: new sample at the limit
    assert second["duration_factor"] == round(1 / 1.5, 3)
    assert first["seed"] == 5 and second["seed"] == 6


def test_runner_handles_a_request_without_a_model(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    sr = 8000
    pcm = np.zeros(sr * 2, dtype=np.int16)
    pcm[sr // 2: sr // 2 + sr] = 12000  # one second of signal after half a second of silence
    seen: dict = {}

    def synth(**kwargs):
        seen.update(kwargs)
        return sr, pcm[:, None]

    out = tmp_path / "x.wav"
    reply = runner.handle_request({
        "id": "t1", "text": "hi", "lang": "en", "spk_prompt": "spk.wav", "emo_prompt": None,
        "emo_alpha": 0.7, "duration_factor": 1.1, "temperature": 0.9, "seed": 3, "out": str(out),
    }, synth)
    assert reply["ok"] and reply["id"] == "t1" and reply["sample_rate"] == sr
    assert reply["duration"] == 2.0 and reply["speech"] == 1.0 and reply["lead"] == 0.5
    assert seen["emo_prompt"] is None and seen["duration_factor"] == 1.1 and seen["seed"] == 3
    assert out.stat().st_size > 44


def test_endpoint_mode_needs_no_local_checkout(tmp_path, monkeypatch):
    provider = indextts.IndexTTSProvider({"endpoint": "indextts:7000"})
    assert provider.available() == (True, "uses the IndexTTS worker at indextts:7000")
    assert indextts.IndexTTSProvider({"endpoint": "indextts"}).available() == (
        False, "endpoint must be host:port",
    )
    worker = _wire(monkeypatch, provider, tmp_path, speech=[2.0])
    req = TTSRequest(text="Hi.", target_duration=2.0,
                     speaker_reference=str(tmp_path / "speaker.wav"),
                     segment_reference=str(tmp_path / "line.wav"))
    asyncio.run(provider.synthesize(req, tmp_path / "take_1.wav", lambda f, m: None))
    assert worker.endpoint == ("indextts", 7000) and worker.cmd == []
    assert worker.key == ("endpoint", "indextts:7000")
    assert Path(worker.requests[0]["out"]).is_absolute()  # the remote side resolves no cwd


def _tcp_worker(load):
    """A `serve_tcp` worker on a free localhost port; returns (port, stop)."""
    import socket
    import threading

    server = socket.create_server(("127.0.0.1", 0))
    thread = threading.Thread(target=runner.serve_tcp, args=(server, load), daemon=True)
    thread.start()

    def stop():
        server.shutdown(socket.SHUT_RDWR)  # wakes the blocked accept(); close() alone doesn't
        server.close()
        thread.join(timeout=5)
        assert not thread.is_alive()

    return server.getsockname()[1], stop


def test_tcp_worker_round_trip_loads_the_model_once(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    loads: list[int] = []

    def synth(**kwargs):
        return 8000, np.full(8000, 12000, dtype=np.int16)

    def load():
        loads.append(1)
        return synth, {"event": "ready", "version": "2.5", "device": "cpu"}

    port, stop = _tcp_worker(load)

    async def one_take(n: int) -> dict:
        worker = indextts._Worker([], tmp_path, ("127.0.0.1", port))
        await worker.start()
        try:
            assert worker.alive and worker.version == "2.5"
            return await worker.request({"id": f"t{n}", "text": "hi", "spk_prompt": "spk.wav",
                                         "out": str(tmp_path / f"t{n}.wav")})
        finally:
            await worker.close()

    try:
        first = asyncio.run(one_take(1))
        second = asyncio.run(one_take(2))  # a reconnect (server restart) reuses the loaded model
    finally:
        stop()
    assert first["ok"] and first["speech"] == 1.0 and (tmp_path / "t1.wav").stat().st_size > 44
    assert second["id"] == "t2" and loads == [1]


def test_tcp_worker_reports_a_failed_load_and_retries(tmp_path):
    attempts: list[int] = []

    def load():
        attempts.append(1)
        raise FileNotFoundError("gpt.pth")

    port, stop = _tcp_worker(load)

    async def connect() -> str:
        worker = indextts._Worker([], tmp_path, ("127.0.0.1", port))
        try:
            await worker.start()
        except RuntimeError as exc:
            return str(exc)
        finally:
            await worker.close()
        return "started"

    try:
        assert "FileNotFoundError: gpt.pth" in asyncio.run(connect())
        assert "FileNotFoundError" in asyncio.run(connect())
    finally:
        stop()
    assert attempts == [1, 1]


def test_unreachable_endpoint_is_a_clear_error(tmp_path):
    import socket

    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]  # closed again before the connect: nothing listens

    async def connect() -> None:
        await indextts._Worker([], tmp_path, ("127.0.0.1", port)).start()

    with pytest.raises(RuntimeError, match=r"cannot reach the IndexTTS worker at 127\.0\.0\.1"):
        asyncio.run(connect())


def test_runner_module_imports_without_ml_deps():
    code = ("import sys; import app.providers.tts._indextts_runner, app.providers.tts.indextts; "
            "assert not {'torch', 'indextts', 'numpy'} & set(sys.modules), 'heavy import'")
    proc = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_package_environment_without_a_checkout(tmp_path):
    model_dir = tmp_path / "checkpoints"
    model_dir.mkdir()
    for name in ("config.yaml", "gpt.pth"):
        (model_dir / name).write_bytes(b"")
    provider = indextts.IndexTTSProvider({
        "python_bin": sys.executable, "model_dir": str(model_dir),
    })
    assert provider.available()[0]
    cmd, key = provider._local_worker()
    assert "--repo" not in cmd
    assert key[1] == str(Path.cwd())
