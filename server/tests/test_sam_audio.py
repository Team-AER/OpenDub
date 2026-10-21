"""Dialogue separation contracts without model downloads or an optional torch import."""
from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.providers.separation import _sam_audio_runner as runner
from app.providers.separation import _subprocess
from app.providers.separation import sam_audio


@pytest.fixture
def audio_tools():
    return pytest.importorskip("numpy"), pytest.importorskip("soundfile")


@pytest.fixture
def configured(tmp_path):
    repo = tmp_path / "sam-audio"
    package = repo / "sam_audio"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    return sam_audio.SAMAudioSeparationProvider({
        "repo_dir": str(repo), "python_bin": sys.executable,
    })


def test_availability_is_cheap_and_reports_missing_configuration(configured, monkeypatch):
    monkeypatch.setattr(_subprocess.asyncio, "create_subprocess_exec", AsyncMock())
    assert sam_audio.SAMAudioSeparationProvider().available() == (
        False, "repo_dir is not configured",
    )
    assert configured.available()[0]
    _subprocess.asyncio.create_subprocess_exec.assert_not_called()
    configured.options["repo_dir"] = "/definitely/missing/sam-audio"
    assert not configured.available()[0]


def test_availability_rejects_missing_interpreter(configured):
    configured.options["python_bin"] = "/definitely/missing/python"
    assert configured.available() == (False, "python_bin is not an executable Python interpreter")


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", ["copy", "replace"])
def test_publication_failure_never_leaves_partial_or_mixed_stems(
    tmp_path, monkeypatch, existing, failure,
):
    first, second = tmp_path / "new_voice.wav", tmp_path / "new_bed.wav"
    first.write_bytes(b"new voice")
    second.write_bytes(b"new bed")
    voice, bed = tmp_path / "voice.wav", tmp_path / "bed.wav"
    if existing:
        voice.write_bytes(b"old voice")
        bed.write_bytes(b"old bed")
    if failure == "copy":
        original = sam_audio.shutil.copyfile

        def copy(source, destination):
            if source == second:
                Path(destination).write_bytes(b"partial")
                raise OSError("disk full")
            return original(source, destination)

        monkeypatch.setattr(sam_audio.shutil, "copyfile", copy)
    else:
        original = Path.replace

        def replace(source, destination):
            if destination == bed and source.name == "ready.wav":
                raise OSError("publication failed")
            return original(source, destination)

        monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError):
        sam_audio._publish_stems([(first, voice), (second, bed)])
    if existing:
        assert voice.read_bytes() == b"old voice"
        assert bed.read_bytes() == b"old bed"
    else:
        assert not voice.exists() and not bed.exists()
    assert not list(tmp_path.glob(".separation-publish-*"))


@pytest.mark.parametrize("frames,channels,rate", [
    (3400, 2, 1000),  # More than three windows, with a short final window.
    (1500, 1, 1000),  # Fits exactly in one window.
    (87, 2, 44100),  # Shorter than the overlap, at a non-model sample rate.
])
def test_streamed_stems_preserve_native_samples_and_stereo(
    tmp_path, audio_tools, frames, channels, rate,
):
    np, sf = audio_tools
    time = np.arange(frames) / rate
    mixture = np.stack([0.4 * np.sin(time * (channel + 1) * 37)
                        for channel in range(channels)], axis=1).astype("float32")
    source, target, bed = (tmp_path / name for name in ("input.wav", "dialogue.wav", "bed.wav"))
    sf.write(source, mixture, rate, subtype="FLOAT")
    calls = []

    def extract(samples, source_rate):
        calls.append((len(samples), source_rate))
        # Make dialogue louder than full scale to catch accidental clipping or normalization.
        return 3.25 * samples

    metadata = runner.separate_file(source, target, bed, extract, 1.5, 0.25, lambda *_: None)
    dialogue, output_rate = sf.read(target, dtype="float32", always_2d=True)
    background, _ = sf.read(bed, dtype="float32", always_2d=True)
    assert output_rate == rate
    assert metadata == {"frames": frames, "sample_rate": rate, "channels": channels}
    assert dialogue.shape == mixture.shape
    assert all(count <= 1.5 * rate and observed_rate == rate for count, observed_rate in calls)
    np.testing.assert_allclose(dialogue, 3.25 * mixture, atol=2e-7)
    np.testing.assert_allclose(dialogue + background, mixture, atol=2e-7)
    if channels == 2:
        assert not np.allclose(background[:, 0], background[:, 1])


def test_overlap_crossfades_disagreeing_predictions(tmp_path, audio_tools):
    np, sf = audio_tools
    source, target, bed = (tmp_path / name for name in ("input.wav", "dialogue.wav", "bed.wav"))
    sf.write(source, np.zeros(1900), 1000, subtype="FLOAT")
    count = 0

    def extract(samples, _):
        nonlocal count
        count += 1
        return np.full_like(samples, count)

    runner.separate_file(source, target, bed, extract, 1, 0.2, lambda *_: None)
    dialogue, _ = sf.read(target)
    assert len(dialogue) == 1900
    assert dialogue[799] == dialogue[800] == 1
    assert dialogue[999] == dialogue[1000] == 2
    assert 1 < dialogue[900] < 2
    assert dialogue[1799] == dialogue[1800] == 3


@pytest.mark.parametrize("failure", ["short", "nan", "multichannel"])
def test_rejects_invalid_model_audio(tmp_path, audio_tools, failure):
    np, sf = audio_tools
    source = tmp_path / "input.wav"
    sf.write(source, np.zeros(100), 1000)

    def extract(samples, _):
        if failure == "short":
            return samples[:-1]
        if failure == "nan":
            return np.full_like(samples, np.nan)
        return samples[:, None]

    with pytest.raises(ValueError, match="invalid samples or the wrong duration"):
        runner.separate_file(source, tmp_path / "voice.wav", tmp_path / "bed.wav",
                             extract, 1, 0.2, lambda *_: None)


def test_target_extraction_handles_actual_upstream_list_and_legacy_tensor(audio_tools):
    np, _ = audio_tools
    expected = np.arange(25)
    for value in ([expected], expected, expected[None, None, :]):
        np.testing.assert_array_equal(runner._target_tensor(SimpleNamespace(target=value)), expected)
    with pytest.raises(ValueError, match="batch size"):
        runner._target_tensor(SimpleNamespace(target=[expected, expected]))
    with pytest.raises(ValueError, match="target shape"):
        runner._target_tensor(SimpleNamespace(target=np.zeros((2, 25))))


@pytest.mark.parametrize("options", [
    {"chunk_seconds": "NaN"}, {"chunk_seconds": 0}, {"chunk_seconds": 61},
    {"overlap_seconds": 0}, {"overlap_seconds": 5}, {"overlap_seconds": "infinity"},
    {"seed": "bad"}, {"seed": -1}, {"seed": 1.2}, {"seed": "NaN"},
])
async def test_invalid_options_fail_before_starting_a_process(configured, monkeypatch, options):
    configured.options.update(options)
    launch = AsyncMock()
    monkeypatch.setattr(sam_audio, "_run_streaming", launch)
    with pytest.raises(ValueError, match="Invalid SAM Audio configuration"):
        await configured.separate(Path("source.wav"), Path("voice.wav"), Path("bed.wav"),
                                  lambda *_: None)
    launch.assert_not_called()


async def test_provider_command_output_validation_and_cleanup(
    configured, tmp_path, audio_tools, monkeypatch,
):
    np, sf = audio_tools
    from app.media import ffmpeg

    audio, voice, bed = (tmp_path / name for name in ("input.wav", "voice.wav", "bed.wav"))
    sf.write(audio, np.ones((12000, 2)) * 0.1, 48000, subtype="FLOAT")
    configured.options.update({"prompt": "woman speaking", "predict_spans": "false"})
    commands = []

    async def run(cmd, cwd, progress):
        commands.append(cmd)
        assert cwd == Path(configured.opt("repo_dir"))
        assert "--predict-spans" not in cmd
        assert cmd[cmd.index("--prompt") + 1] == "woman speaking"
        assert cmd[cmd.index("--source") + 1] == str(audio.resolve())
        for flag in ("--target", "--background"):
            sf.write(cmd[cmd.index(flag) + 1], np.ones((12000, 2)) * 0.05,
                     48000, subtype="FLOAT")
        Path(cmd[cmd.index("--manifest") + 1]).write_text(json.dumps({
            "frames": 12000, "sample_rate": 48000, "channels": 2,
        }))
        return 0, []

    monkeypatch.setattr(sam_audio, "_run_streaming", run)
    monkeypatch.setattr(ffmpeg, "wav_duration", AsyncMock(return_value=0.25))
    progress = []
    await configured.separate(audio, voice, bed, lambda *event: progress.append(event))
    assert sf.info(voice).subtype == sf.info(bed).subtype == "FLOAT"
    assert sf.info(voice).frames == sf.info(bed).frames == 12000
    assert progress[-1] == (1.0, "done")
    assert not Path(commands[0][commands[0].index("--manifest") + 1]).parent.exists()


@pytest.mark.parametrize("failure", ["error", "missing", "truncated", "duration"])
async def test_failed_separation_preserves_existing_outputs(
    configured, tmp_path, audio_tools, monkeypatch, failure,
):
    np, sf = audio_tools
    from app.media import ffmpeg

    voice, bed = tmp_path / "voice.wav", tmp_path / "bed.wav"
    voice.write_bytes(b"previous voice")
    bed.write_bytes(b"previous bed")
    created = []

    async def run(cmd, cwd, progress):
        manifest = Path(cmd[cmd.index("--manifest") + 1])
        created.append(manifest.parent)
        if failure == "error":
            return 1, ["checkpoint access denied"]
        if failure != "missing":
            for flag in ("--target", "--background"):
                sf.write(cmd[cmd.index(flag) + 1], np.zeros((10, 2)), 1000, subtype="FLOAT")
            manifest.write_text(json.dumps({
                "frames": 1000 if failure == "truncated" else 10,
                "sample_rate": 1000, "channels": 2,
            }))
        return 0, []

    monkeypatch.setattr(sam_audio, "_run_streaming", run)
    monkeypatch.setattr(ffmpeg, "wav_duration", AsyncMock(side_effect=[10.0, 0.01, 0.01]))
    with pytest.raises(RuntimeError, match={
        "error": "checkpoint access denied", "missing": "valid separated outputs",
        "truncated": "valid separated outputs", "duration": "duration does not match",
    }[failure]):
        await configured.separate(tmp_path / "input.wav", voice, bed, lambda *_: None)
    assert voice.read_bytes() == b"previous voice"
    assert bed.read_bytes() == b"previous bed"
    assert all(not directory.exists() for directory in created)


async def test_streaming_progress_handles_carriage_returns_and_caps_logs(monkeypatch):
    output = AsyncMock()
    output.read.side_effect = [
        b"loading\rOPENDUB_PROGRESS 0.8 first\nOPENDUB_PROGRESS 0.2 second\n",
        b"x" * 10000,
        b"\nOPENDUB_PROGRESS 1 complete\n",
        b"",
    ]
    proc = SimpleNamespace(stdout=output, returncode=0, wait=AsyncMock(return_value=0))
    monkeypatch.setattr(_subprocess.asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    events = []
    code, tail = await sam_audio._run_streaming(["python"], Path("."), lambda *e: events.append(e))
    assert code == 0
    assert [fraction for fraction, _ in events] == sorted(fraction for fraction, _ in events)
    assert events[-1] == (0.99, "complete")
    assert all(len(line) <= 2000 for line in tail)


async def test_cancellation_kills_and_reaps_the_child(monkeypatch):
    started = asyncio.Event()

    async def read(_):
        started.set()
        await asyncio.Future()

    proc = SimpleNamespace(stdout=SimpleNamespace(read=read), returncode=None)
    proc.wait = AsyncMock(return_value=-9)

    def kill():
        proc.returncode = -9

    proc.kill = kill
    monkeypatch.setattr(_subprocess.asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    task = asyncio.create_task(sam_audio._run_streaming(["python"], Path("."), lambda *_: None))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert proc.returncode == -9
    proc.wait.assert_awaited_once()


async def test_external_runner_entry_point_without_ml_weights(
    configured, tmp_path, audio_tools, monkeypatch,
):
    """Exercise import isolation, upstream list outputs, padding, streaming and subprocess IO."""
    np, sf = audio_tools
    from app.media import ffmpeg

    repo = Path(configured.opt("repo_dir"))
    # Minimal NumPy-backed tensor double in the external checkout, deliberately unavailable
    # through the provider's own package path. Loading the adjacent provider by mistake fails.
    (repo / "torch.py").write_text(textwrap.dedent("""\
        import contextlib
        from types import SimpleNamespace
        import numpy as np

        class Tensor(np.ndarray):
            def unsqueeze(self, axis):
                return np.expand_dims(self, axis)
            def detach(self):
                return self
            def float(self):
                return self.astype(np.float32)
            def cpu(self):
                return self
            def numpy(self):
                return np.asarray(self)

        def from_numpy(value):
            return value.view(Tensor)
        def pad(value, padding):
            return np.pad(value, ((0, 0), padding)).view(Tensor)

        nn = SimpleNamespace(functional=SimpleNamespace(pad=pad))
        cuda = SimpleNamespace(is_available=lambda: False)
        manual_seed = lambda seed: None
        inference_mode = contextlib.nullcontext
    """), encoding="utf-8")
    (repo / "torchaudio").mkdir()
    (repo / "torchaudio" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "torchaudio" / "functional.py").write_text("", encoding="utf-8")
    (repo / "sam_audio" / "__init__.py").write_text(textwrap.dedent("""\
        from types import SimpleNamespace

        class SAMAudio:
            @classmethod
            def from_pretrained(cls, model):
                assert model == 'facebook/sam-audio-base'
                return cls()
            def eval(self):
                return self
            def to(self, device):
                assert device == 'cpu'
                return self
            def separate(self, batch, *, predict_spans, reranking_candidates):
                assert predict_spans and reranking_candidates == 1
                assert batch.wav.shape[-1] % 16 == 0
                return SimpleNamespace(target=[batch.wav[0] * 0.3])

        class SAMAudioProcessor:
            audio_sampling_rate = 1000
            audio_hop_length = 16
            @classmethod
            def from_pretrained(cls, model):
                return cls()
            def __call__(self, *, audios, descriptions):
                assert len(audios) == 1 and descriptions == ['spoken dialogue']
                batch = SimpleNamespace(wav=audios[0])
                batch.to = lambda device: batch
                return batch
    """), encoding="utf-8")
    configured.options.update({"chunk_seconds": 1, "overlap_seconds": 0.2, "predict_spans": True})
    source, target, bed = (tmp_path / name for name in ("input.wav", "dialogue.wav", "bed.wav"))
    mixture = np.random.default_rng(1).uniform(-0.8, 0.8, (1767, 2)).astype("float32")
    sf.write(source, mixture, 1000, subtype="FLOAT")
    monkeypatch.setattr(ffmpeg, "wav_duration", AsyncMock(return_value=1.767))
    await configured.separate(source, target, bed, lambda *_: None)
    voice, rate = sf.read(target, dtype="float32", always_2d=True)
    background, _ = sf.read(bed, dtype="float32", always_2d=True)
    assert rate == 1000
    np.testing.assert_allclose(voice, mixture * 0.3, atol=5e-8)
    np.testing.assert_allclose(voice + background, mixture, atol=5e-8)
