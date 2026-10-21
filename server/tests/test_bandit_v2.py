"""Bandit-v2 dialogue separation contracts without the real checkout or checkpoint."""
from __future__ import annotations

import json
import math
import shutil
import textwrap
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.providers.separation import _bandit_v2_runner as runner
from app.providers.separation import _subprocess, bandit_v2


@pytest.fixture
def np():
    return pytest.importorskip("numpy")


@pytest.fixture
def sf():
    return pytest.importorskip("soundfile")


@pytest.fixture
def configured(tmp_path, monkeypatch):
    repo = tmp_path / "bandit-v2"
    for name in (runner.MODEL_SOURCE, runner.MODEL_CONFIG):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint-multi.ckpt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(bandit_v2.BanditV2SeparationProvider, "_can_import",
                        staticmethod(lambda *modules: (True, "ready")))
    return bandit_v2.BanditV2SeparationProvider({
        "repo_dir": str(repo), "checkpoint": str(checkpoint),
    })


def official_overlap_add(mixture, estimate, chunk, hop):
    """Reference: unfold every chunk, fold and crop, as the official tensor handler does."""
    import numpy as np

    plan = runner.plan_chunks(mixture.shape[1], chunk, hop)
    padded = np.pad(mixture, ((0, 0), plan.reflect_pad), mode="reflect")
    if plan.constant_pad:
        padded = np.pad(padded, ((0, 0), plan.constant_pad))
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(chunk) / chunk)) / (chunk / (2 * hop))
    out = np.zeros_like(padded, dtype=np.float64)
    for start in range(0, plan.padded - chunk + 1, hop):
        out[:, start:start + chunk] += estimate(padded[:, start:start + chunk]) * window
    return out[:, plan.front_pad:plan.front_pad + mixture.shape[1]]


def test_availability_is_cheap_and_reports_missing_configuration(configured, monkeypatch):
    monkeypatch.setattr(_subprocess.asyncio, "create_subprocess_exec", AsyncMock())
    assert bandit_v2.BanditV2SeparationProvider().available() == (
        False, "repo_dir is not configured",
    )
    assert configured.available() == (True, "ready")
    repo, checkpoint = configured.opt("repo_dir"), configured.opt("checkpoint")
    configured.options["checkpoint"] = ""
    assert configured.available() == (False, "checkpoint is not configured")
    configured.options["checkpoint"] = checkpoint + ".missing"
    assert configured.available() == (False, "checkpoint file not found")
    configured.options.update({"checkpoint": checkpoint, "repo_dir": str(Path(repo).parent)})
    assert configured.available() == (
        False, "repo_dir must be a checkout of kwatcharasupat/bandit-v2",
    )
    _subprocess.asyncio.create_subprocess_exec.assert_not_called()


def test_plan_follows_official_padding_and_skips_only_silent_chunks():
    chunk, hop = 8, 2
    front = 2 * (chunk - hop)
    for n in (1, 5, front - 1, front, front + 7, 40, 101):
        plan = runner.plan_chunks(n, chunk, hop)
        official_chunks = math.ceil((n + 2 * front - chunk) / hop) + 1
        end_pad = (official_chunks - 1) * hop + chunk - n
        assert plan.front_pad == front
        assert plan.padded == n + 2 * front + end_pad
        assert sum(plan.reflect_pad) + sum(plan.constant_pad or (0, 0)) == plan.padded - n
        assert max(plan.reflect_pad) <= n - 1
        assert plan.starts[0] + chunk > front and plan.starts[-1] < front + n
    with pytest.raises(ValueError, match="multiple"):
        runner.plan_chunks(10, 8, 3)
    with pytest.raises(ValueError, match="multiple"):
        runner.plan_chunks(10, 8, 8)
    with pytest.raises(ValueError, match="nonempty"):
        runner.plan_chunks(0, 8, 2)


@pytest.mark.parametrize("hop", [1, 2, 4])
@pytest.mark.parametrize("frames", [1, 7, 23, 24, 61, 300])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_overlap_add_matches_the_official_fold(np, hop, frames, batch_size):
    chunk = 8
    rng = np.random.default_rng(frames)
    mixture = rng.uniform(-0.9, 0.9, (2, frames)).astype("float32")
    calls = []

    def estimate(chunks):
        calls.append(chunks.shape)
        # Nonlinear, so an error in windowing, chunk placement or channel order shows up.
        return np.tanh(3 * chunks), chunks - np.tanh(3 * chunks)

    progress = []
    dialogue, background = runner.separate_array(
        mixture, estimate, chunk, hop, batch_size, lambda *event: progress.append(event),
    )
    expected = official_overlap_add(mixture, lambda c: np.tanh(3 * c), chunk, hop)
    assert dialogue.shape == background.shape == mixture.shape
    np.testing.assert_allclose(dialogue, expected, atol=1e-6)
    # Hann windows at hop chunk/K sum to one: complementary stems reconstruct the input.
    np.testing.assert_allclose(dialogue + background, mixture, atol=1e-6)
    assert all(rows <= 2 * batch_size and width == chunk for rows, width in calls)
    assert progress[-1][0] == 0.99


@pytest.mark.parametrize("failure", ["shape", "nan"])
def test_rejects_invalid_model_output(np, failure):
    def estimate(chunks):
        if failure == "shape":
            return chunks[:, :-1], chunks[:, :-1]
        return np.full_like(chunks, np.nan), chunks

    with pytest.raises(ValueError, match="invalid samples or the wrong shape"):
        runner.separate_array(np.zeros((2, 50), "float32"), estimate, 8, 2, 4, lambda *_: None)


@pytest.mark.parametrize("options", [
    {"hop_seconds": "3"}, {"hop_seconds": "NaN"}, {"hop_seconds": 0.5},
    {"batch_size": 0}, {"batch_size": 1.5}, {"batch_size": "NaN"}, {"batch_size": 65},
])
async def test_invalid_options_fail_before_starting_a_process(configured, monkeypatch, options):
    configured.options.update(options)
    launch = AsyncMock()
    monkeypatch.setattr(bandit_v2, "run_streaming", launch)
    with pytest.raises(ValueError, match="Invalid Bandit-v2 configuration"):
        await configured.separate(Path("source.wav"), Path("voice.wav"), Path("bed.wav"),
                                  lambda *_: None)
    launch.assert_not_called()


def write_outputs(cmd, sf, samples, rate, frames=None):
    for flag in ("--dialogue", "--background"):
        sf.write(cmd[cmd.index(flag) + 1], samples, rate, subtype="FLOAT")
    Path(cmd[cmd.index("--manifest") + 1]).write_text(json.dumps({
        "frames": len(samples) if frames is None else frames,
        "sample_rate": rate, "channels": samples.shape[1],
    }))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not on PATH")
async def test_provider_command_conversion_and_cleanup(configured, tmp_path, np, sf, monkeypatch):
    audio, voice, bed = (tmp_path / name for name in ("input.wav", "voice.wav", "bed.wav"))
    sf.write(audio, np.full((12000, 2), 0.1), 48000, subtype="PCM_16")
    configured.options.update({"hop_seconds": "2", "batch_size": "8", "device": "cpu"})
    commands = []

    async def run(cmd, cwd, progress):
        commands.append(cmd)
        assert cwd == Path(configured.opt("repo_dir")).resolve()
        assert cmd[cmd.index("--hop-seconds") + 1] == "2"
        assert cmd[cmd.index("--batch-size") + 1] == "8"
        assert cmd[cmd.index("--device") + 1] == "cpu"
        assert cmd[cmd.index("--source") + 1] == str(audio.resolve())
        progress(1.0, "separation complete")
        write_outputs(cmd, sf, np.full((12000, 2), 0.05, "float32"), 48000)
        return 0, []

    monkeypatch.setattr(bandit_v2, "run_streaming", run)
    progress = []
    await configured.separate(audio, voice, bed, lambda *event: progress.append(event))
    for path in (voice, bed):
        info = sf.info(path)
        assert (info.samplerate, info.channels, info.frames, info.subtype) == (
            48000, 2, 12000, "PCM_16",
        )
    assert progress[-1] == (1.0, "done")
    assert max(fraction for fraction, _ in progress[:-1]) <= 0.95
    assert not Path(commands[0][commands[0].index("--manifest") + 1]).parent.exists()


@pytest.mark.parametrize("failure", ["error", "missing", "truncated", "duration"])
async def test_failed_separation_preserves_existing_outputs(
    configured, tmp_path, np, sf, monkeypatch, failure,
):
    from app.media import ffmpeg

    voice, bed = tmp_path / "voice.wav", tmp_path / "bed.wav"
    voice.write_bytes(b"previous voice")
    bed.write_bytes(b"previous bed")
    created = []

    async def run(cmd, cwd, progress):
        created.append(Path(cmd[cmd.index("--manifest") + 1]).parent)
        if failure == "error":
            return 1, ["CUDA out of memory"]
        if failure != "missing":
            write_outputs(cmd, sf, np.zeros((10, 2), "float32"), 48000,
                          frames=1000 if failure == "truncated" else None)
        return 0, []

    monkeypatch.setattr(bandit_v2, "run_streaming", run)
    monkeypatch.setattr(ffmpeg, "to_std_wav", AsyncMock())
    monkeypatch.setattr(ffmpeg, "wav_duration", AsyncMock(side_effect=[10.0, 0.01, 0.01]))
    with pytest.raises(RuntimeError, match={
        "error": "CUDA out of memory", "missing": "valid separated outputs",
        "truncated": "valid separated outputs", "duration": "duration does not match",
    }[failure]):
        await configured.separate(tmp_path / "input.wav", voice, bed, lambda *_: None)
    assert voice.read_bytes() == b"previous voice"
    assert bed.read_bytes() == b"previous bed"
    assert all(not directory.exists() for directory in created)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not on PATH")
async def test_runner_entry_point_with_a_stub_checkout(configured, tmp_path, np, sf):
    """Real subprocess, torch and checkpoint loading; the network is a fixed per-stem gain."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    repo = Path(configured.opt("repo_dir"))
    files = {
        "src/__init__.py": "",
        "src/models/__init__.py": "",
        "src/models/bandit/__init__.py": "",
        # The official base class: exercises the runner's pytorch_lightning stand-in.
        "src/models/base.py": """\
            import pytorch_lightning as pl

            class BaseEndToEndModule(pl.LightningModule):
                pass
        """,
        runner.MODEL_SOURCE: """\
            import torch
            from ..base import BaseEndToEndModule

            class Bandit(BaseEndToEndModule):
                def __init__(self, in_channels, stems, fs, scale):
                    super().__init__()
                    assert in_channels == 1 and fs == 48000
                    self.stems = stems
                    self.gains = torch.nn.Parameter(torch.zeros(len(stems)))
                    self.scale = scale

                def forward(self, batch):
                    audio = batch["mixture"]["audio"]
                    assert audio.ndim == 3 and audio.shape[1:] == (1, 384000)
                    batch["estimates"] = {
                        stem: {"audio": audio * self.gains[i] * self.scale}
                        for i, stem in enumerate(self.stems)
                    }
                    return batch
        """,
        runner.MODEL_CONFIG: "cls: Bandit\nkwargs:\n  in_channels: 1\n  scale: 2.0\n",
    }
    for name, text in files.items():
        (repo / name).write_text(textwrap.dedent(text), encoding="utf-8")
    torch.save({
        "state_dict": {"model.gains": torch.tensor([0.125, 0.25, 0.125]),
                       "loss_handler.speech_weight": torch.tensor(1.0)},
        "epoch": 3,
    }, configured.opt("checkpoint"))
    configured.options.update({"device": "cpu", "hop_seconds": "4", "batch_size": 2})

    source, voice, bed = (tmp_path / name for name in ("input.wav", "voice.wav", "bed.wav"))
    mixture = np.random.default_rng(3).uniform(-0.5, 0.5, (30000, 2)).astype("float32")
    sf.write(source, mixture, 48000, subtype="FLOAT")
    progress = []
    await configured.separate(source, voice, bed, lambda *event: progress.append(event))
    dialogue, rate = sf.read(voice, dtype="float32", always_2d=True)
    background, _ = sf.read(bed, dtype="float32", always_2d=True)
    assert rate == 48000 and dialogue.shape == background.shape == mixture.shape
    np.testing.assert_allclose(dialogue, 0.25 * mixture, atol=1e-4)
    np.testing.assert_allclose(background, 0.75 * mixture, atol=1e-4)
    assert any(message.startswith("separating chunk") for _, message in progress)
