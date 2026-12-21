"""Anime preview limits and failures must never overwrite an existing render."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import AsyncMock

import pytest

from app.models import MediaInfo
from app.providers.lipsync import xdub

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("xdub_runner", ROOT / "docker/run-xdub.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def configured(tmp_path):
    for name in (*xdub.REQUIRED_WEIGHTS, "run-opendub.py", "diffsynth/pipelines/lip_sync.py"):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    return xdub.XDubProvider({
        "repo_dir": str(tmp_path), "model_dir": str(tmp_path), "python_bin": sys.executable,
    })


def test_missing_anime_detector_is_not_ready(tmp_path):
    provider = configured(tmp_path)
    assert provider.available()[0]
    (tmp_path / "anime_face.safetensors").unlink()
    assert "anime_face.safetensors" in provider.available()[1]


@pytest.mark.parametrize("duration", [0, 3.001, 90])
async def test_long_or_empty_clip_rejected_before_preparation(tmp_path, monkeypatch, duration):
    prepare = AsyncMock()
    monkeypatch.setattr(xdub.ffmpeg, "probe", AsyncMock(return_value=MediaInfo(duration=duration)))
    monkeypatch.setattr(xdub.ffmpeg, "prepare_lipsync_preview", prepare)
    with pytest.raises(RuntimeError, match="up to 3 seconds"):
        await configured(tmp_path).sync(tmp_path / "v.mp4", tmp_path / "a.wav",
                                        tmp_path / "out.mp4", lambda *args: None)
    prepare.assert_not_awaited()


@pytest.mark.parametrize("code", [0, 1])
async def test_output_is_replaced_only_after_success(tmp_path, monkeypatch, code):
    provider = configured(tmp_path)
    monkeypatch.setattr(xdub.ffmpeg, "probe", AsyncMock(return_value=MediaInfo(duration=0.68)))
    monkeypatch.setattr(xdub.ffmpeg, "prepare_lipsync_preview", AsyncMock())
    captured = []

    async def run(cmd, cwd, progress):
        destination = Path(cmd[cmd.index("--output") + 1])
        captured.append(destination)
        destination.write_bytes(b"new preview")
        destination.with_suffix(".json").write_text(json.dumps({"total_frames": 17, "processed_frames": 15}))
        return code, ["Loading detector", "OPENDUB_INPUT_ERROR: No confident anime face"]

    monkeypatch.setattr(xdub, "_run_streaming", run)
    output = tmp_path / "render/out.mp4"
    output.parent.mkdir()
    output.write_bytes(b"existing render")
    if code:
        with pytest.raises(RuntimeError, match="^X-Dub preview: No confident anime face$"):
            await provider.sync(tmp_path / "v.mp4", tmp_path / "a.wav", output, lambda *a: None)
        assert output.read_bytes() == b"existing render"
    else:
        summary = await provider.sync(tmp_path / "v.mp4", tmp_path / "a.wav", output, lambda *a: None)
        assert "animated 15/17 frames" in summary
        assert "Kept 2 frames" in summary
        assert output.read_bytes() == b"new preview"
    assert not captured[0].parent.exists()


def test_crop_encloses_motion_without_jitter():
    boxes = [[[100, 80, 200, 200, .99]]] * 5 + [[[120, 90, 210, 205, .95]]] * 5
    plan = runner.preview_plan(boxes, 640, 480)
    x, y, right, bottom = plan["crop"]
    assert 0 <= x <= 100 and 0 <= y <= 80
    assert 210 <= right <= 640 and 205 <= bottom <= 480
    assert right - x == bottom - y
    assert plan["processed_frames"] == 10
    assert plan["preserved_frames"] == 0


@pytest.mark.parametrize("boxes, message", [
    ([[]] * 10, "Could not track"),
    ([[[10, 10, 50, 50, .4]]] * 10, "Could not track"),
    ([[[10, 10, 50, 50, .9], [70, 10, 110, 50, .9]]], "Multiple anime faces"),
    ([[[10, 10, 50, 50, .9]]] * 4, "at least 0.20 seconds"),
])
def test_plan_rejects_unsupported_scenes(boxes, message):
    with pytest.raises(ValueError, match=message):
        runner.preview_plan(boxes, 640, 480)


def test_brief_detection_gaps_do_not_abort_or_animate_uncertain_frames():
    face = [[100, 80, 200, 200, .99]]
    boxes = [face] * 12
    boxes[4] = []
    boxes[8] = [[100, 80, 200, 200, .28]]
    boxes[9] = []
    plan = runner.preview_plan(boxes, 640, 480)
    assert (plan["start"], plan["end"]) == (0, 12)
    assert plan["animate_indices"] == [0, 1, 2, 3, 5, 6, 7, 10, 11]
    assert plan["preserved_frames"] == 3


def test_cut_after_dropout_never_switches_to_the_other_character():
    first = [[100, 80, 200, 200, .99]]
    second = [[400, 80, 500, 200, .99]]
    boxes = [first] * 27 + [[]] + [second] * 10
    boxes[4] = []
    boxes[22] = [[100, 80, 200, 200, .28]]
    plan = runner.preview_plan(boxes, 640, 480)
    assert (plan["start"], plan["end"]) == (0, 27)
    assert plan["animate_indices"] == [i for i in range(27) if i not in (4, 22)]
    assert plan["preserved_frames"] == 13


@pytest.mark.parametrize("interrupt", ["long_gap", "ambiguity", "visual_cut"])
def test_track_stops_on_unsafe_reacquisition(interrupt):
    face = [[100, 80, 200, 200, .99]]
    boxes = [face] * 15
    cuts = []
    if interrupt == "long_gap":
        boxes[6:9] = [[], [], []]
    elif interrupt == "ambiguity":
        boxes[6] = face + [[400, 80, 500, 200, .99]]
    else:
        cuts = [6]
    plan = runner.preview_plan(boxes, 640, 480, cuts=cuts)
    assert plan["end"] == 6
    assert plan["animate_indices"] == list(range(6))


def test_leading_missing_frames_remain_outside_the_audio_and_video_track():
    boxes = [[], []] + [[[100, 80, 200, 200, .99]]] * 10
    plan = runner.preview_plan(boxes, 640, 480)
    assert (plan["start"], plan["end"]) == (2, 12)
    assert plan["preserved_frames"] == 2


async def test_pipeline_keeps_partial_coverage_summary(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app import store
    from app.models import Job, Project, ProviderChoice
    from app.pipeline import stages

    project = Project(name="anime coverage")
    project.pipeline.lipsync = ProviderChoice(provider_id="lipsync.xdub")
    root = store.project_dir(project.id)
    (root / "audio").mkdir(parents=True)
    (root / "audio/dub_mix.wav").touch()
    (root / "playback.mp4").touch()
    detail = "X-Dub preview: animated 25/38 frames. Kept 13 frames unchanged."

    async def sync(video, audio, output, progress):
        output.write_bytes(b"preview")
        return detail

    provider = SimpleNamespace(meta=SimpleNamespace(id="lipsync.xdub"), sync=sync)
    monkeypatch.setattr(stages, "_typed_provider", lambda *args: provider)
    job = Job(project_id=project.id, kind="pipeline", stages=["lipsync"])
    assert await stages.run_lipsync(project, job, lambda *args: None) == detail
