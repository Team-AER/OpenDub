"""A slightly shorter dub must not remove the last frames of an exported video."""
import json

import pytest

from app.media import ffmpeg


@pytest.mark.parametrize("audio_duration", [1.50, 2.0])
async def test_render_preserves_all_video_frames(tmp_path, audio_duration):
    video, audio, output = (tmp_path / name for name in ("video.mp4", "mix.wav", "final.mp4"))
    await ffmpeg._ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=25:duration=1.52",
        "-an", "-c:v", "libx264", str(video),
    )
    await ffmpeg.silent_wav(audio, audio_duration)
    await ffmpeg.mux(video, audio, output)
    metadata = json.loads(await ffmpeg._ffprobe(
        "-show_entries", "stream=codec_type,duration,nb_frames", "-of", "json", str(output),
    ))
    streams = {s["codec_type"]: s for s in metadata["streams"]}
    assert int(streams["video"]["nb_frames"]) == 38
    assert float(streams["video"]["duration"]) == pytest.approx(1.52, abs=.001)
    assert float(streams["audio"]["duration"]) == pytest.approx(1.52, abs=.002)


async def test_render_still_supports_audio_only_sources(tmp_path):
    source, mix, output = (tmp_path / name for name in ("source.wav", "mix.wav", "out.mp4"))
    await ffmpeg.silent_wav(source, 1.52)
    await ffmpeg.silent_wav(mix, 1.50)
    await ffmpeg.mux(source, mix, output)
    info = await ffmpeg.probe(output)
    assert info.width == 0 and info.has_audio
    assert info.duration == pytest.approx(1.50, abs=.002)
