"""Cross-feature behavior shared by the timeline and compact editors."""
import pytest

from app import config, store
from app.api.segments import SplitBody, merge_segment_with_next, split_segment
from app.models import GlossaryEntry, Project, Segment, SubtitleCue, TimeRange
from app.pipeline import versions


@pytest.fixture
def script(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path)
    project = Project(
        name="Subtitle review", script_source="english_srt", subtitle_filename="cues.srt",
        subtitle_cues=[SubtitleCue(index=1, start=0, end=4, text="A fixed English line")],
        song_mode="keep_original", glossary=[GlossaryEntry(source="東京", target="Tokyo")],
        segments=[Segment(start=0, end=4, source_text="source text",
                          translated_text="A fixed English line")],
    )
    store.save(project)
    return project


async def test_editor_does_not_lose_english_script_on_split_or_merge(script):
    first = script.segments[0].id
    split = await split_segment(script.id, first, SplitBody(at=2.0))
    assert [s.translated_text for s in split.segments] == ["A fixed", "English line"]
    assert not any(s.translate_dirty for s in split.segments)
    merged = await merge_segment_with_next(script.id, first)
    assert merged.segments[0].translated_text == "A fixed English line"
    assert not merged.segments[0].translate_dirty


async def test_snapshot_restores_script_and_song_state_with_editor_ranges(script):
    script.skip_ranges = [TimeRange(start=0, end=1)]
    store.save(script)
    audio = store.resolve(script, "audio")
    audio.mkdir()
    (audio / "dub_mix.wav").write_bytes(b"mix")
    (audio / "dub_mix.m4a").write_bytes(b"preview")
    srt = store.resolve(script, "subtitles.srt")
    srt.write_bytes(b"original")
    version = await versions.snapshot(script.id, kind="manual")
    script.script_source = "translation"
    script.subtitle_cues.clear()
    script.glossary.clear()
    script.song_mode = "dub"
    script.skip_ranges.clear()
    store.save(script)
    srt.write_bytes(b"later")
    (audio / "dub_mix.m4a").unlink()
    restored = await versions.restore(script.id, version.id, restore_point=False)
    assert restored.script_source == "english_srt"
    assert restored.subtitle_cues[0].text == "A fixed English line"
    assert restored.glossary[0].target == "Tokyo"
    assert restored.song_mode == "keep_original"
    assert restored.skip_ranges[0].end == 1
    assert srt.read_bytes() == b"original"
    assert (audio / "dub_mix.m4a").read_bytes() == b"preview"
