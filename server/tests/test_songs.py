"""Song handling (`song_mode == "keep_original"`): gain envelope + ffmpeg envelope/mix helpers,
keep-span merging, the heuristic detector, stage-level gating (translate/synthesize/mix/songs),
the orchestrator's dirty check, store merging and speaker-reference exclusion.

No server: stages run directly on `Project` objects laid out under the test data dir. Audio
checks are pure Python over the `wave` module (per-window RMS and a Goertzel band level).
"""
from __future__ import annotations

import math
import wave
from array import array
from pathlib import Path

import pytest

from app import store
from app.media import ffmpeg
from app.models import (
    Job,
    MediaInfo,
    PipelineConfig,
    Project,
    ProviderChoice,
    Segment,
    SongRegion,
    SongSegmentInput,
    Speaker,
    StageState,
    Take,
)
from app.pipeline import audio as audio_utils
from app.pipeline import stages
from app.pipeline.audio import build_gain_envelope, merge_spans, song_keep_spans
from app.pipeline.orchestrator import _stage_needs_run
from app.providers.base import get_provider_class, load_all

load_all()

RATE = 48000
Span = tuple[float, float]


# ---- pure-python audio helpers --------------------------------------------------------------


def write_sine(
    path: Path,
    freq: float,
    duration: float,
    amp: float = 0.1,
    spans: list[Span] | None = None,
) -> None:
    """48k s16 stereo sine (both channels), optionally only inside `spans` (silence elsewhere)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = round(duration * RATE)
    samples = array("h", bytes(2 * n))
    windows = spans if spans is not None else [(0.0, duration)]
    scale = amp * 32767
    w = 2 * math.pi * freq / RATE
    for start, end in windows:
        for i in range(max(0, round(start * RATE)), min(n, round(end * RATE))):
            samples[i] = int(scale * math.sin(w * i))
    stereo = array("h", bytes(4 * n))
    stereo[0::2] = samples
    stereo[1::2] = samples
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(stereo.tobytes())


def read_left(path: Path) -> tuple[int, array]:
    with wave.open(str(path), "rb") as wf:
        assert wf.getsampwidth() == 2
        rate = wf.getframerate()
        channels = wf.getnchannels()
        data = array("h", wf.readframes(wf.getnframes()))
    return rate, data[0::channels]


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def band_db(path: Path, freq: float, start: float, end: float) -> float:
    """Goertzel amplitude (dBFS) of `freq` within [start, end] of the left channel."""
    rate, samples = read_left(path)
    i0, i1 = round(start * rate), min(len(samples), round(end * rate))
    n = i1 - i0
    assert n > 0
    coeff = 2 * math.cos(2 * math.pi * freq / rate)
    s_prev = s_prev2 = 0.0
    for i in range(i0, i1):
        s = samples[i] / 32768.0 + coeff * s_prev - s_prev2
        s_prev2, s_prev = s_prev, s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    amplitude = 2 * math.sqrt(max(power, 0.0)) / n
    return 20 * math.log10(max(amplitude, 1e-9))


def rms_db(path: Path, start: float, end: float) -> float:
    rate, samples = read_left(path)
    i0, i1 = round(start * rate), min(len(samples), round(end * rate))
    acc = 0.0
    for i in range(i0, i1):
        v = samples[i] / 32768.0
        acc += v * v
    return 10 * math.log10(max(acc / max(1, i1 - i0), 1e-18))


# ---- project scaffolding --------------------------------------------------------------------


def make_project(name: str, duration: float, song_mode: str = "keep_original") -> Project:
    project = Project(
        name=name,
        media=MediaInfo(duration=duration, width=320, height=180, fps=24.0),
        pipeline=PipelineConfig(),
        song_mode=song_mode,  # type: ignore[arg-type]
    )
    store.project_dir(project.id).mkdir(parents=True, exist_ok=True)
    return project


def add_take(project: Project, seg: Segment, freq: float) -> Take:
    rel = f"audio/segments/{seg.id}/take_1.wav"
    write_sine(store.resolve(project, rel), freq, seg.duration, amp=0.2)
    take = Take(path=rel, duration=seg.duration, provider_id="tts.mock")
    seg.takes.append(take)
    seg.active_take_id = take.id
    return take


def noop(fraction: float, message: str = "") -> None:
    pass


# ---- envelope + spans -----------------------------------------------------------------------


def test_build_gain_envelope_shape():
    env = build_gain_envelope(10.0, [(2.0, 4.0)], [(3.0, 3.5)])
    assert len(env) == 10_000
    assert env[1000] == 0.0 and env[5000] == 0.0  # outside keep spans
    assert env[2500] == pytest.approx(1.0)  # inside, before the duck
    assert env[3250] == pytest.approx(10 ** (-12 / 20), abs=1e-3)  # ≈ 0.251 under the line
    fade_in = env[2000:2051]
    assert all(b >= a for a, b in zip(fade_in, fade_in[1:])) and fade_in[-1] == pytest.approx(1.0)
    fade_out = env[3950:4000]
    assert all(b <= a for a, b in zip(fade_out, fade_out[1:]))
    attack = env[2920:3001]
    assert all(b <= a for a, b in zip(attack, attack[1:]))
    release = env[3500:3751]
    assert all(b >= a for a, b in zip(release, release[1:]))
    assert env[3800] == pytest.approx(1.0)
    assert all(0.0 <= g <= 1.0 for g in env)


def test_build_gain_envelope_duck_only_matters_inside_keep_spans():
    env = build_gain_envelope(5.0, [(1.0, 2.0)], [(3.0, 4.0)])
    assert env[3500] == 0.0
    assert env[1500] == pytest.approx(1.0)
    assert len(build_gain_envelope(0.0, [], [])) == 1


def test_merge_spans():
    assert merge_spans([(5.0, 6.0), (1.0, 2.0), (2.5, 3.0), (4.0, 4.0)], gap=0.75, hi=5.5) == [
        (1.0, 3.0),
        (5.0, 5.5),
    ]
    assert merge_spans([(-1.0, 1.0), (0.5, 2.0)]) == [(0.0, 2.0)]
    assert merge_spans([]) == []


def test_song_keep_spans():
    project = make_project("spans", 12.0)
    kept = Segment(start=1.0, end=3.0, song_override=True)
    spoken = Segment(start=3.5, end=4.5, song_detected=True, song_override=False)
    project.segments = [kept, spoken]
    project.song_regions = [SongRegion(start=5.0, end=11.0, source="manual")]
    assert song_keep_spans(project) == [(0.85, 3.15), (5.0, 11.0)]

    project.segments.append(Segment(start=4.4, end=4.9, song_detected=True))
    assert song_keep_spans(project) == [(0.85, 3.15), (4.25, 11.0)]

    project.song_regions.append(SongRegion(start=11.8, end=20.0))  # clamped to the media
    assert song_keep_spans(project)[-1] == (11.8, 12.0)

    project.song_mode = "dub"
    assert song_keep_spans(project) == []


# ---- ffmpeg helpers on synthetic sines ------------------------------------------------------


async def test_apply_envelope_and_amix_weighted(tmp_path: Path):
    src = tmp_path / "src.wav"
    write_sine(src, 440.0, 6.0, amp=0.1)
    gated = tmp_path / "gated.wav"
    await audio_utils.build_song_track(src, [(1.0, 3.0)], [(2.0, 2.5)], 6.0, gated)

    assert wav_seconds(gated) == pytest.approx(6.0, abs=0.002)
    ref = band_db(src, 440.0, 1.2, 1.9)
    assert band_db(gated, 440.0, 1.2, 1.9) == pytest.approx(ref, abs=0.5)  # kept
    assert band_db(gated, 440.0, 2.05, 2.45) == pytest.approx(ref - 12.0, abs=1.0)  # ducked
    assert rms_db(gated, 3.5, 5.5) < rms_db(src, 3.5, 5.5) - 50  # outside: silence
    assert rms_db(gated, 0.0, 0.9) < rms_db(src, 0.0, 0.9) - 50

    other = tmp_path / "other.wav"
    write_sine(other, 880.0, 6.0, amp=0.1)
    mixed = tmp_path / "mixed.wav"
    await ffmpeg.amix_weighted([(gated, 0.0), (other, -6.0)], mixed)
    assert wav_seconds(mixed) == pytest.approx(6.0, abs=0.002)
    assert band_db(mixed, 440.0, 1.2, 1.9) == pytest.approx(ref, abs=0.5)
    assert band_db(mixed, 880.0, 1.2, 1.9) == pytest.approx(band_db(other, 880.0, 1.2, 1.9) - 6, abs=0.5)
    assert band_db(mixed, 440.0, 4.0, 5.0) < ref - 50


# ---- heuristic detector ---------------------------------------------------------------------


async def test_heuristic_rules(tmp_path: Path):
    provider = get_provider_class("song_detection.heuristic")({})
    vocals = tmp_path / "vocals.wav"
    write_sine(vocals, 300.0, 20.0, amp=0.1)
    loud_bed = tmp_path / "background.wav"
    write_sine(loud_bed, 220.0, 20.0, amp=0.3, spans=[(0.0, 12.0)])  # silent after 12 s

    fast_ja = "これはテストですこれはテストですこれはテストです"  # 24 chars / 2 s = 12/s
    segs = [
        SongSegmentInput(id="slow_ja", start=0.0, end=3.0, text="ららら"),  # 1/s over loud bed
        SongSegmentInput(id="placeholder", start=3.0, end=6.0, text="[line 1]"),
        SongSegmentInput(id="note", start=6.0, end=8.0, text="♪"),
        SongSegmentInput(id="music_tag", start=6.0, end=8.0, text="[music]"),
        SongSegmentInput(id="fast_ja", start=8.0, end=10.0, text=fast_ja),
        SongSegmentInput(id="short", start=10.0, end=11.0, text="ら"),  # < 1.5 s
        SongSegmentInput(id="quiet_bed", start=13.0, end=16.0, text="ららら"),  # bed silent here
        SongSegmentInput(id="empty", start=16.0, end=17.0, text="..."),
    ]
    result = await provider.detect(vocals, loud_bed, segs, 20.0, "ja", noop)
    assert result.regions == []
    assert "placeholder" not in result.segments and "empty" not in result.segments
    assert result.segments["slow_ja"].sung is True and result.segments["slow_ja"].score >= 0.5
    assert result.segments["note"].sung is True and result.segments["note"].score == 1.0
    assert result.segments["music_tag"].sung is True
    assert result.segments["fast_ja"].sung is False and result.segments["fast_ja"].score < 0.5
    assert result.segments["short"].sung is False
    assert result.segments["quiet_bed"].sung is False

    # Passthrough separation: silent background → rate-only with stricter limits.
    silent_bed = tmp_path / "silent.wav"
    write_sine(silent_bed, 220.0, 20.0, amp=0.0)
    segs = [
        SongSegmentInput(id="slow_ja", start=0.0, end=3.0, text="ららら"),  # 1/s < 2/s, 3 s
        SongSegmentInput(id="medium_ja", start=3.0, end=5.0, text="らららららら"),  # 3/s
        SongSegmentInput(id="slow_en", start=5.0, end=8.0, text="la la la"),  # 2/s < 4/s
        SongSegmentInput(id="short", start=8.0, end=10.0, text="らら"),  # 2 s < 2.5 s
    ]
    result = await provider.detect(vocals, silent_bed, segs, 20.0, "ja", noop)
    assert result.segments["slow_ja"].sung is True
    assert result.segments["slow_en"].sung is True
    assert result.segments["medium_ja"].sung is False
    assert result.segments["short"].sung is False


# ---- stages ---------------------------------------------------------------------------------


async def test_run_mix_keeps_song_vocals_and_ducks_under_dubbed_line():
    project = make_project("mix", 12.0)
    job = Job(project_id=project.id, kind="pipeline", stages=["mix"])
    write_sine(store.resolve(project, "audio/vocals.wav"), 440.0, 12.0, amp=0.1)
    write_sine(store.resolve(project, "audio/background.wav"), 100.0, 12.0, amp=0.0)

    kept = Segment(start=1.0, end=3.0, source_text="la", song_override=True)
    add_take(project, kept, 340.0)  # stale take from before the line was marked as a song
    dubbed = Segment(start=7.0, end=8.0, source_text="hi", translated_text="hi")
    add_take(project, dubbed, 340.0)
    project.segments = [kept, dubbed]
    project.song_regions = [SongRegion(start=5.0, end=11.0, source="manual")]
    # The tone counts as untranscribed vocals everywhere else; test the song gate on its own.
    project.keep_untranscribed_vocals = False

    detail = await stages.run_mix(project, job, noop)
    assert "kept original vocals in 2 span(s)" in detail
    assert store.resolve(project, "audio/song_vocals.wav").exists()
    mix = store.resolve(project, "audio/dub_mix.wav")
    assert wav_seconds(mix) == pytest.approx(12.0, abs=0.01)

    kept_level = band_db(mix, 440.0, 1.3, 2.7)
    assert kept_level > -40
    assert band_db(mix, 440.0, 3.5, 4.5) < kept_level - 40  # outside any keep span
    assert band_db(mix, 440.0, 5.5, 6.5) == pytest.approx(kept_level, abs=1.0)  # region
    assert band_db(mix, 440.0, 7.15, 7.95) == pytest.approx(kept_level - 12.0, abs=1.5)  # ducked
    dub_level = band_db(mix, 340.0, 7.1, 7.9)
    assert dub_level > -40
    assert band_db(mix, 340.0, 1.3, 2.7) < dub_level - 30  # stale take not mixed

    # Back to dub mode: the stale take is voiced again and no original vocals remain.
    project.song_mode = "dub"
    detail = await stages.run_mix(project, job, noop)
    assert "kept original" not in detail
    assert not store.resolve(project, "audio/song_vocals.wav").exists()
    assert band_db(mix, 340.0, 1.3, 2.7) > -40
    assert band_db(mix, 440.0, 5.5, 6.5) < -70


async def test_run_mix_allows_all_song_project():
    project = make_project("allsong", 4.0)
    job = Job(project_id=project.id, kind="pipeline", stages=["mix"])
    write_sine(store.resolve(project, "audio/vocals.wav"), 440.0, 4.0, amp=0.1)
    write_sine(store.resolve(project, "audio/background.wav"), 100.0, 4.0, amp=0.0)
    project.segments = [Segment(start=0.5, end=3.5, source_text="la", song_detected=True)]
    detail = await stages.run_mix(project, job, noop)
    assert "mixed 0 take(s)" in detail and "kept original vocals in 1 span(s)" in detail
    mix = store.resolve(project, "audio/dub_mix.wav")
    assert band_db(mix, 440.0, 1.0, 3.0) > -40

    project.song_mode = "dub"
    with pytest.raises(stages.StageError, match="no segments have an active take"):
        await stages.run_mix(project, job, noop)


def test_style_reference_span_grows_short_lines_into_their_moment():
    project = make_project("styleref", 10.0, song_mode="dub")
    a = Segment(start=0.0, end=0.6, speaker_id="s1", source_text="a")
    other = Segment(start=0.6, end=0.75, speaker_id="s2", source_text="x")  # other speaker
    b = Segment(start=0.8, end=1.4, speaker_id="s1", source_text="b")
    c = Segment(start=3.0, end=5.0, speaker_id="s1", source_text="c")  # too far from b
    d = Segment(start=5.2, end=5.5, speaker_id="s1", source_text="d")
    project.segments = [a, other, b, c, d]

    assert stages.style_reference_span(project, a) == (0.0, 1.4, "a b")
    assert stages.style_reference_span(project, b) == (0.0, 1.4, "a b")
    assert stages.style_reference_span(project, c) == (3.0, 5.0, "c")  # long enough already
    assert stages.style_reference_span(project, d) == (3.0, 5.5, "c d")  # grows backwards
    assert stages.style_reference_span(project, other) == (0.6, 0.75, "x")  # nobody near
    # The cap stops growth: a long neighbour isn't pulled in.
    e = Segment(start=5.6, end=12.0, speaker_id="s1", source_text="e")
    project.segments = [d, e]
    assert stages.style_reference_span(project, d) == (5.2, 5.5, "d")


async def test_run_mix_keeps_untranscribed_vocals_clear_of_dubbed_lines():
    project = make_project("orphan", 12.0, song_mode="dub")
    job = Job(project_id=project.id, kind="pipeline", stages=["mix"])
    # Source vocals: a dubbed line at 1-3 s and singing at 6-9 s that no segment covers.
    write_sine(
        store.resolve(project, "audio/vocals.wav"), 440.0, 12.0, amp=0.1,
        spans=[(1.0, 3.0), (6.0, 9.0)],
    )
    write_sine(store.resolve(project, "audio/background.wav"), 100.0, 12.0, amp=0.0)
    dubbed = Segment(start=1.0, end=3.0, source_text="hi", translated_text="hi")
    add_take(project, dubbed, 340.0)
    project.segments = [dubbed]

    detail = await stages.run_mix(project, job, noop)
    assert "kept untranscribed vocals in 1 span(s) (3.0s)" in detail
    assert len(project.untranscribed_vocal_spans) == 1
    assert project.untranscribed_vocal_spans[0][0] == pytest.approx(6.0, abs=0.05)
    assert project.untranscribed_vocal_spans[0][1] == pytest.approx(9.0, abs=0.05)
    mix = store.resolve(project, "audio/dub_mix.wav")
    assert band_db(mix, 440.0, 6.5, 8.5) > -40  # the singing survived
    assert band_db(mix, 440.0, 1.3, 2.7) < -70  # the original line under the dub did not
    assert band_db(mix, 340.0, 1.3, 2.7) > -40  # the dub plays

    project.keep_untranscribed_vocals = False
    detail = await stages.run_mix(project, job, noop)
    assert "untranscribed" not in detail and project.untranscribed_vocal_spans == []
    assert not store.resolve(project, "audio/song_vocals.wav").exists()
    assert band_db(mix, 440.0, 6.5, 8.5) < -70


async def test_run_translate_and_synthesize_skip_kept_segments():
    project = make_project("gating", 6.0)
    job = Job(project_id=project.id, kind="pipeline", stages=["translate", "synthesize"])
    write_sine(store.resolve(project, "audio/vocals.wav"), 300.0, 6.0, amp=0.1)
    kept = Segment(start=0.0, end=2.0, source_text="[line 1]", song_override=True)
    spoken = Segment(start=3.0, end=4.0, source_text="[line 2]")
    project.segments = [kept, spoken]

    assert await stages.run_translate(project, job, noop) == "translated 1 segment(s)"
    assert kept.translated_text == "" and spoken.translated_text.startswith("(en)")

    detail = await stages.run_synthesize(project, job, noop)
    assert detail == "synthesized 1/1 segment(s)"
    assert kept.takes == [] and spoken.active_take() is not None

    translation = stages.resolve_provider(project, "translation")
    with pytest.raises(stages.StageError, match="keeps its original audio"):
        await stages.translate_one(project, translation, kept, noop)
    tts = stages.resolve_provider(project, "tts")
    with pytest.raises(stages.StageError, match="keeps its original audio"):
        await stages.synthesize_one(project, tts, kept, noop)

    # Un-keeping makes it ordinary work again.
    kept.song_override = None
    assert await stages.run_translate(project, job, noop) == "translated 1 segment(s)"
    assert kept.translated_text.startswith("(en)")


async def test_run_songs_writes_detection_and_rebuilds_references():
    project = make_project("songs", 10.0)
    job = Job(project_id=project.id, kind="pipeline", stages=["songs"])
    vocals = store.resolve(project, "audio/vocals.wav")
    write_sine(vocals, 300.0, 10.0, amp=0.1)
    write_sine(store.resolve(project, "audio/background.wav"), 220.0, 10.0, amp=0.3)
    speaker = Speaker(name="Speaker 1", color="#4c9be8")
    project.speakers = [speaker]
    sung = Segment(start=0.0, end=5.0, source_text="♪", speaker_id=speaker.id)
    spoken = Segment(start=6.0, end=8.0, source_text="[line 2]", speaker_id=speaker.id)
    forced = Segment(
        start=8.0, end=9.0, source_text="[line 3]", speaker_id=speaker.id, song_override=True
    )
    project.segments = [sung, spoken, forced]
    project.song_regions = [SongRegion(start=1.0, end=2.0, source="manual")]
    project.stages["translate"] = StageState(status="done")

    detail = await stages.run_songs(project, job, noop)
    assert sung.song_detected is True and sung.song_score == 1.0
    assert spoken.song_detected is False and spoken.song_score is None
    assert forced.song_detected is False and forced.song_override is True  # untouched
    assert [r.source for r in project.song_regions] == ["manual"]
    assert "2/3 sung line(s)" in detail and "rebuilt 1 speaker reference(s)" in detail
    assert speaker.reference_path and 1.9 < wav_seconds(
        store.resolve(project, speaker.reference_path)
    ) < 2.4
    assert project.stage("translate").status == "dirty"

    # Second run: nothing changed, nothing rebuilt, nothing dirtied.
    project.stages["translate"] = StageState(status="done")
    detail = await stages.run_songs(project, job, noop)
    assert "rebuilt" not in detail and project.stage("translate").status == "done"

    project.song_mode = "dub"
    with pytest.raises(stages.StageSkipped):
        await stages.run_songs(project, job, noop)


def test_stage_needs_run_ignores_kept_segments():
    project = make_project("needs", 5.0)
    project.stages["translate"] = StageState(status="done")
    project.stages["synthesize"] = StageState(status="done")
    kept = Segment(start=0.0, end=1.0, translate_dirty=True, synth_dirty=True, song_override=True)
    project.segments = [kept]
    assert _stage_needs_run(project, "translate") is False
    assert _stage_needs_run(project, "synthesize") is False
    project.segments.append(Segment(start=2.0, end=3.0, synth_dirty=True))
    assert _stage_needs_run(project, "translate") is False
    assert _stage_needs_run(project, "synthesize") is True
    project.song_mode = "dub"
    assert _stage_needs_run(project, "translate") is True


def test_save_merged_preserves_user_song_fields():
    project = make_project("merge", 5.0, song_mode="keep_original")
    seg = Segment(start=0.0, end=1.0, source_text="la")
    project.segments = [seg]
    store.save(project)

    job_copy = store.load(project.id, track=True)
    assert job_copy is not None

    # Meanwhile the user edits on disk: override, mode and a manual region.
    user_copy = store.load(project.id)
    assert user_copy is not None
    user_copy.segment(seg.id).song_override = True
    user_copy.song_mode = "dub"
    user_copy.song_regions = [SongRegion(start=1.0, end=2.0, source="manual")]
    store.save(user_copy)

    # The job writes detection results + auto regions, then checkpoints.
    job_seg = job_copy.segment(seg.id)
    job_seg.song_detected = True
    job_seg.song_score = 0.9
    job_copy.song_regions = [SongRegion(start=3.0, end=4.0, source="auto")]
    store.save_merged(job_copy)

    merged = store.load(project.id)
    assert merged is not None
    ms = merged.segment(seg.id)
    assert ms.song_override is True and ms.song_detected is True and ms.song_score == 0.9
    assert merged.song_mode == "dub"
    assert [(r.start, r.end, r.source) for r in merged.song_regions] == [
        (1.0, 2.0, "manual"),
        (3.0, 4.0, "auto"),
    ]


async def test_speaker_reference_excludes_song_segments():
    project = make_project("ref", 10.0)
    vocals = store.resolve(project, "audio/vocals.wav")
    write_sine(vocals, 300.0, 10.0, amp=0.1)
    speaker = Speaker(name="Speaker 1", color="#4c9be8")
    project.speakers = [speaker]
    sung = Segment(start=0.0, end=5.0, source_text="la", speaker_id=speaker.id, song_override=True)
    spoken = Segment(start=6.0, end=8.0, source_text="hi", speaker_id=speaker.id)
    project.segments = [sung, spoken]

    await stages._build_speaker_reference(project, speaker, vocals)
    assert speaker.reference_path
    assert 1.9 < wav_seconds(store.resolve(project, speaker.reference_path)) < 2.4

    # A speaker who only sings falls back to their sung lines.
    project.segments = [sung]
    await stages._build_speaker_reference(project, speaker, vocals)
    assert 4.9 < wav_seconds(store.resolve(project, speaker.reference_path)) < 5.4


def test_project_pipeline_choice_includes_song_detection():
    cfg = PipelineConfig()
    assert cfg.choice("song_detection") == ProviderChoice(provider_id="song_detection.heuristic")


# ---- AST classifier -------------------------------------------------------------------------

AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"


def _ast_model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    try:
        config = try_to_load_from_cache(AST_MODEL, "config.json")
        weights = try_to_load_from_cache(AST_MODEL, "model.safetensors") or (
            try_to_load_from_cache(AST_MODEL, "pytorch_model.bin")
        )
    except Exception:  # noqa: BLE001 - any cache lookup failure just means "not cached"
        return False
    return isinstance(config, str) and isinstance(weights, str)


def test_ast_available_reports_missing_cache_or_package(monkeypatch: pytest.MonkeyPatch):
    cls = get_provider_class("song_detection.ast")
    assert cls.meta.kind == "song_detection" and cls.meta.runtime == "local"
    result = cls({}).available()
    assert isinstance(result, tuple) and len(result) == 2
    assert isinstance(result[0], bool) and isinstance(result[1], str)

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    ok, reason = cls({"model": "/nonexistent-not-a-repo"}).available()
    assert ok is False
    try:
        import transformers  # noqa: F401
    except ImportError:
        assert "not installed" in reason
    else:
        assert "cache" in reason and "pre-fetch" in reason


@pytest.mark.skipif(not _ast_model_cached(), reason=f"{AST_MODEL} is not in the HF cache")
async def test_ast_detect_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # cached: never phone home from the test suite
    provider = get_provider_class("song_detection.ast")({"batch_size": 4})
    ok, reason = provider.available()
    assert ok is True, reason

    vocals = tmp_path / "vocals.wav"
    write_sine(vocals, 220.0, 4.0, amp=0.1)
    background = tmp_path / "background.wav"
    write_sine(background, 110.0, 4.0, amp=0.0)
    segs = [
        SongSegmentInput(id="a", start=0.2, end=1.8, text="la la"),
        SongSegmentInput(id="b", start=2.0, end=3.9, text="hello"),
    ]
    messages: list[str] = []
    result = await provider.detect(
        vocals, background, segs, 4.0, "en", lambda f, m: messages.append(m)
    )
    assert set(result.segments) == {"a", "b"}
    for score in result.segments.values():
        assert isinstance(score.sung, bool)
        assert score.score is not None and 0.0 <= score.score <= 1.0
    assert isinstance(result.regions, list)
    for start, end in result.regions:
        assert 0.0 <= start < end <= 4.0
    assert messages and messages[-1] == "done"
