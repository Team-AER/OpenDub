"""Dialogue-over-song evaluation tests: deterministic stems, no models or network."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.models import Project
from app.providers.base import ASRProvider, ConfigField, ProviderMeta, SeparationProvider
from bench.metrics.base import BenchCase, MetricContext
from bench.metrics.dialogue import overlap_scores
from bench.separate import compare_separation


@pytest.fixture
def stems(tmp_path):
    rate = 8000
    t = np.arange(rate) / rate
    speech = np.column_stack([0.15 * np.sin(2 * np.pi * 110 * t)] * 2)
    singing = np.column_stack([0.18 * np.sin(2 * np.pi * 170 * t)] * 2)
    other = np.column_stack([0.08 * np.sin(2 * np.pi * 230 * t),
                             0.10 * np.sin(2 * np.pi * 310 * t)])
    bed = singing + other
    arrays = {"dialogue": speech, "singing": singing, "background": bed}
    refs = {}
    for key, array in arrays.items():
        refs[key] = tmp_path / f"ref_{key}.wav"
        sf.write(refs[key], array, rate, subtype="FLOAT")
    source = tmp_path / "source.wav"
    sf.write(source, speech + bed, rate, subtype="FLOAT")
    dialogue, background = tmp_path / "vocals.wav", tmp_path / "background.wav"
    sf.write(dialogue, speech, rate, subtype="FLOAT")
    sf.write(background, bed, rate, subtype="FLOAT")
    spans = [{"start": 0.25, "end": 0.75}]
    overlap = tmp_path / "ref_overlap.jsonl"
    overlap.write_text(json.dumps(spans[0]) + "\n")
    return dict(rate=rate, arrays=arrays, refs=refs, source=source, dialogue=dialogue,
                background=background, spans=spans, overlap=overlap)


def scored(stems, **kwargs):
    result = overlap_scores(stems["dialogue"], stems["background"], stems["refs"],
                            stems["spans"], **kwargs)
    return {m.name.removeprefix("separation.overlap_"): m for m in result}


def test_overlap_detects_speech_leakage_and_singing_removal(stems):
    good = scored(stems)
    assert good["dialogue_sdr"].value > 100
    assert good["background_sdr"].value > 100
    assert good["background_dialogue_leakage"].value < -100
    assert good["singing_gain_error"].value == pytest.approx(0, abs=1e-5)

    speech, bed, singing = (stems["arrays"][k] for k in ("dialogue", "background", "singing"))
    # Exactly the old failure: the "vocals" stem still contains the singer.
    sf.write(stems["dialogue"], speech + singing, stems["rate"], subtype="FLOAT")
    sf.write(stems["background"], bed + 0.5 * speech, stems["rate"], subtype="FLOAT")
    leak = scored(stems)
    assert leak["dialogue_sdr"].value < 0
    assert leak["background_dialogue_leakage"].value == pytest.approx(-6.0206, abs=0.001)
    assert leak["background_sdr"].value < 20
    assert leak["singing_gain_error"].value == pytest.approx(0, abs=1e-5)

    sf.write(stems["background"], bed - singing, stems["rate"], subtype="FLOAT")
    deleted = scored(stems)
    assert deleted["singing_gain_error"].value == pytest.approx(1, abs=1e-5)
    assert deleted["background_sdr"].value < 5
    assert deleted["background_dialogue_leakage"].value < -100


def test_overlap_only_and_gain_sensitive_scoring(stems):
    speech = stems["arrays"]["dialogue"].copy()
    speech[:2000] = 0  # Outside overlap must not improve/worsen its score.
    sf.write(stems["dialogue"], speech, stems["rate"], subtype="FLOAT")
    assert scored(stems)["dialogue_sdr"].value > 100
    sf.write(stems["dialogue"], speech * 0.5, stems["rate"], subtype="FLOAT")
    assert scored(stems)["dialogue_sdr"].value == pytest.approx(6.0206, abs=0.001)
    sf.write(stems["dialogue"], speech * 0, stems["rate"], subtype="FLOAT")
    assert scored(stems)["dialogue_sdr"].value == pytest.approx(0)


@pytest.mark.parametrize("problem", ["rate", "length", "channels", "silent", "nan"])
def test_invalid_references_never_receive_a_quality_score(stems, problem):
    ref = stems["arrays"]["dialogue"].copy()
    rate = stems["rate"]
    if problem == "rate":
        rate //= 2
    elif problem == "length":
        ref = ref[:-1]
    elif problem == "channels":
        ref = ref[:, 0]
    elif problem == "silent":
        ref *= 0
    else:
        ref[3000] = np.nan
    sf.write(stems["refs"]["dialogue"], ref, rate, subtype="FLOAT")
    result = scored(stems)
    assert result["dialogue_sdr"].value is None
    assert result["dialogue_sdr"].note
    assert result["background_sdr"].value > 100  # Independent metric still evaluates.


def test_delay_is_penalized_not_aligned_away(stems):
    speech = np.roll(stems["arrays"]["dialogue"], 12, axis=0)
    sf.write(stems["dialogue"], speech, stems["rate"], subtype="FLOAT")
    assert scored(stems)["dialogue_sdr"].value < 2


@pytest.mark.parametrize("spans", [None, [], [{"start": 0.2, "end": 1.1}],
                                    [{"start": -0.1, "end": 0.3}],
                                    [{"start": 0.2, "end": float("nan")}]] )
def test_invalid_overlap_reports_unavailable(stems, spans):
    stems["spans"] = spans
    result = scored(stems)
    assert all(m.value is None for m in result.values())
    assert all(m.note for m in result.values())


def test_missing_and_dependent_references_are_explicit(stems):
    stems["refs"].pop("singing")
    result = scored(stems)
    assert result["singing_gain_error"].value is None
    assert "ref_singing" in result["singing_gain_error"].note
    assert result["dialogue_sdr"].value > 100
    stems["refs"]["background"] = stems["refs"]["dialogue"]
    result = scored(stems)
    assert result["background_dialogue_leakage"].value is None
    assert "independent" in result["background_dialogue_leakage"].note


def test_speech_only_overlap_transcript_and_actual_empty_prediction(stems):
    reference = [{"start": 0.3, "end": 0.7, "text": "Hello world"}]
    prediction = [{"start": 0, "end": 0.2, "text": "song lyrics"},
                  {"start": 0.3, "end": 0.7, "text": "hello words"}]
    result = scored(stems, speech_reference=reference, speech_prediction=prediction)
    assert result["speech_wer"].value == 0.5
    assert result["speech_cer"].value > 0
    assert scored(stems, speech_reference=reference)["speech_wer"].value is None
    assert scored(stems, speech_reference=reference,
                  speech_prediction=[])["speech_wer"].value == 1


def test_speech_error_rates_preserve_unicode_normalization_and_empty_reference(stems):
    reference = [{"start": 0.3, "end": 0.7, "text": "ＨＥＬＬＯ， world! ♥"}]
    prediction = [{"start": 0.3, "end": 0.7, "text": "hello WORLD"}]
    result = scored(stems, speech_reference=reference, speech_prediction=prediction)
    assert result["speech_wer"].value == 0
    assert result["speech_cer"].value == 0
    reference[0]["text"] = "… ♥"
    result = scored(stems, speech_reference=reference, speech_prediction=prediction)
    assert result["speech_wer"].value is None
    assert result["speech_cer"].value is None


@pytest.mark.parametrize("text", [None, 7, ["hello"]])
def test_invalid_transcript_text_is_not_coerced_into_a_reference(stems, text):
    reference = [{"start": 0.3, "end": 0.7, "text": text}]
    result = scored(stems, speech_reference=reference, speech_prediction=reference)
    assert result["speech_wer"].value is None
    assert "must be a string" in result["speech_wer"].note


def test_out_of_audio_overlap_cannot_receive_a_perfect_transcript_score(stems):
    stems["spans"] = [{"start": 0.25, "end": 2}]
    reference = [{"start": 0.3, "end": 0.7, "text": "hello"}]
    result = scored(stems, speech_reference=reference, speech_prediction=reference)
    assert result["speech_wer"].value is None
    assert "beyond audio" in result["speech_wer"].note


def test_registered_native_wav_fixture_preserves_original_source(stems, monkeypatch):
    from bench import cases

    registry = stems["source"].parent / "cases.yaml"
    name = stems["source"].parent.name
    registry.write_text(f"cases:\n  - name: {name}\n    source_lang: en\n    target_lang: en\n")
    monkeypatch.setattr(cases, "BENCH_DIR", stems["source"].parent.parent)
    monkeypatch.setattr(cases, "REGISTRY", registry)
    case, = cases.load_cases([name])
    assert case.source == stems["source"]


@pytest.mark.asyncio
async def test_legacy_song_metrics_do_not_call_dialogue_output_karaoke(tmp_path):
    songs = pytest.importorskip("bench.metrics.songs")
    project = Project(name="test", song_mode="keep_original", separation_target="dialogue")
    ctx = MetricContext(project, tmp_path, BenchCase("test", tmp_path / "source.mp4"))
    result = await songs.score(ctx)
    assert all(m.value is None for m in result)
    assert all("singing in background" in m.note for m in result)


def test_suite_includes_overlap_and_retains_output_channels(stems):
    score_example = pytest.importorskip("bench.suite.scoring").score_example
    refs = {k: str(v) for k, v in stems["refs"].items()}
    refs["overlap"] = stems["spans"]
    row = {"inputs": {"audio": str(stems["source"])}, "references": refs}
    scores, _ = score_example("separation", row, {
        "audio": str(stems["dialogue"]), "background": str(stems["background"]),
    })
    assert scores["overlap_dialogue_sdr"]["value"] > 100
    assert scores["overlap_singing_gain_error"]["value"] == pytest.approx(0, abs=1e-5)


@pytest.mark.asyncio
async def test_separation_comparison_isolated_outputs_and_hosted_opt_in(stems, tmp_path, monkeypatch):
    from bench import separate

    class Local(SeparationProvider):
        meta = ProviderMeta(id="separation.test_local", name="test", kind="separation",
                            separation_target="dialogue",
                            fields=[ConfigField(key="api_key", label="key", type="secret")])

        async def separate(self, audio, vocals_out, background_out, progress):
            shutil.copyfile(stems["refs"]["dialogue"], vocals_out)
            shutil.copyfile(stems["refs"]["background"], background_out)

    class Hosted(Local):
        meta = Local.meta.model_copy(update={"id": "separation.test_hosted", "runtime": "cloud"})

    classes = {c.meta.id: c for c in (Local, Hosted)}
    monkeypatch.setattr(separate, "load_all", lambda: None)
    monkeypatch.setattr(separate, "get_provider_class", classes.__getitem__)
    monkeypatch.setattr(separate.config, "provider_options", lambda pid: {"api_key": "PRIVATE"})
    case = BenchCase("overlap", stems["source"], ref_overlap=stems["overlap"],
                     **{f"ref_{k}": v for k, v in stems["refs"].items()})
    output = tmp_path / "comparison"
    with pytest.raises(ValueError, match="allow-hosted"):
        await compare_separation([case], list(classes), output)
    assert not output.exists()
    report = await compare_separation([case], list(classes), output, allow_hosted=True)
    assert [r["status"] for r in report["results"]] == ["done", "done"]
    saved = json.loads((output / "results.json").read_text())
    assert "PRIVATE" not in json.dumps(saved)
    assert all(r["separation_target"] == "dialogue" for r in saved["results"])
    assert all(Path(r["artifacts"]["background"]).is_file() for r in saved["results"])
    assert all(len(r["references"]) == 4 for r in saved["results"])
    with pytest.raises(FileExistsError):
        await compare_separation([case], [Local.meta.id], output)

    class BrokenASR(ASRProvider):
        meta = ProviderMeta(id="asr.broken", name="test ASR", kind="asr")

        async def transcribe(self, audio, language, progress):
            raise RuntimeError("independent ASR failure")

    classes[BrokenASR.meta.id] = BrokenASR
    partial = await compare_separation([case], [Local.meta.id], tmp_path / "asr-failed",
                                       asr_provider=BrokenASR.meta.id)
    row = partial["results"][0]
    assert row["status"] == "partial"
    assert row["asr_error"] == "independent ASR failure"
    metrics = {m["name"]: m for m in row["metrics"]}
    assert metrics["separation.overlap_dialogue_sdr"]["value"] > 100
    assert metrics["separation.overlap_speech_wer"]["value"] is None

    class BrokenSeparation(Local):
        meta = Local.meta.model_copy(update={"id": "separation.broken"})

        async def separate(self, audio, vocals_out, background_out, progress):
            raise RuntimeError("request failed: PRIVATE and env-secret-in-provider-error")

    classes[BrokenSeparation.meta.id] = BrokenSeparation
    monkeypatch.setenv("OPENDUB_TEST_UNUSED_TOKEN", "env-secret-in-provider-error")
    failed_dir = tmp_path / "separation-failed"
    failed = await compare_separation([case], [BrokenSeparation.meta.id], failed_dir)
    assert failed["results"][0]["status"] == "error"
    assert failed["results"][0]["error"] == "request failed: [redacted] and [redacted]"
    persisted = (failed_dir / "results.json").read_text()
    assert "PRIVATE" not in persisted
    assert "env-secret-in-provider-error" not in persisted
