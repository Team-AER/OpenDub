"""Benchmark correctness and process isolation tests; never download or load ML models."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bench.suite.adapters import preflight
from bench.suite.catalog import default_suite
from bench.suite.datasets import read_examples, select_examples
from bench.suite.evaluate import score_run
from bench.suite.report import build_report, compare_models, review_packet
from bench.suite.recipe import Recipe
from bench.suite.runner import build_plan, process, run_plan
from bench.suite.schema import Category, DatasetSpec, Example, ModelSpec, Suite, assert_local_options
from bench.suite.scoring import (
    aligned_audio,
    alignment_metrics,
    detection_metrics,
    diarization_metrics,
    parse_syncnet,
    score_example,
    si_sdr,
    summarize,
    text_metrics,
)


def test_text_counts_and_empty_reference():
    scores, stats = text_metrics("Hello, world!", "hello")
    assert scores["wer"]["value"] == 0.5
    assert stats["word_errors"] == 1
    empty, _ = text_metrics("", "invented words")
    assert empty["wer"]["value"] is None
    assert empty["silence_insertions"]["value"] == 2
    japanese, _ = text_metrics("今日は。", "今日は")
    assert japanese["cer"]["value"] == 0


def test_corpus_wer_is_not_mean_sentence_wer():
    a, sa = text_metrics("a", "")
    b, sb = text_metrics("b c d e f g h i j", "b c d e f g h i j")
    result = summarize([{"scores": a, "stats": sa}, {"scores": b, "stats": sb}], "asr")
    assert result["wer"]["value"] == 0.1


def test_der_handles_label_permutation_overlap_and_false_alarms():
    ref = [{"start": 0, "end": 2, "speaker": "A"}, {"start": 1, "end": 3, "speaker": "B"}]
    hyp = [{"start": 0, "end": 2, "speaker": "Y"}, {"start": 1, "end": 3, "speaker": "X"}]
    scores, stats = diarization_metrics(ref, hyp)
    assert scores["der"]["value"] == 0
    assert scores["jer"]["value"] == 0
    assert stats["ref_speaker_seconds"] == 4
    hyp.append({"start": 3, "end": 4, "speaker": "Y"})
    scores, _ = diarization_metrics(ref, hyp)
    assert scores["der"]["value"] == 0.25
    cropped, _ = diarization_metrics(ref, hyp, [{"start": 0, "end": 3}])
    assert cropped["der"]["value"] == 0


def test_detection_uses_union_and_one_to_one_events():
    ref = [{"start": 1, "end": 3}]
    hyp = [{"start": 0, "end": 2}, {"start": 1, "end": 2}]
    scores, stats = detection_metrics(ref, hyp, 4)
    assert scores["iou"]["value"] == pytest.approx(1 / 3)
    assert stats == {"tp": 1, "fp": 1, "fn": 1, "event_tp": 0, "ref_events": 1, "hyp_events": 1}
    silent, _ = detection_metrics([], [], 4)
    assert silent["f1"]["value"] is None
    assert silent["false_alarm_seconds"]["value"] == 0


def test_alignment_missing_words_reduce_recall():
    refs = [{"text": "hello", "start": 0, "end": 1}, {"text": "world", "start": 1, "end": 2}]
    scores, _ = alignment_metrics(refs, refs[:1])
    assert scores["boundary_mae"]["value"] == 0
    assert scores["boundary_recall_100ms"]["value"] == 0.5
    assert scores["word_coverage"]["value"] == 0.5


def test_no_silent_audio_truncation(tmp_path):
    ref, hyp = tmp_path / "ref.wav", tmp_path / "hyp.wav"
    sf.write(ref, np.ones(100), 16000)
    sf.write(hyp, np.ones(90), 16000)
    with pytest.raises(ValueError, match="identical"):
        aligned_audio(str(ref), str(hyp))


def test_eer_perfect_and_tied():
    data = [{"stats": {"same_speaker": True, "similarity": 0.9}},
            {"stats": {"same_speaker": False, "similarity": 0.1}}]
    assert summarize(data, "verification")["eer"]["value"] == 0
    data[1]["stats"]["similarity"] = 0.9
    assert summarize(data, "verification")["eer"]["value"] == 0.5


def test_classification_macro_f1():
    data = []
    for ref, hyp in [("a", "a"), ("a", "a"), ("b", "a")]:
        scores, stats = score_example("classification", {"inputs": {}, "references": {"label": ref}},
                                      {"label": hyp})
        data.append({"scores": scores, "stats": stats})
    result = summarize(data, "classification")
    assert result["accuracy"]["value"] == pytest.approx(2 / 3)
    assert result["macro_f1"]["value"] == 0.4


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "https://example.com/v1",
                                 "file:///tmp/model", "http://user:password@localhost/v1"])
def test_hosted_endpoints_rejected(url):
    with pytest.raises(ValueError):
        assert_local_options({"translit_base_url": url}, [])


def test_local_endpoints_and_cloud_provider_metadata():
    assert_local_options({"base_url": "http://127.0.0.1:11434/v1"}, [])
    assert_local_options({"base_url": "http://[::1]:8000/v1"}, [])
    assert_local_options({"base_url": "http://my-gpu:8000/v1"}, ["my-gpu"])
    model = ModelSpec(id="cloud", name="cloud", category="asr", adapter="provider",
                      provider="asr.openai_whisper")
    assert preflight(model, [])[0] == "excluded_hosted"


def test_sample_selection_is_model_independent_and_balanced():
    rows = [Example(id=str(i), source_lang="en" if i < 10 else "ja", inputs={}) for i in range(20)]
    chosen = select_examples(rows, 4, 42)
    assert len([r for r in chosen if r.source_lang == "en"]) == 2
    assert [r.id for r in chosen] == [r.id for r in select_examples(list(reversed(rows)), 4, 42)]


def test_dataset_rejects_missing_gt_and_duplicate_ids(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"id": "1", "inputs": {"text": "x"}}) + "\n")
    with pytest.raises(ValueError, match="missing references"):
        read_examples(path, "translation")
    line = json.dumps({"id": "1", "inputs": {"text": "x"}, "references": {"text": "y"}})
    path.write_text(line + "\n" + line + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_examples(path, "translation")


def test_catalog_is_unique_and_keeps_unconfigured_candidates():
    suite = default_suite()
    assert len(suite.models) > 100
    assert len(suite.categories) > 30
    assert any(m.id == "separation.bandit-v2" and m.adapter == "command" for m in suite.models)
    hosted = [m for m in suite.models if m.runtime == "hosted"]
    assert hosted and all(preflight(m, [])[0] == "excluded_hosted" for m in hosted)
    assert len({m.id for m in suite.models}) == len(suite.models)


def test_syncnet_parse():
    result = parse_syncnet("AV offset: -2\nMin dist: 6.3\nConfidence: 8.1\n")
    assert result["lse_c"]["value"] == 8.1
    assert result["lse_d"]["value"] == 6.3
    with pytest.raises(ValueError):
        parse_syncnet("GPU 0 memory 50 MiB")


def fixture_suite(tmp_path):
    path = tmp_path / "examples.jsonl"
    path.write_text("\n".join(json.dumps({"id": str(i), "group": str(i),
        "source_lang": "en", "target_lang": "en", "inputs": {"text": text},
        "references": {"text": text}}) for i, text in enumerate(["hello world", "a second line"])))
    models = [ModelSpec(id=name, name=name, category="translation", adapter="baseline", baseline=True,
                        revision="builtin-v1") for name in ("copy-a", "copy-b")]
    suite = Suite(categories={"translation": Category(task="translation", primary_metrics=["chrf++"])},
                  models=models, datasets=[DatasetSpec(id="fixture", category="translation", path=str(path),
                    revision="v1", license="CC0", source="synthetic CPU fixture")])
    return suite


def test_run_score_report_resume_and_pairing(tmp_path):
    suite = fixture_suite(tmp_path)
    plan = build_plan(suite, tmp_path / "suite.yaml", "smoke", None, None, 1, 30, 0, True)
    output = tmp_path / "run"
    index = run_plan(plan, output)
    assert all(j["status"] == "ok" for j in index["jobs"])
    request = json.loads((Path(index["jobs"][0]["directory"]) / "request.json").read_text())
    assert all("references" not in row for row in request["examples"])
    scores = score_run(output)
    assert len(scores["records"]) == 4
    report = build_report(output, draws=10)
    assert all(r["status"] == "complete" for r in report["summary"])
    assert report["summary"][0]["metrics"]["chrf++"]["value"] == 100
    comparison = compare_models(output, "copy-a", "copy-b", "fixture", "chrf++", draws=10)
    assert comparison["delta_b_minus_a"] == 0
    assert comparison["ci95"] == [0, 0]
    resumed = run_plan(plan, output, resume=True)
    assert all(j["resumed"] for j in resumed["jobs"])
    with pytest.raises(ValueError, match="changed"):
        run_plan({**plan, "fingerprint": "different"}, output, resume=True)
    review_packet(output, tmp_path / "review", count=2)
    assert (tmp_path / "review/ratings.csv").is_file()


def test_process_timeout_and_memory_guard(tmp_path):
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    result = process(cmd, tmp_path, dict(os.environ), tmp_path / "timeout.log", 0.1, 0)
    assert result["status"] == "timeout"
    if Path("/proc/meminfo").exists():
        result = process(cmd, tmp_path, dict(os.environ), tmp_path / "memory.log", 10, 1e9)
        assert result["status"] == "memory_guard"


def test_recipe_maps_local_sdk_calls_without_reference_access(tmp_path):
    recipe = Recipe({"setup": [{"call": "collections:Counter", "save": "counter"}],
        "predict": [{"call": "builtins:str.upper", "args": ["$inputs.text"], "save": "text"}],
        "output": {"text": "$state.text"}})
    assert recipe.predict({"inputs": {"text": "hello"}}, tmp_path) == {"text": "HELLO"}


@pytest.mark.skipif(not Path("/proc").exists(), reason="Linux process state inspection")
def test_process_cleans_up_descendants_after_worker_exits(tmp_path):
    import time

    pidfile = tmp_path / "child.pid"
    descendant = ("import os, signal, time; from pathlib import Path; "
                  "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                  f"Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(30)")
    parent = ("import subprocess, sys, time; from pathlib import Path; "
              f"subprocess.Popen([sys.executable, '-c', {descendant!r}]); "
              f"p = Path({str(pidfile)!r})\n"
              "while not p.exists(): time.sleep(0.01)")
    result = process([sys.executable, "-c", parent], tmp_path, dict(os.environ),
                     tmp_path / "descendant.log", 10, 0)
    assert result["status"] == "ok"
    pid = int(pidfile.read_text())
    state = Path(f"/proc/{pid}/stat")
    # A killed orphan may remain briefly as a zombie until the host reaps it.
    for _ in range(100):
        if not state.exists() or state.read_text().split(")", 1)[1].split()[0] == "Z":
            break
        time.sleep(0.01)
    else:
        pytest.fail("benchmark worker left a live descendant")


def test_unconfigured_translation_never_falls_back_to_another_model():
    model = ModelSpec(id="unknown", name="unknown", category="translation", adapter="provider",
                      provider="translation.openai_compatible", options={"model": ""})
    assert preflight(model, [])[0] == "unconfigured"


def test_silent_estimate_is_not_rewarded_by_sdr():
    reference = np.sin(np.arange(1000) / 8)
    assert si_sdr(reference, np.zeros(1000)) == -120


def test_cli_workflow_runs_monitored_scorer(tmp_path):
    suite = fixture_suite(tmp_path)
    manifest = tmp_path / "suite.yaml"
    manifest.write_text(suite.model_dump_json())
    run = tmp_path / "cli-run"
    commands = [
        ["--manifest", str(manifest), "run", "--out", str(run), "--min-available-gib", "0"],
        ["score", str(run)],
        ["report", str(run), "--bootstrap", "5"],
        ["review", str(run), "--out", str(tmp_path / "review")],
    ]
    for command in commands:
        result = subprocess.run([sys.executable, "-m", "bench", "suite", *command],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    assert (run / "summary.csv").exists()
    assert json.loads((run / "scores.json").read_text())["records"]
