"""G phase (judges): model-free tests of judge workers' pure parts, G specs, builders, registry."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import types
from typing import ClassVar

import numpy as np
import pytest
import soundfile as sf

from bench.arena import envs, judgelib, paths, stats
from bench.arena.packs import Item, load_pack
from bench.arena.registry import load_candidates

WORKERS = paths.WORKERS_DIR
G_WORKERS = ["judge_audio", "judge_speaker_sim", "judge_mos", "judge_emotion", "judge_lipsync",
             "g1_ctc", "g1_panel", "g6_rubric", "g6_gemini", "g6_openai", "g6_qwen3_omni",
             "g6_audio_flamingo", "g6_transcript_review"]
HEAVY = ["numpy", "torch", "transformers", "soundfile", "funasr", "speechbrain", "google",
         "openai", "anthropic", "faster_whisper", "ctranslate2"]


@pytest.fixture()
def workers_path(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKERS))
    yield


def _item(**kw) -> Item:
    base = {"id": "x", "lang": "hi", "inputs": {}, "refs": {}, "group": "g", "meta": {}}
    base.update(kw)
    return Item(**base)


# ------------------------------------------------------------------ registry / envs / specs

@pytest.mark.parametrize("cap", ["G1", "G2", "G3", "G4", "G5", "G6"])
def test_g_candidates_load_and_resolve(cap):
    cands = load_candidates(cap)
    assert len(cands) >= 5
    assert len({c.id for c in cands}) == len(cands)
    for c in cands:
        assert c.url.startswith("https://"), (cap, c.id)
        assert c.kind in ("local", "api", "method")
        assert c.sources, (cap, c.id)
        if not c.enabled:
            assert c.notes, (cap, c.id)  # disabled rows say why
            continue
        assert (WORKERS / f"{c.worker}.py").exists(), (cap, c.id, c.worker)
        env = envs.load_env(c.env)
        if c.env != "server":
            assert env.setup.get("x86_64") or env.setup.get("any"), c.env
            if "aarch64" not in env.setup and "any" not in env.setup:
                assert "x86_64" in c.requires.arch, (cap, c.id)
        if c.kind == "api":
            assert c.requires.api_keys, (cap, c.id)


def test_g_envs_have_both_arch_recipes_or_pin_x86():
    for name in ["judge_speaker", "judge_mos", "judge_emotion", "judge_lipsync_synchformer",
                 "judge_lipsync_syncnet", "judge_lipsync_peavs", "g6_api", "g6_qwen3_omni",
                 "g6_audio_flamingo"]:
        env = envs.load_env(name)
        assert {"x86_64", "aarch64"} <= set(env.setup), name
        assert env.check and env.python.startswith("~/.opendub/envs/"), name


def test_g_specs_registered_with_corpus_primaries():
    from bench.arena.specs import SPECS

    for cap in ["G1", "G2", "G3", "G4", "G5", "G6"]:
        spec = SPECS[cap]
        prim = spec.primary_for("hi")
        assert prim in spec.higher_is_better
        for m in spec.secondary:
            assert m in spec.higher_is_better, (cap, m)
        for name, cm in spec.corpus.items():
            assert name in spec.higher_is_better, (cap, name)
            assert cm.pred in spec.higher_is_better or cm.pred.startswith("p_"), (cap, cm.pred)
        from bench.arena.builders import BUILDERS

        for b in spec.packs:
            assert b in BUILDERS and cap in BUILDERS[b].capabilities, (cap, b)


def test_workers_import_stdlib_only():
    code = (f"import sys; sys.path.insert(0, {str(WORKERS)!r})\n"
            + "".join(f"import {w}\n" for w in G_WORKERS)
            + f"bad = [m for m in {HEAVY!r} if m in sys.modules]\n"
            + "assert not bad, bad\n")
    subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------------ judgelib factories

def test_judgelib_factories_match_workers():
    names = {j.id.split("@")[0] for j in judgelib.asr_roundtrip("hi")}
    assert "asr_roundtrip.mms" in names
    mms = next(j for j in judgelib.asr_roundtrip("hi") if j.id.startswith("asr_roundtrip.mms"))
    assert mms.worker == "g1_ctc" and (WORKERS / "g1_ctc.py").exists()
    for enc in judgelib.SIM_ENCODERS:
        j = judgelib.speaker_similarity(enc)
        assert j.worker == "judge_speaker_sim" and j.params == {"encoder": enc}
        rows = j.to_rows(_item(), {"metrics": {f"sim_{enc}": 0.7}, "score": 0.7}, {})
        assert rows == [(f"sim_{enc}", 0.7, 1.0)]
    for model in judgelib.MOS_MODELS:
        assert judgelib.naturalness(model).env == "judge_mos"
    emo = judgelib.emotion_consistency()
    assert emo.params == {"model": "emotion2vec", "avd": True}
    assert judgelib.emotion_consistency("odyssey-avd").params["avd"] is True
    for m in judgelib.LIPSYNC_MODELS:
        j = judgelib.lipsync_score(m)
        assert j.env == f"judge_lipsync_{m}" and (WORKERS / f"{j.worker}.py").exists()
        envs.load_env(j.env)


# ------------------------------------------------------------------ G spec function judges

def test_auc_matches_mann_whitney_with_ties():
    from bench.arena.specs._gmeta import auc

    assert auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert auc([0.5, 0.5], [1, 0]) == 0.5
    assert math.isnan(auc([0.1, 0.2], [1, 1]))
    assert math.isnan(auc([0.1, 0.2, 0.3], [0.5, 1, 0]))
    val = stats.corpus_value(auc, np.array([0.3, 0.2, 0.9, 0.1]), np.array([1.0, 0, 1, 0]))
    assert val == 1.0


def test_g1_defect_rows_cer_floor_and_worker_score():
    from bench.arena.specs.g1 import defect_rows

    clean = _item(lang="hi", inputs={"text": "नमस्ते दुनिया"},
                  refs={"text": "नमस्ते दुनिया", "defective": 0})
    rows = {m: v for m, v, _ in defect_rows(clean, {"text": "नमस्ते दुनिया"}, None)}
    assert rows["cer"] == 0.0 and rows["floor_cer"] == 0.0 and rows["defect_score"] == 0.0
    bad = _item(lang="hi", refs={"text": "नमस्ते दुनिया", "defective": 1})
    rows = {m: v for m, v, _ in defect_rows(bad, {"text": "नमस्ते", "defect_score": 3.2}, None)}
    assert "floor_cer" not in rows and rows["defect_score"] == 3.2 and rows["cer"] > 0


def test_score_judge_and_g5_rows():
    from bench.arena.specs._gmeta import score_judge
    from bench.arena.specs.g5 import _detect, sync_rows

    assert score_judge()(_item(), {"score": 0.4}, None) == [("pred", 0.4, 1.0)]
    assert score_judge()(_item(), {"score": None}, None) == []
    it = _item(refs={"offset_ms": -120.0})
    rows = {m: v for m, v, _ in sync_rows(it, {"desync": 100.0, "offset_ms": -100.0}, None)}
    assert rows == {"desync": 100.0, "offset_ms": -100.0, "offset_abs_err_ms": 20.0}
    assert sync_rows(it, {"desync": 1.2, "offset_ms": None}, None) == [("desync", 1.2, 1.0)]
    assert _detect(_item(refs={"offset_ms": 40.0})) is None
    assert _detect(_item(refs={"offset_ms": 0.0})) == 0.0
    assert _detect(_item(refs={"offset_ms": -80.0})) == 1.0


def test_g6_review_rows_balanced_accuracy():
    from bench.arena.specs.g6 import SPEC, review_rows

    clean = _item(refs={"defects": [], "has_video": False, "weight": 0.8})
    out = {"metrics": {"p_wrong_speaker": 0.1, "p_off_sync": 0.9, "p_clipping": 0.2,
                       "p_untranslated": 0.0}}
    rows = {m: (v, w) for m, v, w in review_rows(clean, out, None)}
    assert "p_off_sync" not in rows  # not applicable without video; its 0.9 is ignored
    assert rows["bal_acc"] == (1.0, 0.8) and rows["false_alarm"] == (0.0, 1.0)
    clip = _item(refs={"defects": ["clipping"], "has_video": False, "weight": 1.5})
    rows = {m: (v, w) for m, v, w in review_rows(clip, out, None)}
    assert rows["recall_clipping"] == (0.0, 1.0) and rows["bal_acc"] == (0.0, 1.5)
    assert SPEC.corpus["auc_off_sync"].target(clean) is None
    assert SPEC.corpus["auc_clipping"].target(clip) == 1.0


# ------------------------------------------------------------------ worker pure parts

def test_rubric_plan_combine_and_parse(workers_path):
    import g6_rubric as R

    inputs = {"audio": "/t.wav", "ref_audio": "/r.wav", "text": "hello", "video": "/v.mp4"}
    hol = R.plan("review", "holistic", inputs, "en", {"video": True})
    assert len(hol) == 1 and set(hol[0]["keys"]) == set(R.DEFECTS)
    dec = R.plan("review", "decomposed", inputs, "en", {"video": False})
    keys = [q["key"] for q in dec]
    assert keys.count("wrong_speaker") == 2 and "off_sync" not in keys  # both orders; no video
    assert all("wrong_speaker" not in q["prompt"] for q in dec)  # no label leakage
    answers = [{"p": 0.9, "evidence": "German speech"}, {"p": 0.1, "evidence": ""},
               {"p": 0.8, "evidence": "different timbre"}, {"p": 0.6, "evidence": ""}]
    out = R.combine("review", dec, answers, {"video": False}, inputs)
    m = out["metrics"]
    assert m["p_untranslated"] == 0.9 and m["p_off_sync"] == 0.0 and out["no_video"]
    assert m["p_wrong_speaker"] == pytest.approx((0.8 + 0.3) / 2)  # unevidenced 0.6 halved
    assert R.parse_json('Sure!\n```json\n{"p": 0.2, "x": {"y": 1}}\n```') == {"p": 0.2,
                                                                               "x": {"y": 1}}
    with pytest.raises(ValueError):
        R.parse_json("no json here")
    spk = R.plan("speaker", "", inputs, "en", {})
    res = R.combine("speaker", spk, [{"rating": 5}, {"rating": 3}], {}, inputs)
    assert res["score"] == pytest.approx(0.75)
    assert R.cost_usd({"in": 1_000_000, "out": 2_000}, {"in": 0.75, "out": 3.75}) == \
        pytest.approx(0.7575)


def test_rubric_run_item_retries_unparseable(workers_path):
    import g6_rubric as R

    calls = []

    def ask(state, parts, prompt):
        calls.append(prompt)
        return ("garbage" if len(calls) == 1 else '{"rating": 4, "evidence": "ok"}',
                {"in": 10, "out": 5})

    item = {"inputs": {"audio": "/a.wav"}}
    out = R.run_item(ask, None, item, "ja", task="mos", protocol="", caps={},
                     prices={"in": 1.0, "out": 1.0})
    assert out["metrics"]["mos_llm"] == 4.0 and out["unparsed"] == 0
    assert out["usage"] == {"in": 20, "out": 10} and out["_cost_usd"] == pytest.approx(3e-5)


def test_judge_audio_helpers(workers_path, tmp_path):
    import judge_audio as A

    assert A.cosine([1, 0], [1, 0]) == 1.0 and A.cosine([1, 0], [0, 2]) == 0.0
    with pytest.raises(ValueError):
        A.cosine([1, 0], [1, 0, 0])
    wav = tmp_path / "a.wav"
    sf.write(wav, np.sin(np.linspace(0, 100, 16000)).astype(np.float32), 16000)
    x = A.load_mono(wav, 16000)
    assert x.dtype == np.float32 and len(x) == 16000
    seen = []
    cache = A.RefCache(lambda p: seen.append(p) or [1.0, 2.0])
    cache(str(wav))
    cache(str(wav))
    assert len(seen) == 1
    if shutil.which("ffmpeg"):
        assert abs(len(A.load_mono(wav, 8000)) - 8000) < 50


def test_rubric_concat_single_audio(workers_path, tmp_path):
    import g6_rubric as R

    for name in ("a", "b"):
        sf.write(tmp_path / f"{name}.wav", np.zeros(16000, dtype=np.float32), 16000)
    parts, note = R.concat_for_single_audio(
        [("text", "Recording A:"), ("audio", str(tmp_path / "a.wav")), ("text", "Recording B:"),
         ("audio", str(tmp_path / "b.wav"))], str(tmp_path))
    assert len(parts) == 1 and "Recording B: from 2.0s to 3.0s" in note
    assert len(sf.read(parts[0][1])[0]) == 3 * 16000


def test_g1_panel_cer_and_ctc_targets(workers_path):
    import g1_ctc
    import g1_panel

    assert g1_panel._cer("Hello, world!", "hello world") == 0.0
    assert g1_panel._cer("abcd", "abxd") == 0.25

    vocab = {"<pad>": 0, "<unk>": 1, "|": 2, "a": 3, "b": 4}

    class Tok:
        pad_token_id, unk_token_id, bos_token_id, eos_token_id = 0, 1, None, None

        def __call__(self, text):
            return types.SimpleNamespace(input_ids=[vocab.get(ch, 1)
                                                    for ch in text.replace(" ", "|")])

    state = {"processor": types.SimpleNamespace(tokenizer=Tok()), "vocab": vocab}
    assert g1_ctc._target_ids(state, "AB, a!") == [3, 4, 2, 3]


# ------------------------------------------------------------------ builders (no downloads)

def _wav(path, n=16000 * 3, freq=220.0):
    t = np.arange(n) / 16000
    sf.write(path, (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32), 16000)
    return path


def test_g1_inject_and_build_items(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena.builders.g1_defects import DEFECTS, build_items, inject

    rng = np.random.default_rng(0)
    x = np.random.default_rng(1).normal(0, 0.1, 16000 * 4).astype(np.float32)
    for d in DEFECTS:
        y = inject(x, d, rng, other=x[:8000])
        assert y.ndim == 1 and len(y) > 0 and not np.array_equal(y, x), d
    src = tmp_path / "src"
    src.mkdir()
    rows = [{"sid": str(i), "file": _wav(src / f"{i}.wav", freq=200 + 30 * i).name,
             "text": f"sentence {i}"} for i in range(8)]
    out = tmp_path / "eval" / "G1" / "hi"
    manifest = build_items(rows, src, out, seed=0)
    assert {m["refs"]["defective"] for m in manifest} == {0, 1}
    for m in manifest:
        assert (out / m["inputs"]["audio"]).exists()
        assert (m["meta"]["defect"] is None) == (m["refs"]["defective"] == 0)


def test_merge_pack_keeps_other_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena.builders._gcommon import merge_pack

    row = {"id": "a", "inputs": {"audio": "x.wav"}, "refs": {"mos": 3.0}}
    merge_pack("G3", "en", [dict(row)], "bvcc", "# BVCC")
    merge_pack("G3", "en", [dict(row, id="b")], "somos", "# SOMOS")
    merge_pack("G3", "en", [dict(row, id="c")], "bvcc", "# BVCC v2")
    ids = sorted(it.id for it in load_pack("G3", "en"))
    assert ids == ["b", "c"]
    lic = (tmp_path / "eval" / "G3" / "en" / "LICENSE.md").read_text()
    assert "BVCC v2" in lic and "SOMOS" in lic and "# BVCC\n" not in lic


def test_rating_parsers():
    from bench.arena.builders.g2_similarity import parse_vcc_similarity, parse_voxsim
    from bench.arena.builders.g3_mos import ttsds_mos

    vox = parse_voxsim(["id1/a/1.wav,id2/b/2.wav,diff,L1,2", "id1/a/1.wav,id2/b/2.wav,diff,L2,4",
                        "clip1,clip2,label,listener,rating"])
    assert vox == {("id1/a/1.wav", "id2/b/2.wav"): 3.0}
    lines = ["121,X,1,32,N06,S00,VCC2SM2,VCC2TF2,HUB,S,,1,,2017",
             "121,X,1,33,T00,D05,VCC2SFX,VCC2TF2,HUB,D,,3,,2017",
             "121,X,1,34,D05,T00,VCC2SFX,VCC2TF2,HUB,D,,1,,2017",
             "121,X,1,0,N14,\\N,VCC2SM1,VCC2TF2,HUB,\\N,1,,,2017"]
    cells = parse_vcc_similarity(lines)
    assert cells == {("D05", "VCC2TF2"): pytest.approx((1 / 3 + 1.0) / 2)}
    recs = [{"audio": "a.wav", "rating_type": "mos", "value": 4, "system": "s", "dataset": "d"},
            {"audio": "a.wav", "rating_type": "mos", "value": 2, "system": "s", "dataset": "d"},
            {"audio": "a.wav", "rating_type": "smos", "value": 1, "system": "s", "dataset": "d"}]
    assert ttsds_mos(recs) == {"a.wav": {"mos": 3.0, "system": "s", "domain": "d"}}


def test_read_mos_list_and_user_ratings(tmp_path):
    from bench.arena.builders.g3_mos import read_mos_list
    from bench.arena.builders.g_user_ratings import read_ratings

    (tmp_path / "test_mos_list.txt").write_text("sys1-u1.wav,3.5\nsys2-u2.wav,4.25\n")
    assert read_mos_list(tmp_path / "test_mos_list.txt") == {"sys1-u1.wav": 3.5,
                                                              "sys2-u2.wav": 4.25}
    csv_path = tmp_path / "t2.csv"
    csv_path.write_text("audio,ref_audio,score,group\nwav/a.wav,ref/r.wav,3.75,sysA\n")
    rows = read_ratings(csv_path, "G4")
    assert rows[0]["refs"] == {"emo": 3.75} and rows[0]["group"] == "sysA"
    assert rows[0]["inputs"]["ref_audio"] == str(tmp_path / "ref" / "r.wav")
    with pytest.raises(ValueError):
        (tmp_path / "bad.csv").write_text("audio,score\na.wav,1\n")
        read_ratings(tmp_path / "bad.csv", "G2")


def test_emotion_pairs_balanced_and_disjoint(tmp_path):
    from bench.arena.builders.g4_emotion import index_corpus, make_pairs

    for spk in ("0011", "0012", "0013", "0001"):
        for k, emo in enumerate(("Angry", "Happy", "Neutral")):
            d = tmp_path / spk / emo
            d.mkdir(parents=True)
            for j in range(3):
                (d / f"{spk}_{k * 350 + j + 1:06d}.wav").write_bytes(b"")
    clips = index_corpus(tmp_path, "esd")
    assert {c["lang"] for c in clips} == {"en", "zh"}
    pairs = make_pairs(clips, "en", 20, seed=0)
    assert len(pairs) == 20 and sum(p["same"] for p in pairs) == 10
    for p in pairs:
        assert p["take"]["spk"] != p["ref"]["spk"] and p["take"]["text_id"] != p["ref"]["text_id"]
        assert (p["take"]["emo"] == p["ref"]["emo"]) == bool(p["same"])
    xl = make_pairs(clips, "en", 6, seed=1, ref_lang="zh")
    assert all(p["ref"]["lang"] == "zh" for p in xl)


def test_signal_edits():
    from bench.arena.builders._gcommon import class_weights, clipped_share, hard_clip, shift_audio

    x = np.arange(1, 17, dtype=np.float32)
    late = shift_audio(x, 1000 * 2 / 16000)       # +2 samples: audio delayed
    early = shift_audio(x, -1000 * 2 / 16000)
    assert list(late[:3]) == [0, 0, 1] and list(early[:2]) == [3, 4] and len(late) == len(x)
    s = np.sin(np.linspace(0, 20, 16000)).astype(np.float32) * 0.5
    assert clipped_share(hard_clip(s)) > 0.3 > clipped_share(s)
    w = class_weights(["clean", "clean", "clean", "clip"])
    assert w["clip"] * 1 == pytest.approx(w["clean"] * 3)


def test_g6_audio_items_and_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena.builders.g6_defects import add_weights, audio_items

    tgt_dir, src_dir = tmp_path / "tgt", tmp_path / "src"
    tgt_dir.mkdir()
    src_dir.mkdir()
    tgt = [{"sid": str(i), "file": _wav(tgt_dir / f"t{i}.wav", freq=150 + 20 * i).name,
            "text": f"line {i}", "gender": "MALE" if i % 2 else "FEMALE"} for i in range(8)]
    src = {str(i): {"sid": str(i), "file": _wav(src_dir / f"s{i}.wav").name, "text": f"源 {i}"}
           for i in range(8)}
    logged, skipped = [], {}
    items = add_weights(audio_items(tgt, src, tgt_dir, src_dir, tmp_path / "out", 8,
                                    log=logged.append, skipped=skipped))
    kinds = [(it["refs"]["defects"] or ["clean"])[0] for it in items]
    # FLEURS rows carry no speaker id: wrong_speaker is skipped (logged), never fabricated
    assert set(kinds) == {"clean", "clipping", "untranslated"}
    assert "wrong_speaker" in skipped and any("wrong_speaker" in m for m in logged)
    for it in items:
        inp = it["inputs"]
        # every take is written under the pack, so a moved pack still resolves
        assert inp["audio"].startswith(str(tmp_path / "out" / "audio"))
        if it["refs"]["defects"] == ["untranslated"]:
            assert inp["audio"].endswith("_untranslated.wav") and inp["text"].startswith("line")
        # no voice reference rather than a slice of the take itself
        assert "ref_audio" not in inp and it["refs"]["has_ref"] is False
        assert it["meta"]["evidence"] == "controlled_alteration"
        assert it["refs"]["weight"] > 0
    json.dumps(items)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_lipsync_offset_rows_mux(tmp_path):
    from bench.arena.builders.g5_offsets import offset_rows

    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=64x64:rate=25", "-t", "1", "-pix_fmt", "yuv420p", str(video)],
                   check=True)
    wav = _wav(tmp_path / "a.wav", n=16000)
    rows = offset_rows("clip000", video, wav, tmp_path / "pack", [-40, 0, 0, 80])
    assert [r["refs"]["offset_ms"] for r in rows] == [-40.0, 0.0, 0.0, 80.0]
    assert len({r["id"] for r in rows}) == 4
    shifted = sf.read(tmp_path / "pack" / rows[-1]["inputs"]["audio"])[0]
    assert np.allclose(shifted[:1280], 0) and len(shifted) == 16000
    assert (tmp_path / "pack" / rows[0]["inputs"]["video"]).exists()


# ------------------------------------------------------------------ G4 / A8 emotion2vec (FunASR)

class _FakeE2VModel:
    """Stands in for funasr.AutoModel: records ctor kwargs and generate() inputs."""
    made: ClassVar[list] = []
    inputs: ClassVar[list] = []

    def __init__(self, **kw):
        _FakeE2VModel.made.append(kw)

    def generate(self, wav, granularity="utterance", extract_embedding=True):
        _FakeE2VModel.inputs.append(wav)
        loud = float(np.abs(sf.read(wav)[0]).mean()) if isinstance(wav, str) else float(
            np.abs(wav).mean())
        p = min(max(loud * 4, 0.05), 0.95)
        row = {"key": "k", "labels": ["生气/angry", "中立/neutral", "<unk>"],
               "scores": [p, 1 - p - 0.01, 0.01]}
        if extract_embedding:
            row["feats"] = np.array([1.0, loud, 0.5], dtype=np.float32)
        return [row]


@pytest.fixture()
def fake_funasr(monkeypatch, workers_path):
    """Fake funasr + huggingface_hub so the emotion2vec loaders run without either package."""
    snaps: list = []

    def snapshot_download(repo, revision=None, ignore_patterns=None):
        snaps.append({"repo": repo, "revision": revision, "ignore": ignore_patterns})
        return f"/hf-cache/{repo}@{revision}"

    _FakeE2VModel.made, _FakeE2VModel.inputs = [], []
    monkeypatch.setitem(sys.modules, "funasr", types.SimpleNamespace(AutoModel=_FakeE2VModel))
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=snapshot_download))
    yield snaps


def test_g4_emotion2vec_loads_hf_mirror_not_modelscope(fake_funasr, tmp_path):
    # 2026-09-28 smoke: FunASR's default hub (modelscope.cn) timed out in the test environment and FunASR
    # then reported "model 'iic/emotion2vec_plus_large' is not registered".
    import judge_emotion as J

    large = "emotion2vec/emotion2vec_plus_large"
    _, ident = J.load_emotion2vec(device="cpu")
    assert fake_funasr[-1] == {"repo": large, "revision": J.E2V_REVISIONS[large],
                               "ignore": J.E2V_SKIP}
    made = _FakeE2VModel.made[-1]
    assert made["hub"] == "hf" and made["model"] == f"/hf-cache/{large}@{J.E2V_REVISIONS[large]}"
    assert made["disable_update"] is True and made["device"] == "cpu"
    assert ident == {"repo": large, "revision": J.E2V_REVISIONS[large], "hub": "hf"}

    J.load_emotion2vec("iic/emotion2vec_plus_base", device="cpu")  # ModelScope id -> HF mirror
    assert fake_funasr[-1]["repo"] == "emotion2vec/emotion2vec_plus_base"
    assert fake_funasr[-1]["revision"] == J.E2V_REVISIONS["emotion2vec/emotion2vec_plus_base"]

    n = len(fake_funasr)
    J.load_emotion2vec(str(tmp_path), device="cpu")  # local snapshot: no hub at all
    assert len(fake_funasr) == n and _FakeE2VModel.made[-1]["model"] == str(tmp_path)
    J.load_emotion2vec(large, hub="ms", device="cpu")  # explicit opt-in to ModelScope
    assert len(fake_funasr) == n
    assert _FakeE2VModel.made[-1]["model"] == "iic/emotion2vec_plus_large"
    assert _FakeE2VModel.made[-1]["hub"] == "ms"
    assert _FakeE2VModel.made[-1]["model_revision"] == "master"


def test_g4_emotion2vec_candidates_and_judge_default_use_hf(workers_path):
    import judge_emotion as J

    e2v = [c for c in load_candidates("G4") if c.params.get("model") == "emotion2vec"]
    assert {c.id for c in e2v} >= {"emotion2vec-plus-large", "emotion2vec-plus-large-posterior"}
    for c in e2v:
        assert c.enabled and c.env == "judge_emotion" and c.params.get("hub", "hf") == "hf"
        repo = c.params.get("e2v_model", J.E2V)
        assert c.params.get("e2v_revision") == J.E2V_REVISIONS[repo], c.id
    # judgelib's D2 emotion judge passes no hub/model: the worker defaults must be the HF mirror.
    params = judgelib.emotion_consistency("emotion2vec").params
    assert "hub" not in params and "e2v_model" not in params
    assert J.E2V in J.E2V_REVISIONS and not J.E2V.startswith("iic/")


def test_g4_emotion2vec_run_metrics_and_score_keys(fake_funasr, tmp_path):
    import judge_emotion as J

    out_wav, ref_wav = tmp_path / "out.wav", tmp_path / "ref.wav"
    t = np.linspace(0, 200, 16000 * 2)
    sf.write(out_wav, (0.05 * np.sin(t)).astype(np.float32), 16000)
    sf.write(ref_wav, (0.20 * np.sin(t)).astype(np.float32), 16000)
    item = {"id": "x", "inputs": {"audio": str(out_wav), "ref_audio": [str(ref_wav)]}}
    by_id = {c.id: c for c in load_candidates("G4")}
    for cid, key in [("emotion2vec-plus-large", "emo_sim_emotion2vec"),
                     ("emotion2vec-plus-large-posterior", "emo_post_sim_emotion2vec")]:
        st = J.load({**by_id[cid].params, "device": "cpu"}, "en")
        assert st["avd"] is None and st["score_key"] == key
        payload = J.run(st, item, tmp_path / "item")
        m = payload["metrics"]
        assert set(m) == {"emo_sim_emotion2vec", "emo_post_sim_emotion2vec", "emo_label_match"}
        assert payload["score"] == m[key] and -1.0 <= m[key] <= 1.0
        assert payload["labels"] == {"out": "neutral", "ref": "angry"} and m["emo_label_match"] == 0
        json.dumps(payload)
        ident = J.describe(st)["emotion2vec"]
        assert ident["hub"] == "hf" and ident["revision"] == by_id[cid].params["e2v_revision"]
    # the worker hands FunASR a 16 kHz mono float32 array (no temp wav, no torchaudio.load)
    wav = _FakeE2VModel.inputs[-1]
    assert isinstance(wav, np.ndarray) and wav.dtype == np.float32 and wav.ndim == 1
    assert len(wav) == 16000 * 2


def test_a8_emotion2vec_uses_shared_hf_loader(fake_funasr, tmp_path):
    import a8_emotion2vec as A8
    import judge_emotion as J

    base = "emotion2vec/emotion2vec_plus_base"
    st = A8.load({"model": base, "hub": "hf"}, "en")
    assert fake_funasr[-1]["repo"] == base and fake_funasr[-1]["revision"] == J.E2V_REVISIONS[base]
    assert _FakeE2VModel.made[-1]["hub"] == "hf" and _FakeE2VModel.made[-1]["device"] == "cuda:0"
    wav = tmp_path / "a.wav"
    sf.write(wav, (0.2 * np.sin(np.linspace(0, 300, 24000))).astype(np.float32), 24000)
    out = A8.run(st, {"id": "x", "inputs": {"audio": str(wav)}}, tmp_path / "a8")
    assert [s["label"] for s in out["segments"]] == ["angry", "neutral", "<unk>"]
    assert out["emotion"] == "angry" and out["segments"][0]["end"] == pytest.approx(1.0)
    assert A8.describe(st)["revision"] == J.E2V_REVISIONS[base]
    a8 = {c.id: c for c in load_candidates("A8")}
    for cid in ("emotion2vec-plus-large", "emotion2vec-plus-base"):
        assert a8[cid].worker == "a8_emotion2vec" and a8[cid].params["model"] in J.E2V_REVISIONS


def test_emotion2vec_workers_import_stdlib_only():
    code = (f"import sys; sys.path.insert(0, {str(WORKERS)!r})\n"
            "import a8_emotion2vec, judge_emotion\n"
            f"bad = [m for m in {HEAVY + ['huggingface_hub', 'modelscope']!r} if m in sys.modules]\n"
            "assert not bad, bad\n")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_g4_judge_emotion_env_pins_funasr_and_check_covers_imports():
    import ast

    env = envs.load_env("judge_emotion")
    for arch in ("x86_64", "aarch64"):
        steps = " ".join(env.setup[arch])
        for pin in ("funasr==1.4.16", "modelscope==1.40.1", "torch==2.11.0", "torchaudio==2.11.0"):
            assert pin in steps, (arch, pin)
        assert '"funasr>=' not in steps and "modelscope>=" not in steps
    checked = set()
    for node in ast.walk(ast.parse(env.check)):
        if isinstance(node, ast.Import):
            checked |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            checked.add(node.module)
    assert "funasr.models.emotion2vec.model" in checked  # `import funasr` hides model failures
    used = set()
    for worker in ("judge_emotion", "judge_audio"):
        tree = ast.parse((WORKERS / f"{worker}.py").read_text())
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            for node in ast.walk(fn):
                if isinstance(node, ast.Import):
                    used |= {a.name for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    used.add(node.module)
    missing = {m for m in used if m not in checked and m.split(".")[0] not in checked}
    assert not missing, missing


# ------------------------------------------------------------------ G6 speaker ids (pack fixes)

def test_g6_pack_wrong_speaker_only_from_real_speaker_ids(tmp_path, monkeypatch):
    """wrong_speaker refs come from a *different* speaker id; same-speaker refs from a
    *different take* of the same id; FLEURS rows (no id) get no reference."""
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena.builders._gcommon import speaker_corpus
    from bench.arena.builders.g6_defects import add_weights, audio_items

    corpus = tmp_path / "spk"
    for s, spk in enumerate(("spkA", "spkB", "spkC")):
        (corpus / spk).mkdir(parents=True)
        for u in range(3):
            _wav(corpus / spk / f"{spk}_{u}.wav", freq=120 + 40 * s + 7 * u)
    (corpus / "transcripts.tsv").write_text("spkA_0\thello there\n")
    rows = speaker_corpus(corpus)
    assert len(rows) == 9 and rows[0]["speaker"] == "spkA" and rows[0]["text"] == "hello there"
    tgt_dir, src_dir = tmp_path / "tgt", tmp_path / "src"
    tgt_dir.mkdir()
    src_dir.mkdir()
    fleurs = [{"sid": str(i), "file": _wav(tgt_dir / f"t{i}.wav", freq=300 + 9 * i).name,
               "text": f"line {i}", "gender": "FEMALE"} for i in range(6)]
    src = {str(i): {"sid": str(i), "file": _wav(src_dir / f"s{i}.wav").name, "text": f"源 {i}"}
           for i in range(6)}
    skipped: dict = {}
    items = add_weights(audio_items(fleurs + rows, src, tgt_dir, src_dir, tmp_path / "out", 15,
                                    log=lambda _: None, skipped=skipped))
    assert not skipped
    kinds = {(it["refs"]["defects"] or ["clean"])[0] for it in items}
    assert kinds == {"clean", "wrong_speaker", "clipping", "untranslated"}
    take_of = {r["uid"]: r for r in rows}
    for it in items:
        m, inp = it["meta"], it["inputs"]
        if m.get("speaker") is None:                       # FLEURS: no identity, no reference
            assert "ref_audio" not in inp and not it["refs"]["has_ref"]
            assert it["refs"]["defects"] != ["wrong_speaker"]
            continue
        assert it["group"] == m["speaker"] and it["refs"]["has_ref"]
        ref_uid = inp["ref_audio"].rsplit("/", 1)[-1].removesuffix("_head.wav")
        own_uid = it["id"].split("-", 2)[2]
        assert ref_uid != own_uid                          # never a slice of the take itself
        assert take_of[ref_uid]["speaker"] == m["ref_speaker"]
        if it["refs"]["defects"] == ["wrong_speaker"]:
            assert m["ref_speaker"] != m["speaker"] and m["ref_kind"] == "other_speaker"
        else:
            assert m["ref_speaker"] == m["speaker"] and m["ref_kind"] == "same_speaker_other_take"
    # one speaker id is not enough for a wrong-speaker contrast
    one = [r for r in rows if r["speaker"] == "spkA"]
    skipped = {}
    items = audio_items(one, {}, tgt_dir, src_dir, tmp_path / "out2", 6, log=lambda _: None,
                        skipped=skipped)
    assert "wrong_speaker" in skipped and "untranslated" in skipped
    assert all(it["refs"]["defects"] != ["wrong_speaker"] for it in items)
    assert all(it["meta"]["ref_kind"] == "same_speaker_other_take" for it in items)
    # the spec does not score the voice question on a reference-free item
    from bench.arena.specs.g6 import review_rows

    clean = Item(id="c", lang="en", inputs={"audio": "a.wav", "text": "x"},
                 refs={"defects": [], "has_video": False, "has_ref": False, "weight": 1.0})
    rows = {k: v for k, v, _ in review_rows(clean, {"metrics": {"p_wrong_speaker": 0.9}}, None)}
    assert rows["bal_acc"] == 1.0 and "p_wrong_speaker" not in rows


# ------------------------------------------------------------------ G2 speaker-similarity judges

def test_g2_judge_speaker_env_pins_and_check_covers_imports():
    # 2026-09-28 smoke: speechbrain 1.0.3 calls torchaudio.list_audio_backends (gone in 2.9) at
    # import, and `import wespeaker` died in s3prl on torchaudio.set_audio_backend.
    import ast

    env = envs.load_env("judge_speaker")
    for arch in ("x86_64", "aarch64"):
        steps = env.setup[arch]
        joined = " ".join(steps)
        for pin in ("torch==2.11.0", "torchaudio==2.11.0", "speechbrain==1.1.1",
                    "modelscope==1.40.1", "transformers==4.57.6", "resemblyzer==0.1.4"):
            assert pin in joined, (arch, pin)
        assert "speechbrain==1.0" not in joined and "modelscope>=" not in joined
        # envs.setup rebuilds via UV_VENV_CLEAR; a hard-coded --clear would defeat `--keep`
        assert steps[0].startswith("uv venv {prefix}") and "--clear" not in steps[0], arch
        wes = [s for s in steps if "wespeaker" in s]
        assert len(wes) == 1 and "--no-deps" in wes[0], arch
        assert "wespeaker.git@9fecd6cb4f47475d01761d87c826298dff4ef18c" in wes[0], arch
        assert any("3D-Speaker checkout 065629c3" in s for s in steps), arch
    tree = ast.parse(env.check)
    checked = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            checked |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            checked.add(node.module)
    assert "wespeaker.models.resnet" in checked and "wespeaker" not in checked  # see the worker
    used = set()
    for worker in ("judge_speaker_sim", "judge_audio"):
        for fn in [n for n in ast.walk(ast.parse((WORKERS / f"{worker}.py").read_text()))
                   if isinstance(n, ast.FunctionDef)]:
            for node in ast.walk(fn):
                if isinstance(node, ast.Import):
                    used |= {a.name for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    used.add(node.module)
    missing = {m for m in used if m not in checked and m.split(".")[0] not in checked
               and not any(c.startswith(m + ".") for c in checked)
               and m.split(".")[0] not in sys.stdlib_module_names}
    assert not missing, missing


def test_g2_eres2netv2_source_defaults_to_pinned_hf_mirror(workers_path):
    # 2026-09-28 smoke: eres2netv2 load_failed on connect timeouts to modelscope.cn; modelscope's
    # .cn -> .ai fallback only handles "repo not found". Default: the HF mirror; ModelScope opt-in.
    import judge_speaker_sim as W

    hf = {"hub": "hf", "model": W.ERES2NETV2_HF, "revision": W.ERES2NETV2_HF_REV,
          "endpoint": None}
    assert W.eres2netv2_source({}, {"MODELSCOPE_ENDPOINT": "https://modelscope.cn"}) == hf
    assert W.eres2netv2_source({"model": "me/other"}, {})["revision"] is None
    assert W.eres2netv2_source({"revision": "abc"}, {})["revision"] == "abc"
    ms = {"hub": "ms", "model": W.ERES2NETV2_ID, "revision": W.ERES2NETV2_REV,
          "endpoint": W.MODELSCOPE_AI}
    assert W.eres2netv2_source({"hub": "ms"}, {}) == ms
    assert W.eres2netv2_source({"hub": "ms", "endpoint": W.MODELSCOPE_AI + "/"}, {}) == ms
    cn = "https://modelscope.cn"
    got = W.eres2netv2_source({"hub": "ms"}, {"MODELSCOPE_ENDPOINT": cn})
    assert (got["endpoint"], got["revision"]) == (cn, None)  # the .ai commit is not a .cn ref
    got = W.eres2netv2_source({"hub": "ms", "endpoint": cn, "revision": "v1.0.1"}, {})
    assert (got["endpoint"], got["revision"]) == (cn, "v1.0.1")
    other = "iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common"
    assert W.eres2netv2_source({"hub": "ms", "model": other}, {})["revision"] is None
    with pytest.raises(ValueError):
        W.eres2netv2_source({"hub": "torchhub"}, {})
    for sha in (W.ERES2NETV2_REV, W.ERES2NETV2_HF_REV, W.WESPEAKER_REV):
        assert len(sha) == 40
    # judgelib's D-capability speaker judge passes only the encoder: it must get the HF default
    assert W.eres2netv2_source(judgelib.speaker_similarity("eres2netv2").params, {}) == hf


def test_g2_check_sha256(workers_path, tmp_path):
    import hashlib

    import judge_speaker_sim as W

    f = tmp_path / "pretrained_eres2netv2.ckpt"
    f.write_bytes(b"x" * 3_000_000)
    good = hashlib.sha256(f.read_bytes()).hexdigest()
    W.check_sha256(f, good)
    W.check_sha256(f, good.upper())
    W.check_sha256(f, None)  # sha256: null skips the check
    with pytest.raises(RuntimeError, match="sha256"):
        W.check_sha256(f, W.ERES2NETV2_SHA256)
    assert len(W.ERES2NETV2_SHA256) == 64


def test_g2_wespeaker_module_for_fbank_families(workers_path):
    import judge_speaker_sim as W

    for name, module in [("ResNet293", "resnet"), ("ResNet34", "resnet"),
                         ("ECAPA_TDNN_GLOB_c512", "ecapa_tdnn"), ("CAMPPlus", "campplus"),
                         ("ERes2Net34_aug", "eres2net"), ("Res2Net34_Base", "res2net"),
                         ("SimAM_ResNet34_ASP", "samresnet"), ("ReDimNet_B2", "redimnet"),
                         ("XVEC", "tdnn"), ("REPVGG_TINY_A0", "repvgg"),
                         ("Gemini_DF_ResNet60", "gemini_dfresnet")]:
        assert W.wespeaker_module(name) == module, name
    for name in ("ReDimNet2_B6", "whisper_PMFA_large_v2", "W2VBert_Adapter_MFA", "Nope"):
        with pytest.raises(ValueError):
            W.wespeaker_module(name)


def test_g2_import_wespeaker_models_skips_package_init(workers_path, tmp_path, monkeypatch):
    import importlib

    import judge_speaker_sim as W

    pkg = tmp_path / "wespeaker"
    (pkg / "models").mkdir(parents=True)
    (pkg / "__init__.py").write_text("raise ImportError('package __init__ must not run')\n")
    (pkg / "models" / "__init__.py").write_text("")
    (pkg / "models" / "pooling_layers.py").write_text("TSTP = 'tstp'\n")
    (pkg / "models" / "resnet.py").write_text(
        "import wespeaker.models.pooling_layers as pooling_layers\n"
        "class ResNet293:\n    pooling = pooling_layers.TSTP\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        for k in [k for k in sys.modules if k == "wespeaker" or k.startswith("wespeaker.")]:
            monkeypatch.delitem(sys.modules, k)
        W.import_wespeaker_models()
        W.import_wespeaker_models()  # idempotent
        mod = importlib.import_module(f"wespeaker.models.{W.wespeaker_module('ResNet293')}")
        assert mod.ResNet293.pooling == "tstp"
    finally:
        for k in [k for k in sys.modules if k == "wespeaker" or k.startswith("wespeaker.")]:
            del sys.modules[k]
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        W.import_wespeaker_models()


def test_g2_torch_load_falls_back_from_weights_only(workers_path, monkeypatch):
    import pickle

    import judge_speaker_sim as W

    calls = []

    def load(path, map_location=None, weights_only=None):
        calls.append(weights_only)
        if weights_only and "pickled" in str(path):
            raise pickle.UnpicklingError("Weights only load failed")
        return {"w": 1}

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(load=load))
    assert W._torch_load("/m/plain.pt") == {"w": 1} and calls == [True]
    assert W._torch_load("/m/pickled.pt") == {"w": 1} and calls[1:] == [True, False]


def test_g2_enabled_local_candidates_use_known_encoders(workers_path):
    import judge_speaker_sim as W

    assert set(W._LOADERS) == set(W.ENCODERS)
    local = [c for c in load_candidates("G2") if c.enabled and c.worker == "judge_speaker_sim"]
    assert {c.params["encoder"] for c in local} == set(W.ENCODERS)
    for c in local:
        assert c.env == "judge_speaker", c.id


# ------------------------------------------------------------------ G3 MOS judges (judge_mos)

def _imports_in_functions(*workers: str) -> set[str]:
    import ast

    used: set[str] = set()
    for worker in workers:
        for fn in [n for n in ast.walk(ast.parse((WORKERS / f"{worker}.py").read_text()))
                   if isinstance(n, ast.FunctionDef)]:
            for node in ast.walk(fn):
                if isinstance(node, ast.Import):
                    used |= {a.name for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    used.add(node.module)
    return used


def test_g3_judge_mos_env_pins_torchvision_with_torch_and_check_covers_imports():
    # 2026-09-28 smoke: torchvision came in unpinned from PyPI (a CUDA 13 build) next to the cu128
    # torch, so timm / torchmetrics / transformers died on "operator torchvision::nms does not exist".
    import ast

    env = envs.load_env("judge_mos")
    for arch, cuda in (("x86_64", "cu128"), ("aarch64", "cu130")):
        steps = env.setup[arch]
        # envs.setup rebuilds via UV_VENV_CLEAR; a hard-coded --clear would defeat `--keep`
        assert steps[0].startswith("uv venv {prefix}") and "--clear" not in steps[0], arch
        torch_step = next(i for i, s in enumerate(steps) if "torch==2.11.0" in s)
        for pin in ("torch==2.11.0", "torchvision==0.26.0", "torchaudio==2.11.0",
                    f"--index-url https://download.pytorch.org/whl/{cuda}"):
            assert pin in steps[torch_step], (arch, pin)
        for later in steps[torch_step + 1:]:  # nothing later may replace the torch-index wheels
            assert "torchvision" not in later and "--index-url" not in later, (arch, later)
            assert "torch==" not in later and "torchaudio" not in later, (arch, later)
        joined = " ".join(steps)
        assert "torchcodec" not in joined  # the worker decodes audio itself
        for pin in ("UTMOSv2.git@cc2700db57bb83ee13dc31ebe1b868c254e15d09", "distillmos==0.9.1",
                    "xls-r-sqa==0.1.0", "audiobox_aesthetics==0.0.4", "torchmetrics==1.9.0",
                    "timm==1.0.30", "transformers==5.17.0", "huggingface_hub==1.33.0",
                    "librosa==1.0.0", "onnxruntime==1.30.0", "soundfile==0.14.0",
                    "NISQA checkout fe84f0f252abec382b24367d5b22498a7ce34dbb"):
            assert pin in joined, (arch, pin)
    checked: set[str] = set()
    for node in ast.walk(ast.parse(env.check)):
        if isinstance(node, ast.Import):
            checked |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            checked.add(node.module)
    assert "torchvision.ops.nms(" in env.check  # runs a torchvision C++ op, not just the import
    assert {"timm", "torchvision", "onnxruntime", "librosa", "requests"} <= checked
    used = _imports_in_functions("judge_mos", "judge_audio")
    missing = {m for m in used if m not in checked and m.split(".")[0] not in checked
               and m.split(".")[0] not in sys.stdlib_module_names}
    assert not missing, missing


def test_g3_xlsr_spec_resolves_pinned_backbones(workers_path):
    import judge_mos as J

    by_id = {c.id: c for c in load_candidates("G3")}
    s2b = J.xlsr_spec(by_id["xls-r-sqa-2b"].params)
    assert s2b == {"size": "2b", "layers": (10,), "variant": "full",
                   "repo": "kul-speech-lab/wav2vec2-xls-r-2b-lay10",
                   "revision": J.XLSR_TRUNC_REVISIONS["2b-lay10"]}
    s300 = J.xlsr_spec(by_id["xls-r-sqa-300m"].params)
    assert s300["repo"].endswith("300m-lay21") and s300["layers"] == (21,)
    # judgelib's naturalness("xls-r-sqa") passes only the model name
    assert J.xlsr_spec(judgelib.naturalness("xls-r-sqa").params)["repo"].endswith("2b-lay10")
    fusion = J.xlsr_spec({"size": "1B", "layers": [10, 41], "variant": "subset"})
    assert fusion["layers"] == (10, 41) and fusion["repo"].endswith("1b-lay41")
    assert J.xlsr_spec({"size": "2b", "revision": "abc"})["revision"] == "abc"
    for bad in ({"size": "2b", "layers": 21}, {"size": "600m"}, {"variant": "all"},
                {"size": "300m", "layers": [5, 21, 21]}):
        with pytest.raises(ValueError):
            J.xlsr_spec(bad)
    for key, sha in J.XLSR_TRUNC_REVISIONS.items():
        size, lay = key.split("-lay")
        assert int(lay) in J.XLSR_LAYERS[size] and len(sha) == 40, key


@pytest.fixture()
def fake_mos_libs(monkeypatch, workers_path):
    """Fake huggingface_hub / audiobox / xls_r_sqa / utmosv2 so judge_mos loaders run model-free."""
    torch = pytest.importorskip("torch")
    calls: dict[str, list] = {"hub": [], "audiobox": [], "e2e": [], "create": [], "predict": []}

    def snapshot_download(repo, revision=None, allow_patterns=None):
        calls["hub"].append(("snapshot", repo, revision))
        return f"/hf-cache/{repo}@{revision}"

    def hf_hub_download(repo, filename, revision=None):
        calls["hub"].append(("file", repo, filename, revision))
        return f"/hf-cache/{repo}@{revision}/{filename}"

    class Predictor:
        def forward(self, batch):
            calls["audiobox"].append(batch)
            return [{"CE": 6.0, "CU": 7.0, "PC": 2.0, "PQ": 7.5}]

    class E2E:
        def __init__(self, cfg, layers, **kw):
            calls["e2e"].append({"cfg": cfg, "layers": layers, **kw})

        def to(self, device):
            return self

        def eval(self):
            return self

        def forward(self, wav):
            assert wav.ndim == 1
            return torch.tensor([3.25])

    class UTMOS:
        def predict(self, **kw):
            calls["predict"].append(kw)
            return torch.tensor([4.5])

    def create_model(**kw):
        calls["create"].append(kw)
        return UTMOS()

    head = WORKERS / "judge_mos.py"  # any existing file stands in for the head .pt
    mods = {
        "huggingface_hub": types.SimpleNamespace(snapshot_download=snapshot_download,
                                                 hf_hub_download=hf_hub_download),
        "audiobox_aesthetics": types.SimpleNamespace(),
        "audiobox_aesthetics.infer": types.SimpleNamespace(initialize_predictor=Predictor),
        "xls_r_sqa": types.SimpleNamespace(config=types.SimpleNamespace(
            XLSR_2B_TRANSFORMER_32DEEP_CONFIG="cfg-2b",
            XLSR_300M_TRANSFORMER_32DEEP_CONFIG="cfg-300m")),
        "xls_r_sqa.e2e_model": types.SimpleNamespace(E2EModel=E2E),
        "xls_r_sqa.utils": types.SimpleNamespace(
            get_model_path=lambda cfg, layers, variant: (None, head)),
        "utmosv2": types.SimpleNamespace(create_model=create_model),
    }
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    calls["head"] = head
    yield calls


def _speech_wav(path, sr=16000, seconds=2.0):
    t = np.arange(int(sr * seconds)) / sr
    sf.write(path, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)
    return str(path)


def test_g3_audiobox_scores_decoded_tensor_not_path(fake_mos_libs, tmp_path):
    # 2026-09-28 smoke: audiobox's reader calls torchaudio.load -> "TorchCodec is required".
    import judge_mos as J
    import torch

    item = {"id": "x", "inputs": {"audio": _speech_wav(tmp_path / "a.wav")}}
    by_id = {c.id: c for c in load_candidates("G3")}
    for cid, key in (("audiobox-aesthetics-pq", "aes_pq"), ("audiobox-aesthetics-ce", "aes_ce")):
        st = J.load({**by_id[cid].params, "device": "cpu"}, "en")
        payload = J.run(st, item, tmp_path / "item")
        assert payload["metrics"] == {"aes_ce": 6.0, "aes_cu": 7.0, "aes_pc": 2.0, "aes_pq": 7.5}
        assert payload["score"] == payload["metrics"][key]
        json.dumps(payload)
    (entry,) = fake_mos_libs["audiobox"][-1]
    assert set(entry) == {"path", "sample_rate"} and entry["sample_rate"] == J.SR
    assert isinstance(entry["path"], torch.Tensor) and entry["path"].dtype == torch.float32
    assert tuple(entry["path"].shape) == (1, 2 * J.SR)


def test_g3_xlsr_sqa_and_utmosv2_fetch_pinned_hf_snapshots(fake_mos_libs, tmp_path):
    import judge_mos as J
    import torch

    item = {"id": "x", "inputs": {"audio": _speech_wav(tmp_path / "a.wav")}}
    by_id = {c.id: c for c in load_candidates("G3")}
    st = J.load({**by_id["xls-r-sqa-2b"].params, "device": "cpu"}, "en")
    rev = J.XLSR_TRUNC_REVISIONS["2b-lay10"]
    assert fake_mos_libs["hub"][-1] == ("snapshot", "kul-speech-lab/wav2vec2-xls-r-2b-lay10", rev)
    e2e = fake_mos_libs["e2e"][-1]
    assert e2e["cfg"] == "cfg-2b" and e2e["layers"] == (10,) and e2e["dataset_variant"] == "full"
    assert e2e["auto_download"] is False and e2e["sqa_path"] == fake_mos_libs["head"]
    assert str(e2e["xlsr_dir"]) == f"/hf-cache/kul-speech-lab/wav2vec2-xls-r-2b-lay10@{rev}"
    payload = J.run(st, item, tmp_path / "item")
    assert payload["metrics"] == {"mos_xls-r-sqa": 3.25} and payload["score"] == 3.25

    st = J.load({**by_id["utmosv2"].params, "device": "cpu"}, "en")
    assert fake_mos_libs["hub"][-1] == ("file", J.UTMOSV2_REPO, "fold0_s42_best_model.pth",
                                        J.UTMOSV2_REVISION)
    created = fake_mos_libs["create"][-1]
    assert created["checkpoint_path"].endswith("fold0_s42_best_model.pth")
    assert created["device"] == "cpu" and created["fold"] == 0
    payload = J.run(st, item, tmp_path / "item")
    assert payload["metrics"] == {"mos_utmosv2": 4.5} and payload["score"] == 4.5
    pred = fake_mos_libs["predict"][-1]
    assert pred["device"] == "cpu" and pred["sr"] == J.SR and pred["verbose"] is False
    assert isinstance(pred["data"], torch.Tensor) and pred["data"].ndim == 1


def test_g6_pack_builder_logs_and_records_skipped_wrong_speaker(tmp_path, monkeypatch, capsys):
    """g6_defects on FLEURS alone: wrong_speaker is skipped with the reason in LICENSE.md; with
    speaker_dir= the speaker-labelled takes add it."""
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena.builders import g6_defects as G

    fdir = tmp_path / "fleurs"
    fdir.mkdir()
    rows = {lang: [{"sid": str(i), "file": _wav(fdir / f"{lang}{i}.wav", freq=200 + 9 * i).name,
                    "text": f"{lang} line {i}", "gender": "FEMALE", "lang": lang}
                   for i in range(6)] for lang in ("hi", "en")}
    monkeypatch.setattr(G, "fleurs_rows", lambda lang: rows[lang])
    monkeypatch.setattr(G, "fleurs_extract", lambda lang, names: fdir)
    G.g6_defects("hi", n=6)
    assert "wrong_speaker not generated" in capsys.readouterr().out
    lic = (tmp_path / "eval" / "G6" / "hi" / "LICENSE.md").read_text()
    assert "Not generated: wrong_speaker" in lic
    items = load_pack("G6", "hi")
    assert items and all(not it.refs["has_ref"] for it in items)
    spk = tmp_path / "spk"
    for s in ("a", "b"):
        (spk / s).mkdir(parents=True)
        for u in range(2):
            _wav(spk / s / f"{s}{u}.wav", freq=140 + 30 * u + (60 if s == "b" else 0))
    G.g6_defects("hi", n=12, speaker_dir=str(spk))
    items = load_pack("G6", "hi")
    assert any(it.refs["defects"] == ["wrong_speaker"] for it in items)
    assert all(it.meta["evidence"] == "controlled_alteration" for it in items)
    assert "Not generated: wrong_speaker" not in (
        tmp_path / "eval" / "G6" / "hi" / "LICENSE.md").read_text()


def test_gcommon_download_resumes_partial_file_and_retries_5xx(tmp_path, monkeypatch):
    """A leftover .part is continued with a Range request; a 503 is retried; a server that
    ignores the range restarts the file."""
    import io
    import urllib.error
    import urllib.request

    from bench.arena.builders import _gcommon

    body = b"0123456789" * 1000
    seen: list[dict] = []
    answers: list = []

    class Resp(io.BytesIO):
        def __init__(self, data, status):
            super().__init__(data)
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        seen.append(dict(req.headers))
        nxt = answers.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt(req)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(_gcommon.time, "sleep", lambda s: None)
    dest = tmp_path / "big.tar.gz"
    part = tmp_path / "big.tar.gz.part"
    part.write_bytes(body[:4000])

    def ranged(req):
        start = int(req.headers["Range"].split("=")[1].rstrip("-"))
        return Resp(body[start:], 206)

    answers[:] = [urllib.error.HTTPError("u", 503, "busy", {}, None), ranged]
    assert _gcommon.download("https://x/big", dest) == dest
    assert dest.read_bytes() == body and not part.exists()
    assert seen[0]["Range"] == "bytes=4000-" and seen[1]["Range"] == "bytes=4000-"

    # server ignores the range (200): the file is rewritten from scratch, not appended
    dest.unlink()
    part.write_bytes(b"junk")
    answers[:] = [lambda req: Resp(body, 200)]
    assert _gcommon.download("https://x/big", dest).read_bytes() == body

    # 416 on a complete .part: just finalise it
    dest.unlink()
    part.write_bytes(body)
    answers[:] = [urllib.error.HTTPError("u", 416, "range", {}, None)]
    assert _gcommon.download("https://x/big", dest).read_bytes() == body

    # a 4xx is not retried
    dest.unlink()
    answers[:] = [urllib.error.HTTPError("u", 404, "gone", {}, None)]
    with pytest.raises(urllib.error.HTTPError):
        _gcommon.download("https://x/big", dest)


def test_vcc2018_builder_matches_the_flat_datashare_layout(tmp_path, monkeypatch):
    """The DataShare archive is flat (<system>_<target>_<source>_<utt>_<task>.wav); cells are
    matched on the stem, and the reference is the target's own reading of the same utterance."""
    import numpy as np
    import soundfile as sf

    from bench.arena.builders import g2_similarity as g2

    src = tmp_path / "vcc2018"
    conv = src / "converted" / "mnt" / "sysope" / "test_files" / "testVCC2"
    ref = src / "reference" / "vcc2018_reference"
    conv.mkdir(parents=True)
    tone = np.zeros(1600, dtype="float32")
    for name in ["N14_VCC2TF2_VCC2SM1_30001_HUB", "N14_VCC2TF2_VCC2SF1_30002_HUB",
                 "D05_VCC2TM2_VCC2SM1_30001_SPO", "T00_VCC2TF2_VCC2SFX_30001_NAT"]:
        sf.write(conv / f"{name}.wav", tone, 16000)
    for spk, utt in [("VCC2TF2", "30001"), ("VCC2TF2", "30002"), ("VCC2TM2", "30001")]:
        (ref / spk).mkdir(parents=True, exist_ok=True)
        sf.write(ref / spk / f"{utt}.wav", tone, 16000)
    lines = ["121,X,1,0,T00,N14,VCC2SFX,VCC2TF2,HUB,D,,1,,20171222",
             "121,X,1,1,T00,N14,VCC2SFX,VCC2TF2,HUB,D,,4,,20171222",
             "121,X,1,2,D05,T00,VCC2SFX,VCC2TM2,HUB,D,,2,,20171222"]
    (src / "vcc2018_evaluation_listening_test_raw_results.txt").write_text("\n".join(lines))
    (src / "vcc2018_submitted_systems_converted_speech.tar.gz").write_bytes(b"x")
    (src / "vcc2018_database_reference.zip").write_bytes(b"x")
    monkeypatch.setattr(g2, "sources", lambda name: src)
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path / "arena"))
    monkeypatch.setattr(g2, "download", lambda url, dest: dest)
    captured = {}
    monkeypatch.setattr(g2, "merge_pack", lambda cap, lang, rows, tag, lic: captured.update(
        rows=rows) or tmp_path)
    g2.vcc2018_sim("en", n=None, per_cell=5)
    rows = captured["rows"]
    by_sys = {}
    for r in rows:
        by_sys.setdefault(r["group"], []).append(r)
    assert set(by_sys) == {"N14", "D05"} and len(by_sys["N14"]) == 2
    n14 = {r["inputs"]["audio"].rsplit("/", 1)[1]: r for r in by_sys["N14"]}
    assert n14["N14_VCC2TF2_VCC2SM1_30001_HUB.wav"]["inputs"]["ref_audio"].endswith(
        "VCC2TF2/30001.wav")
    assert n14["N14_VCC2TF2_VCC2SF1_30002_HUB.wav"]["inputs"]["ref_audio"].endswith(
        "VCC2TF2/30002.wav")
    assert by_sys["N14"][0]["refs"]["sim"] == pytest.approx(0.5)   # answers 1 and 4 → mean 0.5
    assert by_sys["D05"][0]["refs"]["sim"] == pytest.approx(2 / 3, abs=1e-4)  # rounded to 4 dp
    assert all(r["meta"]["evidence"] == "human_rating" for r in rows)
