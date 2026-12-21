"""Model arena: worker protocol, caching, paired stats, reports — with the model-free echo worker."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bench.arena import db, judges, runner, stats
from bench.arena.packs import load_pack, write_pack
from bench.arena.registry import Candidate
from bench.arena.report import audit_data, audit_html, leaderboard

SENTENCES = [f"the quick brown fox number {i} jumps over the lazy dog" for i in range(40)]
LONG = "a very long reference sentence " * 20  # longer than a file name may be


@pytest.fixture()
def arena(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    rows = [{"id": f"s{i:02d}", "group": f"g{i // 2}", "inputs": {"text": s},
             "refs": {"text": s}, "meta": {"duration_s": 2.0}} for i, s in enumerate(SENTENCES)]
    rows.append({"id": "zz-long", "split": "dev", "inputs": {"text": LONG}, "refs": {"text": LONG}})
    write_pack("T0", "de", rows, "# test pack\n")
    return tmp_path


def _cands():
    return [
        Candidate(id="exact", capability="T0", worker="echo", params={"field": "text"},
                  baseline=True),
        Candidate(id="drops", capability="T0", worker="echo",
                  params={"field": "text", "drop_words": 2}),
        Candidate(id="flaky", capability="T0", worker="echo",
                  params={"field": "text", "fail_ids": ["s03"]}, languages=["de"]),
        Candidate(id="hindi-only", capability="T0", worker="echo", languages=["hi"]),
    ]


def test_generate_score_rank_and_cache(arena):
    items = load_pack("T0", "de")
    cands = _cands()
    made = runner.generate("T0", "de", cands, items, check_gpu=False, log=lambda _: None)
    assert made[cands[0].key] == 40 and made[cands[2].key] == 39
    assert cands[3].key not in made  # language not declared: skipped, never generated

    # second run: everything ok is cached; the failed item is retried
    again = runner.generate("T0", "de", cands, items, check_gpu=False, log=lambda _: None)
    assert again[cands[0].key] == 0 and again[cands[1].key] == 0

    assert judges.score("T0", "de", cands, items) > 0
    assert judges.score("T0", "de", cands, items) == 0  # already scored at this judge version

    md, rows = leaderboard("T0", "de", cands, len(items))
    by_id = {r["candidate"]: r for r in rows}
    assert rows[0]["candidate"] in ("exact", "flaky") and by_id["exact"]["mean"] == 0.0
    assert by_id["drops"]["in_winner_set"] is False
    assert by_id["drops"]["mean"] == pytest.approx(2 / 11)
    assert "hindi-only" in md  # listed as not evaluated in de


def test_outputs_are_kept_per_item_for_audit(arena):
    items = load_pack("T0", "de")
    cands = _cands()[:2]
    runner.generate("T0", "de", cands, items, check_gpu=False, log=lambda _: None)
    judges.score("T0", "de", cands, items)
    con = db.connect()
    db.add_audit(con, "T0", "de", cands[1].key, "s00", "bad", "drops the article")
    con.close()

    data = audit_data("T0", "de", cands, items)
    first = data["items"][0]
    assert first["outputs"][cands[0].key]["text"] == SENTENCES[0]
    assert first["outputs"][cands[1].key]["mark"] == {"verdict": "bad",
                                                      "note": "drops the article"}
    page = audit_html(data, "leaderboard")
    assert "</script>" in page and json.dumps("s00") in page
    out = runner.output_prefix(cands[0], items[0])
    assert out.with_suffix(".json").exists() and str(arena) in str(out)


def test_rank_holm_and_practical_threshold():
    groups = [f"g{i}" for i in range(50)]
    rng = np.random.default_rng(1)
    base = rng.uniform(0.05, 0.15, size=50)

    def sums(v):
        return np.stack([v * 10, np.full_like(v, 10.0)], axis=1)

    table = stats.MetricTable(groups=groups, n_items=50, sums={
        "best": sums(base), "tiny-worse": sums(base + 0.002), "much-worse": sums(base + 0.05)})
    ranked = {r.cand_key: r for r in stats.rank(table, higher_is_better=False, threshold=0.01)}
    assert ranked["best"].in_winner_set
    assert ranked["much-worse"].in_winner_set is False and ranked["much-worse"].p_adj < 0.05
    # significantly worse but within the practical threshold stays in the winner set
    assert ranked["tiny-worse"].in_winner_set
    assert ranked["tiny-worse"].diff_vs_best == pytest.approx(0.002)


def test_text_errors_unspaced_and_marks():
    from bench.arena.packs import Item

    ja = Item(id="a", lang="ja", inputs={}, refs={"text": "今日は、晴れです。"})
    rows = {m: v for m, v, _ in judges.text_errors(ja, {"text": "今日は晴れ です"}, None)}
    assert rows["cer"] == 0.0 and "wer" not in rows
    hi = Item(id="b", lang="hi", inputs={}, refs={"text": "किताब"})
    rows = {m: v for m, v, _ in judges.text_errors(hi, {"text": "कताब"}, None)}
    assert rows["wer"] == 1.0  # a dropped matra is an error, not normalised away


def test_long_reference_text_is_not_treated_as_a_path(arena):
    items = {it.id: it for it in load_pack("T0", "de", split=None)}
    assert items["zz-long"].refs["text"] == LONG and len(items) == 41


def test_hardware_requirements_gate_candidates(tmp_path, monkeypatch):
    from bench.arena import hardware

    hw = hardware.Hardware(host="t", arch="x86_64", ram_gb=24, disk_free_gb=90,
                           gpus=[hardware.Gpu("RTX 5060 Ti", 15.9, "12.0")], api_keys=[],
                           tools=["ffmpeg"])
    ok = hardware.Requires.parse({"vram_gb": 8})
    assert hardware.check(ok, hw) == []
    big = hardware.Requires.parse({"vram_gb": 60, "arch": "aarch64", "api_keys": ["X_KEY"],
                                   "tools": ["nvcc"]})
    why = hardware.check(big, hw)
    assert any("VRAM" in w for w in why) and any("arch" in w for w in why)
    assert any("X_KEY" in w for w in why) and any("nvcc" in w for w in why)
    spark = hardware.Hardware(host="s", arch="aarch64", ram_gb=128, disk_free_gb=900,
                              gpus=[hardware.Gpu("NVIDIA GB10", 112, "12.1", unified=True)])
    assert hardware.check(big, spark) == ["missing API key(s): X_KEY", "missing tool(s): nvcc"]
    assert spark.profile == "spark-112g"

    cand = Candidate(id="c", capability="T0", worker="echo", enabled=False,
                     requires={"vram_gb": 60})
    assert cand.blockers(hw)[0] == "disabled in registry" and cand.requires.gpu


def test_model_judges_derived_metrics_gates_and_cache(arena, monkeypatch):
    from bench.arena import judges as jmod
    from bench.arena.judges import ModelJudge, Spec, mean_of

    judge = ModelJudge(id="echo_judge@1", worker="echo_judge",
                       inputs=lambda item, out, prefix: {"text": out["text"]},
                       to_rows=lambda item, p, out: [(k, float(v), 1.0)
                                                     for k, v in p["metrics"].items()])
    spec = Spec(id="T0", title="t", judges={"text_errors@1": judges.text_errors},
                primary={"*": "wer"}, higher_is_better={"wer": False, "echo_len": True},
                model_judges=[judge], derived={"echo_mean": mean_of("echo_len", "")},
                gates={"echo_len": (">=", 10.0)})
    monkeypatch.setattr(jmod, "get_spec", lambda cap: spec)
    import bench.arena.report as rep
    monkeypatch.setattr(rep, "get_spec", lambda cap: spec)

    items = load_pack("T0", "de")
    cands = _cands()[:2]
    runner.generate("T0", "de", cands, items, check_gpu=False, log=lambda _: None)
    assert jmod.score("T0", "de", cands, items, check_gpu=False, log=lambda _: None) > 0
    con = db.connect()
    rows = {(r["cand_key"], r["metric"]): r["value"] for r in db.scores(con, "T0", "de")
            if r["item"] == "s00"}
    con.close()
    assert rows[(cands[0].key, "echo_len")] == 11 and rows[(cands[1].key, "echo_len")] == 9
    assert rows[(cands[0].key, "echo_mean")] == pytest.approx((11 + 22) / 2)
    # judged outputs are cached: a second pass starts no judge job and writes nothing
    assert jmod.score("T0", "de", cands, items, check_gpu=False, log=lambda _: None) == 0

    md, ranked = leaderboard("T0", "de", cands, len(items))
    by_id = {r["candidate"]: r for r in ranked}
    assert by_id["drops"]["in_winner_set"] is False and "echo_len" in md  # 9 words fails ≥ 10


def test_api_budget_caps_spend(arena):
    items = load_pack("T0", "de")
    cand = Candidate(id="paid", capability="T0", worker="echo", kind="api",
                     params={"field": "text", "cost_per_item": 0.25})
    runner.generate("T0", "de", [cand], items, check_gpu=False, budget_usd=1.0,
                    log=lambda _: None)
    con = db.connect()
    rows = con.execute("SELECT status, cost_usd FROM outputs WHERE candidate='paid'").fetchall()
    con.close()
    assert sum(r["status"] == "ok" for r in rows) == 4
    assert sum(r["cost_usd"] or 0 for r in rows) == pytest.approx(1.0)
    assert sum(r["status"] == "skipped" for r in rows) == 36


def test_registry_is_consistent():
    """Every enabled candidate names an existing worker and env; ids are unique; specs load."""
    from bench.arena import envs, paths
    from bench.arena.registry import capabilities, load_candidates
    from bench.arena.specs import SPECS

    assert "A4" in SPECS
    for cap in capabilities():
        cands = load_candidates(cap)  # raises on duplicate ids / unknown fields
        for c in cands:
            assert c.kind in ("local", "api", "method"), (cap, c.id)
            if not c.enabled:
                continue
            assert (paths.WORKERS_DIR / f"{c.worker}.py").exists(), (cap, c.id, c.worker)
            envs.load_env(c.env)  # raises if the env is not defined
            assert c.languages == "*" or isinstance(c.languages, list), (cap, c.id)


def test_corpus_metric_ranks_judges_by_agreement_with_humans(arena, monkeypatch):
    """G-style meta-evaluation: the judge whose scores track the human ratings wins."""
    from bench.arena import judges as jmod
    from bench.arena import report as rep
    from bench.arena.judges import CorpusMetric, Spec

    rows = [{"id": f"u{i:02d}", "group": f"g{i}", "inputs": {"text": "x " * (i + 1)},
             "refs": {"mos": float(i)}} for i in range(30)]
    write_pack("T0", "ja", rows, "# t\n")
    spec = Spec(id="T0", title="t",
                judges={"len@1": lambda it, out, row: [("pred", float(len(out["text"])), 1.0)]},
                primary={"*": "srcc"}, higher_is_better={"srcc": True, "pred": True},
                corpus={"srcc": CorpusMetric("pred", lambda it: it.refs.get("mos"))})
    monkeypatch.setattr(jmod, "get_spec", lambda cap: spec)
    monkeypatch.setattr(rep, "get_spec", lambda cap: spec)
    items = load_pack("T0", "ja")
    good = Candidate(id="tracks-humans", capability="T0", worker="echo", params={"field": "text"})
    bad = Candidate(id="ignores-input", capability="T0", worker="echo", params={"field": "nope"})
    runner.generate("T0", "ja", [good, bad], items, check_gpu=False, log=lambda _: None)
    jmod.score("T0", "ja", [good, bad], items, check_gpu=False, log=lambda _: None)
    _md, ranked = leaderboard("T0", "ja", [good, bad], items)
    assert ranked[0]["candidate"] == "tracks-humans" and ranked[0]["mean"] == pytest.approx(1.0)


def test_item_ids_with_dots_get_distinct_outputs(arena):
    from bench.arena.packs import Item

    cand = _cands()[0]
    a = Item(id="clip.1", lang="de", inputs={"text": "a"})
    b = Item(id="clip.2", lang="de", inputs={"text": "b"})
    pa, pb = runner.output_prefix(cand, a), runner.output_prefix(cand, b)
    assert pa.with_suffix(".json") != pb.with_suffix(".json")


# ------------------------------------------------------------------ pack builders: CLI contract

def test_every_builder_satisfies_the_pack_contract():
    """`arena pack <b> --lang …` can call every registered builder, and every capability a
    builder advertises is reachable with --cap (regression: c1_srt_words, c5_inhouse,
    c6_srt_pairs, iwslt_subtitling, mtme and nemo_tn_tests used to TypeError on `n`)."""
    from bench.arena.builders import BUILDERS, contract_problems

    bad = {name: p for name, b in BUILDERS.items() if (p := contract_problems(b))}
    assert not bad, bad
    for name, b in BUILDERS.items():
        assert b.kwargs() == {} and b.kwargs(n=7) == {"n": 7}, name
        for cap in b.capabilities:
            kw = b.kwargs(cap=cap)
            assert kw == ({b.cap_arg: cap} if b.cap_arg else {}), name
    # a single-capability builder's `capability` keyword is not the output pack (the E arena
    # builders read *from* D1): --cap only validates there
    assert BUILDERS["e1-arena-takes"].cap_arg is None
    assert BUILDERS["fleurs_voice"].cap_arg == "capability"
    assert BUILDERS["arena_audit"].cap_arg == "capability"   # not `capabilities` (the sources)


def _fake_builders(monkeypatch):
    from bench.arena.builders import BUILDERS, Builder

    calls: list[tuple] = []

    def shared(lang: str, n: int | None = 5, seed: int = 0, capability: str = "X1",
               names: list[str] | None = None, rate: float = 1.0, label: str = "a",
               flag: bool = False):
        calls.append(("shared", lang, n, seed, capability, names, rate, label, flag))
        return Path(f"/tmp/{capability}/{lang}")

    def legacy(lang: str, chunk: int = 20):  # pre-contract signature: no `n`
        calls.append(("legacy", lang, chunk))
        return Path("/tmp/legacy")

    monkeypatch.setitem(BUILDERS, "zz_shared", Builder("zz_shared", shared, ["X1", "X2"], ["en"],
                                                       cap_arg="capability"))
    monkeypatch.setitem(BUILDERS, "zz_legacy", Builder("zz_legacy", legacy, ["X1"]))
    return calls


def _pack_cli(argv: list[str]) -> int:
    import argparse

    from bench.arena import cli

    ap = argparse.ArgumentParser()
    cli.add_parser(ap.add_subparsers(dest="cmd"))
    a = ap.parse_args(["arena", "pack", *argv])
    return a.func(a)


def test_cmd_pack_cap_opt_and_signature_errors(monkeypatch, capsys):
    from bench.arena.builders import BUILDERS, contract_problems

    calls = _fake_builders(monkeypatch)
    # no --n: the builder's own default applies (n is not forced to 300)
    assert _pack_cli(["zz_shared", "--lang", "en", "hi"]) == 0
    assert [c[2] for c in calls] == [5, 5] and calls[0][4] == "X1"
    calls.clear()
    assert _pack_cli(["zz_shared", "--lang", "en", "--n", "3", "--cap", "X2",
                      "--opt", "names=a,b", "--opt", "rate=0.5", "--opt", "label=7",
                      "--opt", "flag=true", "--opt", "seed=4"]) == 0
    assert calls == [("shared", "en", 3, 4, "X2", ["a", "b"], 0.5, "7", True)]
    assert "zz_shared en: /tmp/X2/en" in capsys.readouterr().out
    calls.clear()
    # errors are reported with the accepted options, never as a TypeError
    for argv, needle in [
        (["--cap", "D1"], "builds X1, X2, not D1"),
        (["--opt", "nope=1"], "unknown option 'nope'"),
        (["--opt", "capability=X2", "--cap", "X1"], "--cap and --opt capability"),
        (["--opt", "n=2", "--n", "3"], "give the limit once"),
        (["--opt", "rate"], "--opt wants key=value"),
    ]:
        assert _pack_cli(["zz_shared", "--lang", "en", *argv]) == 2, argv
        err = capsys.readouterr().err
        assert needle in err, (argv, err)
        if "unknown option" in needle:
            assert "accepted: n=5, seed=0, capability='X1', names=None" in err
    assert not calls
    # a builder that breaks the contract is caught by the contract check and by the CLI
    assert contract_problems(BUILDERS["zz_legacy"]) == ["does not accept the `n` limit"]
    assert _pack_cli(["zz_legacy", "--lang", "en", "--n", "3"]) == 2
    assert "unexpected keyword argument 'n'" in capsys.readouterr().err
    assert _pack_cli(["zz_legacy", "--lang", "en", "--opt", "chunk=5"]) == 0
    assert calls == [("legacy", "en", 5)]
    assert _pack_cli(["zz_shared", "--help-builder"]) == 0
    out = capsys.readouterr().out
    assert "X1, X2  (pick with --cap; default 'X1')" in out and "flag=False" in out
    assert _pack_cli(["zz_shared"]) == 2                  # --lang is still required to build


def test_parse_opt_follows_annotations():
    from bench.arena.builders import parse_opt

    assert parse_opt("12", "int | None") == 12 and parse_opt("null", "int | None") is None
    assert parse_opt("0.25", "float") == 0.25 and parse_opt("false", "bool") is False
    assert parse_opt("007", "str") == "007" and parse_opt("x,y", "str | None") == "x,y"
    assert parse_opt("16000,24000", "tuple[int, ...]") == [16000, 24000]
    assert parse_opt('["a", "b"]', "list[str] | None") == ["a", "b"]
    assert parse_opt("hdtf,lrs3", "tuple[str, ...]") == ["hdtf", "lrs3"]
    assert parse_opt("~/clips", None) == "~/clips"


def test_shared_builders_write_only_the_selected_capability(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena.builders import arena_audit, scene_dub

    built: list[str] = []
    monkeypatch.setattr(scene_dub, "build_rows", lambda lang, cap, **kw: [{"id": cap}])
    monkeypatch.setattr(scene_dub, "merge_pack",
                        lambda cap, lang, src, rows, lic: built.append(cap) or Path(cap))
    scene_dub.scene_dub("en")
    assert built == ["F3", "F1"]                       # default unchanged: both packs
    built.clear()
    scene_dub.scene_dub("en", capability="F1")
    assert built == ["F1"]
    built.clear()
    scene_dub.scene_dub("en", capability="F1", both=True)
    assert built == ["F3", "F1"]
    with pytest.raises(ValueError):
        scene_dub.scene_dub("en", capability="B2")

    built.clear()
    monkeypatch.setattr(arena_audit, "audit_items",
                        lambda lang, caps: ([{"id": "g1"}], [{"id": "g3"}]))
    monkeypatch.setattr(arena_audit, "merge_pack",
                        lambda cap, lang, rows, src, lic: built.append(cap) or Path(cap))
    arena_audit.arena_audit("en")
    assert built == ["G1", "G3"]
    built.clear()
    arena_audit.arena_audit("en", capability="G3")
    assert built == ["G3"]


# ------------------------------------------------------------------ write_pack merge / evidence

def test_write_pack_merges_sources_and_keeps_every_licence(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena.packs import pack_dir

    def row(i, **meta):
        return {"id": i, "inputs": {"text": i}, "refs": {"text": i}, "meta": dict(meta)}

    root = pack_dir("C2", "ja-en")
    write_pack("C2", "ja-en", [row("legacy")], "# old replace-mode pack\n")
    write_pack("C2", "ja-en", [row("f1", source="per-item"), row("f2")], "# FLORES+ CC-BY-SA\n",
               source="flores_plus")
    assert "dropped 1 untagged rows" in capsys.readouterr().out
    write_pack("C2", "ja-en", [row("b1"), row("b2")], "# BSD CC-BY-NC-SA\n", source="bsd")
    items = {it.id: it for it in load_pack("C2", "ja-en")}
    assert set(items) == {"f1", "f2", "b1", "b2"}
    assert items["f1"].meta == {"source": "per-item", "pack_source": "flores_plus"}
    lic = (root / "LICENSE.md").read_text()
    assert "CC-BY-SA" in lic and "CC-BY-NC-SA" in lic and "old replace-mode" not in lic
    # rebuilding a source replaces only its own rows; an id collision goes to the new row
    write_pack("C2", "ja-en", [row("f3"), row("b2")], "# FLORES+ v2\n", source="flores_plus")
    items = {it.id: it for it in load_pack("C2", "ja-en")}
    assert set(items) == {"f3", "b1", "b2"} and items["b2"].meta["pack_source"] == "flores_plus"
    assert "replaced" in capsys.readouterr().out
    lic = (root / "LICENSE.md").read_text()
    assert "FLORES+ v2" in lic and "BSD" in lic and "CC-BY-SA\n" not in lic
    # a source whose rows are all gone loses its licence section too
    write_pack("C2", "ja-en", [row("b1"), row("b2")], "# FLORES+ v3\n", source="flores_plus")
    assert "BSD" not in (root / "LICENSE.md").read_text()
    assert sorted(p.name for p in (root / "LICENSE.d").iterdir()) == ["flores_plus.md"]
    # replace mode (no source) is unchanged: exactly the rows and the licence given
    write_pack("C2", "ja-en", [row("only")], "# replaced\n")
    assert [it.id for it in load_pack("C2", "ja-en")] == ["only"]
    assert (root / "LICENSE.md").read_text() == "# replaced\n"


def test_c6_builders_share_a_pack(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena import paths
    from bench.arena.builders import c_srt

    srt = ("1\n00:00:00,000 --> 00:00:01,000\nOne\n\n2\n00:00:01,000 --> 00:00:02,000\nTwo\n\n"
           "3\n00:00:02,000 --> 00:00:03,000\nThree\n")
    for sub, names in (("c6_srt", ("a", "b")), ("iwslt26_subtitling", ("talk1", "talk2"))):
        d = paths.eval_dir() / "_sources" / sub / "en-ja"
        d.mkdir(parents=True)
        for name in names:
            (d / f"{name}.full.srt").write_text(srt)
            (d / f"{name}.ref.srt").write_text(srt)
    c_srt.c6_srt_pairs("en-ja", n=None, chunk=1)
    c_srt.iwslt_subtitling("en-ja", n=2, chunk=1)        # n now limits chunks (was a TypeError)
    items = load_pack("C6", "en-ja")
    by_src: dict[str, int] = {}
    for it in items:
        by_src[it.meta["pack_source"]] = by_src.get(it.meta["pack_source"], 0) + 1
    assert by_src == {"c6_srt_pairs": 6, "iwslt_subtitling": 2}
    lic = (paths.eval_dir() / "C6" / "en-ja" / "LICENSE.md").read_text()
    assert "local subtitle pairs" in lic and "IWSLT 2026" in lic


def test_evidence_labels_are_validated(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENDUB_ARENA_DATA", str(tmp_path))
    from bench.arena.builders.a5_align_gold import A5_EVIDENCE
    from bench.arena.builders.scene_dub import speech_evidence
    from bench.arena.packs import EVIDENCE

    assert set(A5_EVIDENCE.values()) <= set(EVIDENCE) and A5_EVIDENCE["pseudo"] == "model_proxy"
    for src in ("asr", "manifest", None):
        assert speech_evidence(src)["evidence"] in EVIDENCE
    with pytest.raises(ValueError, match="meta.evidence"):
        write_pack("T9", "en", [{"id": "x", "inputs": {}, "meta": {"evidence": "gold"}}], "")


def test_env_setup_rebuilds_or_keeps_existing_venv(tmp_path, monkeypatch):
    """uv ≥ 0.8 refuses `uv venv` on an existing dir: plain setup sets UV_VENV_CLEAR, --keep
    rewrites the venv step to --allow-existing (dropping any --clear) and leaves the env alone."""
    from bench.arena import envs

    seen: list[tuple[str, str | None]] = []

    def fake_run(cmd, *, shell=False, check=False, env=None, **kw):
        seen.append((cmd if isinstance(cmd, str) else " ".join(cmd),
                     (env or {}).get("UV_VENV_CLEAR")))
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(envs.subprocess, "run", fake_run)
    monkeypatch.delenv("UV_VENV_CLEAR", raising=False)
    env = envs.Env(name="x", python=str(tmp_path / "x" / "bin" / "python"),
                   setup={"x86_64": ["uv venv {prefix} --python 3.12 --clear",
                                     "uv pip install --python {python} numpy"]})
    assert envs.setup(env, arch="x86_64") == 0
    assert seen[0][1] == "1" and "--clear" in seen[0][0]
    seen.clear()
    assert envs.setup(env, arch="x86_64", keep=True) == 0
    venv_cmd, clear = seen[0]
    assert clear is None and "--clear" not in venv_cmd and "--allow-existing" in venv_cmd
    assert venv_cmd.startswith("uv venv --allow-existing ")
    assert seen[1][0].startswith("uv pip install")


def test_worker_environ_defaults_modelscope_endpoint(monkeypatch):
    """modelscope.cn timed out in the smoke-test environment; workers get the .ai mirror unless the user sets one."""
    from bench.arena import runner

    monkeypatch.delenv("MODELSCOPE_ENDPOINT", raising=False)
    assert runner.worker_environ()["MODELSCOPE_ENDPOINT"] == "https://www.modelscope.ai"
    monkeypatch.setenv("MODELSCOPE_ENDPOINT", "https://example.invalid")
    assert runner.worker_environ()["MODELSCOPE_ENDPOINT"] == "https://example.invalid"
    assert runner.worker_environ()["PATH"]


def test_leaderboard_evidence_line_flags_proxy_labels():
    from bench.arena.packs import Item
    from bench.arena.report import evidence_lines

    assert evidence_lines([]) == []
    items = [Item(id="a", lang="en", inputs={}, meta={"evidence": "human_transcript",
                                                       "pack_source": "fleurs"}),
             Item(id="b", lang="en", inputs={}, meta={"evidence": "human_transcript",
                                                       "pack_source": "fleurs"}),
             Item(id="c", lang="en", inputs={}, meta={"source": "https://example.org/x.wav"})]
    (line,) = evidence_lines(items)
    assert "human_transcript ×2" in line and "unstated ×1" in line and "fleurs ×2" in line
    assert "example.org" not in line and "not gold" not in line
    (line,) = evidence_lines([Item(id="d", lang="ja", inputs={}, meta={"evidence": "model_proxy"})])
    assert "model_proxy" in line and "not gold" in line


def test_jobwatch_evicts_only_newly_downloaded_repos(tmp_path, monkeypatch):
    from bench.arena import hygiene

    hub = tmp_path / "hub"
    (hub / "models--old--repo").mkdir(parents=True)
    (hub / "models--old--repo" / "w.bin").write_bytes(b"x" * 10)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(hygiene, "gpu_used_mib", lambda: None)
    monkeypatch.setattr(hygiene, "gpu_pids", dict)
    monkeypatch.setattr(hygiene, "ollama_loaded", list)
    watch = hygiene.JobWatch.start()
    (hub / "models--new--repo").mkdir()
    (hub / "models--new--repo" / "w.bin").write_bytes(b"x" * (30 * 2**20))
    assert watch.new_repos() == {"models--new--repo"}
    assert watch.downloaded_gb() == pytest.approx(30 / 1024, abs=5e-3)
    assert watch.evict_new_weights() == ["models--new--repo"]
    assert (hub / "models--old--repo" / "w.bin").exists()
    assert not (hub / "models--new--repo").exists()
    assert watch.settle(settle_s=0) is None and watch.leaks() == []


def test_generate_disk_guard_and_leak_stop(arena, monkeypatch):
    from bench.arena import hygiene

    items = load_pack("T0", "de")[:3]
    cand = Candidate(id="exact", capability="T0", worker="echo", params={"field": "text"},
                     requires={"disk_gb": 50})
    monkeypatch.setattr(hygiene, "free_disk_gb", lambda p: 40.0)
    with pytest.raises(RuntimeError, match="40 GB free"):
        runner.generate("T0", "de", [cand], items, check_gpu=False, check_hardware=False,
                        min_free_disk_gb=15, log=lambda _: None)
    monkeypatch.setattr(hygiene, "free_disk_gb", lambda p: 400.0)

    # a worker that leaves something resident stops the sweep (unless told to only warn)
    monkeypatch.setattr(hygiene, "gpu_used_mib", lambda: 0.0)
    monkeypatch.setattr(hygiene, "gpu_pids", dict)
    monkeypatch.setattr(hygiene, "ollama_loaded", list)
    monkeypatch.setattr(runner, "ensure_gpu_room", lambda *_a, **_k: None)
    monkeypatch.setattr(hygiene.JobWatch, "leaks", lambda self: ["ollama gemma3:12b"])
    with pytest.raises(RuntimeError, match="gemma3"):
        runner.generate("T0", "de", [cand], items, check_gpu=True, check_hardware=False,
                        force=True, log=lambda _: None)
    warned: list[str] = []
    made = runner.generate("T0", "de", [cand], items, check_gpu=True, check_hardware=False,
                           force=True, stop_on_leak=False, log=warned.append)
    assert made[cand.key] == 3 and any("gemma3" in w for w in warned)


def test_cmd_run_is_candidate_outer_and_evicts_after_last_language(arena, monkeypatch, capsys):
    """`arena run` serves every language with one candidate before moving on, and only asks
    for eviction on the candidate's last language."""
    import argparse

    from bench.arena import cli

    rows = [{"id": f"h{i}", "group": f"g{i}", "inputs": {"text": s}, "refs": {"text": s}}
            for i, s in enumerate(SENTENCES[:4])]
    write_pack("T0", "hi", rows, "# test pack\n")
    cands = _cands()[:2]
    monkeypatch.setattr(cli, "load_candidates", lambda cap: cands)
    monkeypatch.setattr(cli, "_caps", lambda names: ["T0"])
    calls: list[tuple[str, str, bool]] = []
    real = runner.generate

    def spy(cap, lang, cs, items, **kw):
        calls.append((cs[0].id, lang, kw["evict_weights"]))
        return real(cap, lang, cs, items, **kw)

    monkeypatch.setattr(cli.runner, "generate", spy)
    ap = argparse.ArgumentParser()
    cli.add_parser(ap.add_subparsers(dest="cmd"))
    a = ap.parse_args(["arena", "run", "T0", "--lang", "de", "hi", "--no-gpu-check",
                       "--evict-weights", "--limit", "4"])
    assert a.func(a) == 0
    assert calls == [("exact", "de", False), ("exact", "hi", True),
                     ("drops", "de", False), ("drops", "hi", True)]
    out = capsys.readouterr().out
    assert out.index("de: scored") < out.index("hi: scored")  # reports after all generation


def test_input_hash_treats_long_or_odd_text_as_content(tmp_path):
    """A 300-character sentence is content, not a path (stat() would raise ENAMETOOLONG); a
    string naming a real file hashes that file's bytes."""
    from bench.arena.packs import Item

    long_text = "Entertainment news website TMZ understands the photographer stopped " * 5
    a = Item(id="a", lang="en", inputs={"text": long_text})
    b = Item(id="b", lang="en", inputs={"text": long_text + "!"})
    assert a.input_hash() != b.input_hash()
    assert Item(id="c", lang="en", inputs={"text": "line one\nline two"}).input_hash()
    f = tmp_path / "x.wav"
    f.write_bytes(b"RIFF" * 10)
    by_path = Item(id="d", lang="en", inputs={"audio": str(f)}).input_hash()
    f.write_bytes(b"RIFF" * 11)
    assert Item(id="d", lang="en", inputs={"audio": str(f)}).input_hash() != by_path


def test_gc_hf_blobs_removes_only_unreferenced_shared_blobs(tmp_path):
    """huggingface_hub ≥ 1.0 layout: hub/blobs/<xx>/<sha> shared store, snapshots symlink in."""
    from bench.arena import hygiene

    hub = tmp_path / "hub"
    keep = hub / "blobs" / "ab" / ("ab" + "1" * 62)
    orphan = hub / "blobs" / "cd" / ("cd" + "2" * 62)
    for b in (keep, orphan):
        b.parent.mkdir(parents=True, exist_ok=True)
        b.write_bytes(b"w" * 2048)
    snap = hub / "models--org--kept" / "snapshots" / "deadbeef"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to(Path("../../../blobs/ab") / keep.name)
    (hub / "models--org--evicted").mkdir()   # emptied repo dir: its blob is now an orphan
    n, gb = hygiene.gc_hf_blobs(hub)
    assert n == 1 and gb == pytest.approx(2048 / 2**30)
    assert keep.exists() and not orphan.exists() and not orphan.parent.exists()
    assert hygiene.gc_hf_blobs(hub) == (0, 0.0)
    assert hygiene.gc_hf_blobs(tmp_path / "nowhere") == (0, 0.0)


def test_jobwatch_separates_our_leaks_from_other_gpu_users(monkeypatch):
    """A GPU process descended from us is a leak; someone else's is reported but not counted,
    and its memory does not count as residual either."""
    import os

    from bench.arena import hygiene

    me = os.getpid()
    assert hygiene.is_descendant(me, me) and hygiene.is_descendant(me, os.getppid())
    assert not hygiene.is_descendant(me, 999999)
    monkeypatch.setattr(hygiene, "gpu_used_mib", lambda: 1000.0)
    monkeypatch.setattr(hygiene, "gpu_procs", dict)
    monkeypatch.setattr(hygiene, "ollama_loaded", list)
    watch = hygiene.JobWatch.start()
    assert watch.baseline_mib == 1000.0 and watch.pids == set()
    # afterwards: 7000 MiB used; a child of ours (4000) and a stranger (2000) appeared
    monkeypatch.setattr(hygiene, "gpu_used_mib", lambda: 7000.0)
    monkeypatch.setattr(hygiene, "gpu_procs",
                        lambda: {11: ("worker-child", 4000.0), 22: (".venv/bin/python", 2000.0)})
    monkeypatch.setattr(hygiene, "is_descendant", lambda pid, anc: pid == 11)
    monkeypatch.setattr(hygiene, "proc_cmdline", lambda pid: f"cmd{pid}")
    ours, theirs = watch.new_gpu_procs()
    assert ours == ["pid 11 (worker-child, 4000 MiB): cmd11"]
    assert theirs == ["pid 22 (.venv/bin/python, 2000 MiB): cmd22"]
    assert watch.external_mib() == 2000.0
    assert watch.settle(settle_s=0) == 4000.0     # 7000 - 1000 baseline - 2000 external
    assert watch.leaks() == ["gpu pid 11 (worker-child, 4000 MiB): cmd11"]


def test_gpu_procs_parses_nvidia_smi_csv(monkeypatch):
    import subprocess

    from bench.arena import hygiene

    class R:
        stdout = "123, /usr/bin/python, 512\n456, weird,name with comma, 7\nbad line\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    assert hygiene.gpu_procs() == {123: ("/usr/bin/python", 512.0),
                                   456: ("weird,name with comma", 7.0)}
