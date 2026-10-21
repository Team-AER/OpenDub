"""Project glossary + context + prompt assembly for the LLM translation providers.

Everything runs against a fake ``complete()`` (no network, no model): the shared helpers in
providers/translation/_llm.py, the translate stage's glossary pass, the pronunciation substitution
on the way to TTS, the PATCH /projects write path, and the store merge rule.
"""
from __future__ import annotations

import json

import httpx
import pytest

from app import store
from app.main import app
from app.models import GlossaryEntry, Job, Project, Segment, TranslationRequest
from app.pipeline import glossary as glossary_utils
from app.pipeline import stages
from app.providers.base import ProviderMeta, TranslationProvider
from app.providers.translation import _llm


def noop(fraction: float, message: str = "") -> None:
    pass


# ---- parsing the glossary pass -----------------------------------------------------------------


def test_parse_glossary_tolerates_fences_duplicates_and_junk():
    raw = (
        "Here you go:\n```json\n"
        '[{"source": "内田", "target": "Uchida", "kind": "name"},'
        ' {"source": "リップリップ", "target": "LipLip", "kind": "band"},'
        ' {"source": "内田", "target": "Ueda", "kind": "name"},'
        ' {"source": "", "target": "x"}, {"source": "東京", "target": null}]\n```'
    )
    entries = _llm.parse_glossary(raw)
    # First rendering of a term wins; an unknown kind becomes "term"; blanks are dropped.
    assert [(e.source, e.target, e.kind) for e in entries] == [
        ("内田", "Uchida", "name"),
        ("リップリップ", "LipLip", "term"),
    ]
    assert _llm.parse_glossary("[]") == []


def test_parse_glossary_strips_honorifics_the_model_kept():
    raw = (
        '[{"source": "ユイさん", "target": "Yui-san", "kind": "name"},'
        ' {"source": "サメヤ君", "target": "Samiya-kun", "kind": "name"},'
        ' {"source": "内田さん", "target": "Uchida", "kind": "name"},'
        ' {"source": "内田", "target": "Ueda", "kind": "name"},'
        ' {"source": "さん", "target": "san", "kind": "term"}]'
    )
    assert [(e.source, e.target) for e in _llm.parse_glossary(raw)] == [
        ("ユイ", "Yui"),
        ("サメヤ", "Samiya"),
        ("内田", "Uchida"),  # the bare duplicate that follows is dropped
        ("さん", "san"),  # an honorific on its own is left alone
    ]
    assert _llm.strip_honorific("柴崎君", "Shibasaki kun") == ("柴崎", "Shibasaki")
    assert _llm.strip_honorific("先生", "Sensei") == ("先生", "Sensei")


def test_parse_glossary_rejects_non_arrays():
    with pytest.raises(ValueError, match="invalid JSON"):
        _llm.parse_glossary("not json at all")
    with pytest.raises(ValueError, match="expected a JSON array"):
        _llm.parse_glossary('{"source": "内田", "target": "Uchida"}')
    with pytest.raises(ValueError, match="malformed glossary item"):
        _llm.parse_glossary('["内田"]')


@pytest.mark.asyncio
async def test_build_glossary_retries_once_and_chunks_with_known_terms(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(_llm, "GLOSSARY_CHUNK_LINES", 2)
    calls: list[list[dict[str, str]]] = []
    responses = iter(
        [
            "sorry, I cannot do that",  # malformed: retried once with an error note
            '[{"source": "内田", "target": "Uchida", "kind": "name"}]',
            # second chunk re-proposes 内田 with another spelling: the first one must win
            '[{"source": "内田", "target": "Ueda", "kind": "name"},'
            ' {"source": "リップリップ", "target": "LipLip", "kind": "group"}]',
        ]
    )

    async def complete(messages: list[dict[str, str]]) -> str:
        calls.append(messages)
        return next(responses)

    lines = ["内田さん", "詳しいっすね内田さん なんか鼻息荒い", "", "そうリップリップが体制するには"]
    entries = await _llm.build_glossary(complete, lines, "ja", "en", noop)
    assert [(e.source, e.target, e.kind) for e in entries] == [
        ("内田", "Uchida", "name"),
        ("リップリップ", "LipLip", "group"),
    ]
    assert len(calls) == 3
    first_user = calls[0][1]["content"]
    assert "1. 内田さん\n2. 詳しいっすね内田さん なんか鼻息荒い\n" in first_user
    assert "リップリップ" not in first_user  # second chunk
    assert "Hepburn" in calls[0][0]["content"] and "-san" in calls[0][0]["content"]
    assert "could not be used" in calls[1][1]["content"]
    assert "Already decided" in calls[2][1]["content"]
    assert "- 内田 → Uchida (name)" in calls[2][1]["content"]


@pytest.mark.asyncio
async def test_build_glossary_gives_up_after_one_retry():
    async def complete(messages: list[dict[str, str]]) -> str:
        return "nope"

    with pytest.raises(RuntimeError, match="malformed output"):
        await _llm.build_glossary(complete, ["内田さん"], "ja", "en", noop)
    assert await _llm.build_glossary(complete, ["", "  "], "ja", "en", noop) == []


# ---- the translation prompt --------------------------------------------------------------------


def test_system_prompt_pins_glossary_idioms_register_and_context():
    glossary = [
        GlossaryEntry(source="内田", target="Uchida"),
        GlossaryEntry(source="リップリップ", target="LipLip", kind="group"),
    ]
    prompt = _llm.build_system_prompt("ja", "en", glossary)
    assert "- 内田 → Uchida (name)\n- リップリップ → LipLip (group)" in prompt
    assert "内田さん → Uchida-san" in prompt
    assert "translate the MEANING" in prompt and "鼻息が荒い" in prompt
    assert "っす" in prompt and "のよ" in prompt and "詳しいっすね" in prompt
    assert "by whichever speaker" in prompt and "never translate, quote, or merge" in prompt
    assert "GLOSSARY - fixed spellings" not in _llm.build_system_prompt("ja", "en")


@pytest.mark.asyncio
async def test_translate_dubbing_prompt_carries_glossary_context_and_budget():
    captured: list[list[dict[str, str]]] = []

    async def complete(messages: list[dict[str, str]]) -> str:
        captured.append(messages)
        return '[{"n": 0, "translation": "You sure know your stuff, Uchida-san."}]'

    req = TranslationRequest(
        text="詳しいっすね内田さん なんか鼻息荒い",
        speaker_name="Speaker 1",
        duration=3.7,
        context_before=["内田さん"],
        context_after=["そうリップリップが体制するには"],
    )
    glossary = [GlossaryEntry(source="内田", target="Uchida")]
    out = await _llm.translate_dubbing(complete, [req], "ja", "en", noop, glossary=glossary)
    assert out == ["You sure know your stuff, Uchida-san."]

    system, user = captured[0]
    assert "- 内田 → Uchida (name)" in system["content"]
    assert "context only, never translate them" in user["content"]
    payload = json.loads(_llm._extract_json_array(user["content"]))
    assert payload[0]["text"] == req.text
    assert payload[0]["context_before"] == ["内田さん"]
    assert payload[0]["context_after"] == ["そうリップリップが体制するには"]
    # The duration budget is untouched by the glossary/context work.
    assert payload[0]["seconds"] == 3.7
    assert payload[0]["max_chars"] == _llm.max_chars_for(3.7) == 67


# ---- the translate stage -----------------------------------------------------------------------


class FakeTranslator(TranslationProvider):
    meta = ProviderMeta(id="translation.fake_glossary", kind="translation", name="Fake")

    def __init__(self) -> None:
        super().__init__()
        self.glossary_calls: list[list[str]] = []
        self.seen_glossaries: list[list[GlossaryEntry]] = []

    def available(self, deep: bool = False) -> tuple[bool, str]:
        return True, "ok"

    async def build_glossary(self, lines, source_lang, target_lang, progress):  # type: ignore[override]
        self.glossary_calls.append(list(lines))
        return [GlossaryEntry(source=" 内田 ", target="Uchida ")]  # normalised by the stage

    async def translate(self, requests, source_lang, target_lang, progress, glossary=()):  # type: ignore[override]
        self.seen_glossaries.append(list(glossary))
        tag = ",".join(e.target for e in glossary)
        return [f"[{tag}] {r.text}" for r in requests]


def _project() -> Project:
    project = Project(name="glossary")
    project.segments = [
        Segment(start=0.0, end=1.0, source_text="内田さん"),
        Segment(start=2.0, end=5.7, source_text="詳しいっすね内田さん"),
        Segment(start=6.0, end=7.0, source_text="   "),
        Segment(start=8.0, end=9.0, source_text="歌", song_override=True),
    ]
    project.song_mode = "keep_original"
    return project


@pytest.mark.asyncio
async def test_translate_stage_builds_glossary_once_and_pins_it(monkeypatch: pytest.MonkeyPatch):
    project = _project()
    fake = FakeTranslator()
    monkeypatch.setattr(stages, "_typed_provider", lambda project, kind, abc: fake)
    job = Job(project_id=project.id, kind="pipeline", stages=["translate"])

    assert await stages.run_translate(project, job, noop) == "translated 2 segment(s)"
    # One pass over the dubbed, non-empty lines in order (kept song lines stay out).
    assert fake.glossary_calls == [["内田さん", "詳しいっすね内田さん"]]
    assert project.glossary == [GlossaryEntry(source="内田", target="Uchida")]
    assert fake.seen_glossaries == [project.glossary]
    assert project.segments[0].translated_text == "[Uchida] 内田さん"

    # From now on the glossary is the user's: a regen uses the edited entry, never rebuilds.
    project.glossary[0].target = "Uchida-edited"
    await stages.translate_one(project, fake, project.segments[1], noop)
    assert fake.glossary_calls == [["内田さん", "詳しいっすね内田さん"]]
    assert project.segments[1].translated_text == "[Uchida-edited] 詳しいっすね内田さん"
    assert project.segments[1].synth_dirty

    # Clearing it asks for a fresh pass on the next translate.
    project.glossary = []
    await stages.translate_one(project, fake, project.segments[0], noop)
    assert len(fake.glossary_calls) == 2
    assert project.glossary == [GlossaryEntry(source="内田", target="Uchida")]


@pytest.mark.asyncio
async def test_failed_glossary_pass_does_not_block_translation(monkeypatch: pytest.MonkeyPatch):
    class Broken(FakeTranslator):
        async def build_glossary(self, lines, source_lang, target_lang, progress):  # type: ignore[override]
            raise RuntimeError("model unreachable")

    project = _project()
    fake = Broken()
    monkeypatch.setattr(stages, "_typed_provider", lambda project, kind, abc: fake)
    messages: list[str] = []

    def progress(fraction: float, message: str = "") -> None:
        messages.append(message)

    job = Job(project_id=project.id, kind="pipeline", stages=["translate"])
    assert await stages.run_translate(project, job, progress) == "translated 2 segment(s)"
    assert project.glossary == []
    assert fake.seen_glossaries == [[]]
    assert any("glossary pass failed (model unreachable)" in m for m in messages)


def test_stage_requests_carry_neighbouring_lines_as_context():
    project = _project()
    ordered = sorted(
        (s for s in project.segments if not project.keeps_original(s)), key=lambda s: s.start
    )
    pos = {s.id: i for i, s in enumerate(ordered)}
    req = stages._translation_request(project, ordered, pos, ordered[1])
    assert req.context_before == ["内田さん"]
    assert req.context_after == ["   "]  # the empty neighbour is harmless; the song line is out
    assert req.duration == pytest.approx(3.7)


# ---- pronunciations on the way to TTS ----------------------------------------------------------


def test_apply_pronunciations_is_whole_word_and_longest_first():
    glossary = [
        GlossaryEntry(source="内田", target="Uchida", pronunciation="oo-CHEE-dah"),
        GlossaryEntry(source="内田さん", target="Uchida-san", pronunciation="oo-CHEE-dah sahn"),
        GlossaryEntry(source="大野", target="Ono", pronunciation=" OH-no "),
        GlossaryEntry(source="リップリップ", target="LipLip"),  # no pronunciation: untouched
    ]
    text = "Uchida-san, meet Uchida and Ono by the phone at LipLip."
    assert glossary_utils.apply_pronunciations(text, glossary) == (
        "oo-CHEE-dah sahn, meet oo-CHEE-dah and OH-no by the phone at LipLip."
    )
    assert glossary_utils.apply_pronunciations("Nothing to say", []) == "Nothing to say"


def test_update_glossary_renames_lines_and_flags_resynthesis():
    project = Project(
        name="g",
        glossary=[
            GlossaryEntry(source="内田", target="Ueda"),
            GlossaryEntry(source="リップリップ", target="RipRip"),
        ],
    )
    a = Segment(start=0.0, end=1.0, source_text="内田さん", translated_text="Mr. Ueda")
    b = Segment(start=2.0, end=3.0, source_text="x", translated_text="To keep RipRip going.")
    c = Segment(start=4.0, end=5.0, source_text="y", translated_text="Nothing here.")
    project.segments = [a, b, c]
    project.stage("mix").status = "done"

    touched = glossary_utils.update_glossary(
        project,
        [
            GlossaryEntry(source="内田", target="Uchida", pronunciation="oo-CHEE-dah"),
            GlossaryEntry(source="リップリップ", target="RipRip", pronunciation="rip rip"),
            GlossaryEntry(source="  ", target="dropped"),
        ],
    )
    assert touched == 2
    assert a.translated_text == "Mr. Uchida" and a.synth_dirty  # renamed in place
    assert b.translated_text == "To keep RipRip going." and b.synth_dirty  # spoken form changed
    assert not c.synth_dirty
    assert [e.source for e in project.glossary] == ["内田", "リップリップ"]
    assert project.stage("mix").status == "dirty"

    # Removing an entry that had a pronunciation re-voices the lines that used it.
    b.synth_dirty = False
    assert glossary_utils.update_glossary(project, [project.glossary[0]]) == 1
    assert b.synth_dirty
    assert [e.source for e in project.glossary] == ["内田"]


def test_save_merged_keeps_glossary_edits_made_during_a_job():
    project = Project(name="g")
    store.save(project)
    job_copy = store.load(project.id, track=True)
    assert job_copy is not None

    # The job builds the glossary while nobody edits it: the job's copy is persisted.
    job_copy.glossary = [GlossaryEntry(source="内田", target="Uchida")]
    store.save_merged(job_copy)
    on_disk = store.load(project.id)
    assert on_disk is not None and [e.target for e in on_disk.glossary] == ["Uchida"]

    # The user edits on disk while the job still holds its copy: the edit wins.
    on_disk.glossary[0].pronunciation = "oo-CHEE-dah"
    store.save(on_disk)
    job_copy.glossary[0].target = "Stale"
    store.save_merged(job_copy)
    reloaded = store.load(project.id)
    assert reloaded is not None
    assert reloaded.glossary == [
        GlossaryEntry(source="内田", target="Uchida", pronunciation="oo-CHEE-dah")
    ]


@pytest.mark.asyncio
async def test_patch_project_glossary_round_trips():
    project = Project(
        name="api",
        segments=[Segment(start=0.0, end=1.0, source_text="内田さん", translated_text="Mr. Ueda")],
        glossary=[GlossaryEntry(source="内田", target="Ueda")],
    )
    store.save(project)
    entry = {
        "source": "内田", "target": "Uchida", "kind": "name",
        "pronunciation": "oo-CHEE-dah", "notes": "the manager",
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with app.router.lifespan_context(app):
            r = await client.patch(f"/api/projects/{project.id}", json={"glossary": [entry]})
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["glossary"] == [entry]
            assert body["segments"][0]["translated_text"] == "Mr. Uchida"
            assert body["segments"][0]["synth_dirty"] is True

            r = await client.get(f"/api/projects/{project.id}")
            assert r.json()["glossary"] == [entry]

