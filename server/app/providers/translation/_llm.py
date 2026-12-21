"""Shared helpers for LLM-based, dubbing-aware translation providers.

Every LLM translation provider (anthropic.py, openai.py, openai_compatible.py) builds an async
``complete(messages) -> str`` closure around its own HTTP call (model, auth headers, endpoint) and
hands it to :func:`translate_dubbing`, which owns everything provider-agnostic:

- the dubbing system prompt (natural spoken dialogue, time-budget aware, emotion-preserving,
  idioms by meaning, register kept) with the project glossary pinned into it
- batching up to :data:`MAX_BATCH_SIZE` lines per request
- building the numbered-JSON user message (with ``max_chars`` computed from each line's duration
  and the neighbouring source lines as context)
- defensively parsing the model's JSON response (stripping code fences, tolerating stray prose)
- the retry-once / fall-back-to-one-line-per-request policy on malformed output
- per-batch progress reporting

``messages`` is the familiar OpenAI-style list of ``{"role": "system"|"user"|"assistant", "content":
str}`` dicts. Providers whose wire format differs (e.g. Anthropic's separate ``system`` field) adapt
it inside their own ``complete()``.

:func:`build_glossary` is the matching first pass: it shows the model every source line of a
project once and asks for one fixed rendering per recurring name/term (see
``models.GlossaryEntry``), so the translation prompts can keep names consistent across batches.

This module also exposes :func:`post_with_retries`, a small httpx retry helper used by every HTTP-based
provider in this package (including the non-LLM DeepL provider) for consistent 429/5xx backoff.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Awaitable, Callable, Sequence, get_args

import httpx

from ..base import ProgressFn
from ...models import GlossaryEntry, GlossaryKind, TranslationRequest

# ---- batching / prompt constants ---------------------------------------------------------------

MAX_BATCH_SIZE = 25
# English speaking rate behind the "max ~N characters" time budget. Conversational English is
# ~15 chars/s, but zero-shot TTS speaks faster (F5-TTS measured at ~24 chars/s on the JA→EN
# bench), so a line written to 15 chars/s fills ~60% of its slot and has to be slowed down in
# the mix. 18 keeps the phrasing natural while leaving less for the stretch to make up.
CHARS_PER_SECOND = 18.0
MIN_MAX_CHARS = 12

CompleteFn = Callable[[list[dict[str, str]]], Awaitable[str]]


def max_chars_for(duration: float) -> int:
    """Approximate character budget for a spoken line of the given slot duration (seconds)."""
    return max(MIN_MAX_CHARS, round(max(0.0, duration) * CHARS_PER_SECOND))


def format_glossary(glossary: Sequence[GlossaryEntry]) -> str:
    """The glossary as prompt lines: ``- 内田 → Uchida (name)``; empty string for no entries."""
    return "\n".join(
        f"- {e.source} → {e.target} ({e.kind})" for e in glossary if e.source and e.target
    )


def build_system_prompt(
    source_lang: str, target_lang: str, glossary: Sequence[GlossaryEntry] = ()
) -> str:
    src = ""
    if source_lang and source_lang.strip().lower() not in ("", "auto"):
        src = f" from {source_lang}"
    glossary_block = ""
    if entries := format_glossary(glossary):
        glossary_block = (
            "\nGLOSSARY - fixed spellings for this project. Whenever a source term below appears, "
            "use EXACTLY the given rendering, never a variant spelling or another romanisation:\n"
            f"{entries}\n"
            "Honorifics stay attached to the glossary spelling with a hyphen: "
            "内田さん → Uchida-san, 内田くん → Uchida-kun.\n"
        )
    return (
        f"You are an expert dubbing translator adapting dialogue{src} into {target_lang} for a "
        "VOICE DUB. The output will be performed by a voice actor or a text-to-speech system, "
        "never read as subtitles.\n\n"
        "Follow these rules for every line:\n"
        "1. Write natural, colloquial SPOKEN dialogue in the target language - how a person would "
        "actually say it out loud - not a stiff, literal, or written-style translation.\n"
        "2. Meaning takes priority over timing. `max_chars` is an approximate upper character "
        "budget derived from the spoken duration, not a length to fill. Prefer concise, natural "
        "phrasing within it; a shorter faithful line is better than invented detail. Never add "
        "actions, relationships, names, or motivations to fill time, or drop essential meaning "
        "just to meet the budget.\n"
        "3. Preserve each line's emotion, register, tone, and the speaker's intent - match the "
        "energy of a shout, a whisper, sarcasm, hesitation, affection, and so on. Never flatten or "
        "neutralize delivery.\n"
        "4. Names: spell every name exactly as the GLOSSARY says (if one is given) and the same "
        "way in every line. Keep Japanese honorifics as a hyphenated suffix - -san, -kun, -chan, "
        "-senpai, -sensei - consistently; never swap them for Mr./Ms. and never invent, drop, or "
        "re-romanise a name.\n"
        "5. Idioms and set phrases: translate the MEANING, never the words. Japanese idioms built "
        "on body parts describe a feeling, not the body: 鼻息が荒い = worked up and eager, "
        "腹が立つ = angry, 顔が広い = well-connected, 耳が痛い = hard to hear. So 「なんか鼻息荒い」 "
        "→ \"you're all fired up about this\" - never \"your breathing is rough\", \"heavy "
        "breathing\" or anything about noses or breath.\n"
        "6. Register: carry over how the speaker talks. Casual っす / だろ / じゃん → relaxed, "
        "contracted speech; feminine のよ / わ / かしら → soft, easy phrasing; polite です / ます → "
        "polite but natural. 「詳しいっすね」 → \"You sure know your stuff, huh?\" - not \"You are "
        "very knowledgeable.\" 「そうなのよ」 → \"That's just how it is, you know.\"\n"
        "7. `context_before` / `context_after` are the source lines spoken just before and after "
        "this one, by whichever speaker. Use them only to resolve ambiguity (who is addressed, "
        "pronouns, a thought that continues across lines, which glossary term is meant) - never "
        "translate, quote, or merge them into the line. Adjacent lines may belong to different "
        "speakers or scenes; a speaker label is only an identifier, not evidence of a character's "
        "identity or family relationship. Keep unresolved references ambiguous rather than "
        "inventing who they refer to.\n"
        "When terminology is supplied, preserve its target spellings consistently. If a "
        "previous_translation and measured_duration are supplied, rewrite that line more concisely "
        "to fit seconds while preserving meaning, names, negation and emotional intent. Do not "
        "drop facts merely to fit. Character budgets are only estimates, not semantic rules.\n"
        "8. Output ONLY the translated line content, inside the required JSON - never add "
        "translator notes, bracketed explanations, parentheticals about tone, or any other "
        "meta-commentary.\n"
        "9. Before returning each line, check who acts, who receives the action, who is being "
        "addressed, and whether it is a request, statement, question, or negation. Preserve these "
        "roles and the direction of requests even when Japanese omits pronouns. For example, "
        "弟子にしてくれ means 'Take me as your apprentice', not 'Be my apprentice'; "
        "サスケ、あいつを頼む means 'Sasuke, take care of him', not 'Take care of Sasuke'. "
        "A name used to address someone is not the object of the action. Do not silently "
        "replace an unclear source phrase with a guessed plot event.\n"
        f"{glossary_block}"
    )


def build_user_content(batch: list[tuple[int, TranslationRequest]], target_lang: str) -> str:
    lines = [
        {
            "n": n,
            "speaker": req.speaker_name or "unknown",
            "emotion": req.emotion or "neutral",
            "seconds": round(req.duration, 2),
            "max_chars": max_chars_for(req.duration),
            "text": req.text,
            "context_before": list(req.context_before),
            "context_after": list(req.context_after),
            "terminology": req.terminology,
            "previous_translation": req.previous_translation,
            "measured_duration": req.measured_duration,
        }
        for n, req in batch
    ]
    payload = json.dumps(lines, ensure_ascii=False)
    return (
        f"Translate the following {len(lines)} line(s) of dialogue into {target_lang} for dubbing.\n"
        "Each object has: n (line id), speaker, emotion, seconds (slot duration), max_chars "
        "(approximate character budget for the translation so it fits the slot when spoken aloud), "
        "text (the source line), context_before/context_after (the source lines spoken just before "
        "and after it, by any speaker - context only, never translate them).\n\n"
        f"{payload}\n\n"
        'Respond with STRICT JSON ONLY: an array of objects {"n": <int>, "translation": <string>}, '
        "one per input line, covering every n exactly once. No markdown code fences, no prose "
        "before or after the array."
    )


def _messages(
    batch: list[tuple[int, TranslationRequest]],
    target_lang: str,
    system_prompt: str,
    error_note: str,
) -> list[dict[str, str]]:
    user_content = build_user_content(batch, target_lang)
    if error_note:
        user_content += (
            "\n\nYour previous response could not be used: "
            f"{error_note}\nRespond again with ONLY a valid JSON array in the exact format "
            "requested, covering every line's n exactly once."
        )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


# ---- defensive JSON parsing ----------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text).strip()


def _extract_json_array(text: str) -> str:
    text = _strip_fences(text)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return text
    return text[start : end + 1]


def parse_translations(raw: str, expected_ns: set[int]) -> dict[int, str]:
    """Parse a strict-JSON-array response into ``{n: translation}``.

    Raises ``ValueError`` (never propagated as a hard failure by itself - callers decide whether to
    retry) on any JSON, shape, or count/id mismatch.
    """
    candidate = _extract_json_array(raw)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON ({e}): {raw[:200]!r}") from e
    if not isinstance(data, list):
        raise ValueError(  # noqa: TRY004 - callers retry on ValueError (see docstring)
            f"expected a JSON array, got {type(data).__name__}: {raw[:200]!r}")

    out: dict[int, str] = {}
    for item in data:
        if not isinstance(item, dict) or "n" not in item or "translation" not in item:
            raise ValueError(f"malformed item (expected {{n, translation}}): {item!r}")
        try:
            n = int(item["n"])
        except (TypeError, ValueError):
            raise ValueError(f"non-integer 'n': {item.get('n')!r}") from None
        translation = item["translation"]
        out[n] = translation if isinstance(translation, str) else str(translation)

    missing = expected_ns - out.keys()
    extra = out.keys() - expected_ns
    if missing or extra:
        raise ValueError(
            f"n mismatch: missing={sorted(missing)} extra={sorted(extra)} "
            f"(expected {len(expected_ns)} lines, got {len(out)})"
        )
    return out


# ---- batching / retry / fallback orchestration ---------------------------------------------------


async def _translate_batch_with_fallback(
    complete: CompleteFn,
    batch: list[tuple[int, TranslationRequest]],
    target_lang: str,
    system_prompt: str,
) -> dict[int, str]:
    expected = {n for n, _ in batch}
    error_note = ""
    last_error = ""
    raw = ""
    for _attempt in range(2):  # first try + one retry with an error note
        raw = await complete(_messages(batch, target_lang, system_prompt, error_note))
        try:
            return parse_translations(raw, expected)
        except ValueError as e:
            error_note = str(e)
            last_error = error_note

    # Still bad after one retry: fall back to one line per request for this batch.
    out: dict[int, str] = {}
    for n, req in batch:
        raw = await complete(_messages([(n, req)], target_lang, system_prompt, ""))
        try:
            out.update(parse_translations(raw, {n}))
        except ValueError as e:
            raise RuntimeError(
                f"translation provider returned malformed output for line {n} "
                f"(previous batch error: {last_error[:150]}): {e} - response excerpt: {raw[:300]!r}"
            ) from e
    return out


async def translate_dubbing(
    complete: CompleteFn,
    requests: list[TranslationRequest],
    source_lang: str,
    target_lang: str,
    progress: ProgressFn,
    glossary: Sequence[GlossaryEntry] = (),
) -> list[str]:
    """Translate every request via an LLM ``complete()`` function, batching up to
    :data:`MAX_BATCH_SIZE` lines per call, with the retry/fallback policy described in the module
    docstring. ``glossary`` is pinned into every prompt. Returns one translation per request, in
    the same order as ``requests``.
    """
    if not requests:
        return []

    system_prompt = build_system_prompt(source_lang, target_lang, glossary)
    indexed = list(enumerate(requests))
    batches = [indexed[i : i + MAX_BATCH_SIZE] for i in range(0, len(indexed), MAX_BATCH_SIZE)]
    results: dict[int, str] = {}
    total = len(batches)
    done_lines = 0
    for bi, batch in enumerate(batches):
        translations = await _translate_batch_with_fallback(complete, batch, target_lang, system_prompt)
        results.update(translations)
        done_lines += len(batch)
        progress((bi + 1) / total, f"translated {done_lines}/{len(requests)} lines")

    return [results[i] for i in range(len(requests))]


# ---- glossary first pass -------------------------------------------------------------------------

# Source lines per glossary request. Later chunks see the entries chosen so far, so one term
# cannot come back with two spellings.
GLOSSARY_CHUNK_LINES = 150
MAX_GLOSSARY_ENTRIES = 200


def build_glossary_messages(
    lines: Sequence[str],
    source_lang: str,
    target_lang: str,
    known: Sequence[GlossaryEntry] = (),
    error_note: str = "",
) -> list[dict[str, str]]:
    src = ""
    if source_lang and source_lang.strip().lower() not in ("", "auto"):
        src = f" from {source_lang}"
    system = (
        f"You are preparing the glossary for a voice dub translated{src} into {target_lang}. "
        "You will read the script once and fix ONE spelling for every proper noun that must be "
        "rendered identically each time it comes up: character names and nicknames, "
        "band/team/company names, place names, titles and invented terms.\n\n"
        "Rules:\n"
        "1. Japanese personal names: Hepburn romanisation, ASCII only - no macrons or apostrophes "
        "(大野 → Ono, 佐藤 → Sato, 新一 → Shinichi). Keep the name order used in the script.\n"
        "2. Strip honorifics from the entry (内田さん → source 内田, target Uchida). The translator "
        "keeps them as -san / -kun / -chan / -senpai / -sensei.\n"
        "3. Katakana or invented names (bands, brands, titles): choose the single most natural "
        f"{target_lang} spelling and commit to it.\n"
        "4. Leave out ordinary vocabulary, pronouns, and generic titles - only things that would "
        "otherwise be spelled inconsistently.\n"
        "5. `source` is the term exactly as the script writes it; one entry per distinct term.\n\n"
        "Respond with STRICT JSON ONLY: an array of objects "
        '{"source": <string>, "target": <string>, "kind": "name" | "place" | "group" | "term"}. '
        "An empty array [] if nothing qualifies. No markdown code fences, no prose."
    )
    numbered = "\n".join(f"{i + 1}. {line}" for i, line in enumerate(lines))
    user = f"Script ({len(lines)} lines):\n{numbered}\n"
    if known_block := format_glossary(known):
        user += (
            "\nAlready decided earlier in this script - keep these spellings and do not list "
            f"them again:\n{known_block}\n"
        )
    user += "\nRespond with the JSON array of new glossary entries."
    if error_note:
        user += (
            "\n\nYour previous response could not be used: "
            f"{error_note}\nRespond again with ONLY a valid JSON array in the exact format "
            "requested."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# Honorific suffixes the glossary pass is told to leave out but models keep anyway. An entry
# ``ユイさん → Yui-san`` becomes ``ユイ → Yui`` so it matches ユイ, ユイさん and ユイちゃん alike;
# the translation prompt re-attaches the honorific.
_HONORIFICS = (
    ("さん", "san"),
    ("くん", "kun"),
    ("君", "kun"),
    ("ちゃん", "chan"),
    ("先輩", "senpai"),
    ("せんぱい", "senpai"),
    ("先生", "sensei"),
    ("様", "sama"),
    ("さま", "sama"),
)


def strip_honorific(source: str, target: str) -> tuple[str, str]:
    for ja, roman in _HONORIFICS:
        if len(source) > len(ja) and source.endswith(ja):
            source = source[: -len(ja)]
            for sep in ("-", " "):
                suffix = f"{sep}{roman}"
                if target.lower().endswith(suffix) and len(target) > len(suffix):
                    target = target[: -len(suffix)]
                    break
            break
    return source, target


def parse_glossary(raw: str) -> list[GlossaryEntry]:
    """Parse the glossary pass's JSON array into entries: blank or malformed items are dropped, an
    unknown ``kind`` becomes ``term``, honorifics are stripped from the pair (see
    :func:`strip_honorific`), and a source listed twice keeps its first rendering.
    Raises ``ValueError`` when the response is not a JSON array of objects at all."""
    candidate = _extract_json_array(raw)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON ({e}): {raw[:200]!r}") from e
    if not isinstance(data, list):
        raise ValueError(f"expected a JSON array, got {type(data).__name__}: {raw[:200]!r}")
    kinds = get_args(GlossaryKind)
    out: list[GlossaryEntry] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            raise ValueError(f"malformed glossary item (expected an object): {item!r}")
        source = str(item.get("source", "") or "").strip()
        target = str(item.get("target", "") or "").strip()
        if source and target:
            source, target = strip_honorific(source, target)
        if not source or not target or source in seen:
            continue
        kind = str(item.get("kind", "") or "").strip().lower()
        if kind not in kinds:
            kind = "term"
        seen.add(source)
        out.append(GlossaryEntry(source=source, target=target, kind=kind))  # type: ignore[arg-type]
    return out[:MAX_GLOSSARY_ENTRIES]


async def build_glossary(
    complete: CompleteFn,
    lines: Sequence[str],
    source_lang: str,
    target_lang: str,
    progress: ProgressFn,
) -> list[GlossaryEntry]:
    """First pass over every source line: ask the model for one fixed rendering per recurring
    name/term. Long scripts go in chunks of :data:`GLOSSARY_CHUNK_LINES`, each seeing what earlier
    chunks decided. One retry per chunk on malformed output, then ``RuntimeError`` (callers
    decide whether a missing glossary blocks translation)."""
    lines = [line.strip() for line in lines if line and line.strip()]
    if not lines:
        return []
    entries: list[GlossaryEntry] = []
    known: set[str] = set()
    step = GLOSSARY_CHUNK_LINES
    chunks = [lines[i : i + step] for i in range(0, len(lines), step)]
    for ci, chunk in enumerate(chunks):
        error_note = ""
        raw = ""
        for attempt in range(2):
            raw = await complete(
                build_glossary_messages(chunk, source_lang, target_lang, entries, error_note)
            )
            try:
                found = parse_glossary(raw)
            except ValueError as e:
                error_note = str(e)
                if attempt == 1:
                    raise RuntimeError(
                        f"glossary pass returned malformed output: {e} - response excerpt: "
                        f"{raw[:300]!r}"
                    ) from e
                continue
            for entry in found:
                if entry.source not in known:
                    known.add(entry.source)
                    entries.append(entry)
            break
        progress(
            (ci + 1) / len(chunks),
            f"glossary: {len(entries)} term(s) after {ci + 1}/{len(chunks)} chunk(s)",
        )
    return entries[:MAX_GLOSSARY_ENTRIES]


# ---- shared HTTP retry helper (used by all LLM providers + DeepL) --------------------------------


async def post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    retries: int = 2,
    timeout: float = 120.0,
    **kwargs: Any,
) -> httpx.Response:
    """POST with retry on 429/5xx and network errors, exponential backoff (1s, 2s, ...).

    Non-retryable 4xx responses raise immediately. On final failure, raises ``RuntimeError`` with an
    excerpt of the provider's error message.
    """
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = await client.post(url, timeout=timeout, **kwargs)
        except httpx.HTTPError as e:
            last_err = e
        else:
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            elif resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            else:
                return resp
        if attempt < retries:
            await asyncio.sleep(float(2**attempt))
    raise RuntimeError(str(last_err) if last_err else f"request to {url} failed")
