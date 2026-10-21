"""Project glossary helpers: how the fixed renderings in ``Project.glossary`` reach the dub.

- :func:`apply_pronunciations` rewrites a translated line into what the TTS should *say*: every
  glossary target with a pronunciation set is swapped for that respelling/phoneme string.
- :func:`update_glossary` is the write path behind ``PATCH /projects`` - it replaces the entries
  and propagates the consequences into the segments (a renamed target is rewritten in every
  translated line; a line whose spoken form changed is flagged for re-synthesis).

Matching is whole-word and case-sensitive, so a target like ``Ono`` never touches ``phone``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from ..models import GlossaryEntry, Project


def _term_re(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")


def mentions(text: str, term: str) -> bool:
    return bool(term) and _term_re(term).search(text) is not None


def rename_term(text: str, old: str, new: str) -> str:
    if not old or old == new:
        return text
    return _term_re(old).sub(lambda _m: new, text)


def apply_pronunciations(text: str, glossary: Iterable[GlossaryEntry]) -> str:
    """The line as the TTS should read it: glossary targets with a pronunciation are replaced by
    it, longest target first so ``Uchida-san`` wins over ``Uchida`` when both are listed."""
    spoken = [e for e in glossary if e.target and e.pronunciation.strip()]
    for entry in sorted(spoken, key=lambda e: len(e.target), reverse=True):
        text = rename_term(text, entry.target, entry.pronunciation.strip())
    return text


def normalize_entries(entries: Iterable[GlossaryEntry]) -> list[GlossaryEntry]:
    """Trim whitespace, drop entries without a source or target, keep the first of duplicates."""
    out: list[GlossaryEntry] = []
    seen: set[str] = set()
    for e in entries:
        source, target = e.source.strip(), e.target.strip()
        if not source or not target or source in seen:
            continue
        seen.add(source)
        out.append(
            e.model_copy(
                update={
                    "source": source,
                    "target": target,
                    "pronunciation": e.pronunciation.strip(),
                    "notes": e.notes.strip(),
                }
            )
        )
    return out


def update_glossary(project: Project, entries: Iterable[GlossaryEntry]) -> int:
    """Replace the project's glossary with ``entries`` and keep the segments consistent with it.
    Returns how many segments were changed or flagged for re-synthesis.

    - A target that changed spelling is renamed in every dubbed line's translation (whole word),
      so the dub does not need a full re-translation to pick up the new name.
    - Lines that mention a target whose pronunciation changed (set, edited, or cleared, including
      through a removed entry) are marked ``synth_dirty`` so the next synthesize run re-voices them.
    """
    new_entries = normalize_entries(entries)
    old_by_source = {e.source: e for e in project.glossary}
    new_by_source = {e.source: e for e in new_entries}
    dubbed = [s for s in project.segments if not project.keeps_original(s)]
    touched: set[str] = set()

    def flag_mentions(term: str) -> None:
        for seg in dubbed:
            if mentions(seg.translated_text, term):
                seg.synth_dirty = True
                touched.add(seg.id)

    for source, new in new_by_source.items():
        old = old_by_source.get(source)
        if old is not None and old.target != new.target:
            for seg in dubbed:
                renamed = rename_term(seg.translated_text, old.target, new.target)
                if renamed != seg.translated_text:
                    seg.translated_text = renamed
                    seg.synth_dirty = True
                    touched.add(seg.id)
        old_pron = old.pronunciation if old is not None else ""
        if old_pron != new.pronunciation:
            flag_mentions(new.target)
    for source, old in old_by_source.items():
        if source not in new_by_source and old.pronunciation:
            flag_mentions(old.target)

    project.glossary = new_entries
    if touched:
        project.mark_downstream_dirty("synthesize")
    return len(touched)
