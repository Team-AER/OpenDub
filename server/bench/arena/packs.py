"""Eval packs: frozen inputs + references for one capability in one language.

``data/eval/<capability>/<lang>/manifest.jsonl``, one item per line::

    {"id": "fleurs-1834", "group": "1834", "split": "test",
     "inputs": {"audio": "audio/1834.wav"}, "refs": {"text": "…"}, "meta": {"duration_s": 6.1}}

Relative paths resolve against the pack directory. ``group`` is the independent resampling unit
for the bootstrap (speaker, file, video or title; never a frame). ``LICENSE.md`` next to the
manifest records where the data came from and under what terms.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths


@dataclass
class Item:
    id: str
    lang: str
    inputs: dict[str, Any]
    refs: dict[str, Any] = field(default_factory=dict)
    group: str = ""
    split: str = "test"
    meta: dict[str, Any] = field(default_factory=dict)

    def input_hash(self) -> str:
        """Hash of the inputs *content* (files by bytes), so moving a pack keeps the cache valid."""
        h = hashlib.sha256()
        for key in sorted(self.inputs):
            val = self.inputs[key]
            h.update(key.encode())
            p = _as_file(val)
            if p is not None:
                h.update(_file_digest(p).encode())
            else:
                h.update(json.dumps(val, sort_keys=True, ensure_ascii=False).encode())
        return h.hexdigest()[:16]

    def ref_hash(self) -> str:
        blob = json.dumps(self.refs, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


_DIGESTS: dict[tuple[str, int, int], str] = {}


def _as_file(val: Any) -> Path | None:
    """``val`` as an existing file, or None. Text inputs (a sentence, a transcript) are strings
    too, and ``stat`` on a 300-character sentence raises ENAMETOOLONG rather than returning
    False, so anything that cannot be a path is treated as content."""
    if not isinstance(val, str) or not val or "\n" in val or "\0" in val:
        return None
    if any(len(part.encode()) > 255 for part in val.split("/")):
        return None
    try:
        p = Path(val)
        return p if p.is_file() else None
    except OSError:
        return None


def _file_digest(p: Path) -> str:
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _DIGESTS:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _DIGESTS[key] = h.hexdigest()
    return _DIGESTS[key]


def pack_dir(capability: str, lang: str) -> Path:
    return paths.eval_dir() / capability / lang


def load_pack(capability: str, lang: str, *, split: str | None = "test",
              limit: int | None = None) -> list[Item]:
    root = pack_dir(capability, lang)
    manifest = root / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"no eval pack at {manifest} (build it with `bench arena pack`)")
    items: list[Item] = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if split and raw.get("split", "test") != split:
            continue
        inputs = {k: _resolve(root, v) for k, v in raw.get("inputs", {}).items()}
        refs = {k: _resolve(root, v) for k, v in raw.get("refs", {}).items()}
        items.append(Item(id=raw["id"], lang=lang, inputs=inputs, refs=refs,
                          group=str(raw.get("group") or raw["id"]),
                          split=raw.get("split", "test"), meta=raw.get("meta", {})))
        if limit and len(items) >= limit:
            break
    return items


def _resolve(root: Path, val: Any) -> Any:
    """Relative file references become absolute; everything else passes through."""
    if not isinstance(val, str) or val.startswith("/") or len(val) > 240 or "\n" in val:
        return val
    try:
        return str((root / val).resolve()) if (root / val).is_file() else val
    except OSError:  # e.g. a reference sentence that merely looks like a name
        return val


# What an item's reference actually is (``meta.evidence``). Reports and audits must not treat
# these as interchangeable gold (docs/evaluation-data-research-2026-10-05.md).
EVIDENCE: dict[str, str] = {
    "human_transcript": "text written or checked by people",
    "human_rating": "a perceptual rating by human listeners/viewers",
    "human_boundary": "time boundaries placed or corrected by people",
    "human_label": "a categorical label given by people (or the corpus's acted/intended class)",
    "source_reference": "the original signal the input was derived from (e.g. the 48 kHz clean)",
    "controlled_alteration": "label known by construction: a defect, offset or degradation "
                             "injected into real media",
    "label_proxy": "a human label of a related quantity standing in for the scored one "
                   "(e.g. emotion categories for perceived emotion similarity)",
    "model_proxy": "derived from a model or heuristic (aligner, ASR, VAD, candidate "
                   "self-report), not gold",
    "unverified": "a reference whose provenance the source does not record — check it before "
                  "treating it as gold",
    "none": "no reference: scored reference-free or not at all",
}

PACK_SOURCE = "pack_source"  # meta key write_pack(source=…) tags rows with


def _check_evidence(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        ev = (row.get("meta") or {}).get("evidence")
        if ev is not None and ev not in EVIDENCE:
            raise ValueError(f"item {row.get('id')!r}: meta.evidence {ev!r} is not one of "
                             f"{sorted(EVIDENCE)}")


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "_"


def write_pack(capability: str, lang: str, rows: list[dict[str, Any]], license_md: str, *,
               source: str | None = None) -> Path:
    """Write ``data/eval/<capability>/<lang>/manifest.jsonl`` and ``LICENSE.md``.

    **Replace** (``source=None``): the manifest becomes exactly ``rows`` and ``LICENSE.md``
    exactly ``license_md``. Used by single-source packs (``fleurs`` → A4, ``spyfamily`` →
    SCENE) and by the per-family merge helpers, which compute the merged rows themselves and
    keep other sources' rows: ``_aphase.write_merged`` (A1–A3, A5–A8), ``_gcommon.merge_pack``
    (G1–G6, ``arena_audit``, ``user_ratings``) and ``e_common.merge_pack`` (E1–E4), all keyed
    by ``meta.source`` with per-source LICENSE sections; ``_fvideo.merge_pack`` (F1–F4,
    ``scene_dub``), keyed by ``meta.pack_source`` with ``LICENSE.d/``.

    **Merge** (``source="<tag>"``): rows are tagged ``meta.pack_source = <tag>``; rows already
    in the pack with the same tag are dropped (rebuilding a source replaces only its own rows),
    rows of other tags are kept, and on an id collision the new row wins. Untagged rows (packs
    written before per-source merging) are dropped with a notice — rebuild their source. Each
    source's licence text lives in ``LICENSE.d/<tag>.md``; ``LICENSE.md`` is their
    concatenation, so a pack mixing differently licensed sources lists every one. Used by
    every B builder, every C builder and the D voice builders (``_dvoice.finish``), whose
    capabilities are fed by several public sources (e.g. C2 from ``wmt24pp``, ``flores_plus``,
    ``bsd``, ``in22_conv`` and ``scene_c2``). ``meta.source`` is left alone: many builders use
    it for per-item provenance (a file, URL or year). To start a pack over, delete its folder.

    ``meta.evidence``, when present, must be a key of :data:`EVIDENCE`.
    """
    _check_evidence(rows)
    root = pack_dir(capability, lang)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.jsonl"
    if source is not None:
        rows, license_md = _merge(root, rows, license_md, source, f"{capability}/{lang}")
    with manifest.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (root / "LICENSE.md").write_text(license_md)
    return root


def _merge(root: Path, rows: list[dict[str, Any]], license_md: str, source: str,
           where: str) -> tuple[list[dict[str, Any]], str]:
    for r in rows:
        r.setdefault("meta", {})[PACK_SOURCE] = source
    new_ids = {r["id"] for r in rows}
    kept: list[dict[str, Any]] = []
    untagged = collided = 0
    manifest = root / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            tag = (raw.get("meta") or {}).get(PACK_SOURCE)
            if tag is None:
                untagged += 1
            elif tag != source:
                if raw.get("id") in new_ids:
                    collided += 1
                else:
                    kept.append(raw)
    if untagged:
        print(f"{where}: dropped {untagged} untagged rows written before per-source merging; "
              "rebuild their sources to keep them")
    if collided:
        print(f"{where}: {collided} rows of other sources had the same ids as {source!r} rows "
              "and were replaced")
    lic_dir = root / "LICENSE.d"
    lic_dir.mkdir(exist_ok=True)
    (lic_dir / f"{_safe(source)}.md").write_text(license_md.strip() + "\n")
    present = {_safe(str((r.get("meta") or {}).get(PACK_SOURCE))) for r in kept + rows}
    texts = []
    for p in sorted(lic_dir.glob("*.md")):
        if p.stem in present:
            texts.append(p.read_text().strip())
        else:
            p.unlink()  # no rows of that source are left in the pack
    return kept + rows, "\n\n".join(texts) + "\n"
