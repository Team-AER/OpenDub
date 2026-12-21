"""Eval-pack builders, one module per data source. Each registers itself with :func:`builder`.

A builder turns downloaded public data (or local sources) into ``data/eval/<ID>/<lang>`` packs::

    @builder("fleurs", capabilities=["A4"], langs=["en", "hi", "ja"], license="CC BY 4.0")
    def fleurs(lang: str, n: int | None = 300, **opts) -> list[Path]: ...

Contract (checked by :func:`contract_problems`, enforced by a test): the first parameter is the
pack language ``lang``; ``n`` (the size limit, builder-defined unit — items, sources, items per
class …; ``None`` = all) is accepted as a keyword; every other parameter has a default, so
``arena pack <name> --lang …`` can call it with nothing else. A builder that declares several
capabilities names the keyword that selects the one it writes (``cap_arg``; detected as
``capability`` when the function has one) so every advertised capability is reachable with
``arena pack <name> --cap <ID>``. Other parameters are reachable with ``--opt key=value``.

Sources download into ``data/eval/_sources/<name>`` and are never committed. Every pack writes a
``LICENSE.md`` naming the source and its terms. Builders must not run models; a builder that
needs model output (e.g. transcripts of an official dub) takes it as a separate, opt-in step.
"""
from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class BuilderArgError(ValueError):
    """The options given to a builder do not fit its signature or capabilities."""


@dataclass
class Builder:
    name: str
    fn: Callable[..., list[Path] | Path]
    capabilities: list[str] = field(default_factory=list)
    langs: list[str] = field(default_factory=list)
    license: str = ""
    description: str = ""
    cap_arg: str | None = None   # keyword selecting the output capability (multi-capability)

    def params(self) -> dict[str, inspect.Parameter]:
        """Keyword options the builder takes (everything after ``lang``)."""
        ps = list(inspect.signature(self.fn).parameters.values())
        return {p.name: p for p in ps[1:]
                if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}

    def takes_any(self) -> bool:
        return any(p.kind == p.VAR_KEYWORD
                   for p in inspect.signature(self.fn).parameters.values())

    def options_help(self) -> str:
        """``n=200, seed=0, capability='D1', …`` — the accepted options and their defaults."""
        out = []
        for p in self.params().values():
            out.append(p.name if p.default is p.empty else f"{p.name}={p.default!r}")
        if self.takes_any():
            out.append("**opts")
        return ", ".join(out) or "(none)"

    def kwargs(self, n: int | None = None, cap: str | None = None,
               opts: dict[str, str] | None = None) -> dict[str, Any]:
        """Keyword arguments for one call from CLI-level ``--n/--cap/--opt`` values.

        ``n`` is passed only when given (the builder's own default applies otherwise);
        ``cap`` must be one of ``capabilities`` and goes to ``cap_arg`` when the builder
        selects among several; ``opts`` values are parsed against the parameter annotation
        (strings stay strings; lists/tuples accept JSON or ``a,b,c``; others accept JSON —
        ``true``, ``0.5``, ``null`` …). Raises :class:`BuilderArgError` with the accepted
        options instead of letting the call fail with a ``TypeError``."""
        params, any_kw = self.params(), self.takes_any()
        out: dict[str, Any] = {}
        for key, raw in (opts or {}).items():
            if key not in params and not any_kw:
                raise BuilderArgError(f"{self.name}: unknown option {key!r}; accepted: "
                                      f"{self.options_help()}")
            out[key] = parse_opt(raw, params[key].annotation if key in params else None)
        if n is not None:
            if "n" in out:
                raise BuilderArgError(f"{self.name}: give the limit once (--n or --opt n=)")
            out["n"] = n
        if cap is not None:
            if cap not in self.capabilities:
                raise BuilderArgError(f"{self.name} builds {', '.join(self.capabilities)}, "
                                      f"not {cap}")
            if self.cap_arg:
                if self.cap_arg in out:
                    raise BuilderArgError(f"{self.name}: --cap and --opt {self.cap_arg}= "
                                          "both given")
                out[self.cap_arg] = cap
        try:
            inspect.signature(self.fn).bind("xx", **out)
        except TypeError as e:
            raise BuilderArgError(f"{self.name}: {e}; accepted: {self.options_help()}") from e
        return out


def parse_opt(raw: str, annotation: Any = None) -> Any:
    """A ``--opt`` value as the builder parameter wants it (see :meth:`Builder.kwargs`)."""
    ann = str(annotation or "").replace(" ", "")
    if ann in ("str", "str|None", "Optional[str]", "<class'str'>"):
        return raw
    try:
        val = json.loads(raw)
    except ValueError:
        val = raw
    if isinstance(val, str) and ("list[" in ann or "tuple[" in ann):
        return [parse_opt(v.strip(), ann.split("[", 1)[1].split(",")[0].split("]")[0])
                for v in val.split(",") if v.strip()]
    return val


def contract_problems(b: Builder) -> list[str]:
    """Why ``b`` cannot be driven by ``arena pack`` (empty when it satisfies the contract)."""
    ps = list(inspect.signature(b.fn).parameters.values())
    probs = []
    if not ps or ps[0].name != "lang" or ps[0].kind not in (
            ps[0].POSITIONAL_ONLY, ps[0].POSITIONAL_OR_KEYWORD):
        probs.append("first parameter must be the positional `lang`")
    params = b.params()
    if "n" not in params and not b.takes_any():
        probs.append("does not accept the `n` limit")
    for p in params.values():
        if p.default is p.empty:
            probs.append(f"option {p.name!r} has no default")
    if len(b.capabilities) > 1 and not b.cap_arg:
        probs.append(f"declares {b.capabilities} but no cap_arg selects among them")
    if b.cap_arg and b.cap_arg not in params and not b.takes_any():
        probs.append(f"cap_arg {b.cap_arg!r} is not a parameter")
    return probs


BUILDERS: dict[str, Builder] = {}


def builder(name: str, *, capabilities: list[str], langs: list[str] | None = None,
            license: str = "", description: str = "", cap_arg: str | None = None):
    """Register a builder. ``cap_arg``: the keyword that selects which of several declared
    ``capabilities`` a call writes; defaults to ``capability`` when the builder declares more
    than one and has that parameter. (Single-capability builders get none: their
    ``capability`` parameter, if any, may mean something else, e.g. the *source* capability
    of ``e1-arena-takes``.)"""
    def wrap(fn):
        if name in BUILDERS:
            raise ValueError(f"duplicate builder {name!r}")
        arg = cap_arg
        if arg is None and len(capabilities) > 1 and \
                "capability" in inspect.signature(fn).parameters:
            arg = "capability"
        BUILDERS[name] = Builder(name, fn, capabilities, langs or [], license,
                                 description or (fn.__doc__ or "").strip().split("\n")[0], arg)
        return fn
    return wrap


def _load_all() -> None:
    for mod in pkgutil.iter_modules(__path__):
        if not mod.name.startswith("_"):
            importlib.import_module(f"{__name__}.{mod.name}")


_load_all()
