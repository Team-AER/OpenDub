"""Declarative local SDK bridge for research models with incompatible environments.

Recipes call installed Python APIs without eval/exec. They are executable configuration and must
come from the benchmark operator, not datasets or model-generated text. `command` remains useful
for upstream repositories that already export the JSONL worker protocol.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any


def lookup(path: str, scope: dict) -> Any:
    value = scope
    for part in path.split("."):
        if isinstance(value, dict):
            value = value[part]
        elif isinstance(value, (list, tuple)):
            value = value[int(part)]
        else:
            value = getattr(value, part)
    return value


def resolve(value: Any, scope: dict) -> Any:
    if isinstance(value, str) and value.startswith("$"):
        return lookup(value[1:], scope)
    if isinstance(value, dict):
        return {k: resolve(v, scope) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, scope) for v in value]
    return value


def import_callable(name: str):
    module, separator, attrs = name.partition(":")
    if not separator or not attrs:
        raise ValueError("recipe call must be 'module:callable' or '$state.object.method'")
    value = importlib.import_module(module)
    for part in attrs.split("."):
        value = getattr(value, part)
    return value


class Recipe:
    def __init__(self, options: dict):
        self.options = options
        self.state: dict[str, Any] = {}
        self._steps(options.get("setup", []), {"state": self.state})

    def _steps(self, steps: list[dict], scope: dict) -> None:
        for step in steps:
            call = step["call"]
            function = resolve(call, scope) if call.startswith("$") else import_callable(call)
            if not callable(function):
                raise ValueError(f"recipe step is not callable: {call}")
            args = resolve(step.get("args", []), scope)
            kwargs = resolve(step.get("kwargs", {}), scope)
            value = function(*args, **kwargs)
            if step.get("save"):
                self.state[step["save"]] = value

    def predict(self, example: dict, directory: Path) -> dict:
        scope = {"state": self.state, "example": example, "inputs": example["inputs"],
                 "directory": str(directory)}
        self._steps(self.options["predict"], scope)
        result = resolve(self.options["output"], scope)
        if not isinstance(result, dict):
            raise ValueError("recipe output must be a prediction object")
        return result


def write_audio(directory: str, samples, sample_rate: int, name: str = "generated.wav") -> str:
    import numpy as np
    import soundfile as sf

    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    samples = np.asarray(samples).squeeze()
    if samples.ndim == 2 and samples.shape[0] <= 2:
        samples = samples.T
    path = Path(directory) / Path(name).name
    sf.write(path, samples, int(sample_rate))
    return str(path)


def project_rows(rows, fields: dict[str, str]) -> list[dict]:
    """Normalize a list of upstream objects/records into words, spans or speaker turns."""
    return [{key: lookup(path, {"row": row}) for key, path in fields.items()} for row in rows]


def cosine(a, b) -> float:
    import numpy as np

    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value).reshape(-1)
    a, b = array(a), array(b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if not norm:
        raise ValueError("empty/zero speaker embedding")
    return float(np.dot(a, b) / norm)
