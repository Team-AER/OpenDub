"""Validated manifests and portable input/output contracts for benchmark workers."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / "data/benchmarks/suite.yaml"
PATH_KEYS = {"audio", "video", "image", "background", "vocals", "speaker_reference",
             "segment_reference", "reference_audio", "reference_video", "dialogue", "singing"}
TASKS = {"asr", "text", "translation", "tts", "separation", "diarization", "detection", "alignment",
         "classification", "regression", "verification", "enhancement", "ocr", "boundary",
         "lipsync", "video", "watermark", "pipeline"}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Category(StrictModel):
    task: str
    primary_metrics: list[str]
    datasets: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def valid_task(self):
        if self.task not in TASKS:
            raise ValueError(f"unknown task: {self.task}")
        if not self.primary_metrics:
            raise ValueError("a category needs primary_metrics")
        return self


class ModelSpec(StrictModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    name: str
    category: str
    adapter: Literal["provider", "faster_whisper", "hf_asr", "pyannote", "command",
                     "qwen_asr", "qwen_aligner", "qwen_tts", "whisperx",
                     "baseline", "pipeline", "recipe"] = "command"
    python: str | None = None
    provider: str | None = None
    runtime: Literal["local", "hosted"] = "local"
    revision: str = "unresolved"
    options: dict[str, Any] = Field(default_factory=dict)
    # An argv array, never a shell command. Tokens {request}, {output}, {workdir} are expanded.
    command: list[str] = Field(default_factory=list)
    cwd: str | None = None
    languages: list[str] = Field(default_factory=list)
    language_role: Literal["source", "target", "both"] = "source"
    baseline: bool = False
    notes: str = ""


class DatasetSpec(StrictModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    category: str
    path: str
    revision: str
    split: str = "test"
    license: str
    source: str


class Suite(StrictModel):
    version: Literal[1] = 1
    seed: int = 20261013
    categories: dict[str, Category]
    models: list[ModelSpec]
    datasets: list[DatasetSpec] = Field(default_factory=list)
    # Only exact hostnames explicitly listed here may supplement loopback inference endpoints.
    self_hosted_hosts: list[str] = Field(default_factory=list)
    scoring: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique_and_known(self):
        for label, entries in [("model", self.models), ("dataset", self.datasets)]:
            ids = [x.id for x in entries]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {label} IDs")
            for item in entries:
                if item.category not in self.categories:
                    raise ValueError(f"{label} {item.id}: unknown category {item.category}")
        return self


class Example(StrictModel):
    id: str
    source_lang: str = "und"
    target_lang: str = "und"
    group: str = ""  # speaker/recording ID for clustered uncertainty estimates
    tags: list[str] = Field(default_factory=list)
    inputs: dict[str, Any]
    references: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def finite_and_intervals(self):
        def check(value):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("non-finite example value")
            if isinstance(value, dict):
                if "start" in value and "end" in value:
                    if not 0 <= value["start"] < value["end"]:
                        raise ValueError("intervals require 0 <= start < end")
                for child in value.values():
                    check(child)
            elif isinstance(value, list):
                for child in value:
                    check(child)
        check(self.inputs)
        check(self.references)
        return self


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def load_suite(path: Path) -> Suite:
    return Suite.model_validate(yaml.safe_load(path.read_text()))


def resolve_env(value: Any) -> Any:
    """Expand whole-value secret references in workers, never in persisted manifests."""
    if isinstance(value, str) and re.fullmatch(r"\$\{[A-Z_][A-Z0-9_]*\}", value):
        key = value[2:-1]
        if not os.environ.get(key):
            raise ValueError(f"required environment variable is unset: {key}")
        return os.environ[key]
    if isinstance(value, dict):
        return {k: resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_env(v) for v in value]
    return value


def assert_local_options(value: Any, allowed_hosts: list[str]) -> None:
    """Reject remote inference URLs, including auxiliary judges/transliteration endpoints."""
    if isinstance(value, dict):
        for key, child in value.items():
            if (key.endswith("url") or key.endswith("endpoint")) and child:
                url = urlsplit(str(child))
                host = (url.hostname or "").lower()
                try:
                    loopback = ipaddress.ip_address(host).is_loopback
                except ValueError:
                    loopback = host == "localhost"
                if url.scheme not in ("http", "https") or url.username or url.password:
                    raise ValueError(f"invalid inference endpoint in {key}")
                if not loopback and host not in allowed_hosts:
                    raise ValueError(f"hosted inference is excluded: {host}")
            assert_local_options(child, allowed_hosts)
    elif isinstance(value, list):
        for child in value:
            assert_local_options(child, allowed_hosts)


def supports(model: ModelSpec, example: Example) -> bool:
    if not model.languages:  # unknown coverage is recorded, not invented
        return True
    langs = {example.source_lang} if model.language_role == "source" else {example.target_lang}
    if model.language_role == "both":
        langs.add(example.source_lang)
    return langs <= set(model.languages)
