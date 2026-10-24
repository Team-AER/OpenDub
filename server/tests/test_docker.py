"""The Docker images install torch from docker/torch-requirements.txt as a shared layer, then the
server's locked deps (and IndexTTS's) on top. The torch pins must equal server/uv.lock, or the
server layer would fail on the image's torch constraint; IndexTTS must leave them to that layer."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line):
            pins[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return pins


def test_torch_layer_pins_match_the_lock():
    with (ROOT / "server" / "uv.lock").open("rb") as f:
        lock = {p["name"]: p["version"] for p in tomllib.load(f)["package"]}
    pins = _pins(ROOT / "docker" / "torch-requirements.txt")
    assert {"torch", "torchaudio", "torchcodec"} <= set(pins)
    stale = {name: (pin, lock.get(name)) for name, pin in pins.items() if lock.get(name) != pin}
    assert not stale, f"run docker/update-pins.sh (pin, lock): {stale}"


def test_indextts_layer_leaves_torch_to_the_base():
    torch_layer = _pins(ROOT / "docker" / "torch-requirements.txt")
    indextts = _pins(ROOT / "docker" / "indextts-requirements.txt")
    assert "transformers" in indextts
    assert not set(torch_layer) & set(indextts)
