"""A7 worker: WeSpeaker model zoo (Apache-2.0 code; weights follow their training data's licence:
VoxCeleb → CC BY 4.0, VoxBlink2 → CC BY-NC-SA 4.0).

A checkpoint is a directory with ``avg_model.pt`` + ``config.yaml`` (``model``, ``model_args``,
``dataset_args``): an HF repo (Wespeaker/wespeaker-voxceleb-resnet293-LM, -campplus-LM,
-ecapa-tdnn512-LM; VoxBlink2 SimAM-ResNets from third-party mirrors because the official
Wespeaker/wespeaker-voxlink2-samresnet34_ft repo is empty) downloaded at a pinned revision with
only those two files, or a local directory.

Why not the ``wespeaker`` Python API: ``import wespeaker`` is broken on torchaudio ≥2.9 (package
``__init__`` → CLI → ``wespeaker.frontend`` → s3prl → ``torchaudio.set_audio_backend``),
``wespeaker.load_model_local`` does not exist at the pinned commit 9fecd6cb, and
``Speaker.extract_embedding(path)`` reads audio with ``torchaudio.load`` (torchcodec on 2.11). So,
like the G2 judge (workers/judge_speaker_sim.py, ``_wespeaker``), the env installs wespeaker
``--no-deps``, this worker imports only ``wespeaker.models.<family>`` (torch-only modules) without
running the package ``__init__``, and mirrors ``Speaker.extract_embedding_from_pcm``: int16-scale
PCM (``torchaudio.load(normalize=False)``), 80-bin Kaldi fbank 25/10 ms hamming, no dither, CMN,
no VAD, ``outputs[-1]`` for tuple outputs (ECAPA returns ``(frames, emb)``), first batch row.
fbank-frontend families only (every candidate here). The helpers below duplicate the judge's on
purpose (an ``a*_`` worker may not import ``judge_*`` modules; see a7_common's docstring).

params: model (HF repo id or local dir), revision (defaults to the pin below for known repos),
sha256 (of avg_model.pt; defaults to the pin, ``null`` skips), device.
"""
from __future__ import annotations

import sys
from pathlib import Path

from _sdk import serve
from a7_common import SR, check_sha256, device_of, load_mono, local_dir, score_item, torch_load

WESPEAKER_COMMIT = "9fecd6cb4f47475d01761d87c826298dff4ef18c"  # bench/envs/a7_wespeaker.yaml
FILES = ["avg_model.pt", "config.yaml"]
# HF repo -> (revision = main on 2026-10-12, sha256 of avg_model.pt from the HF LFS pointer).
# State-dict keys/shapes of each were checked against the class built from its config.yaml.
PINNED = {
    "Wespeaker/wespeaker-voxceleb-resnet293-LM": (
        "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83",
        "e7b8447ea84345e26432461b4dda224d1af34a3985a438268e0dfbbde059b1ce"),
    "Wespeaker/wespeaker-voxceleb-campplus-LM": (
        "c5e01c6fcffcce160861e7e79782828320192b5c",
        "3ced11d16c68ee4d1b9b8aea2494f56516d7cc07782d451fb437480ad00a6ac7"),
    "Wespeaker/wespeaker-ecapa-tdnn512-LM": (
        "a2f3dcb1c8702caccc7a55ceb57f5e8d1842112b",
        "c4c3cdaae5aba872ea888c904f5f4fd9fa41651ec072b1ebf40d611eb93e8d3e"),
    # voxblink2_samresnet34_ft (VoxBlink2 pretrain + VoxCeleb2 fine-tune); byte-identical
    # avg_model.pt in bzikst/voxblink2_samresnet34_ft (b68394c1, uploaded independently)
    "gaunernst/wespeaker-voxblink2-samresnet34-ft": (
        "0bfae5ffe2cc3e29379bb0f07511bac878b8c25b",
        "f95981b3b381cfd9fae7926d915b24dae5a5321fa4cc21e384f4cb94aff15dbb"),
    # voxblink2_samresnet100_ft
    "bzikst/voxblink2_samresnet100_ft": (
        "c6d82a1706f3b6ca214a41dcbdf8d35012e741b6",
        "5aeee438ca23c0ca6e341bab6c6bf7f465497e1dc323bb1bc1074d6a0c778b11"),
}
# wespeaker.models.speaker_model.get_speaker_model (commit 9fecd6cb) by name prefix, first match
# wins. Only fbank-frontend families whose modules import nothing but torch; None = refused
# (ReDimNet2 imports wespeaker.frontend → s3prl; whisper/W2V-BERT need their own frontends).
FAMILIES = (("ReDimNet2", None), ("XVEC", "tdnn"), ("ECAPA_TDNN", "ecapa_tdnn"),
            ("ResNet", "resnet"), ("REPVGG", "repvgg"), ("CAMPPlus", "campplus"),
            ("ERes2Net", "eres2net"), ("Res2Net", "res2net"), ("Gemini", "gemini_dfresnet"),
            ("ReDimNet", "redimnet"), ("SimAM_ResNet", "samresnet"))


def wespeaker_module(model_name: str) -> str:
    """The ``wespeaker.models`` submodule defining ``model_name`` (ECAPA_TDNN_GLOB_c512 →
    ecapa_tdnn, CAMPPlus → campplus, SimAM_ResNet34_ASP → samresnet …)."""
    for prefix, module in FAMILIES:
        if model_name.startswith(prefix):
            if module:
                return module
            break
    raise ValueError(f"WeSpeaker model {model_name!r} is not supported here (fbank families: "
                     + ", ".join(p for p, m in FAMILIES if m) + ")")


def import_wespeaker_models() -> None:
    """Make ``wespeaker.models.*`` importable without executing ``wespeaker/__init__.py``:
    register a bare package module whose ``__path__`` is the installed package directory."""
    import importlib.util
    import types

    if "wespeaker" in sys.modules:
        return
    spec = importlib.util.find_spec("wespeaker")  # top-level name: locates, does not execute
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("wespeaker is not installed (see bench/envs/a7_wespeaker.yaml)")
    pkg = types.ModuleType("wespeaker")
    pkg.__path__ = list(spec.submodule_search_locations)
    pkg.__package__ = "wespeaker"
    sys.modules["wespeaker"] = pkg


def source(params: dict) -> dict:
    """{model, revision, sha256, local} for params (pins apply only to the pinned repos)."""
    model = params.get("model")
    if not model:
        raise ValueError("a7_wespeaker needs params.model (HF repo id or local dir)")
    rev, sha = PINNED.get(model, (None, None))
    return {"model": model, "revision": params.get("revision", rev),
            "sha256": params.get("sha256", sha), "local": local_dir(model) is not None}


def checkpoint_dir(src: dict) -> Path:
    local = local_dir(src["model"])
    if local is not None:
        return local
    if "/" not in src["model"]:
        raise ValueError(f"{src['model']!r} is neither a local dir nor an HF repo id "
                         "(wespeaker.load_model names need modelscope.cn; not supported)")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(src["model"], revision=src["revision"], allow_patterns=FILES))


def build_model(ckpt: Path, device: str):
    """The embedding model from ``config.yaml`` with ``avg_model.pt`` loaded; returns
    (model, cfg). projection.* (the training classifier head) is dropped; any other missing
    tensor is an error."""
    import importlib

    import yaml

    cfg = yaml.safe_load((ckpt / "config.yaml").read_text())
    frontend = (cfg.get("dataset_args") or {}).get("frontend", "fbank")
    if frontend != "fbank":
        raise RuntimeError(f"{ckpt}: frontend {frontend!r} is not supported (fbank models only)")
    import_wespeaker_models()
    module = importlib.import_module(f"wespeaker.models.{wespeaker_module(cfg['model'])}")
    model = getattr(module, cfg["model"])(**cfg["model_args"])
    state = torch_load(ckpt / "avg_model.pt", "a7_wespeaker")
    state = state.get("state_dict", state)
    missing, unexpected = model.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith("projection.")}, strict=False)
    if missing:
        raise RuntimeError(f"{ckpt}: checkpoint lacks {len(missing)} {cfg['model']} tensors, "
                           f"e.g. {missing[:3]}")
    if unexpected:
        print(f"[a7_wespeaker] ignoring {len(unexpected)} unexpected tensors, e.g. "
              f"{unexpected[:3]}", file=sys.stderr)
    return model.to(device).eval(), cfg


def make_embed(model, cfg: dict, device: str):
    import torch
    from torchaudio.compliance import kaldi

    fbank = (cfg.get("dataset_args") or {}).get("fbank_args") or {}
    n_mels = int(fbank.get("num_mel_bins", 80))

    def embed(path: str):
        pcm = torch.from_numpy(load_mono(path, SR)).unsqueeze(0) * (1 << 15)
        feat = kaldi.fbank(pcm, num_mel_bins=n_mels, frame_length=25, frame_shift=10,
                           sample_frequency=SR, window_type="hamming")
        feat = (feat - feat.mean(dim=0)).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(feat)
        out = out[-1] if isinstance(out, tuple) else out
        return out[0].float().cpu().numpy()
    return embed


def load(params: dict, lang: str):
    src = source(params)
    ckpt = checkpoint_dir(src)
    check_sha256(ckpt / "avg_model.pt", src["sha256"])
    device = device_of(params)
    model, cfg = build_model(ckpt, device)
    return {"embed": make_embed(model, cfg, device), "params": params, "device": device,
            "ident": {"model": src["model"], "revision": src["revision"], "arch": cfg["model"],
                      "sha256_checked": bool(src["sha256"]), "wespeaker": WESPEAKER_COMMIT}}


def run(state: dict, item: dict, out: Path) -> dict:
    return score_item(state["embed"], item, out, state["params"])


def describe(state: dict) -> dict:
    return {**state["ident"], "device": state["device"]}


if __name__ == "__main__":
    serve(load, run, describe)
