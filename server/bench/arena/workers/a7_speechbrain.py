"""A7 worker: SpeechBrain ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb; Apache-2.0 code,
VoxCeleb-trained weights) — the encoder OpenDub's quality stage loads today.

SpeechBrain 1.1.1 on torch/torchaudio 2.11 (1.0.x calls the removed
``torchaudio.list_audio_backends`` at import). The repo files the hyperparams need are fetched
with ``huggingface_hub.snapshot_download`` at a pinned revision (``allow_patterns``), then
``EncoderClassifier.from_hparams`` runs on that local directory with network disabled and
``pretrained_path`` pointed at it (the card's hyperparams.yaml otherwise makes the Pretrainer
fetch ``speechbrain/spkrec-ecapa-voxceleb/*.ckpt`` from the Hub at whatever revision is
current). ``savedir=None``: files are read in place, no symlink farm to go stale.
Audio: 16 kHz mono float decoded with soundfile (a7_common.load_mono; ``load_audio`` would go
through torchaudio I/O), then ``encode_batch`` (Fbank → sentence mean norm → ECAPA, 192-dim).

params: model (HF repo id or local dir), revision (defaults to the pin for the default repo),
sha256 (of embedding_model.ckpt; defaults to the pin, ``null`` skips), device.
"""
from __future__ import annotations

import re
from pathlib import Path

from _sdk import serve
from a7_common import SR, check_sha256, device_of, load_mono, local_dir, score_item

SB_ID = "speechbrain/spkrec-ecapa-voxceleb"
SB_REV = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"  # HF main of SB_ID, 2025-02-18
SB_SHA256 = "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"  # embedding_model
# everything hyperparams.yaml's pretrainer loads (classifier + label encoder included: the
# Pretrainer refuses to load with any of its paths missing)
FILES = ["hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt",
         "label_encoder.txt"]


def source(params: dict) -> dict:
    model = params.get("model", SB_ID)
    pinned = (SB_REV, SB_SHA256) if model == SB_ID else (None, None)
    return {"model": model, "revision": params.get("revision", pinned[0]),
            "sha256": params.get("sha256", pinned[1])}


def model_dir(src: dict) -> Path:
    local = local_dir(src["model"])
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(src["model"], revision=src["revision"], allow_patterns=FILES))


def load(params: dict, lang: str):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig

    src = source(params)
    root = model_dir(src)
    check_sha256(root / "embedding_model.ckpt", src["sha256"])
    hp = (root / "hyperparams.yaml").read_text()
    overrides = {}
    if re.search(r"^pretrained_path:", hp, re.MULTILINE):
        overrides["pretrained_path"] = str(root)
    device = device_of(params)
    enc = EncoderClassifier.from_hparams(source=str(root), savedir=None, overrides=overrides,
                                         fetch_config=FetchConfig(allow_network=False),
                                         run_opts={"device": device})
    enc.eval()

    def embed(path: str):
        wav = torch.from_numpy(load_mono(path, SR)).unsqueeze(0)
        with torch.inference_mode():
            return enc.encode_batch(wav).flatten().float().cpu().numpy()

    return {"embed": embed, "params": params, "device": device,
            "ident": {k: v for k, v in src.items() if v is not None and k != "sha256"}
            | {"sha256_checked": bool(src["sha256"])}}


def run(state: dict, item: dict, out: Path) -> dict:
    return score_item(state["embed"], item, out, state["params"])


def describe(state: dict) -> dict:
    return {**state["ident"], "device": state["device"]}


if __name__ == "__main__":
    serve(load, run, describe)
