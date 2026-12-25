"""A7 worker: 3D-Speaker (Alibaba DAMO; Apache-2.0) ERes2NetV2 / CAM++ speaker embeddings.

No ModelScope pipeline: it needs the full modelscope[audio] stack and downloads from the default
modelscope.cn endpoint, which times out from outside China (modelscope_hub falls back from .cn to
.ai only on "not found", not on a timeout). Instead, like the G2 judge's ERes2NetV2 path
(workers/judge_speaker_sim.py) and 3D-Speaker's own ``speakerlab/bin/infer_sv.py`` (commit
065629c3): ``modelscope.hub.snapshot_download`` with an explicit ``endpoint`` (param →
``$MODELSCOPE_ENDPOINT`` → https://www.modelscope.ai), a pinned revision and ``allow_patterns``
(checkpoint + configuration.json), sha256 check, then the model class from the 3D-Speaker repo
(``repo``, default ~/.opendub/src/3D-Speaker) built with infer_sv.py's args and loaded strictly.
Features: 16 kHz mono float PCM in [-1, 1] (infer_sv.py's ``torchaudio.load``; decoded here with
soundfile), ``speakerlab.process.processor.FBank(80, mean_nor=True)`` (Kaldi fbank, no dither,
CMN), embedding = model(feat)[0].

params: model (a ``MODELS`` id, or a local dir with ``arch`` naming the MODELS entry), endpoint,
revision (defaults to the pinned .ai commit when the endpoint is modelscope.ai), sha256 (default
the pinned file's; ``null`` skips), repo, device.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from _sdk import serve
from a7_common import SR, check_sha256, device_of, load_mono, local_dir, score_item, torch_load

MODELSCOPE_AI = "https://www.modelscope.ai"
REPO_DEFAULT = "~/.opendub/src/3D-Speaker"  # bench/envs/a7_3dspeaker.yaml, commit 065629c3
# Per model: the class + args of infer_sv.py's `supports` table (commit 065629c3), the checkpoint
# file, the www.modelscope.ai master commit (the .ai mirror has no tags; the .cn site tags this
# content v1.0.1 / v1.0.2) and that file's sha256 from the .ai file listing (2026-10-12). Each
# configuration.json at that commit matches the args; the checkpoints' state-dict keys/shapes
# match the classes exactly (checked from the checkpoint headers).
MODELS = {
    "iic/speech_eres2netv2_sv_zh-cn_16k-common": {
        "cls": ("speakerlab.models.eres2net.ERes2NetV2", "ERes2NetV2"),
        "args": {"feat_dim": 80, "embedding_size": 192, "baseWidth": 26, "scale": 2,
                 "expansion": 2},
        "checkpoint": "pretrained_eres2netv2.ckpt",
        "revision": "1f6d49f5447e02386f9253c562936f3e00fb278f",
        "sha256": "0eb4057106b2573dd7b132cf0c36273ab29afd192c1610f80baa9c556dbb963c",
    },
    "iic/speech_campplus_sv_en_voxceleb_16k": {
        "cls": ("speakerlab.models.campplus.DTDNN", "CAMPPlus"),
        "args": {"feat_dim": 80, "embedding_size": 512},
        "checkpoint": "campplus_voxceleb.bin",
        "revision": "18cc3893905ac77516aa9b22056c9bfe980e9536",
        "sha256": "5b1a88b6f8d85826fabef804779c3372b42f3af21457fa48bd5c097c0686b2de",
    },
}
# configuration.json model_config key -> constructor arg it must equal
CONFIG_KEYS = {"embed_dim": "embedding_size", "emb_size": "embedding_size",
               "fbank_dim": "feat_dim", "feat_dim": "feat_dim", "baseWidth": "baseWidth",
               "scale": "scale", "expansion": "expansion"}


def modelscope_source(params: dict, environ=os.environ) -> dict:
    """{model, arch, endpoint, revision, sha256, local}: where the checkpoint comes from."""
    model = params.get("model")
    if not model:
        raise ValueError("a7_3dspeaker needs params.model (" + ", ".join(MODELS) + ")")
    local = local_dir(model) is not None
    arch = params.get("arch", model)
    if arch not in MODELS:
        raise ValueError(f"unknown 3D-Speaker model {arch!r} (set arch to one of "
                         + ", ".join(MODELS) + ")")
    spec = MODELS[arch]
    endpoint = (params.get("endpoint") or environ.get("MODELSCOPE_ENDPOINT")
                or MODELSCOPE_AI).rstrip("/")
    # the pinned commit is a www.modelscope.ai commit id, not a ref on other endpoints
    pinned = spec["revision"] if endpoint == MODELSCOPE_AI and not local else None
    return {"model": model, "arch": arch, "endpoint": None if local else endpoint,
            "revision": params.get("revision", pinned),
            "sha256": params.get("sha256", spec["sha256"]), "local": local}


def checkpoint_dir(src: dict) -> Path:
    if src["local"]:
        return local_dir(src["model"])
    from modelscope.hub.snapshot_download import snapshot_download

    ckpt = MODELS[src["arch"]]["checkpoint"]
    return Path(snapshot_download(src["model"], revision=src["revision"],
                                  endpoint=src["endpoint"],
                                  allow_patterns=[ckpt, "configuration.json"]))


def check_configuration(ckpt_dir: Path, arch: str) -> None:
    """Refuse a configuration.json (when present) that disagrees with the args we construct."""
    import json

    path = ckpt_dir / "configuration.json"
    if not path.exists():
        return
    model = json.loads(path.read_text()).get("model") or {}
    spec = MODELS[arch]
    if model.get("pretrained_model") not in (None, spec["checkpoint"]):
        raise RuntimeError(f"{path}: pretrained_model {model['pretrained_model']!r} != "
                           f"{spec['checkpoint']!r}")
    for key, value in (model.get("model_config") or {}).items():
        arg = CONFIG_KEYS.get(key)
        if arg in spec["args"] and spec["args"][arg] != value:
            raise RuntimeError(f"{path}: model_config.{key}={value!r} but {arch} is built with "
                               f"{arg}={spec['args'][arg]!r}")


def load(params: dict, lang: str):
    import importlib

    import torch

    repo = Path(os.path.expanduser(params.get("repo", REPO_DEFAULT)))
    if not (repo / "speakerlab").is_dir():
        raise RuntimeError(f"3D-Speaker repo not found at {repo} (see bench/envs/a7_3dspeaker.yaml)")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from speakerlab.process.processor import FBank

    src = modelscope_source(params)
    spec = MODELS[src["arch"]]
    ckpt_dir = checkpoint_dir(src)
    check_configuration(ckpt_dir, src["arch"])
    check_sha256(ckpt_dir / spec["checkpoint"], src["sha256"])
    module, name = spec["cls"]
    model = getattr(importlib.import_module(module), name)(**spec["args"])
    model.load_state_dict(torch_load(ckpt_dir / spec["checkpoint"], "a7_3dspeaker"))  # strict
    device = device_of(params)
    model = model.to(device).eval()
    fbank = FBank(80, sample_rate=SR, mean_nor=True)

    def embed(path: str):
        wav = torch.from_numpy(load_mono(path, SR)).unsqueeze(0)  # (1, T) like infer_sv.py
        feat = fbank(wav).unsqueeze(0).to(device)
        with torch.inference_mode():
            return model(feat)[0].float().cpu().numpy()

    ident = {k: v for k, v in src.items() if v is not None and k not in ("local", "sha256")}
    return {"embed": embed, "params": params, "device": device,
            "ident": {**ident, "class": name, "sha256_checked": bool(src["sha256"])}}


def run(state: dict, item: dict, out: Path) -> dict:
    return score_item(state["embed"], item, out, state["params"])


def describe(state: dict) -> dict:
    return {**state["ident"], "device": state["device"]}


if __name__ == "__main__":
    serve(load, run, describe)
