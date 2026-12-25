"""Judge worker: speaker similarity (cosine of speaker embeddings) between an output and a reference.

item.inputs: {audio, ref_audio}; ``ref_audio`` may be a list (a reference set: the embeddings
are L2-normalised and averaged). Payload: ``{"metrics": {"sim_<encoder>": cos}, "score": cos}``.
``score`` is the uniform prediction the G2 meta-evaluation ranks by.

params: encoder (below), device, plus per-encoder options:

- ``wavlm-sv``: microsoft/wavlm-base-plus-sv (transformers WavLMForXVector, 16 kHz; the card's
  same-speaker threshold is 0.86). ``model`` overrides the repo id.
- ``eres2netv2``: 3D-Speaker ERes2NetV2 (ModelScope iic/speech_eres2netv2_sv_zh-cn_16k-common,
  checkpoint pretrained_eres2netv2.ckpt, 80-dim FBank with mean norm, 192-dim embedding). Needs
  the 3D-Speaker repo (``repo``, default ~/.opendub/src/3D-Speaker) for ``speakerlab``.
  ``hub: hf`` (default) downloads the checkpoint from a Hugging Face mirror (``model``, default
  bandad/eres2netv2_pretrained, at a pinned ``revision``); modelscope.cn times out from outside
  China and modelscope's .cn→.ai fallback only triggers on "not found", not on a timeout.
  ``hub: ms`` (opt-in) uses ModelScope: ``model`` default the iic id, ``endpoint`` default
  $MODELSCOPE_ENDPOINT else https://www.modelscope.ai, ``revision`` default the pinned .ai commit
  (the .ai mirror has only ``master``, none of the .cn tags such as v1.0.1). ``model`` may also be
  a local directory. Either way the default checkpoint must match ``sha256`` (the official
  ModelScope file's; ``sha256: null`` skips the check).
- ``redimnet2``: torch.hub PalabraAI/redimnet2 (``model_name`` b0–b6, ``train_type`` ptn|lm|dis,
  ``dataset`` vox2 | vb2+vox2_v0 | vb2+vox2+cnc2_v0, ``hub_ref`` = pinned commit). 16 kHz raw
  waveform (batch, samples) in, (batch, dim) out.
- ``ecapa``: speechbrain/spkrec-ecapa-voxceleb (EncoderClassifier, 16 kHz, 192-dim), the encoder
  OpenDub's pipeline already names (app/pipeline/quality.py). Needs speechbrain ≥1.1 on
  torchaudio ≥2.9 (1.0.x calls the removed ``torchaudio.list_audio_backends`` at import).
- ``wespeaker-resnet293``: WeSpeaker ResNet293-LM (``model`` = local dir or HF repo with
  avg_model.pt + config.yaml, ``revision``). ``import wespeaker`` is broken on torchaudio ≥2.9
  (its ``__init__`` → CLI → s3prl frontend → ``torchaudio.set_audio_backend`` /
  ``torchaudio.sox_effects``, plus onnxruntime for diarization), so the model class is imported
  from ``wespeaker.models`` without running the package ``__init__`` and
  ``Speaker.extract_embedding_from_pcm`` is mirrored: int16-scale PCM, 80-bin Kaldi fbank
  (25/10 ms, hamming), CMN, no VAD, ``outputs[-1]``. fbank-frontend model families only.
- ``resemblyzer``: GE2E d-vector (Resemblyzer VoiceEncoder), the hobby-pipeline floor.

Every encoder here takes 16 kHz; audio is resampled by ``judge_audio.load_mono``. Reference
embeddings are cached per path within the job.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from _sdk import serve
from judge_audio import RefCache, as_list, cosine, device_of, load_mono, mean_embedding

SR = 16000
ENCODERS = ("wavlm-sv", "eres2netv2", "redimnet2", "ecapa", "wespeaker-resnet293", "resemblyzer")
REDIMNET2_REF = "c5bbe0b76e37df698c403f8844e41304ceab6307"  # PalabraAI/redimnet2 main, 2026-08-28
ERES2NETV2_ID = "iic/speech_eres2netv2_sv_zh-cn_16k-common"
ERES2NETV2_CKPT = "pretrained_eres2netv2.ckpt"
# sha256 of ERES2NETV2_CKPT as published by ModelScope (www.modelscope.ai file listing, 2026-10-12)
ERES2NETV2_SHA256 = "0eb4057106b2573dd7b132cf0c36273ab29afd192c1610f80baa9c556dbb963c"
# Third-party HF mirror holding exactly that file (same size and LFS sha256), main on 2026-10-12
ERES2NETV2_HF = "bandad/eres2netv2_pretrained"
ERES2NETV2_HF_REV = "3083314ad9ed06e2ecbe3d1f81a7a136c2f4d64a"
MODELSCOPE_AI = "https://www.modelscope.ai"
# modelscope.ai master of ERES2NETV2_ID (only commit, 2025-03-10); configuration.json there matches
# the model args below. The .cn site tags this content v1.0.1/v1.0.2 (3D-Speaker infer_sv.py).
ERES2NETV2_REV = "1f6d49f5447e02386f9253c562936f3e00fb278f"
WESPEAKER_ID = "Wespeaker/wespeaker-voxceleb-resnet293-LM"
WESPEAKER_REV = "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83"  # HF main of WESPEAKER_ID, 2024-05-06
# wespeaker.models.speaker_model.get_speaker_model (commit 9fecd6cb) by name prefix, first match
# wins. Only fbank-frontend families whose modules import nothing but torch; None = refused
# (ReDimNet2 imports wespeaker.frontend → s3prl).
WESPEAKER_FAMILIES = (("ReDimNet2", None), ("XVEC", "tdnn"), ("ECAPA_TDNN", "ecapa_tdnn"),
                      ("ResNet", "resnet"), ("REPVGG", "repvgg"), ("CAMPPlus", "campplus"),
                      ("ERes2Net", "eres2net"), ("Res2Net", "res2net"),
                      ("Gemini", "gemini_dfresnet"), ("ReDimNet", "redimnet"),
                      ("SimAM_ResNet", "samresnet"))


def eres2netv2_source(params: dict, environ=os.environ) -> dict:
    """Where the ERes2NetV2 checkpoint comes from: {hub, model, revision, endpoint}."""
    hub = params.get("hub", "hf")
    if hub == "hf":
        model = params.get("model", ERES2NETV2_HF)
        pinned = ERES2NETV2_HF_REV if model == ERES2NETV2_HF else None
        return {"hub": "hf", "model": model, "revision": params.get("revision", pinned),
                "endpoint": None}
    if hub != "ms":
        raise ValueError(f"eres2netv2 hub must be 'hf' or 'ms', not {hub!r}")
    model = params.get("model", ERES2NETV2_ID)
    endpoint = (params.get("endpoint") or environ.get("MODELSCOPE_ENDPOINT")
                or MODELSCOPE_AI).rstrip("/")
    pinned = ERES2NETV2_REV if (model, endpoint) == (ERES2NETV2_ID, MODELSCOPE_AI) else None
    return {"hub": "ms", "model": model, "revision": params.get("revision", pinned),
            "endpoint": endpoint}


def check_sha256(path, expected: str | None) -> None:
    """Raise unless ``path`` hashes to ``expected`` (no-op when ``expected`` is falsy)."""
    import hashlib

    if not expected:
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected.lower():
        raise RuntimeError(f"{path}: sha256 {h.hexdigest()} != expected {expected}")


def wespeaker_module(model_name: str) -> str:
    """The ``wespeaker.models`` submodule that defines ``model_name`` (e.g. ResNet293 → resnet)."""
    for prefix, module in WESPEAKER_FAMILIES:
        if model_name.startswith(prefix):
            if module:
                return module
            break
    raise ValueError(f"WeSpeaker model {model_name!r} is not supported here (fbank families: "
                     + ", ".join(p for p, m in WESPEAKER_FAMILIES if m) + ")")


def import_wespeaker_models() -> None:
    """Make ``wespeaker.models.*`` / ``wespeaker.utils.*`` importable without executing
    ``wespeaker/__init__.py`` (which pulls s3prl and onnxruntime; see the module docstring):
    register a bare package module whose ``__path__`` is the installed package directory."""
    import importlib.util
    import types

    if "wespeaker" in sys.modules:
        return
    spec = importlib.util.find_spec("wespeaker")  # top-level name: locates, does not execute
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("wespeaker is not installed (see bench/envs/judge_speaker.yaml)")
    pkg = types.ModuleType("wespeaker")
    pkg.__path__ = list(spec.submodule_search_locations)
    pkg.__package__ = "wespeaker"
    sys.modules["wespeaker"] = pkg


def _torch_load(path):
    """``torch.load`` tensors-only first; the pinned official checkpoints are expected to be plain
    state dicts, but WeSpeaker's own loader uses ``weights_only=False``, so fall back to that."""
    import pickle

    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        print(f"[judge_speaker_sim] {Path(path).name}: weights_only load refused ({e}); "
              "retrying with weights_only=False", file=sys.stderr)
        return torch.load(path, map_location="cpu", weights_only=False)


def _wavlm(params: dict, device: str):
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

    repo = params.get("model", "microsoft/wavlm-base-plus-sv")
    fe = Wav2Vec2FeatureExtractor.from_pretrained(repo, revision=params.get("revision"))
    model = WavLMForXVector.from_pretrained(repo, revision=params.get("revision")).to(device).eval()

    def embed(path: str):
        wav = load_mono(path, SR)
        inputs = fe(wav, sampling_rate=SR, return_tensors="pt").to(device)
        with torch.inference_mode():
            emb = model(**inputs).embeddings
        return torch.nn.functional.normalize(emb, dim=-1)[0].float().cpu().numpy()
    return embed, {"model": repo}


def _eres2netv2(params: dict, device: str):
    import torch

    repo = Path(os.path.expanduser(params.get("repo", "~/.opendub/src/3D-Speaker")))
    if not (repo / "speakerlab").is_dir():
        raise RuntimeError(f"3D-Speaker repo not found at {repo} (see bench/envs/judge_speaker.yaml)")
    sys.path.insert(0, str(repo))
    from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2
    from speakerlab.process.processor import FBank

    src = eres2netv2_source(params)
    ckpt_name = params.get("checkpoint", ERES2NETV2_CKPT)
    local = Path(os.path.expanduser(src["model"]))
    if local.is_dir():
        ckpt_dir = local
    elif src["hub"] == "hf":
        from huggingface_hub import snapshot_download

        ckpt_dir = Path(snapshot_download(src["model"], revision=src["revision"],
                                          allow_patterns=[ckpt_name]))
    else:
        from modelscope.hub.snapshot_download import snapshot_download

        ckpt_dir = Path(snapshot_download(src["model"], revision=src["revision"],
                                          endpoint=src["endpoint"],
                                          allow_patterns=[ckpt_name, "configuration.json"]))
    check_sha256(ckpt_dir / ckpt_name, params.get(
        "sha256", ERES2NETV2_SHA256 if ckpt_name == ERES2NETV2_CKPT else None))
    model = ERes2NetV2(feat_dim=80, embedding_size=192, baseWidth=26, scale=2, expansion=2)
    model.load_state_dict(_torch_load(ckpt_dir / ckpt_name))
    model = model.to(device).eval()
    fbank = FBank(80, sample_rate=SR, mean_nor=True)

    def embed(path: str):
        wav = torch.from_numpy(load_mono(path, SR)).unsqueeze(0)  # (1, T) like infer_sv.py
        feat = fbank(wav).unsqueeze(0).to(device)
        with torch.inference_mode():
            return model(feat)[0].float().cpu().numpy()
    return embed, {k: v for k, v in src.items() if v is not None}


def _redimnet2(params: dict, device: str):
    import torch

    ref = params.get("hub_ref", REDIMNET2_REF)
    kwargs = {"model_name": params.get("model_name", "b6"),
              "train_type": params.get("train_type", "lm"), "pretrained": True}
    if params.get("dataset"):
        kwargs["dataset"] = params["dataset"]
    model = torch.hub.load(f"PalabraAI/redimnet2:{ref}", "redimnet2", trust_repo=True, **kwargs)
    model = model.to(device).eval()

    def embed(path: str):
        wav = torch.from_numpy(load_mono(path, SR)).unsqueeze(0).to(device)
        with torch.inference_mode():
            return model(wav)[0].float().cpu().numpy()
    return embed, {"model": f"redimnet2-{kwargs['model_name']}-{kwargs['train_type']}",
                   "hub_ref": ref, "dataset": kwargs.get("dataset", "vox2")}


def _ecapa(params: dict, device: str):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    repo = params.get("model", "speechbrain/spkrec-ecapa-voxceleb")
    save = Path.home() / ".cache" / "opendub" / "speechbrain" / repo.replace("/", "_")
    clf = EncoderClassifier.from_hparams(source=repo, savedir=str(save),
                                         run_opts={"device": device})

    def embed(path: str):
        wav = torch.from_numpy(load_mono(path, SR)).unsqueeze(0)
        with torch.inference_mode():
            return clf.encode_batch(wav).flatten().float().cpu().numpy()
    return embed, {"model": repo}


def _wespeaker(params: dict, device: str):
    import importlib

    import torch
    import yaml
    from torchaudio.compliance import kaldi

    name = params.get("model", WESPEAKER_ID)
    revision = params.get("revision", WESPEAKER_REV if name == WESPEAKER_ID else None)
    src = Path(os.path.expanduser(name))
    if not src.is_dir():
        from huggingface_hub import snapshot_download

        src = Path(snapshot_download(name, revision=revision,
                                     allow_patterns=["avg_model.pt", "config.yaml"]))
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    frontend = (cfg.get("dataset_args") or {}).get("frontend", "fbank")
    if frontend != "fbank":
        raise RuntimeError(f"{name}: frontend {frontend!r} is not supported (fbank models only)")
    import_wespeaker_models()
    module = importlib.import_module(f"wespeaker.models.{wespeaker_module(cfg['model'])}")
    model = getattr(module, cfg["model"])(**cfg["model_args"])
    state = _torch_load(src / "avg_model.pt")
    state = state.get("state_dict", state)
    # projection.* is the training-time classifier head (not part of the embedding model)
    missing, unexpected = model.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith("projection.")}, strict=False)
    if missing:
        raise RuntimeError(f"{name}: checkpoint lacks {len(missing)} {cfg['model']} tensors, "
                           f"e.g. {missing[:3]}")
    if unexpected:
        print(f"[judge_speaker_sim] {name}: ignoring {len(unexpected)} unexpected tensors, "
              f"e.g. {unexpected[:3]}", file=sys.stderr)
    model = model.to(device).eval()
    n_mels = cfg["model_args"].get("feat_dim", 80)

    def embed(path: str):
        # wespeaker reads int16-scale PCM (torchaudio.load(normalize=False)); training does the same
        pcm = torch.from_numpy(load_mono(path, SR)).unsqueeze(0) * (1 << 15)
        feat = kaldi.fbank(pcm, num_mel_bins=n_mels, frame_length=25, frame_shift=10,
                           sample_frequency=SR, window_type="hamming")
        feat = (feat - feat.mean(dim=0)).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(feat)
        out = out[-1] if isinstance(out, tuple) else out
        return out[0].float().cpu().numpy()
    return embed, {"model": name, "revision": revision, "arch": cfg["model"]}


def _resemblyzer(params: dict, device: str):
    from resemblyzer import VoiceEncoder, preprocess_wav

    enc = VoiceEncoder(device=device)

    def embed(path: str):
        return enc.embed_utterance(preprocess_wav(load_mono(path, SR), source_sr=SR))
    return embed, {"model": "resemblyzer-ge2e"}


_LOADERS = {"wavlm-sv": _wavlm, "eres2netv2": _eres2netv2, "redimnet2": _redimnet2,
            "ecapa": _ecapa, "wespeaker-resnet293": _wespeaker, "resemblyzer": _resemblyzer}


def load(params: dict, lang: str):
    encoder = params.get("encoder", "wavlm-sv")
    if encoder not in _LOADERS:
        raise ValueError(f"unknown encoder {encoder!r}; one of {', '.join(ENCODERS)}")
    device = device_of(params)
    embed, ident = _LOADERS[encoder](params, device)
    return {"encoder": encoder, "embed": embed, "ref": RefCache(embed), "ident": ident,
            "device": device}


def run(state: dict, item: dict, out: Path) -> dict:
    inputs = item["inputs"]
    refs = as_list(inputs.get("ref_audio"))
    if not inputs.get("audio") or not refs:
        raise ValueError("speaker similarity needs inputs.audio and inputs.ref_audio")
    ref = state["ref"](refs[0]) if len(refs) == 1 else mean_embedding(refs, state["ref"])
    cos = cosine(state["embed"](inputs["audio"]), ref)
    return {"metrics": {f"sim_{state['encoder']}": cos}, "score": cos,
            "encoder": state["encoder"]}


def describe(state: dict) -> dict:
    return {"encoder": state["encoder"], "device": state["device"], **state["ident"]}


if __name__ == "__main__":
    serve(load, run, describe)
