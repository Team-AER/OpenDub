"""Judge worker: reference-free naturalness / quality (MOS predictors).

item.inputs: {audio}. Payload: ``{"metrics": {"mos_<model>": x, ...}, "score": <primary>}``.
``score`` is the uniform prediction the G3 meta-evaluation ranks by (``params.score`` picks a
sub-score, e.g. ``aes_pq``).

Every model gets its audio decoded here (``judge_audio.load_mono``: soundfile, ffmpeg resampler)
and handed over as a tensor. Nothing calls ``torchaudio.load``: torchaudio >= 2.9 routes it through
TorchCodec, which the env does not install (no CUDA or aarch64 build for torch 2.11 on the PyTorch
index, and it needs system FFmpeg).

params.model:

- ``utmosv2``: sarulab-speech/UTMOSv2 (``utmosv2.create_model(checkpoint_path=...)``,
  ``model.predict(data=..., sr=16000, device=...)``). VMC2024 track 1 winner. Compare within a
  language only. The fold checkpoint comes from the HF repo at a pinned revision (``fold``,
  ``revision``, or ``checkpoint`` for a local file).
- ``distillmos``: microsoft/Distill-MOS (``distillmos.ConvTransformerSQAModel()``, 16 kHz
  waveform [batch, samples] -> MOS 1..5). 4.3M params, XLS-R-SQA student.
- ``audiobox``: facebookresearch/audiobox-aesthetics (``initialize_predictor().forward(
  [{"path": <[1, T] tensor>, "sample_rate": 16000}])`` -> CE, CU, PC, PQ on a 1..10 scale); metrics
  ``aes_ce``, ``aes_cu``, ``aes_pc``, ``aes_pq``; default score = ``aes_pq`` (production quality,
  the artefact axis).
- ``nisqa``: NISQA v2.0 via torchmetrics (``non_intrusive_speech_quality_assessment(preds, fs)``
  -> [mos, noisiness, discontinuity, coloration, loudness]); metrics ``mos_nisqa`` + ``nisqa_noi``,
  ``nisqa_dis``, ``nisqa_col``, ``nisqa_loud``. Weights fetched by torchmetrics from the NISQA
  repo (CC BY-NC-SA 4.0 weights).
- ``nisqa-tts``: the NISQA-TTS naturalness head from the NISQA repo (``repo`` default
  ~/.opendub/src/NISQA, weights/nisqa_tts.tar) through its ``nisqaModel`` predict_file mode.
- ``dnsmos``: DNSMOS via torchmetrics (``deep_noise_suppression_mean_opinion_score``, ONNX,
  [p808_mos, mos_sig, mos_bak, mos_ovr]); metrics ``mos_dnsmos`` (= P.808) + ``dnsmos_sig``,
  ``dnsmos_bak``, ``dnsmos_ovr``. Built for noise suppression, not TTS: kept as a floor.
- ``xls-r-sqa``: lcn-kul XLS-R-SQA (the Distill-MOS teacher; ``size`` 300m|1b|2b, ``layers`` one
  layer or two for the fusion head, ``variant`` full|subset). The SQA head ships in the wheel; the
  truncated XLS-R backbone (kul-speech-lab/wav2vec2-xls-r-<size>-lay<max layer>) is fetched into
  the HF cache at a pinned revision and passed as ``xlsr_dir`` (the package's own auto-download
  git-lfs-clones it into site-packages, which every env rebuild wipes).
"""
from __future__ import annotations

import os
from pathlib import Path

from _sdk import serve
from judge_audio import device_of, load_mono

SR = 16000
DEFAULT_SCORE = {"utmosv2": "mos_utmosv2", "distillmos": "mos_distillmos", "audiobox": "aes_pq",
                 "nisqa": "mos_nisqa", "nisqa-tts": "mos_nisqa-tts", "dnsmos": "mos_dnsmos",
                 "xls-r-sqa": "mos_xls-r-sqa"}

# https://huggingface.co/sarulab-speech/UTMOSv2 (fold<k>_s42_best_model.pth), main on 2026-10-12.
UTMOSV2_REPO = "sarulab-speech/UTMOSv2"
UTMOSV2_REVISION = "506474f2b33dc77c234d668cc419be1861899cad"

# Truncated XLS-R backbones (xls_r_sqa.utils.TRUNCATED_MODEL_REPOS), HF main on 2026-10-12.
XLSR_TRUNC_REVISIONS = {
    "300m-lay5": "2df3e0cd08f618c91fb1cdbc95650a9347d087ea",
    "300m-lay21": "0c219004a7c9cb2677243b5fdcbe56edadbf0682",
    "1b-lay10": "40139f610b042c2968920daa04814ba8a11bca37",
    "1b-lay41": "b42780b0e4426f511a566747db5998ca6ad793b7",
    "2b-lay10": "455db3b83fec8fa2d5f6ae11d16dba25349bf7ec",
    "2b-lay41": "e6204f80df2cc082c4a5ac1a7d65c92a5abc5442",
}
XLSR_LAYERS = {"300m": (5, 21), "1b": (10, 41), "2b": (10, 41)}  # layers with released heads
XLSR_DEFAULT_LAYER = {"300m": 21, "1b": 10, "2b": 10}


def xlsr_spec(params: dict) -> dict:
    """Resolve an XLS-R-SQA variant from params: size, layers (tuple of 1 or 2), dataset variant,
    and the HF repo + revision of the truncated backbone it needs."""
    size = str(params.get("size", "2b")).lower()
    if size not in XLSR_LAYERS:
        raise ValueError(f"xls-r-sqa size {size!r}; one of {', '.join(XLSR_LAYERS)}")
    raw = params.get("layers", XLSR_DEFAULT_LAYER[size])
    layers = tuple(int(x) for x in raw) if isinstance(raw, (list, tuple)) else (int(raw),)
    if not 1 <= len(layers) <= 2 or any(x not in XLSR_LAYERS[size] for x in layers):
        raise ValueError(f"xls-r-sqa {size} layers {list(layers)}: one or two of "
                         f"{list(XLSR_LAYERS[size])}")
    variant = str(params.get("variant", "full"))
    if variant not in ("full", "subset"):
        raise ValueError(f"xls-r-sqa variant {variant!r}; full or subset")
    trunc = f"{size}-lay{max(layers)}"
    return {"size": size, "layers": layers, "variant": variant,
            "repo": f"kul-speech-lab/wav2vec2-xls-r-{trunc}",
            "revision": params.get("revision") or XLSR_TRUNC_REVISIONS[trunc]}


def _utmosv2(params: dict, device: str):
    import torch
    import utmosv2

    fold = int(params.get("fold", 0))
    ckpt = params.get("checkpoint")
    if not ckpt:
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download(UTMOSV2_REPO, f"fold{fold}_s42_best_model.pth",
                               revision=params.get("revision", UTMOSV2_REVISION))
    # create_model's device only maps the checkpoint; predict(device=) moves the model.
    model = utmosv2.create_model(pretrained=True, fold=fold, checkpoint_path=ckpt, device=device)

    def score(path: str) -> dict:
        wav = torch.from_numpy(load_mono(path, SR))
        mos = model.predict(data=wav, sr=SR, device=device, verbose=False)
        return {"mos_utmosv2": float(mos.reshape(-1)[0])}
    return score


def _distillmos(params: dict, device: str):
    import distillmos
    import torch

    model = distillmos.ConvTransformerSQAModel().to(device).eval()

    def score(path: str) -> dict:
        wav = torch.from_numpy(load_mono(path, SR)).unsqueeze(0).to(device)
        with torch.inference_mode():
            return {"mos_distillmos": float(model(wav).flatten()[0])}
    return score


def _audiobox(params: dict, device: str):
    import torch
    from audiobox_aesthetics.infer import initialize_predictor

    predictor = initialize_predictor()

    def score(path: str) -> dict:
        # A tensor under "path" (+ "sample_rate") skips audiobox's torchaudio.load reader.
        wav = torch.from_numpy(load_mono(path, SR)).unsqueeze(0)
        res = predictor.forward([{"path": wav, "sample_rate": SR}])[0]
        return {f"aes_{k.lower()}": float(v) for k, v in res.items() if k in ("CE", "CU", "PC", "PQ")}
    return score


def _nisqa(params: dict, device: str):
    import torch
    from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment

    fs = int(params.get("fs", 48000))

    def score(path: str) -> dict:
        wav = torch.from_numpy(load_mono(path, fs))
        mos, noi, dis, col, loud = (float(x) for x in
                                    non_intrusive_speech_quality_assessment(wav, fs).flatten())
        return {"mos_nisqa": mos, "nisqa_noi": noi, "nisqa_dis": dis, "nisqa_col": col,
                "nisqa_loud": loud}
    return score


def _nisqa_tts(params: dict, device: str):
    import sys

    repo = Path(os.path.expanduser(params.get("repo", "~/.opendub/src/NISQA")))
    weights = repo / "weights" / params.get("weights", "nisqa_tts.tar")
    if not weights.exists():
        raise RuntimeError(f"NISQA-TTS weights not found at {weights}")
    sys.path.insert(0, str(repo))
    from nisqa.NISQA_model import nisqaModel

    def score(path: str) -> dict:
        args = {"mode": "predict_file", "pretrained_model": str(weights), "deg": path,
                "output_dir": None, "ms_channel": None, "tr_bs_val": 1, "tr_num_workers": 0,
                "tr_parallel": False}
        df = nisqaModel(args).predict()
        return {"mos_nisqa-tts": float(df["mos_pred"].iloc[0])}
    return score


def _dnsmos(params: dict, device: str):
    import torch
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score

    personalized = bool(params.get("personalized", False))
    ort_device = params.get("ort_device", "cpu")  # ONNX on CPU: no CUDA-lib preload needed

    def score(path: str) -> dict:
        wav = torch.from_numpy(load_mono(path, SR))
        p808, sig, bak, ovr = (float(x) for x in deep_noise_suppression_mean_opinion_score(
            wav, SR, personalized, device=ort_device).flatten())
        return {"mos_dnsmos": p808, "dnsmos_sig": sig, "dnsmos_bak": bak, "dnsmos_ovr": ovr}
    return score


def _xlsr_sqa(params: dict, device: str):
    import torch
    from huggingface_hub import snapshot_download
    from xls_r_sqa import config as cfgs
    from xls_r_sqa.e2e_model import E2EModel
    from xls_r_sqa.utils import get_model_path

    spec = xlsr_spec(params)
    cfg = getattr(cfgs, f"XLSR_{spec['size'].upper()}_TRANSFORMER_32DEEP_CONFIG")
    _, sqa_path = get_model_path(cfg, spec["layers"], spec["variant"])
    if not Path(sqa_path).exists():
        raise RuntimeError(f"XLS-R-SQA head not found at {sqa_path}")
    xlsr_dir = Path(snapshot_download(spec["repo"], revision=spec["revision"],
                                      allow_patterns=["*.json", "*.bin", "*.safetensors"]))
    model = E2EModel(cfg, spec["layers"], xlsr_dir=xlsr_dir, sqa_path=sqa_path,
                     dataset_variant=spec["variant"], auto_download=False).to(device).eval()

    def score(path: str) -> dict:
        wav = torch.from_numpy(load_mono(path, SR)).to(device)
        with torch.inference_mode():
            return {"mos_xls-r-sqa": float(model.forward(wav).reshape(-1)[0])}
    return score


_LOADERS = {"utmosv2": _utmosv2, "distillmos": _distillmos, "audiobox": _audiobox,
            "nisqa": _nisqa, "nisqa-tts": _nisqa_tts, "dnsmos": _dnsmos, "xls-r-sqa": _xlsr_sqa}


def load(params: dict, lang: str):
    model = params.get("model", "utmosv2")
    if model not in _LOADERS:
        raise ValueError(f"unknown MOS model {model!r}; one of {', '.join(_LOADERS)}")
    device = device_of(params)
    return {"model": model, "fn": _LOADERS[model](params, device), "device": device,
            "score_key": params.get("score", DEFAULT_SCORE[model]), "params": params}


def run(state: dict, item: dict, out: Path) -> dict:
    audio = item["inputs"].get("audio")
    if not audio:
        raise ValueError("MOS judge needs inputs.audio")
    metrics = state["fn"](audio)
    return {"metrics": metrics, "score": metrics.get(state["score_key"]),
            "model": state["model"]}


def describe(state: dict) -> dict:
    p = state["params"]
    return {"model": state["model"], "device": state["device"], "score": state["score_key"],
            **{k: p[k] for k in ("size", "layers", "variant", "revision", "fold") if k in p}}


if __name__ == "__main__":
    serve(load, run, describe)
