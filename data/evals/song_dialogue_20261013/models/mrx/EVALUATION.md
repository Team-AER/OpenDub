# MERL Cocktail Fork MRX evaluation, 2026-10-13

This evaluation actually ran the official **default MRX** checkpoint on all ten cases in
`../../inputs/manifest.json`: six independently constructed recorded speech + recorded song
mixtures, two song-only controls, and two original Japanese anime mixtures. The six controlled
mixtures reuse two songs and one male English speaker, so they are not six independent songs.
The original anime clips have no reference stems and cannot support objective quality claims.

## Model and artifact provenance

- Official code: https://github.com/merlresearch/cocktail-fork-separation
- Revision: `19b3de827ebc4bfb014570cf92dd32b4ee3b6921`.
- Official checkpoint: `default_mrx_pre_trained_weights.pth`, direct GitHub LFS download;
  122,317,463 bytes, SHA256 `9cecc071c9e58afda34d1a98609a1540f61320e718bafecc4c9c1c5e3ed20a0c`.
- The default checkpoint uses SNR training. We did not use the paper checkpoint, whose
  scale-invariant training can change output levels, or the adapted loudness/EQ checkpoints.
- Official README and code license: MIT. Downloaded copies are available locally and are not
  committed; restore the exact revision using the instructions below.
- No Hugging Face artifact, API separation service, or paid service was used.

## Exact inference

The runner `run_mrx.py` imports the unmodified official `mrx.py` and calls official
`separate.separate_soundtrack` with the loaded model, `consistency_mode="pass"` and
`input_lufs=-27.0`. The official function normalizes the input to -27 LUFS and applies the
inverse gain to all outputs. The model processes the complete clip; it treats channels
independently without downmixing stereo. Source order is verified from official
`dnr_dataset.py`: music, speech, sfx. The primary dialogue output is `vocals.wav`, and primary
background is the sum of the model's music and sfx outputs.

A separately named `background_residual.wav` is the original input minus dialogue. This is a
postprocessing alternative, not the primary model-provided background. The output comparison
must label the two variants rather than selecting whichever scores best on each clip.

Inputs are 48 kHz stereo. `scipy.signal.resample_poly` resamples to the required 44.1 kHz and
restores 48 kHz after inference. Only deterministic resampling endpoint padding/trimming restores
the original sample count; there is no fitted delay, gain, or reference-informed correction.
All output WAVs are float32, preventing clipping/PCM quantization from changing the scores.

Runtime: existing project Python/torch `2.13.0+cu130`, CUDA:0, float32, eight CPU threads, seed 0.
Dependency-only pinned `pyloudnorm==0.1.1` and `future==1.0.0` were installed into local `deps/`;
no application dependency or lockfile changed. Ten cases (74.4 seconds total) completed. Maximum
allocated CUDA memory was 898,157,056 bytes. Per-case runtime and hashes are in
`../../outputs/mrx/run.json`. Times were measured during a shared GPU evaluation and are not
valid comparative latency benchmarks; they exclude checkpoint loading and WAV serialization.

Restore these files into this directory from the pinned revision of the official repository:
`mrx.py`, `separate.py`, `consistency.py`, `dnr_dataset.py`, `README.md`, and `LICENSE.md`.
Each source URL is
`https://raw.githubusercontent.com/merlresearch/cocktail-fork-separation/19b3de827ebc4bfb014570cf92dd32b4ee3b6921/<filename>`.
Download the checkpoint from `checkpoint_url` in the retained `model_manifest.json` into
`default_mrx_pre_trained_weights.pth`; the runner verifies SHA256 before loading. None of
these downloaded files or the dependency directory is committed.

Reproduce from repository root after restoring model code/checkpoint and input manifest.
The project environment supplies NumPy/SoundFile/Torch/Torchaudio; the measured SciPy version
was 1.18.0. Additional packages below are isolated in `deps/`, not application dependencies:

```sh
uv pip install --target data/evals/song_dialogue_20261013/models/mrx/deps --no-deps pyloudnorm==0.1.1 future==1.0.0 scipy==1.18.0
server/.venv/bin/python data/evals/song_dialogue_20261013/models/mrx/run_mrx.py \
  --manifest data/evals/song_dialogue_20261013/inputs/manifest.json \
  --output data/evals/song_dialogue_20261013/outputs/mrx_repeated
```

The runner also imports path helpers from the retained `../../prepare_inputs.py`. Saved run
records and their runner hashes describe the original measured run; later portability edits
only resolve archived input paths against the current checkout. The local listening HTML and
audio previews are generated artifacts, not committed files.

## Interpretation safeguards

Use `bench.metrics.dialogue.overlap_scores` over the explicit reference-energy overlap mask,
which is not a human annotation. Compare gain-sensitive dialogue and background SDR together
with the joint-fit dialogue leakage and singing gain error diagnostics. Singing gain alone
does not quantify artifacts or timbre quality. Silent speech references in song-only controls
make dialogue SDR/leakage undefined, so separately score background preservation and unintended
foreground energy. No human listening study or ASR quality evaluation was performed here.
