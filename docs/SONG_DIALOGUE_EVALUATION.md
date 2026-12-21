# Song and spoken dialogue separation evaluation

Actual inference run on 13 October 2026: **Demucs htdemucs, Bandit-v2 multilingual DnR, and
MERL Cocktail Fork MRX**, each on ten clips totaling 74.4 seconds. Hugging Face and API-based
models, including SAM Audio and AudioShake, were excluded as requested.

**Bandit-v2 improves dialogue recovery and song preservation over the current Demucs separator
on all six controlled mixtures, while leaving more original speech in the background.**
It is the strongest candidate from this evaluation for keeping songs while replacing speech.
This result supports further Bandit integration and listening review; it does not establish
quality across Japanese anime or justify silently replacing the project's separator.

> **Update (Nov 2026).** This is a record of the 13 Oct 2026 evaluation. Its numbers have not been
> re-measured. What has changed since:
>
> - Bandit-v2 is now a selectable local provider, `separation.bandit_v2`
>   (`server/app/providers/separation/bandit_v2.py`). It uses the same repository revision and
>   checkpoint as this evaluation, with the unpatched official code, and its defaults match the
>   settings used here (8 s chunks, 1 s hops, batch 4). The Docker image includes the checkout.
>   It is chosen per project in Settings.
> - "Current provider" and "the project's separator" in this report mean `separation.demucs`.
> - SAM Audio and AudioShake, which were excluded here, also exist as dialogue-separation
>   providers (`separation.sam_audio`, local; `separation.audioshake`, hosted). MRX has not been
>   integrated.
> - `python -m bench separate` (run from `server/`) compares separation providers on registered
>   benchmark cases with the same overlap scorer, `bench.metrics.dialogue`.
> - A follow-up on a full episode is in `data/evals/bandit_v2_prj_e5bac7ca_20261021/REPORT.md`
>   (local only, not committed). It reports that on that episode, with quieter background music,
>   Bandit-v2 left less of the original speech in the background than Demucs. That is the
>   opposite direction from the leakage result below, which used speech mixed against loud singing.

[Local listening report](../data/evals/song_dialogue_20261013/listening.html) ·
[Full scores](../data/evals/song_dialogue_20261013/scores.json) ·
[Input provenance](../data/evals/song_dialogue_20261013/inputs/manifest.json) ·
[Input validation](../data/evals/song_dialogue_20261013/inputs/validation.json)

The listening HTML and its audio previews are generated locally and are **not committed**.
That link becomes available after restoring the media and running the report builder below.

## Measured results

Medians across six controlled mixtures, measured only during reference-energy overlap windows:

| Model | Dialogue SDR ↑ dB | Background SDR ↑ dB | Singing gain error ↓ | Dialogue leakage ↓ dB |
|---|---:|---:|---:|---:|
| Demucs htdemucs, current provider | 7.27 | 6.05 | 0.918 | **−30.01** |
| MERL MRX | 10.62 | 8.39 | 0.236 | −20.38 |
| Bandit-v2 multilingual DnR | **13.35** | **11.84** | **0.099** | −25.41 |

SDR is gain-sensitive signal-to-error ratio: larger values mean closer reconstruction of the
actual recorded reference. Singing gain error is the absolute error from a fitted gain of 1:
0 is ideal, and 1 corresponds to deleting the singing. It is an amplitude diagnostic, not a
perceptual fidelity score. Dialogue leakage is the fitted original-speech gain in the retained
background; more negative is better, and 0 dB means the original speech level remains.

Compared with Demucs, Bandit improved dialogue SDR by **2.35–9.86 dB** and background SDR by
**2.40–9.81 dB** in individual mixtures. Singing gain error fell in every mixture. However,
dialogue leakage was **4.00–10.57 dB worse** in every mixture. Its weakest leakage result was
−13.02 dB on the Louis Cressy song with speech 6 dB below the song. Preserving a song and fully
removing the original dialogue remain competing objectives on difficult overlap.

MRX also improved reconstruction and singing preservation over Demucs, but its median dialogue
leakage was worse than both alternatives. It is not an unqualified replacement either.

### Song-only controls

These measure whether a separator removes a singer when no spoken dialogue is present.
Background SDR uses the entire clip; fitted singing gain should be 1.

| Song | Model | Background SDR ↑ dB | Singing gain, ideal 1 | Unwanted foreground energy ↓ dB relative to input |
|---|---|---:|---:|---:|
| Cristina Vane — So Easy | Demucs | 6.31 | 0.027 | −6.32 |
| Cristina Vane — So Easy | MRX | 27.66 | 0.974 | −55.56 |
| Cristina Vane — So Easy | Bandit-v2 | 49.53 | 1.001 | −93.77 |
| Louis Cressy Band — Good Time | Demucs | 7.36 | 0.107 | −7.43 |
| Louis Cressy Band — Good Time | MRX | 27.19 | 0.964 | −56.23 |
| Louis Cressy Band — Good Time | Bandit-v2 | 25.90 | 0.978 | −26.26 |

Both dialogue separators retain far more singing than Demucs. Bandit is not uniformly better
than MRX: on the second song MRX produces a cleaner background by SDR and less unintended
foreground, despite Bandit's fitted singing gain being closer to 1.

### Original anime clips

The same models processed *Heroine Tarumono* source-clip intervals **43.5–51.5 s** and
**65–77 s**. The listening report includes the original mixture, extracted dialogue, and
retained background for each model. These clips have no independent reference stems.
**No objective anime-quality ranking, intelligibility result, or human listening result is
claimed.** The six controlled mixtures use English speech and cannot establish Japanese
dialogue quality. No ASR evaluation was run.

## Test construction and scoring

- Six mixtures: two recorded songs, each mixed with recorded speech at −6, 0, and +6 dB
  speech-to-full-song RMS ratio. Each clip is 6.8 seconds, the actual length of the upstream
  nominal seven-second samples. The same male English speaker, Barack Obama, appears in two
  recordings; the six conditions are not six independent speakers or songs.
- Song sources: the test partition of the official
  [SigSep MUSDB18 sample release](https://github.com/sigsep/sigsep-mus-db/releases/tag/v0.4.0).
  Background is the sum of the independently decoded recorded stems; singing is the recorded
  vocal stem. No separator output is used as ground truth. Dataset use terms and original
  recording URLs are retained in the input manifest.
- Speech sources: existing public-domain White House weekly-address benchmark recordings
  from 2016-12-31 and 2016-07-02. References retain their original recording noise.
- One common gain is applied to every source and reference after setting the speech/song
  ratio. All inputs use 48 kHz stereo. The float references sum to the mixture within
  `5.97e-8`; ratios and hashes were validated.
- Overlap windows use nonoverlapping 20 ms frames where both recorded dialogue and recorded
  singing exceed −35 dB relative to their respective peak-frame RMS. This is a documented
  reference-energy mask, not a human annotation or learned detector.
- Evaluation does not fit output delay, normalize stems, crop mismatched outputs, or use
  reference-informed corrections. The existing overlap scorer checks lengths/rates/channels.
  Joint fits distinguish speech leakage and singing amplitude from the other background.
- Two trivial full-clip baselines are also saved: mixture-as-dialogue with silent background,
  and entire-mixture-as-background with silent dialogue. Their full-clip scores are separate
  from the overlap-window table above.
- Primary background is each model's normal output: Demucs non-vocals, or music plus effects
  for MRX/Bandit. Separately labeled input-minus-dialogue variants were also scored. They
  provide no consistent overlap advantage; Bandit's native/residual median background SDRs
  are 11.837/11.815 dB. No per-case selection of the better variant was made.

An independent subagent recomputed all **72 primary overlap scores** directly from the WAVs
with separate NumPy calculations. Every score matched within five-decimal rounding.

This evaluates actual separator behavior, including output processing. Demucs uses the
current provider's official CLI defaults and PCM16 conversion; MRX and Bandit retain float
WAV outputs. It is not an architecture-only comparison or a full dubbing-pipeline benchmark.
No confidence interval or broad language/genre generalization is warranted by two songs.

## Models and settings actually used

| Model | Source and version | Inference settings |
|---|---|---|
| Demucs | [Official repository](https://github.com/facebookresearch/demucs), package 4.0.1, `htdemucs`, checkpoint `955717e8-8726e21a.th` from Meta's public model host | Existing OpenDub provider, CUDA, two-stem vocals mode, CLI defaults, seed 0; standard 48 kHz stereo PCM16 outputs |
| Bandit-v2 | [Official repository](https://github.com/kwatcharasupat/bandit-v2), revision `d5563d9031e95fdaa3e5a73d5020b9a0df61adb6`; [official multilingual checkpoint](https://zenodo.org/records/12701995) | 48 kHz, official 8 s chunks / 1 s hops, batch 4, channels processed independently, float32 with TF32 enabled; music + effects retained |
| MRX | [Official MERL repository](https://github.com/merlresearch/cocktail-fork-separation), revision `19b3de827ebc4bfb014570cf92dd32b4ee3b6921`; default SNR-trained checkpoint from official GitHub LFS | Whole clip, official −27 LUFS normalization with inverse gain, consistency mode `pass`, 44.1 kHz model rate then deterministic return to 48 kHz and original frame count; music + effects retained |

Checkpoint SHA256 values:

```text
Demucs  8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4
Bandit  abcfccf65446752a057f4a302c941479a54b7560ebf8d7bca039d2ea98e64cfc
MRX     9cecc071c9e58afda34d1a98609a1540f61320e718bafecc4c9c1c5e3ed20a0c
```

Hardware: NVIDIA GB10, existing Python 3.12 / PyTorch `2.13.0+cu130`. Bandit loaded all 2,946
model tensors strictly (37,022,688 parameters). Its evaluation clone has two compatibility
changes that remove unused Lightning and StreamReader dependencies; the patch is saved with
the run. MRX uses unmodified official model/inference files and isolated `pyloudnorm==0.1.1`
and `future==1.0.0` dependencies. Application dependencies and lockfiles were not changed.

All 30 model/case runs completed, with finite outputs and the original 48 kHz stereo frame
counts. Per-case timings are retained, but jobs shared the GPU and startup costs differ;
these are **not controlled latency comparisons**. Bandit's measured inference total was
193.29 seconds and peak CUDA allocation approximately 7.43 GiB.

Bandit code is Apache-2.0 and its Zenodo checkpoint is CC BY-SA 4.0; MERL code is MIT.
The input recordings have their own dataset/source terms. The local listening previews are
evaluation artifacts; copying them does not grant redistribution rights.

## Reproduction and saved artifacts

Everything is under `data/evals/song_dialogue_20261013/`. Authored scripts, compact JSON run
records, scores, and the compatibility patch are retained; downloaded code, weights, source
audio, model outputs, listening HTML, and previews are intentionally excluded. Model manifests
include original run paths, settings, hashes and per-case timings:

- [Demucs run manifest](../data/evals/song_dialogue_20261013/outputs/demucs_htdemucs/run.json)
- [Bandit run manifest](../data/evals/song_dialogue_20261013/outputs/bandit_v2/run.json) and
  [compatibility patch](../data/evals/song_dialogue_20261013/outputs/bandit_v2/compatibility.patch)
- [MRX run manifest](../data/evals/song_dialogue_20261013/outputs/mrx/run.json) and
  [setup notes](../data/evals/song_dialogue_20261013/models/mrx/EVALUATION.md)

Before running, restore these external inputs and dependencies:

- `data/benchmarks/{heroine_tarumono_pv,weekly_address_20161231,weekly_address_20160702}/source.mp4`.
  Original URLs, source hashes, trim offsets and evaluation intervals are in the input manifest.
  These pre-existing source videos are required; the script does not download them. The
  selected official-transcript sentences are embedded in `prepare_inputs.py`. Run that script
  to download the hash-checked SigSep sample archive and rebuild the controlled mixtures.
- Use a CUDA-capable Python environment with the recorded Torch/Torchaudio versions, Demucs
  4.0.1, NumPy, SoundFile, PyYAML, tqdm and einops. Existing server `bench` and `separation`
  extras supply the main libraries; Bandit imports only the inference modules, not its full
  training requirements. The evaluation Demucs script supplies its own seeded CLI compatibility
  wrapper and SoundFile fallback; it does not require uncommitted application-provider edits.
- Clone `https://github.com/kwatcharasupat/bandit-v2` into `models/bandit-v2` within the evaluation
  directory, check out `d5563d9031e95fdaa3e5a73d5020b9a0df61adb6`, and apply the saved
  `outputs/bandit_v2/compatibility.patch` with `git apply` from that clone. Download
  `https://zenodo.org/records/12701995/files/checkpoint-multi.ckpt` into `models/`; the runner
  verifies its recorded size and checksum. MRX code/checkpoint restoration is in its setup notes.

From the repository root, after restoring those prerequisites (omit the preparation command
when the generated inputs are already present):

```bash
server/.venv/bin/python data/evals/song_dialogue_20261013/prepare_inputs.py
server/.venv/bin/python data/evals/song_dialogue_20261013/run_demucs.py
server/.venv/bin/python data/evals/song_dialogue_20261013/run_bandit.py --batch-size 4
server/.venv/bin/python data/evals/song_dialogue_20261013/models/mrx/run_mrx.py \
  --manifest data/evals/song_dialogue_20261013/inputs/manifest.json \
  --output data/evals/song_dialogue_20261013/outputs/mrx
OPENBLAS_NUM_THREADS=4 server/.venv/bin/python data/evals/song_dialogue_20261013/score_outputs.py
server/.venv/bin/python data/evals/song_dialogue_20261013/build_listening_report.py
```

The [input preparation script](../data/evals/song_dialogue_20261013/prepare_inputs.py) records
exact extraction/mixing steps. Run manifests and WAV outputs retain the originals; the listening
page uses PCM16 WAV previews without additional gain or loudness matching. All preview inputs
peak below 1, so conversion does not clip. At the time of this evaluation, Bandit and MRX ran
only through these evaluation scripts, not as selectable OpenDub providers. Bandit-v2 has since
become one (see the update at the top).

The JSON files remain the original measured run records, including their absolute paths and
original runner hashes. Subsequent script edits add portable path resolution, the local Demucs
wrapper, and output-path options; they do not change the separation/scoring algorithms or
rewrite those records. `prepare_inputs.py` also provides the shared path helpers imported by
the runners/scorer/report builder. In another checkout they rebase archived evaluation paths
to that checkout. Use new output directories to preserve the original records: Demucs accepts
`--output-dir`, Bandit accepts `--output-dir`, MRX accepts `--output`, and the scorer accepts
`--outputs-dir` and `--output`. Group repeated model outputs under the same model directory names
when scoring them. The scorer uses `bench.metrics.dialogue` directly; no broader suite is required.
