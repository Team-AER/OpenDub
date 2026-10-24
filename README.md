# OpenDub

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Self-hosted, voice-preserving video dubbing studio.**

OpenDub takes a video (anime first), transcribes it, translates it, and re-voices every line in
English — keeping each character's **own voice and emotional delivery**, with optional lip sync.
A video-editor-style web UI lets you scrub the timeline, check every translated line, edit it,
and re-voice a single segment in one click.

Every AI stage is pluggable: run open-source models on your own GPU, plug in cloud API keys, or
use the built-in zero-dependency fallbacks.

```
 upload → ingest → separate → transcribe → translate → synthesize → mix → lip sync → render
            │         │           │            │            │         │       │         │
         ffmpeg    Demucs    Faster-Whisper  Ollama/vLLM  F5-TTS   fit+mix Wav2Lip   dubbed.mp4
                 (or none)   (or Whisper    (or Claude /  (or Eleven-      (or Latent-
                              API, mock)     GPT / DeepL)  Labs, mock)      Sync, none)
```

## How it keeps voice and emotion

- **Voice** — each speaker gets a reference clip built from their own clearest lines. The TTS
  stage zero-shot-clones that voice: F5-TTS locally, or ElevenLabs in the cloud.
- **Emotion** — every line is synthesized with its *own source audio* as the style reference, so
  the original delivery (shouting, whispering, sobbing) carries into the dub. A free-text emotion
  hint also steers the translation.
- **Timing** — translations are written to a time budget (~15 characters per second) so each dub
  line fits its slot. Any leftover mismatch is gently time-stretched and shown in the UI as a
  ×rate badge.

## Quick start

Requirements: Python 3.11+ ([uv](https://docs.astral.sh/uv/)), Node 18+, ffmpeg. Optional: an
NVIDIA GPU for local models, `espeak-ng` for a nicer placeholder voice.

```bash
make setup        # server venv + web deps
make dev          # API on :8000, UI on :5173
```

Open http://localhost:5173, drop in a video, and press **Run pipeline**.

Out of the box every stage uses a zero-dependency fallback (silence-based segmenter, mock
translator, placeholder voice), so you can try the full workflow — timeline, editing, re-voicing,
render — without installing any model. Switch stages to real providers in **Settings** when
you're ready.

Production-ish serving: `make serve` (everything from FastAPI on :8000), or Docker below.

### Docker (NVIDIA GPUs, arm64 or amd64)

The full local model stack runs with plain `docker compose`. It needs Docker with the NVIDIA
Container Toolkit (`--gpus` / CDI). No `nvidia` runtime registration or privileged containers are
required.

```bash
# API + UI on http://127.0.0.1:8000, plus Ollama for translation and the IndexTTS-2.5 worker
# (builds on first run)
docker compose up -d --wait
# hot-reload dev: UI with HMR on :5173, edits synced into the containers
docker compose -f docker-compose.yml -f docker-compose.dev.yml watch
# back to the production setup after dev
docker compose up -d --wait --remove-orphans
```

The UI/API port is published on `127.0.0.1` by default. To open it from other machines, set
`OPENDUB_BIND` to the server's LAN address, for example `OPENDUB_BIND=192.0.2.10` in a `.env`
file next to `docker-compose.yml` (gitignored), and browse to `http://<server>:8000`. OpenDub has
no login, so do this only on a trusted network.

- **Images.** One `Dockerfile` with shared layers. A CUDA base image holds Ubuntu's Python,
  FFmpeg and PyPI torch, pinned by `docker/torch-requirements.txt` (`docker/update-pins.sh`
  regenerates it from `server/uv.lock`). On top of that come the locked server deps, then the
  UI, then the app code, so an app edit rebuilds only the last layer. There are no venvs: each
  image is its own environment, and IndexTTS gets a separate image. On arm64, CTranslate2 is
  compiled with CUDA for `OPENDUB_CT2_CUDA_ARCHS` (default `121`, the GB10) because PyPI's
  aarch64 wheels are CPU-only. On amd64 the PyPI wheel is used.
- **CUDA version.** `OPENDUB_CUDA_VERSION` (default `13.0.2`) must not exceed the host driver's
  CUDA version, as shown by `nvidia-smi`.
- **State.** Projects, settings, model caches and Ollama models live in the `opendub_*` named
  volumes; nothing is bind-mounted. To move an existing install's files in, use
  `docker/copy-into-volume.sh`. Settings that point at host paths are overridden for the
  containers by the `OPENDUB_*` variables in `docker-compose.yml`.
- **Memory.** On unified-memory machines (DGX Spark), container memory limits bound only CPU-side
  memory, so GPU memory is managed per service: Ollama holds one model and unloads it when idle,
  and the IndexTTS worker idles at a few MB, loads its model (~8 GB) on the first take and keeps
  it until `docker compose stop indextts`.
- **Cleanup.** `docker compose -f docker-compose.yml -f docker-compose.dev.yml down --rmi local
  --remove-orphans` removes this project's containers, networks and built images,
  and keeps the volumes. Adding `-v` also deletes the volumes, including the model weights and
  projects.

## Providers

Each pipeline stage delegates to a provider you pick per project in Settings. Included:

| Stage | Self-hosted (OSS) | Cloud API | Zero-dep fallback |
|---|---|---|---|
| Separation | Demucs (all vocals), Bandit-v2 (dialogue), SAM Audio (dialogue, experimental) | AudioShake (dialogue), LALAL.AI (all vocals) | passthrough |
| Transcription | Faster-Whisper | OpenAI Whisper | silence segmenter |
| Diarization | pyannote 3.1 | pyannoteAI | single speaker |
| Translation | any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio…) | Claude, OpenAI, DeepL | mock |
| Voice (TTS + cloning) | F5-TTS | ElevenLabs | beep/espeak |
| Lip sync | Wav2Lip, LatentSync | Replicate¹ | none |

¹ Cloud lip-sync uses human-face models — not for 2D anime (see `lipsync.replicate`). Every other
stage has a fully cloud path, so OpenDub can run **without a local GPU** on API keys alone.

Install the local model stack with `make gpu-extras` (Faster-Whisper + Demucs + F5-TTS).

Settings live in `configs/settings.yaml` — written by the UI, documented in
`configs/providers.example.yaml`. Environment variables override the file, e.g.
`OPENDUB_TRANSLATION_ANTHROPIC_API_KEY=sk-ant-…`. Secrets are write-only through the API and
masked everywhere else.

**Adding a provider is one file**: subclass the stage ABC in `server/app/providers/<kind>/`,
declare `meta` (the Settings UI renders its config form automatically), implement one method,
decorate with `@register`. Details in `ARCHITECTURE.md`.

## The editor

- **Timeline** — waveforms, one lane per speaker, dub lane. Click to seek, wheel to pan,
  Ctrl+wheel to zoom, drag segment edges to retime.
- **Player** — toggle original ↔ dubbed audio (`1`/`2`), Space to play, ↑/↓ to walk segments.
- **Inspector** — edit the transcript or translation (with a fits-the-slot meter), set an
  emotion hint, audition takes, **Re-translate** / **Re-voice** just that line.
- **Glossary** — one fixed spelling per recurring name or term, built by the translator on its
  first pass over the whole script and pinned into every translation prompt. Edit a rendering
  and existing lines are renamed; add a pronunciation (a respelling or phonemes) and that is
  what the voice says for it.
- **Transcript** — the whole episode as a list, synced to playback. The fastest way to review.

Edits mark exactly the right downstream work dirty (edit a translation → that line re-voices →
mix and render re-run), and the pipeline only redoes dirty work.

## Spoken dialogue over songs

Demucs and vocal/instrumental separators put speech **and singing** in the same foreground
stem. Classifying song intervals afterwards cannot separate two voices sounding at once.
For dialogue over a song, select a **dialogue separator** in the project's Settings → Separation:

- **AudioShake dialogue** (`separation.audioshake`) requests the documented `dialogue` and
  `music_fx` targets. Configure its paid API key in Settings or
  `OPENDUB_SEPARATION_AUDIOSHAKE_API_KEY`. Running it uploads audio to AudioShake.
- **SAM Audio** (`separation.sam_audio`) uses the prompt `spoken dialogue` and retains
  input minus extracted speech as the background. It is experimental: independent channel
  predictions can affect stereo imaging, and speech versus singing quality needs auditioning.
- **Bandit-v2** (`separation.bandit_v2`) runs the multilingual cinematic DnR model locally:
  speech becomes the dialogue stem, music + effects (singing included) the background. It
  needs the server's `separation` extra, a clone of
  [kwatcharasupat/bandit-v2](https://github.com/kwatcharasupat/bandit-v2) (`repo_dir`) and
  `checkpoint-multi.ckpt` from [Zenodo](https://zenodo.org/records/12701995) (`checkpoint`,
  md5 `fea2868787551b0cff36cfcf7c3622a3`). The weights are **CC BY-SA 4.0** (code Apache-2.0).
  It reconstructs dialogue and songs far better than Demucs, but leaves more of the original
  speech audible in the background under loud music.

After changing the separator, rerun the pipeline from **Separate** to rebuild the transcript,
voice references, takes, and mix. Dialogue stems preserve singing in the background regardless
of the legacy song-mode setting; song detection and per-line song overrides are then unused.
An empty ASR result is valid for a song-only clip with dialogue stems, allowing a background-only
mix. Existing projects retain their prior vocal-stem behavior until separation succeeds.

SAM Audio runs in a separate environment so its ML dependencies do not change the server lock:

```bash
git clone https://github.com/facebookresearch/sam-audio.git /path/to/sam-audio
python3 -m venv /path/to/sam-audio/.venv
/path/to/sam-audio/.venv/bin/python -m pip install /path/to/sam-audio soundfile
/path/to/sam-audio/.venv/bin/hf auth login
```

First request access to the selected SAM checkpoint on Hugging Face. Set `repo_dir` to that
checkout and `python_bin` to its `.venv/bin/python` in Settings. Python 3.11+ is required and
CUDA is recommended; upstream TorchCodec can require FFmpeg shared libraries. Weights download
on the first run unless already cached. The default 10-second chunks with 2-second overlap
bound inference memory; increase them only if GPU memory permits. Outputs preserve source
duration, sample rate, channels and floating-point headroom.

Implementation sources: [SAM Audio setup and API](https://github.com/facebookresearch/sam-audio),
[AudioShake dubbing guide](https://developer.audioshake.ai/remove-dialogue-for-dubbing), and
[AudioShake API schema](https://developer.audioshake.ai/api-reference/openapi.json).
These integrations have automated adapter and pipeline tests; they are not a measured claim
that either model cleanly separates every song/dialogue mixture.

A [real-audio evaluation of Demucs, Bandit-v2 and MERL MRX](docs/SONG_DIALOGUE_EVALUATION.md)
includes measured speech/song separation, model settings, reproduction commands, and listening
comparisons. Bandit improved song preservation and reconstruction in the controlled mixtures,
with more original-speech leakage than Demucs. SAM Audio and AudioShake were excluded from that run.

## Project layout

```
server/   FastAPI backend — pipeline, providers, jobs, media
web/      React + TypeScript editor UI
configs/  provider settings
data/     per-project media + manifest.json
```

`ARCHITECTURE.md` has the full contracts: domain model, provider system, HTTP API.

## Tests

- `make test` — backend end-to-end pipeline over a synthesized video (zero-dep providers: no
  GPU, no network, no downloads) + frontend component tests (Vitest, headless jsdom).
- `make e2e` — drives the real app in headless Chromium (Playwright), library → editor →
  settings, and captures screenshots.

## Benchmarking & quality assessment

For reproducible category-by-category comparisons of local models, use `python -m bench suite`
from `server/`. The [OpenCode benchmarking runbook](docs/OPENCODE_BENCHMARK_RUNBOOK.md) includes
dataset preparation, model configuration, memory limits, resume commands, scoring, and reporting.
The candidate inventory lives in `data/benchmarks/suite.yaml`; hosted inference is excluded.

`server/bench/` measures how each pipeline stage actually performs. `make bench` runs the real
pipeline over every case in `data/benchmarks/cases.yaml` and writes a scored report.

Each stage gets **reference-free** metrics (always) plus **ground-truth** metrics when you supply
reference files:

| stage | reference-free | ground truth (optional files) |
|---|---|---|
| separation | foreground/background loudness balance (not quality) | vocal SI-SDR; dialogue/song overlap metrics (below) |
| transcribe | speech coverage, segments/min | WER / CER (`ref_transcript.jsonl`) |
| translate | time-budget compliance, LLM judge (adequacy + fluency, via your Ollama) | chrF (`ref_translation.jsonl`) |
| tts | degenerate-take rate, duration-clamp rate | *(round-trip WER / speaker-sim slots)* |
| mix | integrated LUFS vs target, lead-in noise floor, dialogue-vs-bed margin | — |
| lipsync | *(SyncNet slot — implemented once a live-action clip exists)* | — |

Plus per-stage wall time, peak VRAM, and realtime factor on every run. Install the ground-truth
extras with `uv sync --locked --inexact --extra dev --extra bench` from `server/`
(jiwer, sacrebleu, soundfile); without them those
metrics simply report "not computed" with a reason.

```bash
make bench                      # all cases
cd server && .venv/bin/python -m bench run moshi
.venv/bin/python -m bench compare results/<old>.json results/<new>.json
```

Add a case by dropping `data/benchmarks/<name>/source.mp4` and listing it in `cases.yaml`; add any
of the ground-truth files next to it to unlock the GT metrics for that case.

Compare separation without running translation, TTS, or creating a project:

```bash
cd server
.venv/bin/python -m bench separate heroine_tarumono_pv \
  --provider separation.demucs --provider separation.sam_audio \
  --asr-provider asr.faster_whisper --output bench/results/dialogue-trial
```

Provider settings use the same configuration/environment as the app. `--options options.json`
overrides them using an object keyed by provider ID. To include AudioShake, add
`--provider separation.audioshake --allow-hosted`; hosted separation or ASR requires that
explicit opt-in. Each run requires a new output directory and saves both stems, optional
transcripts, timings, reference hashes and `results.json`. No model is selected implicitly.

To measure overlapping speech and singing, place these optional references beside the case's
`source.mp4` (or a native `source.wav` when no video exists):

| File | Contents |
|---|---|
| `ref_dialogue.wav` | Isolated spoken dialogue |
| `ref_background.wav` | Singing, instruments and effects, without dialogue |
| `ref_singing.wav` | Isolated singing at its original mixture gain |
| `ref_overlap.jsonl` | Overlap intervals, e.g. `{"start":12.4,"end":16.8}` per line |
| `ref_speech.jsonl` | Speech-only transcript, e.g. `{"start":12.6,"end":14.1,"text":"spoken words"}` per line |

Reference WAVs must share the full source timeline, sample rate, channel layout and gain
(video ingestion produces 48 kHz stereo). Scores do not crop, normalize or align away errors.
Metrics include gain-sensitive dialogue/background SDR, projected dialogue leakage, singing
gain error, and overlap WER/CER when ASR runs. Text scoring selects utterances by midpoint;
annotate boundaries accordingly. Missing/invalid references yield null scores with reasons.
Synthetic tests verify failure detection and routing; listening to real output remains necessary.

## License

OpenDub is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

That covers OpenDub's own source. The AI models and libraries it drives are installed separately
and each carries its **own** license; some model weights (e.g. F5-TTS) are **non-commercial**. If
you plan to use OpenDub commercially, check the upstream license of every provider you enable —
see [NOTICE](NOTICE) for the list.

## Roadmap

- More target languages (the pipeline is language-parameterized; EN is the curated default)
- Per-speaker manual reference audio upload & voice profiles
- Segment splitting/merging in the timeline
- Sidechain ducking + music re-balance in the mix stage
- More providers (Seed-VC voice conversion, CosyVoice, Azure/Google cloud stacks)
