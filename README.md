# OpenDub

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Self-hosted, voice-preserving video dubbing studio.**

OpenDub takes a video (anime first), transcribes it, translates it, and re-voices every line in
English — keeping each character's **own voice and emotional delivery**, with optional lip sync.
A video-editor-style web UI lets you scrub the timeline, check every translated line, edit it,
and re-voice a single line in one click.

Every AI stage is pluggable: run open-source models on your own GPU, plug in cloud API keys, or
use the built-in fallbacks that need no model at all.

## How the pipeline works

A dub runs through eleven stages, always in this order:

```
upload → ingest → separate → analyze → transcribe → songs → translate → synthesize → mix → lip sync → review → render
```

| Stage | What it does | Done by |
|---|---|---|
| Ingest | Checks the file, makes a browser-friendly copy, extracts the audio | ffmpeg |
| Separate | Splits the voices from the music and effects | separation provider |
| Analyze | Collect optional picture and audio features | enabled analysis steps |
| Transcribe | Writes down each spoken line with its timing, works out who says it, and cuts a voice reference clip for each speaker | transcription + diarization providers |
| Songs | Marks sung lines so they can keep their original vocals | song detection provider |
| Translate | Translates each line so it fits its time slot | translation provider |
| Synthesize | Voices each translated line in the speaker's cloned voice | voice (TTS) provider |
| Mix | Fits each take to its slot and lays the new voices over the background | ffmpeg |
| Lip sync | Re-times mouth movement to the new audio | lip-sync provider |
| Review | Run optional checks before export | enabled review steps |
| Render | Writes the final `dubbed.mp4` | ffmpeg |

The following stages can be skipped.

- **Analyze** and **Review** run only when their steps are enabled.

- **Songs** runs only when the project's song handling is **Keep original songs**
  (see [Songs and singing](#songs-and-singing)).
- **Translate** is off when you supply your own English script
  (see [Use an English SRT script](#use-an-english-srt-script)).
- **Lip sync** is off while the lip-sync model is **No lip sync**, which is the default.

## How it keeps voice and emotion

- **Voice** — each speaker gets a reference clip (up to about 30 seconds) cut from their own
  longest lines. The voice stage clones that voice with no training ("zero-shot"): F5-TTS,
  Chatterbox or IndexTTS-2.5 locally, or ElevenLabs in the cloud.
- **Emotion** — the local voice models also use each line's *own source audio* as a style
  reference, so the original delivery (shouting, whispering) carries into the dub. OpenDub also
  measures how each line was delivered compared with that speaker's usual level (loud, soft,
  fast, animated…) and passes that to the translator and the voice model as a hint. Type your own
  emotion hint on a line to override it. ElevenLabs has no style-reference input, so there the
  delivery comes from the text alone.
- **Timing** — LLM translators write each line to a time budget (about 18 characters per second)
  so it fits its slot. A take that still runs long may spill into the pause before the next line.
  Any mismatch left after that is time-stretched, within 0.8×–1.25×, and shown as a ×rate note
  next to the take.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) (it sets up Python 3.12 for the server), Node 18+,
and `ffmpeg`/`ffprobe` on your PATH. Optional: an NVIDIA GPU for local models, `espeak-ng` for a
nicer placeholder voice.

```bash
make setup        # server venv + web deps
make dev          # API on :8000, UI on :5173
```

Then:

1. Open http://localhost:5173.
2. Drop in a video (mp4, mkv, mov, webm, avi or m4v), pick its language, and create the project.
3. Press **Run pipeline**.

Out of the box every stage uses a built-in fallback (silence-based segmenter with placeholder
text, mock translator, placeholder voice), so you can try the full workflow — timeline, editing,
re-voicing, render — without installing any model. The result is not a real dub yet.

When you're ready for real models, install them (see [Providers](#providers)), open a project,
and switch its stages to real providers in **Settings**.

`make serve` builds the UI and serves everything from FastAPI on :8000. It listens on every
network interface and OpenDub has no login, so use it only on a trusted network. Or use Docker,
below.

### Docker (NVIDIA GPUs, arm64 or amd64)

The full local model stack runs with plain `docker compose`. It needs Docker with the NVIDIA
Container Toolkit (`--gpus` / CDI). No `nvidia` runtime registration or privileged containers are
required.

```bash
docker compose up -d --wait        # builds on first run
```

This starts two services by default. The local translation server is optional.

| Service | What it is |
|---|---|
| `opendub` | The API and UI, on http://127.0.0.1:8000 |
| `ollama` | Optional local translation server, profile `local-llm` |
| `indextts` | The IndexTTS-2.5 voice worker |

**The images hold code, not model weights.** A fresh stack starts on the built-in fallbacks, just
like the native quick start. Before you select real providers:

- **Translation** uses the [configured proxy](#configuration) when selected.
- **Hugging Face models** — Compose sets `HF_HUB_OFFLINE=1`, so nothing is downloaded from
  Hugging Face at run time. Either copy an existing cache into the volumes with
  `docker/copy-into-volume.sh`, or start the stack with `HF_HUB_OFFLINE=0` to allow downloads.
- **IndexTTS-2.5** — the worker reads its weights from `/models/indextts/checkpoints`.
- **Bandit-v2** — the server expects `/models/bandit_v2/checkpoint-multi.ckpt`.
- **Lip sync** — see [Lip sync](#lip-sync).

`docker/copy-into-volume.sh` copies host files into a service's volume; run it with no arguments
for usage.

For development with hot reload:

```bash
# UI with hot reload on :5173, edits synced into the containers
docker compose -f docker-compose.yml -f docker-compose.dev.yml watch
# back to the production setup afterwards
docker compose up -d --wait --remove-orphans
```

**Opening it to other machines.** The UI/API port is published on `127.0.0.1` by default. To
reach it from other machines, set `OPENDUB_BIND` to the server's LAN address, for example
`OPENDUB_BIND=192.0.2.10` in a `.env` file next to `docker-compose.yml` (gitignored), and browse
to `http://<server>:8000`. OpenDub has no login, so do this only on a trusted network.

Settings you can put in the shell environment or in `.env`:

| Variable | Default | What it does |
|---|---|---|
| `OPENDUB_BIND` | `127.0.0.1` | Address the UI/API port is published on |
| `OPENDUB_PORT` | `8000` | Host port for the UI/API |
| `OPENDUB_WEB_PORT` | `5173` | Host port for the hot-reload UI (dev only) |
| `OPENDUB_CUDA_VERSION` | `13.0.2` | CUDA base image. Must not exceed the host driver's CUDA version, as shown by `nvidia-smi` |
| `OPENDUB_CT2_CUDA_ARCHS` | `121` | arm64 only: GPU targets for the CTranslate2 build (`121` = GB10, `90` = GH200) |
| `OPENDUB_MEM_LIMIT`, `OPENDUB_CPUS` | `48g`, `16` | Memory and CPU limits of the `opendub` container |
| `OLLAMA_KEEP_ALIVE` | `5m` | How long Ollama keeps an idle model loaded |
| `HF_HUB_OFFLINE` | `1` | `0` lets the containers download from Hugging Face |

Good to know:

- **Images.** One `Dockerfile` with shared layers. A CUDA base image holds Ubuntu's Python,
  FFmpeg and PyPI torch, pinned by `docker/torch-requirements.txt` (`docker/update-pins.sh`
  regenerates it from `server/uv.lock`). On top of that come the locked server deps, then the
  UI, then the app code, so an app edit rebuilds only the last layer. IndexTTS gets a separate
  image. On arm64, CTranslate2 (used by Faster-Whisper) is compiled with CUDA because PyPI's
  aarch64 wheels are CPU-only. On amd64 the PyPI wheel is used.
- **State.** Projects, settings, model caches and Ollama models live in the `opendub_*` named
  volumes; nothing is bind-mounted.
- **Paths set by Compose.** Settings that hold container paths or URLs (model folders, Python
  interpreters, the translation endpoint) are set by `OPENDUB_*` variables in `docker-compose.yml`.
  Those win over the Settings page, so change them in the compose file.
- **Memory.** On unified-memory machines (DGX Spark), container memory limits bound only CPU-side
  memory, so GPU memory is managed per service: Ollama holds one model and unloads it when idle,
  and the IndexTTS worker idles at a few MB, loads its model (~8 GB) on the first take and keeps
  it until `docker compose stop indextts`.
- **Cleanup.** `docker compose -f docker-compose.yml -f docker-compose.dev.yml down --rmi local
  --remove-orphans` removes this project's containers, networks and built images,
  and keeps the volumes. Adding `-v` also deletes the volumes, including the model weights and
  projects.

## Providers

Each pipeline stage hands its work to a *provider*: one model or API behind a common interface.
You pick providers per project. Open a project, go to **Settings**, choose the stage, and select
a provider. A provider's configuration (paths, API keys, model names) is shared by all projects.

| Stage | Runs on your machine | Cloud API | Built-in fallback |
|---|---|---|---|
| Separation | Demucs (speech + singing), Bandit-v2 (dialogue), SAM Audio (dialogue, experimental) | AudioShake (dialogue), LALAL.AI (speech + singing) | No separation |
| Transcription | Faster-Whisper | OpenAI Whisper API | Silence segmenter (placeholder text) |
| Diarization | ECAPA clustering, Pyannote 3.1 | pyannoteAI | Single speaker |
| Songs | AudioSet AST classifier | — | Heuristic |
| Translation | Any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio…), Gemma 4 (proxy) | Anthropic Claude, OpenAI GPT, DeepL | Mock translator |
| Voice (TTS + cloning) | F5-TTS, Chatterbox, IndexTTS-2.5 | ElevenLabs | Beep voice (`espeak-ng` if installed) |
| Lip sync | Wav2Lip, LatentSync, X-Dub (anime preview) | Replicate¹ | No lip sync |

¹ Cloud lip sync uses human-face models — not for 2D anime (see `lipsync.replicate`). Every other
stage has a cloud provider or a built-in fallback, so OpenDub can run **without a local GPU** on
API keys alone.

A few things to know when choosing:

- **Diarization** means working out who speaks each line. **Single speaker** does not detect
  speakers: every line shares one voice. Pick ECAPA clustering (no account needed) or pyannote
  (needs a Hugging Face token) for multiple voices.
- **Dialogue vs. speech + singing.** Most separators put speech and singing in the same stem.
  The *dialogue* separators keep singing in the background — see
  [Songs and singing](#songs-and-singing).
- **Songs** providers only run when song handling is **Keep original songs**. The AST classifier
  is experimental on anime and J-pop vocals; the heuristic plus per-line overrides is often the
  better choice there.
- **DeepL** is not dubbing-aware. It ignores emotion, speaker and time budget, so its lines may
  not fit their slots.
- **A provider that is not ready says why** in Settings. A run never falls back to another
  provider on its own; the stage fails with that reason instead.
- **New projects start on the built-in fallbacks.** To start on other providers, add a
  `defaults:` block to `configs/settings.yaml` (see `configs/providers.example.yaml`). The UI
  does not edit defaults.
- A measured comparison of [IndexTTS-2.5 and Chatterbox](docs/INDEXTTS_EVALUATION.md) is in `docs/`.

### Installing local models

| Provider | Native install | In the Docker image |
|---|---|---|
| Faster-Whisper, Demucs, F5-TTS, AST song classifier | `make gpu-extras` | Yes |
| Chatterbox | `cd server && uv sync --locked --inexact --extra tts-chatterbox` | Yes |
| ECAPA clustering | `cd server && uv sync --locked --inexact --extra diarization-local` | Yes |
| Pyannote 3.1 | `cd server && uv sync --locked --inexact --extra diarization`, plus a Hugging Face token | No |
| Bandit-v2 | `make gpu-extras`, plus a code checkout and a checkpoint (see [Spoken dialogue over songs](#spoken-dialogue-over-songs)) | Code yes, checkpoint no |
| SAM Audio | Its own checkout and Python environment (same section) | No |
| IndexTTS-2.5 | Its own checkout and Python environment; set the paths in Settings | Separate `indextts` service; weights not included |
| Wav2Lip, LatentSync, X-Dub | Their own checkouts and Python environments; set the paths in Settings | Code yes, weights no (see [Lip sync](#lip-sync)) |

Models installed through a server extra download their weights on first use. The ones with their
own checkout need the weights their upstream project describes. Cloud providers only need an API
key.

On arm64 Linux, PyPI's CTranslate2 is CPU-only, so a natively installed Faster-Whisper runs on
the CPU unless you build CTranslate2 with CUDA yourself. The Docker image does that build for you.

### Configuration

Settings live in `configs/settings.yaml` — written by the UI, documented in
`configs/providers.example.yaml`. Environment variables override the file. The name is
`OPENDUB_` + the provider ID in capitals with dots as underscores + `_` + the field, e.g.
`OPENDUB_TRANSLATION_ANTHROPIC_API_KEY=sk-ant-…`. Secrets are write-only through the API and
masked everywhere else.

To translate via an OpenAI-compatible proxy, put these values in the ignored Compose
`.env` file. Replace the example URL with a trusted endpoint. For a native server,
export the same variables or set the provider and options in `configs/settings.yaml`.

```dotenv
OPENDUB_DEFAULT_TRANSLATION=translation.openai_compatible
OPENDUB_TRANSLATION_OPENAI_COMPATIBLE_BASE_URL=https://proxy.example.com/v1
OPENDUB_TRANSLATION_OPENAI_COMPATIBLE_MODEL=mistral-5-nano
```

New projects use this provider for translation and glossary generation. Existing projects
keep their provider selection. Choose **OpenAI-compatible** in project settings to switch.
Set `OPENDUB_TRANSLATION_OPENAI_COMPATIBLE_API_KEY` privately if the proxy requires it.
The **Gemma 4 (proxy)** preset requires its own URL. No translation server starts by default.
For an optional local server, enable the `local-llm` Compose profile and explicitly configure
`http://ollama:11434/v1` and an installed model.

**Adding a provider is one file**: subclass the stage ABC in `server/app/providers/<kind>/`,
declare `meta` (the Settings UI renders its config form automatically), implement one method,
decorate with `@register`. Details in `ARCHITECTURE.md`.

## Lip sync

Lip sync is optional and off by default. It changes the picture only: it does not translate
dialogue or generate voices.

To try it:

1. In the editor, pick a model under **Lip-sync model**. The list shows every integration plus
   **No lip sync**. A model that still needs setup is marked "setup needed", and the status
   line says what is missing.
2. Press **Configure lip sync** to set the model's repository and checkpoint paths and Python
   interpreter, or its Replicate API token (the cloud model defaults to `bytedance/latentsync`).
3. Once the **Mix** stage is done, press **Run lip sync & render**. It uses the current dub mix
   and refreshes the export.
4. Switch the player to **Dubbed** to watch the lip-synced video, or **Original** to compare.

The model choice is saved per project; its configuration is shared by all projects.

### Wav2Lip and LatentSync in Docker

The Docker server image includes isolated Wav2Lip and LatentSync 1.6 environments, but not their
weights. Install the weights once into the models volume (about 6 GB downloaded). The download
script needs Python 3.11+, `curl` and `uv` on the host, and the stack must be running:

```bash
python3 docker/download-lipsync.py ~/.local/share/opendub/lipsync/models
docker compose exec --user root indextts mkdir -p /models/lipsync
docker cp ~/.local/share/opendub/lipsync/models/. "$(docker compose ps -q indextts):/models/lipsync/"
docker compose build opendub
docker compose up -d --no-deps --wait opendub
```

The copy goes through the `indextts` container because `opendub` mounts the models volume
read-only.

- The downloader verifies SHA-256 checksums. It fetches the authors' Wav2Lip GAN checkpoint, the
  S3FD face detector, the LatentSync 1.6 UNet, Whisper tiny, the VAE, and face-alignment weights.
- Compose sets the container paths automatically.
- LatentSync 1.6 uses `configs/unet/stage2_512.yaml`. `stage2.yaml` is the 256-pixel
  configuration for older checkpoints.
- Face detection runs on the CPU; the lip-sync networks use CUDA.
- The pinned upstream compatibility patches and the isolated dependency lock are in
  `docker/prepare-lipsync.py` and `docker/lipsync.lock.txt`.

### Anime

Wav2Lip, LatentSync and the Replicate models are trained on human faces. On drawn faces they
often fail with "Face not detected", and a run that does succeed can produce human-looking lips.
When face detection fails, the editor offers **Render without lip sync**, which keeps the
original animation under your dubbed audio.

**X-Dub (anime preview)** uses a separate anime face detector and the public
[X-Dub](https://github.com/KlingAIResearch/X-Dub) model. It is experimental and limited:

- Upload a **clip of at most 3 seconds showing the speaker**. It does not process whole episodes.
- It follows the first clear face and tolerates up to two missed frames in a row.
- It stops tracking at a shot change, when more than one face is visible, or when the face is
  lost for longer. It does not identify speakers across cuts.
- Uncertain frames and later shots keep their original animation. The finished preview reports
  how many frames were animated and how many were left unchanged.
- It needs at least five confidently tracked frames, and a CUDA GPU. Inference can take several
  minutes.

Review the generated appearance and mouth timing. A good short clip is not a quality guarantee
for other anime.

The Docker image includes X-Dub's isolated runtime. Install its optional weights (~30 GB)
separately:

```bash
python3 docker/download-xdub.py ~/.local/share/opendub/lipsync/models/xdub
docker compose exec --user root indextts mkdir -p /models/lipsync/xdub
docker cp ~/.local/share/opendub/lipsync/models/xdub/. "$(docker compose ps -q indextts):/models/lipsync/xdub/"
docker compose build opendub
docker compose up -d --no-deps --wait opendub
```

Model revisions and checksums are recorded in `docker/xdub-models.json`. The runtime pins are
in `docker/xdub-requirements.txt`, on top of the shared lip-sync media lock. X-Dub shows as
"setup needed" until its weights are installed, and it is never selected automatically.

## The editor

Use **Timeline editor** for word timing, split and merge, skip ranges, speaker controls and
saved versions. Each successful mix saves a version. **Compact** keeps the script, preview
and line inspector accessible on smaller screens. English SRT projects open there by default.

**Settings** offers presets and a map of 41 capabilities. Choose **Providers & songs** for
provider configuration, keys, and song handling. Advanced projects use stricter speech and
timing checks. Set `providers.quality.runtime.strict_delivery` in the settings file to
override this behavior.

The compact editor has a stage strip across the top, three panels (**Script**, **Preview**,
**Line inspector**) and a timeline along the bottom.

- **Stage strip** — every stage with its status. Click a stage to read its details and to run,
  re-run or retry just that stage. A failed stage shows a plain-language summary with the
  technical details one click away. The strip also shows how many lines are translated and voiced.
- **Script** — the whole episode as a list, synced to playback. The fastest way to review.
- **Player** — toggle original ↔ dubbed audio (`1`/`2`), Space to play, ↑/↓ to walk lines,
  ←/→ to step one second (Shift for five).
- **Line inspector** — edit the transcript or translation (with a fits-the-slot meter), change
  the speaker, set an emotion hint, audition takes and choose one, **Re-translate** or
  **Re-voice line**.
- **Timeline** — waveforms, one lane per speaker, dub lane. Click to seek, wheel to pan,
  Ctrl+wheel (or `+`/`-`) to zoom, drag segment edges to retime.
- **Glossary** — one fixed spelling per recurring name or term, built by the translator on its
  first pass over the whole script and pinned into every translation prompt. Edit a rendering
  and existing lines are renamed; add a pronunciation (a respelling or phonemes) and that is
  what the voice says for it.
- **Live run view** — while a run is in progress you can watch the stages, see lines arrive as
  they are transcribed, translated and voiced, name the speakers, or cancel.
- **Export dub** — appears once the render is up to date, and downloads `dubbed.mp4`.

Edits mark exactly the right downstream work dirty (edit a translation → that line re-voices →
mix and render re-run), and the pipeline only redoes dirty work. After edits the run button reads
**Run N changed lines**. Re-voicing a single line does not rebuild the mix; run the pipeline to
update the mix and the video.

## Use an English SRT script

If you already have English subtitles, OpenDub can voice them instead of writing its own
translation.

- **New project:** in the **New project** dialog, set **Script source** to
  **Upload English SRT** and choose an English `.srt` file that matches the video.
- **Existing project:** in the editor's **Script** panel, press **Import English SRT** (or
  **Replace English SRT**). Wait for any running job to finish first.

Transcription and speaker detection still run. OpenDub needs them to know who speaks when and to
clone each speaker's voice. **Translation is off** in this mode: pipeline runs, retries,
source-transcript edits, and translation-provider changes never translate the script.

How subtitles are matched to speech:

- Cues are matched by overlapping timestamps, not cue numbers.
- Cues and spoken lines that belong to the same speaker can be combined, so the English text is
  spoken once.
- Matches that cross speakers, or dialogue with no English cue, are flagged for review. Enter the
  English text in the line inspector before generating speech.
- Cues that the transcription missed stay as editable lines. Assign a speaker before voicing them.

The Script panel lists these mapping warnings and takes you to the first line that needs
attention.

Review signs, sound descriptions, lyrics, and speaking duration: subtitles written for reading
are not always ready to be spoken aloud.

Limits of this first version:

- It accepts numbered UTF-8 `.srt` files (a UTF-8 BOM is fine) up to 2 MiB.
- Cues must not overlap and must end inside the video's duration.
- Basic styling tags (`<i>`, `<b>`, `<font>`, `<br>`, `{\an8}`) are removed; the rest is spoken
  as written.
- It does not translate non-English subtitles or repair timing offsets.

What is saved, and what a re-import resets:

- The original file, the parsed cues, and the original speaker-labelled transcript are saved with
  the project.
- Replacing the SRT rebuilds the line mapping from that transcript and **resets line edits and
  voice takes**.
- Rerunning transcription creates a fresh transcript and reapplies the saved cues.

## Songs and singing

Openings, endings and insert songs need a decision: dub them like dialogue, or keep the original
performance. OpenDub offers two approaches.

### Keep original songs

By default sung lines are translated and voiced like any other line. To keep them instead:

1. Open the project and go to **Settings → Songs**.
2. Set song handling to **Keep original songs**.
3. Run the pipeline. The **Songs** stage marks the sung lines.

Kept lines play their original vocals over the music and are not translated or voiced. If the
detector gets a line wrong, select it and tick or untick **Song — keep original audio** in the
line inspector; **Reset to auto** goes back to the detector's call.

The same Settings page has **Keep original vocals no line covers** (on by default). It keeps
singing, laughs and shouts that no transcribed line covers. Lines the transcription missed then
play in the source language; untick it to drop them.

This approach works per line. It cannot help when someone *talks over* a song, because the
separator puts both voices in the same stem.

### Spoken dialogue over songs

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
voice references, takes, and mix. What changes with a dialogue separator:

- Singing stays in the background automatically, whatever the song handling setting says. Song
  detection and per-line song overrides are then unused.
- A song-only clip with no speech is valid: the mix is the background alone.
- An existing project keeps its previous behavior until the new separation succeeds.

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
server/   FastAPI backend — pipeline, providers, jobs, media; tests/ and bench/
web/      React + TypeScript editor UI; e2e/ browser tests
configs/  provider settings (providers.example.yaml; settings.yaml is written at run time)
docker/   pinned requirements, weight downloaders and helpers for the Docker images
docs/     evaluation write-ups and the benchmarking runbook
data/     projects/<id>/ (media + manifest.json) and benchmarks/
next.md   the experiment currently proposed for a future trial
```

`ARCHITECTURE.md` has the full contracts: domain model, provider system, HTTP API.

## Tests

- `make test` — the backend test suite (pytest), including an end-to-end pipeline run over a
  synthesized video with the built-in providers (no GPU, no network, no downloads), plus the
  frontend component tests (Vitest, headless jsdom).
- `make lint` — ruff for the server and the TypeScript compiler for the UI.
- `make e2e` — drives the real app in headless Chromium (Playwright), library → editor →
  settings and the English SRT flow, and captures screenshots. It starts its own servers on
  ports 18000 and 15173 with throwaway data, so it never touches your projects. First time
  only: `cd web && npx playwright install chromium`.

## Benchmarking & quality assessment

Run the benchmark commands from `server/`. Use `python -m bench arena --help` to
compare models on frozen evaluation packs and `python -m bench gate --help` to check
for regressions between saved reports. See [backend quality](docs/backend-quality.md)
for delivery checks and the [arena guide](server/bench/arena/CONTRIBUTING.md) for workers.

### Comparing local models (`bench suite`)

For reproducible category-by-category comparisons of local models, use `python -m bench suite`
from `server/`. The [OpenCode benchmarking runbook](docs/OPENCODE_BENCHMARK_RUNBOOK.md) includes
dataset preparation, model configuration, memory limits, resume commands, scoring, and reporting.
The candidate inventory lives in `data/benchmarks/suite.yaml`; hosted inference is excluded.

### Scoring the pipeline (`make bench`)

`make bench` runs the real pipeline over every case in `data/benchmarks/cases.yaml` and writes a
scored report to `server/bench/results/`. Each case becomes a `bench:<name>` project in your
library, using the same providers a new project would get.

```bash
make bench                      # all cases
make bench CASES=heroine_tarumono_pv        # one case
cd server
.venv/bin/python -m bench run heroine_tarumono_pv
.venv/bin/python -m bench compare bench/results/<old>.json bench/results/<new>.json
```

Each stage gets **reference-free** metrics (always) plus **ground-truth** metrics when you supply
reference files:

| stage | reference-free | ground truth (optional files) |
|---|---|---|
| separation | foreground/background loudness balance (not quality) | vocal SI-SDR (`ref_vocals.wav`); dialogue/song overlap metrics (below) |
| transcribe | speech coverage, segments/min | WER / CER (`ref_transcript.jsonl`) |
| songs | seconds of kept vocals, whether they survived into the mix | kept-span overlap, sung lines dubbed anyway (`ref_songs.jsonl`) |
| translate | time-budget compliance, LLM judge (adequacy + fluency, via your configured endpoint) | chrF (`ref_translation.jsonl`) |
| tts | degenerate-take rate, duration-clamp rate, round-trip WER, speaker similarity | — |
| mix | integrated LUFS vs target, lead-in level, dialogue-vs-bed margin | — |
| lipsync | *(SyncNet slot — implemented once a live-action clip exists)* | — |

Plus per-stage wall time, peak VRAM, and realtime factor on every run.

`make setup` already installs the ground-truth extras (jiwer, sacrebleu, soundfile). Round-trip
WER and speaker similarity load models and need one more extra:
`cd server && uv sync --locked --inexact --extra bench-ml`. A metric whose dependency or
reference file is missing reports "not computed" with a reason; it is never scored as zero.

Add a case by dropping `data/benchmarks/<name>/source.mp4` and listing it in `cases.yaml`; add any
of the ground-truth files next to it to unlock the GT metrics for that case.

### Comparing separators only (`bench separate`)

Compare separation without running translation, TTS, or creating a project:

```bash
cd server
.venv/bin/python -m bench separate heroine_tarumono_pv \
  --provider separation.demucs --provider separation.sam_audio \
  --asr-provider asr.faster_whisper --output bench/results/dialogue-trial
```

- Provider settings use the same configuration and environment as the app.
  `--options options.json` overrides them using an object keyed by provider ID.
- To include AudioShake, add `--provider separation.audioshake --allow-hosted`. Hosted separation
  or ASR requires that explicit opt-in.
- Each run requires a new output directory. It saves both stems, optional transcripts, timings,
  reference hashes and `results.json`.
- No model is selected implicitly.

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
and each carries its **own** license; some model weights (e.g. F5-TTS) are **non-commercial**,
and others have their own terms (Bandit-v2's weights are CC BY-SA 4.0; IndexTTS-2.5 uses
bilibili's Model Use License). If you plan to use OpenDub commercially, check the upstream
license of every provider you enable — start with [NOTICE](NOTICE) and each provider's
"Provider details & licensing" in Settings.

## Roadmap

- Overlapping speech: recover, transcribe and dub people who talk at the same time. This is the
  currently proposed experiment; see [next.md](next.md).
- Expand target-language coverage across voice providers
- Per-speaker manual reference audio upload & voice profiles
- Segment splitting/merging in the timeline
- Sidechain ducking of the music under dialogue (the mix uses fixed levels today, matched to the
  original's voice-to-music balance)
- More providers (Seed-VC voice conversion, CosyVoice, Azure/Google cloud stacks)
