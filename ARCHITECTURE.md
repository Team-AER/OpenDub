# OpenDub — Architecture

OpenDub is a self-hosted web app that dubs video (anime first) into English while keeping each
speaker's voice and delivery. A fixed pipeline chains pluggable models — local open-source models
or cloud APIs — and an editor-style web UI lets you review and correct every step (transcript,
translation, voice takes) and regenerate single lines.

This document is a map for contributors: what the parts are, how they talk to each other, and the
rules that keep them consistent. The code is the source of truth; paths are given so you can check.

## Components and deployment

```
Browser (React SPA)
   │  REST + Server-Sent Events under /api
   ▼
FastAPI server ── job engine ── pipeline stages ── providers ──┬─ in-process models
   │                                                           ├─ subprocess workers
   ├─ data/projects/<id>/    manifest.json + all media         └─ cloud APIs (httpx)
   └─ configs/settings.yaml  provider options + defaults
```

There is no database: each project is a directory holding its media and one `manifest.json`.

- **Native (development).** `make dev` starts uvicorn on `:8000` (auto-reload) and Vite on `:5173`,
  which proxies `/api` to `127.0.0.1:8000`. `make serve` builds the UI and lets FastAPI serve
  everything on `:8000` (`server/app/main.py` mounts `web/dist` at `/`). All commands live in the
  root `Makefile`.
- **Docker Compose (project `opendub`).** `docker-compose.yml` runs two services by default: `opendub` (API
  + built UI on `:8000`, published on `OPENDUB_BIND`, default `127.0.0.1`) and `indextts` (the IndexTTS-2.5 worker, reached at
  `indextts:7000`; it loads its model on the first take). State lives in named volumes only.
  The optional `local-llm` profile adds Ollama.
  `docker-compose.dev.yml` adds a Vite `web` service and hot reload via `docker compose watch`.

The app has no login, so only bind it to a network you trust.

## Repository layout

```
OpenDub/
├── server/                 # Python 3.12 FastAPI backend (uv-managed, venv in server/.venv)
│   ├── app/
│   │   ├── main.py         # app factory, lifespan, route mounting, serves the built web UI
│   │   ├── config.py       # paths + settings persistence (configs/settings.yaml, env overrides)
│   │   ├── models.py       # pydantic domain models                          ← CONTRACT
│   │   ├── store.py        # project persistence: data/projects/<id>/manifest.json
│   │   ├── jobs.py         # async job engine + event bus (feeds SSE)
│   │   ├── subtitles.py    # SRT parsing and validation
│   │   ├── api/            # REST + SSE routes: projects, segments, jobs, providers, media, events
│   │   ├── pipeline/       # orchestrator.py (what runs when), stages.py (one function per stage),
│   │   │                   # audio.py (fit/mix), prosody.py, glossary.py, subtitle_mapping.py
│   │   ├── providers/      # base.py (ABCs + registry) ← CONTRACT; one package per provider kind
│   │   └── media/          # ffmpeg.py (probe/extract/mux/...), waveform.py (peaks JSON)
│   ├── bench/              # benchmark harness (`make bench`)
│   └── tests/              # pytest; mock providers run the whole pipeline with no ML deps
├── web/                    # React 18 + TypeScript (strict) + Vite + zustand
│   ├── src/
│   │   ├── types.ts        # mirrors models.py field for field (snake_case)    ← CONTRACT
│   │   ├── api/client.ts   # typed REST client + SSE subscription              ← CONTRACT
│   │   ├── state/store.ts  # the zustand app store
│   │   ├── theme.css       # design tokens (dark + light)
│   │   ├── views/          # Library, Editor, Settings
│   │   ├── editor/         # Player, Timeline, Inspector, TranscriptList, PipelineBar, RunView, ...
│   │   └── components/     # TopBar, primitives (Button, Select, Modal, ...), Toasts, StageFailure
│   └── e2e/                # Playwright tests (headless Chromium)
├── configs/                # providers.example.yaml; settings.yaml is generated at runtime
├── docker/                 # image build helpers (version pins, model download, volume scripts)
├── docs/                   # model evaluation notes and runbooks
└── data/projects/          # per-project media + manifest (gitignored)
```

## Pipeline

The stage order is fixed: `STAGE_ORDER` in `server/app/models.py`. `ingest`, `mix` and `render`
are pure ffmpeg; every other stage delegates to the provider chosen in the project's `pipeline`
config. Each stage is one `run_<stage>` function in `server/app/pipeline/stages.py`.

| stage        | provider kind         | reads                                | writes (paths relative to the project dir) |
|--------------|-----------------------|--------------------------------------|--------------------------------------------|
| `ingest`     | — (ffmpeg)            | uploaded `source.<ext>`              | `playback.mp4` (browser-playable), `audio/original.wav` (48 kHz stereo), `media` info, `waveforms/original.json` |
| `separate`   | `separation`          | `audio/original.wav`                 | `audio/vocals.wav`, `audio/background.wav`, `waveforms/vocals.json`; records `separation_target` |
| `analyze` | optional steps | stems and source video | audio and picture analysis |
| `transcribe` | `asr` + `diarization` | `audio/vocals.wav`                   | replaces `segments[]` and `speakers[]`; `speakers/<id>/reference.wav` (the speaker's longest spoken lines, up to ~30 s) |
| `songs`      | `song_detection`      | both stems + segments                | `song_detected` / `song_score` per segment, automatic `song_regions` |
| `translate`  | `translation`         | `source_text`, neighbouring lines, delivery hint, slot length, glossary | `translated_text`; builds the project `glossary` on the first run |
| `synthesize` | `tts`                 | `translated_text`, speaker reference, the line's own source audio | `audio/segments/<seg>/take_<n>.wav`, appended to `takes[]`, `active_take_id` set |
| `mix`        | — (ffmpeg)            | active takes, both stems             | `audio/dub_vocals.wav`, `audio/song_vocals.wav` (kept original vocals, if any), `audio/dub_mix.wav`, `audio/dub_mix.m4a` (editor preview), `waveforms/dub_mix.json` |
| `lipsync`    | `lipsync`             | `playback.mp4` + `audio/dub_mix.wav` | `render/lipsync.mp4` |
| `review` | optional steps | mix and active takes | review reports |
| `render`     | — (ffmpeg)            | lip-synced video if that stage is `done`, else `playback.mp4`; + `audio/dub_mix.wav` | `render/dubbed.mp4` |

Analyze and Review skip when no steps are enabled. Other optional stages include `songs` (song mode is `dub`, or the separator already
isolates dialogue), `translate` (an English script was imported) and `lipsync` (`lipsync.none`).

**Voice and delivery.** Every TTS request carries two reference clips: the speaker reference (who
is talking) and a clip of the line itself (how it was said; a very short line borrows adjacent
lines of the same speaker). The text hint is `Segment.delivery()`: the user's `emotion` if set,
otherwise `emotion_detected`, which `pipeline/prosody.py` measures from the source audio relative
to that speaker's norm ("loud, animated"). The same hint goes into the translation prompt.

**Glossary.** The first translate run asks the translation provider for one fixed rendering per
recurring name or term (`Project.glossary`). After that the glossary belongs to the user. It is
sent with every translation request, and an entry's `pronunciation` replaces the written name in
the text sent to TTS (`pipeline/glossary.py`).

**Mix.** Each active take is trimmed of edge silence and time-stretched to its slot, with the rate
clamped to 0.8–1.25 (`pipeline/audio.py`; the applied factor is stored as `Take.rate_factor`). A
take that is still too long may run on until just before the next line. The background keeps the
level it had relative to the voice in the source. With `keep_untranscribed_vocals` on, original
vocals that no segment covers (laughs, shouts, lines the ASR missed) are kept instead of going
silent.

### Songs

`Project.song_mode` is `dub` (sung lines are dubbed like dialogue) or `keep_original` (sung
passages keep their original vocals; only spoken lines are dubbed).

- `Project.keeps_original(seg)` (TS: `keepsOriginal(p, s)`) is the **only** gate for "this line
  plays the original audio". Translate, synthesize, mix, the orchestrator's run checks, segment
  regeneration and the UI all go through it. It is true when `song_mode == "keep_original"`, the
  stems are vocal stems (`separation_target == "vocals"`) and the segment is a song.
- A segment is a song when `song_override` says so, otherwise when `song_detected` does. Only the
  songs stage writes `song_detected` / `song_score`; only `PATCH /segments` writes `song_override`.
  Keeping the two apart means re-detection never undoes a manual choice.
- In the mix, `audio.song_keep_spans()` collects the kept spans, and `audio/song_vocals.wav` (the
  original vocals, faded at the edges and ducked under dubbed lines) becomes a third mix input.
- Separators that output dialogue only (`separation_target == "dialogue"`) leave singing in
  `background.wav`. It survives without any song handling, so the `songs` stage is skipped.

### Subtitle-script mode

A project can take its English lines from an uploaded `.srt` instead of machine translation
(`Project.script_source == "english_srt"`, chosen at upload or imported later).

- `server/app/subtitles.py` validates the file (UTF-8, at most 2 MiB, numbered cues, no overlaps,
  nothing past the end of the video) and the cues are stored in `subtitle_cues`.
- Transcription and diarization still run, because voices and timing come from the source audio.
  `pipeline/subtitle_mapping.py` then matches cues to transcribed segments by time overlap. Lines
  of one speaker under the same cue are merged; anything it cannot place safely (several speakers
  under one cue, a cue with no speech) is left for the user and listed in `subtitle_warnings`.
- The `translate` stage is `skipped` and `translate_dirty` is never set. Synthesis refuses to
  start while a dubbed line has no English text, no speaker, or overlaps its neighbour.

### Dirty tracking / invalidation

Editing never re-runs anything by itself; it marks what is out of date (`api/segments.py`,
`api/projects.py`).

| edit                                                       | effect                                    |
|------------------------------------------------------------|-------------------------------------------|
| segment `source_text`                                      | `translate_dirty` + `synth_dirty` (only `synth_dirty` in subtitle-script mode) |
| segment `translated_text`, `speaker_id`, `emotion`, timing | `synth_dirty`                             |
| segment `active_take_id`                                   | no segment flag; `mix` onwards is dirty   |
| segment `song_override`                                    | the line joins or leaves the dub; flags are set as needed |
| project provider choice                                    | that stage onwards is dirty; a new translation or TTS provider flags every segment |
| project `song_mode`                                        | `songs` onwards is dirty                  |
| project glossary                                           | renamed terms are rewritten in translations; affected lines get `synth_dirty` |

When a segment becomes dirty, every later stage that was `done` or `error` turns `dirty`
(`Project.mark_downstream_dirty`). `translate` and `synthesize` only process segments that are
dirty or have no result yet, so re-running them is cheap.

`POST .../pipeline/run` without a stage list starts at the first stage that still has work and
runs everything after it; with a list it runs exactly those stages, in pipeline order.
Regenerating one segment runs translate and/or synthesize for that line and marks `mix` onwards
dirty — it does **not** re-run the mix.

### Jobs

`server/app/jobs.py` holds the job engine and the event bus. Job kinds are `ingest` (started
automatically by an upload), `pipeline` and `segment`.

- One job runs at a time per project; different projects run concurrently. Jobs live in memory
  (the 50 most recent finished ones are kept) and do not survive a restart.
- The orchestrator reloads the project before every stage and saves with `store.save_merged`,
  which re-applies edits the user made while the stage was running.
- If a stage fails or is cancelled the run stops, that stage is marked `error`, and stages that
  never started return to their earlier status.
- Cancelling kills subprocesses. In-process model inference runs in a thread and cannot be
  interrupted; it finishes in the background and its output is discarded.

## Domain model (contract — mirrored in web/src/types.ts)

`server/app/models.py` defines the data shapes and `web/src/types.ts` mirrors them field for field
in snake_case. **Change both files together.**

| type             | what it holds                                                                   |
|------------------|---------------------------------------------------------------------------------|
| `Project`        | name, languages, `media`, `pipeline`, `stages`, `speakers`, `segments`; song settings (`song_mode`, `song_regions`, `separation_target`, `keep_untranscribed_vocals`); `glossary`; subtitle fields (`script_source`, `subtitle_cues`, `subtitle_warnings`, ...) |
| `Segment`        | one line: `start`/`end` (seconds), `speaker_id`, `source_text`, `translated_text`, `emotion`, `emotion_detected`, `notes`, `takes[]`, `active_take_id`, the two dirty flags, the song fields |
| `Take`           | one synthesized attempt: `path`, `duration`, `provider_id`, `rate_factor`       |
| `Speaker`        | `name`, `color`, `reference_path`                                               |
| `PipelineConfig` | one `ProviderChoice {provider_id, options}` per provider kind; defaults are the zero-dependency providers |
| `StageState`     | `status` (`pending`, `queued`, `running`, `done`, `dirty`, `error`, `skipped`), `detail`, `updated_at` |
| `Job`            | `kind`, `stages`, `segment_id`, `status`, `progress` (0–1), current `stage`, `message`, `error` |

IDs are `<prefix>_<8 hex chars>` (`uuid4().hex[:8]`) with the prefixes `prj_`, `seg_`, `spk_`,
`take_`, `job_`. Times are float seconds. The types handed to providers (`TranslationRequest`,
`TTSRequest`, `ASRSegment`, ...) sit at the bottom of `models.py` and are server-only.

**Skip ranges (keep the original).** `Project.skip_ranges: TimeRange[]` are spans excluded from
dubbing. `pipeline/regions.py` normalizes them and derives `Segment.skipped` (midpoint inside a
range, or ≥ 50 % overlap); skipped lines are never translated or voiced, the mix splices
`audio/original.wav` back in over those spans with 50 ms crossfades (`audio.splice_ranges`, before
mastering so levels match), and lip sync overlays the original picture there
(`ffmpeg.overlay_ranges`). Editing ranges marks `mix`+ dirty.

**Anchors.** `GET /projects/{pid}/anchors` merges shot changes (`ffmpeg` scene score, cached in
`analysis/scenes.json` at ingest), dialogue silences (`silencedetect` over `vocals.wav`, cached in
`analysis/silences.json` at separate) and segment edges into one sorted list the timeline draws
under its ruler; `?refresh=1` re-runs the detectors. `GET /projects/{pid}/filmstrip` builds a
contact sheet (`analysis/filmstrip.jpg`) for the timeline's video row.

**Versions.** Every pipeline run that completes `mix` snapshots the on-disk state to
`versions/<vid>/` (`meta.json` = `Version`, `state.json` = `VersionState`, copies of
`dub_mix.wav` / `playback_dub.mp4` / `dubbed.mp4` / the waveform, hardlinks of take files and
speaker references — take files are immutable but `run_transcribe` deletes the directory).
Manual snapshots and restores go through `/versions`; restore refuses while a job runs, first
snapshots the working state as a `pre_restore` version when it is not already a version, then
copies outputs back and relinks takes. `Project.active_version_id` names the version the working
state equals; every mutation route clears it. A project has one working `target_lang`; changing it
snapshots the current dub, flags every line for re-translation and re-voicing, and versions carry
their own `target_lang`, so dubs in several languages coexist as lineages (`Take.lang` records
the language each take was voiced in).

## Capability map

`server/app/capabilities.py` is the declarative registry of the **41 capabilities** in the
inference map (phases A–G: audio in, picture in, text, voice, audio out, picture out, judges).
Each `Capability` names its provider `kind`, the macro stage it runs in, a `slot`
(`pre`/`post` = run by the stage's step loop around the stage body; `inline` = the stage body
consults it), a `tier`, hard `needs` / soft `uses` dependencies, an optional feature gate
(`lipsync` / `subtitles`), an always-available builtin provider and its own `params`.

- The six original kinds are capabilities too (A1 separation, A4 asr, A6 diarization,
  C2 translation, D1 tts, F1 lipsync); their provider choice stays in the `PipelineConfig` field
  of the same name. Every other capability is configured in `PipelineConfig.capabilities[<id>]`
  (`CapabilityChoice {enabled, provider_id, options, params}`).
- **Simple mode** = `apply_preset(cfg, preset, runtime, lipsync, subtitles)`: writes concrete
  choices for all 41 (presets `minimal` | `balanced` | `max`; runtimes `builtin` | `local` |
  `cloud`, falling back cloud → local → builtin when no provider is `available()`, with notes).
  New projects default to `minimal` + `builtin`. **Advanced mode** edits one capability at a time
  and flips `preset` to `custom`.
- `resolve(cfg)` is the single answer to "what will run": explicit choice → preset membership →
  dependency closure (`needs` are switched on) → feature gates → core capabilities are always
  on → a `<kind>.off` provider means off. Each result carries a human `reason`.
- Stages `analyze` (after `separate`) and `review` (before `render`) have no body: they run
  their enabled steps and are `skipped` when none are. A failing step is recorded in
  `StageState.steps[<capability id>]` and never fails the stage.
- Adding a capability provider: subclass `StepProvider` in `server/app/providers/steps/`,
  `meta.id = "<kind>.<slug>"`, implement `run(ctx: StepContext, progress) -> str`, `@register`.
- E5 (watermark + provenance) is registered but tier `deferred`: in no preset, not implemented.

Roadmap and per-capability builtins/providers: `docs/plans/capability-map-implementation.md`.
Model picks per capability under three compute budgets (DGX Spark / unconstrained / API):
`docs/model-candidates-by-compute.md`.

## Provider system (contract)

A provider is one model integration. `server/app/providers/base.py` defines seven kinds, each with
an abstract base class: `separation`, `asr`, `diarization`, `song_detection`, `translation`, `tts`,
`lipsync`.

To add one, create `server/app/providers/<kind>/<slug>.py`, subclass the kind's ABC and decorate
the class with `@register`. `load_all()` imports every module in those packages at startup, so
there is no list to maintain. A provider declares:

- `meta: ProviderMeta` — `id` (`"<kind>.<slug>"`), `kind`, `name`, `description`, `runtime` (`local`
  or `cloud`) and `fields: [ConfigField]`. The Settings UI builds its forms from these fields, so a
  new option needs no frontend work. Separation providers also set `separation_target`.
- `available(deep=False) -> (ok, reason)` — a cheap check (is the package importable, is the key
  set). `deep=True` is used by "Test connection" and may call the network.
- the kind's async method (`separate`, `transcribe`, `diarize`, `detect`, `translate`,
  `synthesize`, `sync`), which reports through a `progress(fraction, message)` callback.
- Options are read with `self.opt()`, `self.opt_bool()` and `self.opt_float()`: values from YAML
  or environment variables may arrive as strings, and these helpers convert them safely.

**The server must start with no ML packages installed.** Provider modules import heavy libraries
inside methods, never at module level, and `available()` must not load a model. The same goes for
helper modules (files starting with `_`), because `load_all()` imports them too. Heavy work runs in
`asyncio.to_thread` or a subprocess so the event loop stays free.

Current providers (ids are `<kind>.<name>`):

| kind             | zero-dependency default | local                                         | cloud (API key)                  |
|------------------|-------------------------|-----------------------------------------------|----------------------------------|
| `separation`     | `passthrough`           | `demucs`, `bandit_v2` (dialogue), `sam_audio` (dialogue, experimental) | `lalalai`, `audioshake` (dialogue) |
| `asr`            | `mock` (silence-based segmenter) | `faster_whisper`                     | `openai_whisper`                 |
| `diarization`    | `single_speaker`        | `ecapa_cluster`, `pyannote` (needs a HF token) | `pyannote_api`                  |
| `song_detection` | `heuristic`             | `ast` (AudioSet classifier)                   | —                                |
| `translation`    | `mock`                  | `openai_compatible` (Ollama, vLLM, LM Studio, ...), `gemma4` (the same client with Gemma 4 proxy defaults) | `anthropic`, `openai`, `deepl` |
| `tts`            | `mock` (espeak-ng if installed, else tones) | `f5_tts`, `chatterbox`, `indextts` | `elevenlabs`                    |
| `lipsync`        | `none`                  | `wav2lip`, `latentsync`, `xdub` (experimental anime preview, clips up to 3 s) | `replicate` |

A new project uses the zero-dependency column unless `settings.yaml` sets other defaults.

**Providers that run outside the server process.** Some models cannot share the server's Python
environment, so the provider only launches them and relays progress:

- `separation.demucs` and `separation.bandit_v2` run as a subprocess of the server's own
  interpreter (Bandit-v2 also needs a checkout: `repo_dir`, `checkpoint`).
- `separation.sam_audio`, `lipsync.wav2lip`, `lipsync.latentsync` and `lipsync.xdub` run in the
  model's own checkout with its own interpreter (`repo_dir`, `python_bin`).
- `tts.indextts` talks to a long-lived worker (`tts/_indextts_runner.py`) that keeps the model
  loaded. Locally it is a child process speaking JSON lines. With the `endpoint` option
  (`host:port`) the same protocol goes over TCP — that is the Docker `indextts` service. Audio is
  passed as file paths, so both sides must see the data directory at the same path.

**Settings.** Provider options are stored in `configs/settings.yaml` (written by the Settings UI,
gitignored, mode 600 because it may hold API keys):

```yaml
providers: { <provider_id>: { <field_key>: value } }
defaults:  { <kind>: <provider_id>, song_mode: keep_original }   # seeds NEW projects only
```

- An environment variable overrides a stored value:
  `OPENDUB_<PROVIDER_ID, dots as underscores, upper case>_<FIELD>`, for example
  `OPENDUB_TRANSLATION_ANTHROPIC_API_KEY`. The Compose file uses this to point path options at
  container paths. When a stage runs, the project's own `ProviderChoice.options` go on top.
- Which provider a project uses is stored in the project (`Project.pipeline`). No API writes
  `defaults:` — edit the YAML (see `configs/providers.example.yaml`).
- Secret fields are write-only through the API: they come back masked as `"•••"`, and sending the
  mask back means "leave unchanged".
- `OPENDUB_DATA_DIR`, `OPENDUB_CONFIGS_DIR` and `OPENDUB_ROOT` relocate the directories.
  `server/app/config.py` reads them once, at import time.

## HTTP API (contract — prefix `/api`)

Routes live in `server/app/api/*.py`; the UI calls them only through `web/src/api/client.ts`.
Errors are JSON `{detail}` with a matching status code.

| method + path                                   | purpose                                             |
|-------------------------------------------------|-----------------------------------------------------|
| `GET /health`                                   | `{ok, version}`                                     |
| `GET /projects`                                 | `ProjectSummary[]`, newest first                    |
| `POST /projects`                                | multipart `{file, name?, source_lang?, target_lang?, script_source?, subtitle_file?}` → `Project`; an ingest job starts automatically |
| `GET /projects/{pid}`                           | `Project`                                           |
| `PATCH /projects/{pid}`                         | any of `{name, source_lang, target_lang, pipeline, song_mode, keep_untranscribed_vocals, glossary}` → `Project` |
| `DELETE /projects/{pid}`                        | cancels the project's jobs, deletes it → `{ok}`     |
| `PUT /projects/{pid}/subtitles`                 | multipart `{subtitle_file}`: import or replace the English SRT → `Project`; 409 while a job is active |
| `PATCH /projects/{pid}/segments/{sid}`          | any of `{source_text, translated_text, speaker_id, start, end, emotion, notes, active_take_id, song_override}` → `Segment` (applies the dirty rules) |
| `POST /projects/{pid}/segments/{sid}/regenerate`| `{stages: ("translate"\|"synthesize")[]}` → `Job`   |
| `PATCH /projects/{pid}/speakers/{spid}`         | `{name?, color?}` → `Speaker`                       |
| `POST /projects/{pid}/pipeline/run`             | `{stages?: StageKey[]}` → `Job`                     |
| `GET /jobs?project_id=`                         | `Job[]`, active plus recent, newest first           |
| `POST /jobs/{job_id}/cancel`                    | `Job`                                               |
| `GET /projects/{pid}/events`                    | Server-Sent Events, see below                       |
| `GET /media/{pid}/{path}`                       | a file from the project directory (checked against path traversal) |
| `GET /projects/{pid}/waveform/{asset}`          | `{version, sample_rate, peaks}`; `asset` is `original`, `vocals` or `dub_mix`; `peaks` is flattened min/max pairs, 50 pairs per second |
| `GET /providers`                                | `ProviderInfo[]` (`{meta, available, reason, configured_options}`, secrets masked) |
| `PUT /settings/providers/{provider_id}`         | `{options}` → `ProviderInfo`                        |
| `POST /providers/{provider_id}/check`           | `{available, reason}` (the deep check)              |

**Events.** The stream carries `project` events (the full `Project` JSON) and `job` events (a
`Job`). On connect it sends the current project and any active jobs, then live updates, with a
keep-alive ping every 15 s. Progress events are throttled to about four per second.

Additional editor routes under `/api` include

- `GET /capabilities`, `GET /projects/{pid}/capabilities` and `POST /projects/{pid}/pipeline/preset`
- `POST /projects/{pid}/segments/{sid}/split`, `merge-next` and `transcribe`
- `PUT /projects/{pid}/skip-ranges`, `GET /projects/{pid}/anchors` and `GET /projects/{pid}/filmstrip`
- `GET` and `POST /projects/{pid}/versions`, `PATCH` and `DELETE /projects/{pid}/versions/{vid}`, and `POST /projects/{pid}/versions/{vid}/restore`
- `GET /system/models` and `POST /system/models/unload`

## Web GUI

Editor layout (an NLE shell):

```
┌ Title bar: project · JA → EN · duration │ Run / progress │ Export · Settings ──────────────┐
├ Status strip: 11 stages as dots + labels (click → popover: detail, run only / run from) ───┤
├ Sidebar (Script | Versions | Cast) ┬ Viewer (black, transport bar) ┬ Inspector (Line|Speaker|Info)┤
├ Timeline: toolbar (tools, snapping, zoom, fit, exclude range) · headers │ ruler + scene strip ┤
│   V filmstrip ▸ ORIGINAL waveform ▸ one lane per speaker ▸ DUB waveform; range selection,   │
│   skip regions (hatched "keep original"), skimmer + playhead                                  │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

- The store owns: `playhead` (written each rAF by Player), `seekRequest {t, nonce}` (Player
  consumes), `playing`, `rate`, `audioTrack: original|dub`, `zoom` (px/s, 2–500), `scrollX`
  (seconds at left edge), `selection` / `skipSelection`, `range {start,end}`, `editing`
  (script row + field), `anchors`, `filmstrip`, `versions`, `previewVersionId`, plus data + actions.
- Dub preview: the `<video>` source swaps between `playback.mp4`, `playback_dub.mp4` and a
  version's `playback_dub.mp4` (same picture, different audio) so one media clock drives both;
  position is restored across the swap.
- Script panel: sentence-by-sentence inline correction (Enter commits + next row, Tab
  source→translation, Esc reverts); word spans seek on click and underline low-confidence ASR
  words; per-row actions (play, re-translate, re-voice, split, merge, keep original, delete).
- Keyboard map: `docs/plans/editor-redesign.md` §7.

### Compact layout


A single-page app with three views. There is no router: `view` in the zustand store
(`web/src/state/store.ts`) decides which one renders.

- **Library** — project cards and drag-and-drop upload. The upload dialog picks the source
  language and whether the English script comes from translation or an SRT file.
- **Editor** — the workspace below.
- **Settings** — one page per provider kind: choose the provider for the open project, fill in its
  options (forms generated from `ConfigField[]`), see availability and "Test connection". The song
  mode and "keep untranscribed vocals" switches are on the song-detection page.

```
┌───────────────────────────────────────────────────────────────────────┐
│ TopBar: project name · Run · Export dub · Glossary · Settings · theme │
│ PipelineStepper: one chip per stage (status, details, failures)       │
├─────────────────┬──────────────────────────────┬──────────────────────┤
│ Script          │ Player                       │ Line inspector       │
│ TranscriptList, │ video, original / dub audio, │ texts, speaker,      │
│ SubtitleImport  │ playback rate                │ delivery, song       │
│                 │                              │ toggle, takes, regen │
├─────────────────┴──────────────────────────────┴──────────────────────┤
│ Timeline (canvas): ruler ▸ original waveform ▸ one lane per speaker   │
│ ▸ dub waveform. Click to seek, drag a segment edge to retime, wheel   │
│ to pan, Ctrl/Cmd + wheel to zoom                                      │
└───────────────────────────────────────────────────────────────────────┘
```

- `editor/RunView.tsx` replaces the workspace during a multi-stage run and shows live progress.
  `editor/PipelineBar.tsx` holds the stepper, failure banners and Run controls;
  `components/StageFailure.tsx` turns raw stage errors into readable messages.
- The store holds the data (`projects`, `project`, `providers`, `jobs`, `waveforms`), the editor
  state (`selection`, `playhead`, `playing`, `audioTrack`, `zoom` in px/s clamped to 2–500,
  `scrollX`, `seekRequest`), toasts and the theme.
- Opening a project subscribes to its event stream. Events sent while disconnected are lost, so
  every (re)connect re-fetches the project and waveforms.
- The Player writes `playhead` continuously and consumes `seekRequest`. For the dub it plays
  `audio/dub_mix.m4a` in an `<audio>` element kept in sync with the muted video, and shows
  `render/lipsync.mp4` once lip sync is done.
- Keyboard (`editor/useKeyboard.ts`): Space play/pause, ←/→ ±1 s (Shift ±5 s), ↑/↓ previous/next
  segment, `+`/`-` zoom, `1`/`2` original/dub audio, Esc clears the selection. Shortcuts are
  ignored while typing in a field.

The two editor layouts share the same project store and pipeline.

## Conventions

- **Keep the contracts in sync.** `models.py` and `types.ts` change together; all API calls go
  through `web/src/api/client.ts`.
- **Media paths are relative to the project directory.** Only `server/app/store.py` resolves
  absolute paths (and rejects path traversal), so a data directory can be moved or mounted
  elsewhere.
- **ffmpeg goes through `server/app/media/ffmpeg.py`**, which always passes
  `-y -hide_banner -loglevel error` and raises with the tail of stderr on failure. Add a helper
  there instead of shelling out elsewhere. (Two existing call sites run ffmpeg themselves:
  `media/waveform.py` and `providers/asr/mock.py`.)
- **No global mutable state** outside the `jobs.py` and `store.py` singletons.
- **Never block the event loop.** Route handlers are async; blocking or CPU-heavy work goes to
  `asyncio.to_thread` or a subprocess.
- **Python:** type hints, pydantic v2, `pathlib`, ruff-clean, line length 100. No formatter is
  configured, so do not reformat whole files.
- **TypeScript:** strict mode, no `any`, named exports, function components and hooks, no
  semicolons, single quotes.
- **Time display:** `formatTime` in `web/src/types.ts` works in integer milliseconds to avoid
  floating-point display errors. Keep it that way.
- **Tests:** `server/tests/` (pytest; `conftest.py` points the data and config directories at a
  temp location before `app` is imported), `web/src/**/*.test.*` (Vitest + jsdom) and `web/e2e/`
  (Playwright, which starts its own backend and Vite). Run `make lint` and `make test` before
  calling a change done, and `make e2e` when `web/` changed.
