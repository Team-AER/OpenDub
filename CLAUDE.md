# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Layout & tooling
- `server/` — Python 3.12 FastAPI backend, managed with **uv**. The venv is `server/.venv` (not repo root); invoke tools as `server/.venv/bin/...`.
- `web/` — React 18 + TS (strict) + Vite + zustand, **npm**. No router — views switch via the zustand store.
- All commands live in the root `Makefile` (`make setup|dev|test|lint|e2e|bench|build|serve`).
- Server deps install from `server/uv.lock` via `uv sync --locked --inexact` (into `server/.venv`). `make setup` = core + `dev` + `bench` (bench is needed by `tests/test_bench_metrics.py`); `make gpu-extras` adds `asr,separation,tts`. `diarization` (pyannote) is opt-in: `cd server && uv sync --locked --inexact --extra diarization`.
- Don't use `uv pip install` for project deps (it ignores the lock; e.g. a newer ruff fails `make lint`). After changing deps in `server/pyproject.toml`, run `cd server && uv lock` and commit `uv.lock`.
- torchaudio ≥ 2.9 loads/saves via torchcodec, which needs FFmpeg *shared* libs; with only a static ffmpeg it fails. `tts/f5_tts.py` and `separation/demucs.py` fall back to soundfile — keep `soundfile` in those extras.
- On aarch64, PyPI torch is already a CUDA build, but PyPI `ctranslate2` (faster-whisper) is CPU-only; GPU ASR there needs a source-built wheel.
- `make bench` / `python -m bench` must run from `server/`. Case names are positional (`python -m bench run <case>`), and each run creates a `bench:<case>` project in the real data dir.
- ffmpeg/ffprobe must be on PATH (the backend e2e test needs them too).

## Docker
- `Dockerfile` (targets `server`, `indextts`, `web-dev`) + `docker-compose.yml` (project `opendub`; prod) + `docker-compose.dev.yml` (`watch` hot reload). Drive it with `docker compose` directly (there are no make targets):
  - prod: `docker compose up -d --wait` starts the server, Ollama and the IndexTTS worker. The worker idles at a few MB, loads its ~8 GB model on the first take and holds it until `docker compose stop indextts`.
  - dev: `docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --wait`, then `... watch --no-up` (sync edits; run it under tmux) — or plain `... watch` in the foreground. Back to prod: `docker compose up -d --wait --remove-orphans`.
  - cleanup: `docker compose -f docker-compose.yml -f docker-compose.dev.yml down --rmi local --remove-orphans`. Never add `-v`: the volumes hold the only copy of the weights and projects.
- No venvs in images (packages go into the image's system Python) and no host bind mounts: all state is in `opendub_*` named volumes. Fill them with `docker/copy-into-volume.sh` (it uses `docker cp`, no bind mounts).
- Layer order is deliberate (CUDA base → torch → locked deps → third-party code → UI → app). Install deps through bind-mounted `pyproject.toml`/`uv.lock` only, never `COPY server/`, or an app edit rebuilds the deps layer.
- `docker/torch-requirements.txt` must match `server/uv.lock` (`tests/test_docker.py`); run `docker/update-pins.sh` after a torch bump. `docker/indextts-requirements.txt` is hand-maintained and must not repeat torch-layer packages.
- Base is `nvcr.io/nvidia/cuda:<ver>-base` + PyPI torch, not NGC PyTorch (no torchaudio there; PyPI torchaudio is ABI-incompatible with NGC torch). `CUDA_VERSION` must not exceed the host driver's CUDA version (`nvidia-smi`).
- The UI/API (and dev Vite) port binds to `OPENDUB_BIND` (default `127.0.0.1`); a machine-local, gitignored `.env` can set a LAN address. The app has no auth, so never default it to `0.0.0.0` in the compose files.
- Container paths for host-pathed settings come from `OPENDUB_*` env overrides in the compose file. IndexTTS runs as its own service: the provider's `endpoint` option speaks the runner's protocol over TCP, and both containers mount the data volume at `/app/data`.
- Never run daemon-wide prunes (`docker system/builder/volume prune`): the daemon is shared. Remove only `opendub` resources.

## Verifying changes
- Before calling a change done: `make lint` (ruff + `tsc -b`) and `make test` (pytest + vitest). Also run `make e2e` when `web/` changed. e2e is self-contained: `web/playwright.config.ts` starts its own backend (127.0.0.1:18000) and Vite (15173) against a temp `OPENDUB_DATA_DIR`/`OPENDUB_CONFIGS_DIR` (never reusing `make dev`'s servers), and `web/e2e/global-setup.ts` seeds a "Demo Episode" project via the upload + mock-pipeline API.
- Single tests: `cd server && .venv/bin/python -m pytest tests/test_e2e.py::<name> -q`; `cd web && npx vitest run src/types.test.ts -t "<name>"`.
- No formatter is configured (no `ruff format`, no prettier) — don't reformat files wholesale. Python line length is 100.
- `server/tests/conftest.py` sets `OPENDUB_DATA_DIR`/`OPENDUB_CONFIGS_DIR` before any `app` import because `app/config.py` captures paths at import time. Don't import `app` in a way that bypasses this.

## Architecture
- Pipeline stage order is `STAGE_ORDER` in `server/app/models.py`: ingest → separate → transcribe → songs → translate → synthesize → mix → lipsync → render. ingest/mix/render are pure ffmpeg; the rest go through providers. `songs` is skipped unless `Project.song_mode == "keep_original"`.
- Providers: `server/app/providers/<kind>/<slug>.py`, subclass the kind ABC in `providers/base.py`, decorate with `@register`. `load_all()` auto-imports every module — no manual registration. Use `/add-provider` for the full checklist.
- **The server must boot with zero ML deps installed**: provider modules import heavy libs lazily inside methods, and `available()` stays cheap.
- Per-project provider choice lives in the project's `PipelineConfig` (defaults = zero-dep fallbacks); `defaults:` in `configs/settings.yaml` apply only to new projects (no API sets them — edit the YAML).
- Settings: `configs/settings.yaml` (gitignored, written by the UI). Env override per field: `OPENDUB_<PROVIDER_ID dots→underscores, UPPER>_<FIELD>`, e.g. `OPENDUB_TRANSLATION_ANTHROPIC_API_KEY`. Secrets are masked as `"•••"` by the API; receiving the mask back means "unchanged".
- Song handling: `Project.song_mode` (`dub` | `keep_original`). `Project.keeps_original(seg)` (TS `keepsOriginal(p, s)`) is the *only* gate — translate/synthesize/mix, `_stage_needs_run`, regenerate and the UI all filter through it. `Segment.song_detected`/`song_score` are written only by the songs stage; `song_override` only by PATCH /segments (never clobber one with the other). Kept spans come from `audio.song_keep_spans()`; the mix adds `audio/song_vocals.wav` (original vocals, gain-enveloped) as a third amix input.
- Editing segments sets dirty flags (source_text → translate+synth dirty; translation/speaker/timing → synth dirty; any dirty segment dirties mix/lipsync/render). A segment regen does not auto-run mix.

## Contracts & conventions
- `server/app/models.py` and `web/src/types.ts` must stay in exact sync (snake_case field names). API calls go through `web/src/api/client.ts`.
- ffmpeg is invoked only via `server/app/media/ffmpeg.py`.
- Media paths are stored relative to the project dir; only `server/app/store.py` resolves absolute paths.
- No global mutable state outside the `jobs.py` and `store.py` singletons.
- IDs: `uuid4().hex[:8]` with prefixes `seg_`, `spk_`, `take_`, `job_`, `prj_`.
- Times are float seconds rounded to 3 decimals on the backend; `formatTime` in `web/src/types.ts` works in integer milliseconds (`Math.round(t*1000)`) to avoid float display bugs — keep it that way.
- TS: no `any`, named exports, function components; semicolon-less, single quotes.
- Vite proxies `/api` to `127.0.0.1:8000`, not `localhost` (Node resolves localhost to `::1`; uvicorn binds IPv4). `OPENDUB_API_PORT` overrides the proxy's backend port.
- `ARCHITECTURE.md` is partly stale (old theme tokens, old project name). Treat the code as the source of truth; you don't need to update that file.

## Git
- Committing directly to `main` is fine. Commit subjects are imperative and capitalized ("Add …", "Fix …"), with no conventional-commit prefixes.
- Don't rewrite published history; fix mistakes with a follow-up commit.
