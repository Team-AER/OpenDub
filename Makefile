.PHONY: setup dev server web build test e2e bench lint gpu-extras

# Server deps are installed from server/uv.lock (exact pinned versions) into server/.venv.
# --locked fails if uv.lock is out of date with pyproject.toml (fix: `cd server && uv lock`).
# --inexact: `uv sync` normally uninstalls anything not in the requested extras, so without it
# `make setup` would silently remove packages installed by `make gpu-extras` or an opt-in extra.
# To get an exact env again, rerun `uv sync --locked --extra ...` in server/ without --inexact.
UV_SYNC = uv sync --locked --inexact --python 3.12

# one-time: install server (core + dev + bench) + web deps
setup:
	cd server && $(UV_SYNC) --extra dev --extra bench
	cd web && npm install

# optional heavy OSS model deps (GPU recommended): asr, separation, tts, songs. Every other extra
# (diarization, diarization-local, tts-chatterbox, bench-data, bench-ml) is opt-in, one at a time:
#   cd server && uv sync --locked --inexact --extra diarization
gpu-extras:
	cd server && $(UV_SYNC) --extra dev --extra bench --extra asr --extra separation --extra tts --extra songs

# run both dev servers (API :8000, UI :5173 with proxy)
dev:
	@trap 'kill 0' INT; \
	( cd server && .venv/bin/uvicorn app.main:app --reload --port 8000 ) & \
	( cd web && npm run dev ) & \
	wait

server:
	cd server && .venv/bin/uvicorn app.main:app --reload --port 8000

web:
	cd web && npm run dev

# production: build UI, then serve everything from FastAPI on :8000
build:
	cd web && npm run build

# listens on every network interface (0.0.0.0) and the app has no login: trusted networks only
serve: build
	cd server && .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000

test:
	cd server && .venv/bin/python -m pytest tests/ -x -q
	cd web && npm run test

# real-browser end-to-end (headless Chromium; auto-starts both servers)
e2e:
	cd web && npm run e2e

# run the pipeline over data/benchmarks/*, score per-stage metrics, write server/bench/results/
bench:
	cd server && .venv/bin/python -m bench run $(CASES)

lint:
	cd server && .venv/bin/python -m ruff check app tests bench
	cd web && npx tsc -b
