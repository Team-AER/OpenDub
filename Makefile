.PHONY: setup dev server web build test e2e bench lint gpu-extras \
	docker-build docker-up docker-indextts docker-dev docker-down docker-clean docker-pins

# Server deps are installed from server/uv.lock (exact pinned versions) into server/.venv.
# --locked fails if uv.lock is out of date with pyproject.toml (fix: `cd server && uv lock`).
# --inexact: `uv sync` normally uninstalls anything not in the requested extras, so without it
# `make setup` would silently remove GPU packages installed by `make gpu-extras` (or diarization).
# To get an exact env again, rerun `uv sync --locked --extra ...` in server/ without --inexact.
UV_SYNC = uv sync --locked --inexact --python 3.12

# one-time: install server (core + dev + bench) + web deps
setup:
	cd server && $(UV_SYNC) --extra dev --extra bench
	cd web && npm install

# optional heavy OSS model deps (GPU recommended). diarization (pyannote) stays opt-in:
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

# ---- Docker (docker-compose.yml): everything lives in the `opendub` compose project ----
DC = docker compose --profile indextts -f docker-compose.yml -f docker-compose.dev.yml

docker-build:
	docker compose --profile indextts build

# API + UI on 127.0.0.1:8000 and Ollama; IndexTTS only with docker-indextts
docker-up:
	docker compose up -d --wait

docker-indextts:
	docker compose --profile indextts up -d --wait indextts

# hot reload: edits are synced into the containers, UI with HMR on 127.0.0.1:5173
docker-dev:
	docker compose -f docker-compose.yml -f docker-compose.dev.yml watch

docker-down:
	$(DC) down

# this project's containers, networks and built images; the volumes (models, projects) stay —
# `docker compose down -v` would delete those too
docker-clean:
	$(DC) down --rmi local --remove-orphans

# regenerate the images' torch layer pins after a torch bump in server/uv.lock
docker-pins:
	docker/update-pins.sh
