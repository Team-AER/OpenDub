# Build the web UI, then run the FastAPI server which serves both API and UI on :8000.
FROM node:20-slim AS webbuild
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN npm install
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg espeak-ng \
    && rm -rf /var/lib/apt/lists/*
# Install exactly the versions pinned in server/uv.lock (--locked fails if it is stale).
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /uvx /bin/
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/server/.venv/bin:$PATH"
WORKDIR /app
# LICENSE is referenced by pyproject's license-files and needed to build the project
COPY LICENSE ./
COPY server/pyproject.toml server/uv.lock server/
RUN cd server && uv sync --locked --no-install-project --no-cache
COPY server/app server/app
RUN cd server && uv sync --locked --no-cache
# Optional heavy OSS model extras — uncomment to bake into the image (large!):
# RUN cd server && uv sync --locked --no-cache --extra asr --extra separation --extra tts
COPY configs/providers.example.yaml configs/
COPY --from=webbuild /web/dist web/dist
ENV OPENDUB_ROOT=/app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--app-dir", "server", "--host", "0.0.0.0", "--port", "8000"]
