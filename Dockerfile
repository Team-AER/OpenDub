# syntax=docker/dockerfile:1.7
#
# OpenDub images for NVIDIA GPUs, built for the host's platform: linux/arm64 (DGX Spark / GB10,
# GH200) or linux/amd64. docker-compose.yml builds the `server` and `indextts` targets.
#
# Layers are ordered by how often they change, so an app edit rebuilds only the last few MB:
#   runtime-base  CUDA base image, Ubuntu's Python, FFmpeg, then torch (docker/torch-requirements.txt)
#   server        locked third-party deps (server/uv.lock) -> Bandit-v2 code -> web UI -> app code
#   indextts      IndexTTS-2.5's own deps on the same torch layer (Docker is the isolation, no venv)
# Packages go into the image's system Python. A uv constraint pins the torch layer so no later
# install can swap torch for another build (the same idea as NGC's /etc/pip/constraint.txt).
# NGC's PyTorch images are not used as the base: they ship no torchaudio, and PyPI's torchaudio is
# ABI-incompatible with NGC's torch. OpenDub's separation, TTS and diarization need it.
#
# Platform knobs (build args, set from docker-compose.yml):
#   CUDA_VERSION    CUDA base image. Must not exceed the host driver's CUDA version (nvidia-smi):
#                   PyPI torch bundles its own CUDA 13 libraries, the image only adds the driver
#                   interface. 13.0.x matches the R580 drivers the DGX Spark ships with.
#   CT2_CUDA_ARCHS  arm64 only: SM targets for the CTranslate2 (faster-whisper) build, because
#                   PyPI's aarch64 CTranslate2 wheels are CPU-only. 121 = GB10, 90 = GH200;
#                   ';'-separated for several. amd64 uses PyPI's CUDA 12 wheel and skips the build.

ARG CUDA_VERSION=13.0.2
ARG UBUNTU_VERSION=24.04
ARG NODE_VERSION=24.21.0
ARG UV_VERSION=0.13.0

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---- web UI: static output, so build it natively even when cross-building ----
FROM --platform=$BUILDPLATFORM node:${NODE_VERSION}-bookworm-slim AS web-deps
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,id=opendub-npm,target=/root/.npm npm ci --no-audit --no-fund

FROM web-deps AS web-build
COPY web/ ./
RUN npm run build

# Vite dev server for docker-compose.dev.yml (`docker compose watch` syncs the source in).
FROM web-deps AS web-dev
COPY web/ ./
EXPOSE 5173
CMD ["npx", "vite", "--host", "0.0.0.0"]

# ---- CTranslate2 with CUDA for arm64 (build-only stage; only the wheel leaves it) ----
FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS ct2-build
ARG CT2_VERSION=4.8.1
ARG CT2_CUDA_ARCHS=121
ARG BUILD_JOBS=12
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake make g++ python3.12-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# googletest/cxxopts are only for tests and the CLI (googletest's pinned commit can't be fetched shallow)
RUN git clone -q --depth 1 --branch v${CT2_VERSION} https://github.com/OpenNMT/CTranslate2.git . \
    && git submodule update --init --depth 1 -- third_party/thrust third_party/cpu_features \
        third_party/spdlog third_party/ruy third_party/cutlass \
    && git -C third_party/ruy submodule update --init --depth 1 -- third_party/cpuinfo
# CMake 3.28's FindCUDA doesn't know Blackwell arch names: pass the -gencode flags directly.
RUN flags=""; for arch in $(echo "$CT2_CUDA_ARCHS" | tr ';,' '  '); do \
        flags="${flags:+$flags;}-gencode=arch=compute_${arch},code=sm_${arch}"; done \
    && sed -i "s|^  cuda_select_nvcc_arch_flags(ARCH_FLAGS \${CUDA_ARCH_LIST})|  set(ARCH_FLAGS \"$flags\")|" CMakeLists.txt \
    && grep -q '^  set(ARCH_FLAGS "-gencode' CMakeLists.txt \
    && cmake -S . -B build -Wno-dev -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/ct2 \
        -DWITH_MKL=OFF -DWITH_RUY=ON -DOPENMP_RUNTIME=COMP -DWITH_CUDA=ON -DWITH_CUDNN=OFF \
        -DCUDA_DYNAMIC_LOADING=ON -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda -DBUILD_CLI=OFF \
    && cmake --build build -j"$BUILD_JOBS" && cmake --install build
RUN --mount=from=uv,source=/uv,target=/bin/uv --mount=from=uv,source=/uvx,target=/bin/uvx \
    --mount=type=cache,id=opendub-uv,target=/root/.cache/uv \
    cd python && CTRANSLATE2_ROOT=/opt/ct2 uv build --wheel --python /usr/bin/python3.12 -o /dist . \
    && LD_LIBRARY_PATH=/opt/ct2/lib uvx --python /usr/bin/python3.12 --from auditwheel --with patchelf \
        auditwheel repair -w /wheels /dist/ctranslate2-*.whl

FROM scratch AS ct2-wheel-arm64
COPY --from=ct2-build /wheels/ /
FROM scratch AS ct2-wheel-amd64
FROM ct2-wheel-${TARGETARCH} AS ct2-wheel

# ---- pinned third-party code (fetched by BuildKit; no git in the images) ----
FROM scratch AS bandit-src
ADD https://github.com/kwatcharasupat/bandit-v2.git#d5563d9031e95fdaa3e5a73d5020b9a0df61adb6 /
FROM scratch AS indextts-src
ADD https://github.com/index-tts/index-tts.git#d9e41aac89fd00b3d71497fddb287b7f24613712 /

# ---- shared runtime: CUDA base + Python + FFmpeg + torch ----
FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-base-ubuntu${UBUNTU_VERSION} AS runtime-base
ARG OPENDUB_UID=1001
ARG DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON=/usr/bin/python3.12 UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch
# FFmpeg's shared libraries also let torchaudio (via torchcodec) load and save audio natively;
# torchcodec's FFmpeg 6 ops link against libpython, which Ubuntu ships separately.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3.12 \
        libpython3.12t64 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python \
    && useradd --uid "$OPENDUB_UID" --user-group --home-dir /app --no-create-home \
        --shell /usr/sbin/nologin opendub \
    && mkdir -p /app/data /app/configs /cache/huggingface /cache/torch /models \
    && chown -R opendub:opendub /app /cache /models
COPY docker/torch-requirements.txt /etc/opendub/torch-requirements.txt
# The pip CUDA 13 libraries go on the loader path so a CUDA CTranslate2 build finds libcublas.so.13.
RUN --mount=from=uv,source=/uv,target=/bin/uv --mount=type=cache,id=opendub-uv,target=/root/.cache/uv \
    uv pip install --no-deps -r /etc/opendub/torch-requirements.txt \
    && python -c "import sysconfig; print(sysconfig.get_path('platlib') + '/nvidia/cu13/lib')" \
        > /etc/ld.so.conf.d/zz-opendub-pip-cuda.conf \
    && ldconfig
ENV UV_CONSTRAINT=/etc/opendub/torch-requirements.txt

# ---- OpenDub server: API + built UI on :8000 ----
FROM runtime-base AS server
ARG SERVER_EXTRAS="asr separation diarization-local tts tts-chatterbox songs"
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/*
# Third-party deps exactly as locked. Only pyproject.toml and uv.lock are mounted, so app edits
# never invalidate this layer. With a CUDA CTranslate2 wheel (arm64), PyPI's CPU build and the
# CUDA 12 cuBLAS it would need are left out.
RUN --mount=type=bind,source=server/pyproject.toml,target=/src/pyproject.toml \
    --mount=type=bind,source=server/uv.lock,target=/src/uv.lock \
    --mount=type=bind,from=ct2-wheel,target=/ct2 \
    --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,id=opendub-uv,target=/root/.cache/uv \
    set -eu; cd /src; extras=""; for e in $SERVER_EXTRAS; do extras="$extras --extra $e"; done; \
    wheel=$(ls /ct2/*.whl 2>/dev/null || true); skip=""; \
    [ -z "$wheel" ] || skip="--no-emit-package ctranslate2 --no-emit-package nvidia-cublas-cu12 --no-emit-package nvidia-cuda-nvrtc-cu12"; \
    uv export --frozen --no-dev --no-emit-project --no-hashes $extras $skip -o /tmp/requirements.txt; \
    uv pip install -r /tmp/requirements.txt $wheel; \
    rm /tmp/requirements.txt
COPY --link --from=bandit-src / /opt/bandit-v2
COPY --link --from=web-build /web/dist /app/web/dist
COPY --link server/app /app/server/app
WORKDIR /app
USER opendub
ENV OPENDUB_ROOT=/app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--app-dir", "server", "--host", "0.0.0.0", "--port", "8000"]

# ---- IndexTTS-2.5 worker: the tts.indextts protocol over TCP on :7000 ----
FROM runtime-base AS indextts
RUN --mount=type=bind,source=docker/indextts-requirements.txt,target=/tmp/requirements.txt \
    --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,id=opendub-uv,target=/root/.cache/uv \
    uv pip install -r /tmp/requirements.txt
COPY --link --from=indextts-src /indextts /opt/index-tts/indextts
COPY --link --from=indextts-src /LICENSE /opt/index-tts/LICENSE
COPY --link server/app/providers/tts/_indextts_runner.py server/app/providers/tts/_takes.py /opt/opendub/
WORKDIR /opt/index-tts
USER opendub
EXPOSE 7000
CMD ["python", "-u", "/opt/opendub/_indextts_runner.py", "--repo", "/opt/index-tts", \
     "--model-dir", "/models/indextts/checkpoints", "--listen", "0.0.0.0:7000"]
