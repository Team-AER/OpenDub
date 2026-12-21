#!/usr/bin/env bash
# Regenerate docker/torch-requirements.txt, the torch layer shared by the server and IndexTTS
# images, from server/uv.lock. The server layer installed on top of it then finds every torch
# and CUDA wheel already satisfied instead of reinstalling it (server/tests/test_docker.py checks
# the pins agree). Run after a torch/torchaudio/torchcodec bump in the lock, then check the
# torchvision pin in docker/lipsync-requirements.txt and docker/xdub-requirements.txt by hand.
set -euo pipefail
cd "$(dirname "$0")/../server"
lock_export=$(mktemp)
trap 'rm -f "$lock_export"' EXIT
uv export --frozen --no-dev --no-emit-project --no-hashes --all-extras -o "$lock_export" >/dev/null
{
  echo "# Torch layer of the OpenDub images (generated from server/uv.lock by docker/update-pins.sh)."
  grep -E '^(torch|torchaudio|torchcodec)==' "$lock_export" | sed -E 's/ ;.*//' |
    uv pip compile --quiet --universal --python-version 3.12 --no-header --no-annotate \
      --constraint "$lock_export" -
} > ../docker/torch-requirements.txt
echo "wrote docker/torch-requirements.txt"
