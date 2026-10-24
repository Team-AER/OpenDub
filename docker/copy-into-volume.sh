#!/usr/bin/env bash
# Copy host files into a compose service's volumes without bind mounts: tar on the host, unpacked
# by `docker cp` into the service's container (created if needed; it doesn't have to be running).
# Ownership is kept (-a), so files owned by the image's `opendub` uid stay readable as that user.
# Copies only; the host originals are left for you to delete once the copy is verified.
#
#   docker/copy-into-volume.sh SERVICE DEST_DIR SRC_DIR [ENTRY...]
#     copies SRC_DIR/ENTRY... (default: all of SRC_DIR) into DEST_DIR inside SERVICE's container
#
# e.g. move a native install's models into the Docker volumes:
#   docker/copy-into-volume.sh opendub /cache/huggingface ~/.cache/huggingface \
#       hub/models--Systran--faster-whisper-large-v3 hub/models--SWivid--F5-TTS
#   docker/copy-into-volume.sh ollama /root/.ollama ~/.ollama models
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
service=$1 dest=$2 src=$3
shift 3
cd "$(dirname "$0")/.."
docker compose create --no-recreate "$service" >/dev/null 2>&1
cid=$(docker compose ps -aq "$service" | head -1)
[ -n "$cid" ] || { echo "no container for service $service" >&2; exit 1; }
if [ $# -eq 0 ]; then set -- .; fi
tar -C "$src" -cf - "$@" | docker cp -a - "$cid:$dest"
echo "copied ${*} from $src to $service:$dest"
