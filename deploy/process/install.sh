#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"

for command in git curl openssl sha256sum; do
  command -v "$command" >/dev/null 2>&1 || {
    echo "Required command not found: $command" >&2
    exit 2
  }
done

UV="$BASE/../../third_party/uv/bin/uv"
KERNEL_DIR="${MEMORY_KERNEL_DIR:-$BASE/../../memory-kernel}"
export UV_CACHE_DIR="$BASE/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$BASE/.python"
export UV_PYTHON_DOWNLOADS=auto

if [[ ! -f memory.env ]]; then
  cp memory.env.example memory.env
  sed -i "s/replace-with-a-random-reader-token/$(openssl rand -hex 32)/" memory.env
  sed -i "s/replace-with-a-different-random-admin-token/$(openssl rand -hex 32)/" memory.env
  chmod 600 memory.env
fi
set -a
source memory.env
set +a
if [[ -z "${MEMORY_READER_TOKEN:-}" ]]; then
  MEMORY_READER_TOKEN=$(openssl rand -hex 32)
  printf '\nMEMORY_READER_TOKEN=%s\n' "$MEMORY_READER_TOKEN" >> memory.env
fi
if [[ -z "${MEMORY_ADMIN_TOKEN:-}" ]]; then
  MEMORY_ADMIN_TOKEN=$(openssl rand -hex 32)
  printf '\nMEMORY_ADMIN_TOKEN=%s\n' "$MEMORY_ADMIN_TOKEN" >> memory.env
fi
if [[ "$MEMORY_READER_TOKEN" == "$MEMORY_ADMIN_TOKEN" ]]; then
  echo "MEMORY_READER_TOKEN and MEMORY_ADMIN_TOKEN must differ" >&2
  exit 2
fi
export MEMORY_READER_TOKEN MEMORY_ADMIN_TOKEN
export AGFS_HOST="${AGFS_HOST:-127.0.0.1}"
export AGFS_PORT="${AGFS_PORT:-18080}"
export EMBEDDING_HOST="${EMBEDDING_HOST:-127.0.0.1}"
export EMBEDDING_PORT="${EMBEDDING_PORT:-18001}"
export MEMORY_MCP_HOST="${MEMORY_MCP_HOST:-127.0.0.1}"
export MEMORY_MCP_PORT="${MEMORY_MCP_PORT:-8765}"
export MEMORY_ROBOT="${MEMORY_ROBOT:-dsh}"
export MEMORY_VERSION="${MEMORY_VERSION:-prod-v1}"
export MEMORY_MCP_READ_ONLY="${MEMORY_MCP_READ_ONLY:-0}"
export MEMORY_PROFILE="${MEMORY_PROFILE:-full}"
if [[ "$MEMORY_PROFILE" != "full" && "$MEMORY_PROFILE" != "edge" ]]; then
  echo "MEMORY_PROFILE must be full or edge" >&2
  exit 2
fi
if [[ "$MEMORY_PROFILE" == "edge" && "$MEMORY_MCP_HOST" != "127.0.0.1" ]]; then
  echo "edge profile requires MEMORY_MCP_HOST=127.0.0.1" >&2
  exit 2
fi
MODEL_SUPPORT_DIR="$BASE/../models/Qwen3-VL-Embedding-2B"
MODEL_DIR="${QWEN_MODEL_DIR:-$MODEL_SUPPORT_DIR}"
if [[ "$MODEL_DIR" != /* ]]; then
  MODEL_DIR="$BASE/$MODEL_DIR"
fi
export QWEN_MODEL_DIR="$MODEL_DIR"

sha256sum -c SHA256SUMS

if [[ ! -x .venv/bin/python ]]; then
  "$UV" python install 3.11
  "$UV" venv --python 3.11 .venv
fi
if ! .venv/bin/python -c 'import torch' >/dev/null 2>&1; then
  mkdir -p downloads
  wheel='torch-2.15.0+cpu-cp311-cp311-manylinux_2_28_x86_64.whl'
  curl -fL -C - --retry 10 --retry-all-errors --retry-delay 3 \
    --speed-limit 1024 --speed-time 120 \
    'https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl' \
    -o "downloads/$wheel"
  "$UV" pip install --python .venv/bin/python "downloads/$wheel"
fi
if ! .venv/bin/python -c 'import torchvision' >/dev/null 2>&1; then
  "$UV" pip install --python .venv/bin/python \
    torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
fi
"$UV" pip install --python .venv/bin/python \
  -c "$KERNEL_DIR/constraints.txt" "$KERNEL_DIR[embedding]" socksio

if [[ ! -f "$MODEL_DIR/model.safetensors" ]]; then
  mkdir -p "$MODEL_DIR"
  MODEL_DIR="$MODEL_DIR" .venv/bin/python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-VL-Embedding-2B", local_dir=os.environ["MODEL_DIR"])'
fi
if [[ "$MODEL_DIR" != "$MODEL_SUPPORT_DIR" ]]; then
  cp -a --update=none "$MODEL_SUPPORT_DIR/." "$MODEL_DIR/"
fi

.venv/bin/python scripts/init_runtime.py "$BASE"
exec ./start.sh
