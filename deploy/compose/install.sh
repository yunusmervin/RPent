#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${COMPOSE_PROJECT_NAME:-dsh-memory-compose}"
cd "$BASE"

for command in docker openssl; do
  command -v "$command" >/dev/null 2>&1 || {
    echo "Required command not found: $command" >&2
    exit 2
  }
done
docker compose version >/dev/null 2>&1 || {
  echo "Docker Compose plugin is required" >&2
  exit 2
}
if [[ ! -f memory.env ]]; then
  cp memory.env.example memory.env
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
export MEMORY_MCP_TOKENS="reader:$MEMORY_READER_TOKEN,admin:$MEMORY_ADMIN_TOKEN"
export MEMORY_BIND_IP="${MEMORY_BIND_IP:-127.0.0.1}"
export MEMORY_MCP_PORT="${MEMORY_MCP_PORT:-8765}"
export MEMORY_ROBOT="${MEMORY_ROBOT:-dsh}"
export MEMORY_VERSION="${MEMORY_VERSION:-prod-v1}"
export MEMORY_MCP_READ_ONLY="${MEMORY_MCP_READ_ONLY:-0}"
export AGFS_CONFIG="${AGFS_CONFIG:-./agfs-config.dsh.yaml}"
if [[ -d "$BASE/tools" ]]; then
  export MEMORY_TOOLS_DIR="$BASE/tools"
else
  export MEMORY_TOOLS_DIR="$BASE/../../memory-kernel/tools"
fi
if [[ -d "$BASE/models/Qwen3-VL-Embedding-2B" ]]; then
  DEFAULT_MODEL_DIR="$BASE/models/Qwen3-VL-Embedding-2B"
else
  DEFAULT_MODEL_DIR="$BASE/../models/Qwen3-VL-Embedding-2B"
fi
MODEL_SUPPORT_DIR="${MODEL_SUPPORT_DIR:-$DEFAULT_MODEL_DIR}"
MODEL_DIR="${QWEN_MODEL_DIR:-$DEFAULT_MODEL_DIR}"
if [[ "$MODEL_DIR" != /* ]]; then
  MODEL_DIR="$BASE/$MODEL_DIR"
fi
if [[ "$MODEL_SUPPORT_DIR" != /* ]]; then
  MODEL_SUPPORT_DIR="$BASE/$MODEL_SUPPORT_DIR"
fi
export QWEN_MODEL_DIR="$MODEL_DIR"

if [[ "${LOAD_IMAGES:-0}" == "1" ]]; then
  docker load -i images/memory-stack.tar
fi
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  sha256sum -c SHA256SUMS

docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml build
fi

if [[ ! -f "$MODEL_DIR/model.safetensors" ]]; then
  mkdir -p "$MODEL_DIR"
  docker run --rm \
    -v "$MODEL_DIR:/models/Qwen3-VL-Embedding-2B" \
    rpent-memory-embedding-server:latest \
    python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-VL-Embedding-2B", local_dir="/models/Qwen3-VL-Embedding-2B")'
fi
if [[ "$MODEL_DIR" != "$MODEL_SUPPORT_DIR" ]]; then
  cp -a --update=none "$MODEL_SUPPORT_DIR/." "$MODEL_DIR/"
fi

docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml \
  run --rm --no-deps --entrypoint python \
  memory-mcp-server /scripts/bootstrap_dsh_corpus.py

docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml up -d

healthy=0
for _ in $(seq 1 150); do
  healthy=$(docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml ps | grep -c 'healthy' || true)
  if [[ "$healthy" -ge 4 ]]; then
    break
  fi
  sleep 2
done
if [[ "$healthy" -lt 4 ]]; then
  docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml ps
  docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml logs --tail=80
  exit 1
fi

docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml ps
printf '\nMemory MCP is ready: http://%s:%s/mcp\n' \
  "$MEMORY_BIND_IP" "$MEMORY_MCP_PORT"
printf 'Run the demo: %s/demo.sh\n' "$BASE"
