#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"
set -a
source memory.env
set +a
VENV_DIR="${MEMORY_VENV:-$BASE/.venv}"
THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-$BASE/../../third_party}"
if [[ -z "${MEMORY_READER_TOKEN:-}" || -z "${MEMORY_ADMIN_TOKEN:-}" ]]; then
  echo "Missing MCP token; run ./install.sh to generate reader/admin tokens" >&2
  exit 2
fi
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
mkdir -p logs pids
MODEL_DIR="${QWEN_MODEL_DIR:-$BASE/../models/Qwen3-VL-Embedding-2B}"
if [[ "$MODEL_DIR" != /* ]]; then
  MODEL_DIR="$BASE/$MODEL_DIR"
fi

start_process() {
  local name=$1
  shift
  local pidfile="pids/$name.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "$name already running with PID $(cat "$pidfile")"
    return
  fi
  rm -f "$pidfile"
  nohup "$@" > "logs/$name.log" 2>&1 &
  echo $! > "$pidfile"
  echo "$name started with PID $(cat "$pidfile")"
}

wait_tcp() {
  local name=$1
  local port=$2
  local pid
  pid=$(cat "pids/$name.pid")
  for _ in $(seq 1 150); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$name exited during startup; see logs/$name.log" >&2
      return 1
    fi
    if (echo > "/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
      return 0
    fi
    sleep 2
  done
  echo "$name did not become ready; see logs/$name.log" >&2
  return 1
}

trap './stop.sh' ERR

if [[ "$MEMORY_PROFILE" == "full" ]]; then
  start_process agfs \
    "$THIRD_PARTY_DIR/agfs/lib/ld-musl-x86_64.so.1" \
    --library-path "$THIRD_PARTY_DIR/agfs/lib" \
    "$THIRD_PARTY_DIR/agfs/bin/agfs-server" \
    -c "$BASE/agfs-config.generated.yaml" \
    -addr "$AGFS_HOST:$AGFS_PORT"
  for _ in $(seq 1 50); do
    if curl -fsS "http://127.0.0.1:$AGFS_PORT/api/v1/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.2
  done
  curl -fsS "http://127.0.0.1:$AGFS_PORT/api/v1/health" >/dev/null
elif [[ -f pids/agfs.pid ]] && kill -0 "$(cat pids/agfs.pid)" 2>/dev/null; then
  echo "AGFS is still running; stop the full profile before switching to edge" >&2
  exit 1
else
  rm -f pids/agfs.pid
fi

embedding_command=(
  "$VENV_DIR/bin/memory-embedding-server"
  --host "$EMBEDDING_HOST" --port "$EMBEDDING_PORT"
  --embedding-model-path "$MODEL_DIR"
)
if [[ "$MEMORY_PROFILE" == "full" ]]; then
  embedding_command+=(--agfs-endpoint "http://127.0.0.1:$AGFS_PORT")
else
  embedding_command+=(
    --localfs-root "$BASE/data/corpus/$MEMORY_ROBOT/_internal/agfs"
  )
fi
start_process embedding "${embedding_command[@]}"
wait_tcp embedding "$EMBEDDING_PORT"

export MEMORY_MCP_TOKENS="reader:$MEMORY_READER_TOKEN,admin:$MEMORY_ADMIN_TOKEN"
mcp_command=(
  "$VENV_DIR/bin/memory-mcp-server"
  --profile "$MEMORY_PROFILE"
  --host "$MEMORY_MCP_HOST" --port "$MEMORY_MCP_PORT"
  --memory-dir "$BASE/data/corpus" --robot "$MEMORY_ROBOT"
  --memory-version "$MEMORY_VERSION"
  --milvus-uri "$BASE/data/milvus/episodes.db"
  --embedding-endpoint "http://127.0.0.1:$EMBEDDING_PORT"
)
if [[ "$MEMORY_PROFILE" == "full" ]]; then
  mcp_command+=(--agfs-endpoint "http://127.0.0.1:$AGFS_PORT")
fi
if [[ -n "${MEMORY_FLEET_ID:-}" ]]; then
  mcp_command+=(--fleet-id "$MEMORY_FLEET_ID")
fi
start_process mcp "${mcp_command[@]}"
wait_tcp mcp "$MEMORY_MCP_PORT"

./status.sh
