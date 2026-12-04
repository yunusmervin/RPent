#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"
set -a
source memory.env
set +a
VENV_DIR="${MEMORY_VENV:-$BASE/.venv}"
if [[ -z "${MEMORY_READER_TOKEN:-}" || -z "${MEMORY_ADMIN_TOKEN:-}" ]]; then
  echo "Missing MCP token; run ./install.sh to generate reader/admin tokens" >&2
  exit 2
fi
MEMORY_MCP_PORT="${MEMORY_MCP_PORT:-8765}"
MEMORY_PROFILE="${MEMORY_PROFILE:-full}"
if [[ "$MEMORY_PROFILE" == "edge" ]]; then
  state="$BASE/data/edge-demo-episode.json"
  $VENV_DIR/bin/python scripts/rpent_episode_smoke.py \
    --url "http://127.0.0.1:$MEMORY_MCP_PORT/mcp" \
    --token "$MEMORY_ADMIN_TOKEN" \
    --reader-token "$MEMORY_READER_TOKEN" \
    --state "$state"
  ./stop.sh
  ./start.sh
  $VENV_DIR/bin/python scripts/rpent_episode_smoke.py \
    --url "http://127.0.0.1:$MEMORY_MCP_PORT/mcp" \
    --token "$MEMORY_ADMIN_TOKEN" \
    --reader-token "$MEMORY_READER_TOKEN" \
    --state "$state" \
    --query-only
else
  $VENV_DIR/bin/python scripts/dsh_session_smoke.py \
    --url "http://127.0.0.1:$MEMORY_MCP_PORT/mcp" \
    --token "$MEMORY_ADMIN_TOKEN" \
    --reader-token "$MEMORY_READER_TOKEN"
fi
