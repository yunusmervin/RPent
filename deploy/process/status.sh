#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"
set -a
source memory.env
set +a
MEMORY_MCP_HOST="${MEMORY_MCP_HOST:-127.0.0.1}"
MEMORY_MCP_PORT="${MEMORY_MCP_PORT:-8765}"
MEMORY_PROFILE="${MEMORY_PROFILE:-full}"
names=(agfs embedding mcp)
if [[ "$MEMORY_PROFILE" == "edge" ]]; then
  echo "agfs: disabled (edge LocalFS)"
  names=(embedding mcp)
fi
for name in "${names[@]}"; do
  if [[ -f "pids/$name.pid" ]] && kill -0 "$(cat "pids/$name.pid")" 2>/dev/null; then
    echo "$name: running PID $(cat "pids/$name.pid")"
  else
    echo "$name: stopped"
  fi
done
echo "MCP endpoint: http://$MEMORY_MCP_HOST:$MEMORY_MCP_PORT/mcp (profile=$MEMORY_PROFILE)"
