#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${COMPOSE_PROJECT_NAME:-dsh-memory-compose}"
cd "$BASE"
set -a
source memory.env
set +a
export MEMORY_MCP_TOKENS="reader:$MEMORY_READER_TOKEN,admin:$MEMORY_ADMIN_TOKEN"
if [[ -d "$BASE/tools" ]]; then
  export MEMORY_TOOLS_DIR="$BASE/tools"
else
  export MEMORY_TOOLS_DIR="$BASE/../../memory-kernel/tools"
fi

docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml exec -T \
  memory-mcp-server python /scripts/dsh_session_smoke.py \
  --url http://127.0.0.1:8765/mcp \
  --token "$MEMORY_ADMIN_TOKEN" \
  --reader-token "$MEMORY_READER_TOKEN"
