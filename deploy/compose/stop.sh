#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${COMPOSE_PROJECT_NAME:-dsh-memory-compose}"
cd "$BASE"
set -a
source memory.env
set +a
export MEMORY_MCP_TOKENS="reader:$MEMORY_READER_TOKEN,admin:$MEMORY_ADMIN_TOKEN"
docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml down
