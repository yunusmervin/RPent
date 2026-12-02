#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${COMPOSE_PROJECT_NAME:-dsh-memory-compose}"
cd "$BASE"
docker compose -p "$PROJECT" --env-file memory.env -f docker-compose.yml down
