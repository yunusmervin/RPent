#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export DSH_HOME="${DSH_HOME:-$HOME/.dsh-memory}"
export MEMORY_MCP_URL="${MEMORY_MCP_URL:-http://127.0.0.1:8765/mcp}"
if [[ -z "${MEMORY_MCP_TOKEN:-}" ]]; then
  echo "MEMORY_MCP_TOKEN is required for Memory MCP access" >&2
  exit 2
fi
if [[ -z "${KIMI_API_KEY:-}" ]]; then
  echo "KIMI_API_KEY is required for the real model call" >&2
  exit 2
fi

exec "${DSH_BIN:-dsh}" \
  --profile headless \
  --patch "$ROOT/integrations/dsh/config/memory-mcp-headless.patch.yml" \
  --patch "$ROOT/integrations/dsh/config/kimi-model.patch.yml" \
  "$@"
