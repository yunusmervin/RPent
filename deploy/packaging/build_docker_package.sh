#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION=$(awk '$1 == "deployment:" {print $2}' "$ROOT/release.yaml")
OUT="$ROOT/deploy/dist/dsh-memory-docker"
ARCHIVE="$ROOT/deploy/dist/dsh-memory-docker-$VERSION.tar.gz"
rm -rf "$OUT"
mkdir -p "$OUT/images" "$ROOT/deploy/dist"

if [[ -z "${MEMORY_MCP_TOKENS:-}" ]]; then
  export MEMORY_MCP_TOKENS="reader:$(openssl rand -hex 32),admin:$(openssl rand -hex 32)"
fi
docker compose -f "$ROOT/deploy/compose/docker-compose.yml" build
tar -cf - -C "$ROOT/deploy/compose" \
  --exclude='memory.env' --exclude='data' --exclude='logs' . | tar -xf - -C "$OUT"
tar -cf - -C "$ROOT/deploy" \
  --exclude='models/Qwen3-VL-Embedding-2B/model.safetensors' models \
  | tar -xf - -C "$OUT"
tar -cf - -C "$ROOT/memory-kernel" --exclude='__pycache__' tools \
  | tar -xf - -C "$OUT"
docker save -o "$OUT/images/memory-stack.tar" \
  rpent-memory-memory-mcp-server:latest \
  rpent-memory-milvus:latest \
  rpent-memory-embedding-server:latest \
  c4pt0r/agfs:latest

cp "$ROOT/release.yaml" "$OUT/"
tar -czf "$ARCHIVE" -C "$ROOT/deploy/dist" dsh-memory-docker
(
  cd "$ROOT/deploy/dist"
  sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256"
)
printf 'Package: %s\n' "$ARCHIVE"
