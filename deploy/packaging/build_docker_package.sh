#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/deploy/dist/dsh-memory-docker"
rm -rf "$OUT"
mkdir -p "$OUT/images" "$ROOT/deploy/dist"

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

tar -czf "$ROOT/deploy/dist/dsh-memory-docker-0.2.0.tar.gz" \
  -C "$ROOT/deploy/dist" dsh-memory-docker
sha256sum "$ROOT/deploy/dist/dsh-memory-docker-0.2.0.tar.gz" \
  > "$ROOT/deploy/dist/dsh-memory-docker-0.2.0.tar.gz.sha256"
printf 'Package: %s\n' "$ROOT/deploy/dist/dsh-memory-docker-0.2.0.tar.gz"
