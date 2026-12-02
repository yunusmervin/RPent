#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION=$(awk '$1 == "deployment:" {print $2}' "$ROOT/release.yaml")
KERNEL_VERSION=$(awk -F '"' '/^version = / {print $2; exit}' "$ROOT/memory-kernel/pyproject.toml")
WHEEL="$ROOT/memory-kernel/dist/memory_kernel-$KERNEL_VERSION-py3-none-any.whl"
OUT="$ROOT/deploy/dist/dsh-memory-process"
ARCHIVE="$ROOT/deploy/dist/dsh-memory-process-$VERSION.tar.gz"
if [[ ! -f "$WHEEL" ]]; then
  echo "Build the kernel wheel first: make -C memory-kernel package" >&2
  exit 2
fi
rm -rf "$OUT"
mkdir -p "$OUT/deploy" "$OUT/memory-kernel/dist" "$ROOT/deploy/dist"

tar -cf - -C "$ROOT/deploy" \
  --exclude='process/memory.env' \
  --exclude='process/data' \
  --exclude='process/logs' \
  --exclude='process/pids' \
  --exclude='process/downloads' \
  --exclude='process/backups' \
  --exclude='process/.venv' \
  --exclude='process/.python' \
  --exclude='process/.uv-cache' \
  --exclude='process/agfs-config.generated.yaml' \
  --exclude='__pycache__' \
  --exclude='models/Qwen3-VL-Embedding-2B/model.safetensors' \
  process models | tar -xf - -C "$OUT/deploy"
tar -cf - -C "$ROOT" third_party | tar -xf - -C "$OUT"
cp "$WHEEL" "$OUT/memory-kernel/dist/"
cp "$ROOT/memory-kernel/constraints.txt" "$OUT/memory-kernel/"
cp "$ROOT/release.yaml" "$OUT/"
(
  cd "$OUT/deploy/process"
  sha256sum \
    "../../memory-kernel/dist/$(basename "$WHEEL")" \
    ../../memory-kernel/constraints.txt \
    ../../release.yaml >> SHA256SUMS
)
tar -czf "$ARCHIVE" -C "$ROOT/deploy/dist" dsh-memory-process
(
  cd "$ROOT/deploy/dist"
  sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256"
)
printf 'Package: %s\n' "$ARCHIVE"
