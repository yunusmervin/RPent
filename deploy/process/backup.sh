#!/usr/bin/env bash
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"
for name in agfs embedding mcp; do
  pidfile="pids/$name.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "Stop Memory services before backup: ./stop.sh" >&2
    exit 2
  fi
done
if [[ ! -d data ]]; then
  echo "No data directory to back up" >&2
  exit 2
fi
output="${1:-$BASE/backups/memory-backup-$(date -u +%Y%m%dT%H%M%SZ).tar.gz}"
mkdir -p "$(dirname "$output")"
tar -czf "$output" -C "$BASE" data
(
  cd "$(dirname "$output")"
  sha256sum "$(basename "$output")" > "$(basename "$output").sha256"
)
printf 'Backup: %s\n' "$output"
