#!/usr/bin/env bash
# CORTEX — Artificial Cognition v4.0.0 Cross-Platform Launcher (macOS Apple Silicon & Linux)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PORT="${CORTEX_PORT:-8765}"
URL="http://127.0.0.1:${PORT}/index.html?v=4.0.0"

echo "Starting CORTEX — Artificial Cognition v4.0.0 on ${URL} ..."
if command -v open >/dev/null 2>&1; then
  (sleep 1 && open "$URL") &
elif command -v xdg-open >/dev/null 2>&1; then
  (sleep 1 && xdg-open "$URL") &
fi

exec python3 "$ROOT/server/cortex_server.py" --host 127.0.0.1 --port "$PORT"
