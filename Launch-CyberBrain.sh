#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PORT=8765
python3 -m http.server "$PORT" &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT
if command -v xdg-open >/dev/null 2>&1; then xdg-open "http://localhost:$PORT/index.html"; fi
if command -v open >/dev/null 2>&1; then open "http://localhost:$PORT/index.html"; fi
wait $PID
