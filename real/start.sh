#!/usr/bin/env bash
# Start the RUA station for the real SO-101. RUA finds the arm by its USB serial under arms/<serial>/.
# Usage: real/start.sh [extra rua serve options, e.g. --camera wrist=0]
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
# The arm registry is this repo unless .env points elsewhere.
export SO101_SETUP_DIRECTORY="${SO101_SETUP_DIRECTORY:-$repo}"

if curl -sf -o /dev/null http://127.0.0.1:8792/state; then
  echo "A station is already running on port 8792. Stop it (Ctrl-C in its terminal) first." >&2
  exit 1
fi

uv sync --locked --quiet
exec uv run --locked rua serve --profile auto --local-only-no-remote-cameras \
  --work-directory "${HEBBIAN_STATION_DIR:-/tmp/hebbian-station}" "$@"
