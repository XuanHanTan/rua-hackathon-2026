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

# The venue arm's base stands on 2 cm blocks, and on the arm the jaws still stopped about 3 cm above
# the food, so in the arm's model the table is 5 cm below RUA's Z = 0 (the surface under the base).
# Serve RUA's own profiles with the table guard moved down to it, so the jaws can reach food on it.
# Set TABLE_BELOW_BASE_M=0 for an arm standing on the table.
table_below="${TABLE_BELOW_BASE_M:-0.05}"
rua_share="$(uv run --locked python -c 'import sys; print(sys.prefix)')/share/hebbian-rua"
profiles="$(mktemp -d)"
cp -R "$rua_share/profiles" "$profiles/profiles"
ln -s "$rua_share/robots" "$profiles/robots"
sed -i.orig "s/^surface_height_meters = 0.0$/surface_height_meters = -$table_below/" "$profiles/profiles/so101-common.toml"
grep -q "^surface_height_meters = -$table_below$" "$profiles/profiles/so101-common.toml" \
  || { echo "Could not set the table height in RUA's profile; check so101-common.toml." >&2; exit 1; }
echo "Table guard at $table_below m below the arm base."

exec uv run --locked rua serve --profile auto --profile-directory "$profiles/profiles" --local-only-no-remote-cameras \
  --work-directory "${HEBBIAN_STATION_DIR:-/tmp/hebbian-station}" "$@"
