#!/usr/bin/env bash
# Start the RUA station and the MuJoCo feeding table. Ctrl-C stops both.
# Usage: sim/start.sh [--viewer]   (--viewer opens a live MuJoCo window: space = mouth open/closed, B = bite)
set -euo pipefail
cd "$(dirname "$0")"
station_dir="${HEBBIAN_SIM_DIR:-/tmp/hebbian-station}"
state_file="$station_dir/sim_state.json"

if curl -sf -o /dev/null http://127.0.0.1:8792/state; then
  echo "A station is already running on port 8792. Stop it (Ctrl-C in its terminal) first." >&2
  exit 1
fi

uv sync --locked --quiet
rm -f "$state_file"
# The simulated arm takes the venue arm's calibrated joint travel (arms/<serial>/ in this repo), so it
# stops where the real arm does and a pose that plans here plans there.
uv run --locked rua serve --local-only-no-remote-cameras \
  --profile "$PWD/profiles/single.toml" \
  --so101-serial "${SO101_SERIAL:-5CBC432354}" --so101-config-directory "$PWD/.." \
  --work-directory "$station_dir" --simulator-connect-seconds 120 &
station=$!
sim=""
trap 'kill $sim "$station" 2>/dev/null || true' EXIT

until curl -sf -o /dev/null http://127.0.0.1:8792/state; do
  kill -0 "$station" 2>/dev/null || { echo "The station exited; see the log above." >&2; exit 1; }
  sleep 1
done

if [[ "${1:-}" == "--viewer" ]]; then
  # mjpython needs the shared libpython, which uv's Python keeps in its LIBDIR.
  libdir="$(uv run --locked python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
  DYLD_LIBRARY_PATH="$libdir" uv run --locked mjpython run.py --socket-directory "$station_dir" --viewer &
else
  uv run --locked python run.py --socket-directory "$station_dir" &
fi
sim=$!

# The first start downloads the SO-101 model, so this can take a minute.
until [[ -f "$state_file" ]]; do
  kill -0 "$sim" 2>/dev/null || { echo "The simulator exited; see the log above." >&2; exit 1; }
  sleep 1
done
echo "Sim ready. Try: uv run python -m tools.try_part fruit"
wait "$sim"
