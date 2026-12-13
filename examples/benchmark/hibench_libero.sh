#!/usr/bin/env bash
# Evaluate openpi's pi0.5-LIBERO, served by hiVLA, on hiBench's LIBERO suites.
#
# The model and the benchmark run in two environments: the model's (openpi plus
# hivla[server]) and the benchmark's (hiBench, hiRobot, LIBERO, hivla[client]).
# Point HIVLA and HIBENCH at the executables of each, or activate one
# environment that has both. Extra arguments go to `hibench run`:
#
#   HIVLA=~/envs/openpi/bin/hivla HIBENCH=~/envs/hibench-libero/bin/hibench \
#   OPENPI_DATA_HOME=~/.cache/openpi \
#       examples/benchmark/hibench_libero.sh --tasks 0 --trials 1
#
# With ENDPOINT set the script uses that server and starts none. The server's
# api_key, if any, is read from HIVLA_API_KEY by the policy.
#
# Environment (defaults in brackets):
#   HIVLA      hivla executable in the model's environment [hivla]
#   HIBENCH    hibench executable in the benchmark's environment [hibench]
#   ENDPOINT   use this running server instead of starting one []
#   PORT       port of the server this script starts, on 127.0.0.1 [8011]
#   SUITE      libero_spatial, libero_object, libero_goal, libero_10, libero_90 [libero_spatial]
#   OUT        summary JSON [hibench_libero_<SUITE>.json]
#   CUDA_VISIBLE_DEVICES, OPENPI_DATA_HOME, LIBERO_CONFIG_PATH, MUJOCO_GL [egl]
#
# What the run is (it goes into hiBench's run identity) is fixed here: the
# model and `-o gripper=raw`, because openpi's LIBERO models already output
# LIBERO's own gripper command in [-1, 1]. hiBench's default (`openness`)
# converts it again and inverts the gripper.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HIVLA=${HIVLA:-hivla}
HIBENCH=${HIBENCH:-hibench}
PORT=${PORT:-8011}
SUITE=${SUITE:-libero_spatial}
OUT=${OUT:-hibench_libero_${SUITE}.json}
export MUJOCO_GL=${MUJOCO_GL:-egl}

if [[ -z "${ENDPOINT:-}" ]]; then
    ENDPOINT="http://127.0.0.1:${PORT}"
    log="${OUT%.json}.serve.log"
    "$HIVLA" serve --config "$ROOT/examples/openpi/pi05_libero.yaml" --host 127.0.0.1 --port "$PORT" >"$log" 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
    echo "starting hivla serve on $ENDPOINT (log: $log)" >&2
    until curl -sf "$ENDPOINT/health" >/dev/null; do
        if ! kill -0 "$server" 2>/dev/null; then
            echo "hivla serve exited; last lines of $log:" >&2
            tail -n 20 "$log" >&2
            exit 1
        fi
        sleep 2
    done
fi

"$HIBENCH" run libero \
    --policy "$ROOT/examples/benchmark/hibench_policy.py:HiVlaPolicy" \
    -p model=openpi-pi05-libero -p endpoint="$ENDPOINT" \
    -o suite="$SUITE" -o gripper=raw \
    --out "$OUT" "$@"
