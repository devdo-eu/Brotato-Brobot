#!/bin/bash
# Timing of the RL kernel on a Mac: builds brobot_nn.so with build_nn_mac.sh into a temporary folder and runs nn_time.py
# (scalar path against the NEON paths of the same build, synthetic states, bit-for-bit check). One command:
#   native/nn/time_nn_mac.sh [RL_DIR]
# RL_DIR: folder with move_rl.nn (and move_rl_z2.nn if present), default ~/BrotatoBrobot/rl as in docs/MACOS.md.
# Output: build line of build_nn_mac.sh without the folder, then one JSON line per model (architecture, paths, times,
# bit-for-bit counts); no host name, user or path. Exit code 0 when every path matched the scalar path bit for bit.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
RL=${1:-$HOME/BrotatoBrobot/rl}
W=()
for f in move_rl.nn move_rl_z2.nn; do [ -f "$RL/$f" ] && W+=(--weights "$RL/$f"); done
[ ${#W[@]} -gt 0 ] || {
    echo "no move_rl.nn in the RL folder (see docs/MACOS.md, RL CPUs); pass the folder as the first argument" >&2
    exit 1
}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
bash "$HERE/build_nn_mac.sh" "$TMP" | sed "s|$TMP/||"
python3 "$HERE/nn_time.py" --lib "$TMP/brobot_nn.so" "${W[@]}"
