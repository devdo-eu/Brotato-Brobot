#!/bin/bash
# Timing of the RL kernel on a Mac: builds brobot_nn.so with build_nn_mac.sh into a temporary folder and runs nn_time.py
# (scalar path against the NEON paths of the same build, synthetic states, bit-for-bit check). One command:
#   native/nn/time_nn_mac.sh [RL_DIR]
# RL_DIR: folder with move_rl.nn (and move_rl_z1.nn, move_rl_z2.nn if present), default ~/BrotatoBrobot/rl as in
# docs/MACOS.md. A net with 8-bit activations runs the same portable code on every path, so its times are equal.
# Output: build line of build_nn_mac.sh without the folder, then one JSON line per model (architecture, paths, times,
# bit-for-bit counts); no host name, user or path. Exit code 0 when every path matched the scalar path bit for bit.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RL=${1:-$HOME/BrotatoBrobot/rl}
W=()
for f in move_rl.nn move_rl_z1.nn move_rl_z2.nn; do [ -f "$RL/$f" ] && W+=(--weights "$RL/$f"); done
[ ${#W[@]} -gt 0 ] || {
    echo "no move_rl.nn in the RL folder (see docs/MACOS.md, RL CPUs); pass the folder as the first argument" >&2
    exit 1
}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
# output without the home folder or the temporary folder (both name the user); a failed build stops the script
hide() { sed -e "s|$TMP/||g" -e "s|$TMP|<tmp>|g" -e "s|$HOME|~|g"; }
bash "$HERE/build_nn_mac.sh" "$TMP" 2> >(hide >&2) | hide
python3 "$HERE/nn_time.py" --lib "$TMP/brobot_nn.so" "${W[@]}" 2> >(hide >&2) | hide
