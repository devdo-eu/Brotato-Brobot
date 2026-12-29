#!/bin/bash
# Builds brobot_nn.so for macOS from nn_move.c (movement model), nn_shop.c (S3 shop model) and nn_state.c (game state text ->
# input of the movement model) with clang.
# Usage: native/nn/build_nn_mac.sh OUTPUT_DIR
# Builds for the host CPU (uname -m): arm64 (Apple Silicon) is tested, x86_64 is allowed but untested. On arm64 the
# NEON paths are built (sdot on every Apple M chip, see NN_ARM in nn_move.c), on x86_64 AVX2 / AVX-VNNI. Same flags as
# build_nn.sh:
# -O3 without -march, -fno-math-errno: lrintf and sqrtf as instructions, -fvisibility=hidden: only the mlk_ / mls_ API
# is exported. Needs the Xcode command line tools (clang); no network.
set -euo pipefail
command -v clang >/dev/null 2>&1 || {
    echo "clang not found: install the Xcode command line tools: xcode-select --install" >&2
    exit 1
}
OUT=${1:?output directory}
HERE=$(cd "$(dirname "$0")" && pwd)
ARCH=$(uname -m)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
TMP="$OUT/brobot_nn.so.tmp"
trap 'rm -f "$TMP"' EXIT
cd "$HERE"
# -ffp-contract=off: clang on arm64 fuses a*b+c into one fused multiply-add by default, which rounds differently
# from the x86-64 builds of build_nn.sh; off keeps the same separate multiply and add. The NEON paths match the scalar
# path bit for bit only in a build without fused multiply-adds (clang, or any compiler with -ffp-contract=off)
clang -arch "$ARCH" -O3 -ffp-contract=off -fno-math-errno -fPIC -shared -fvisibility=hidden -Wall \
    -Wno-unused-function -o "$TMP" nn_move.c nn_shop.c nn_state.c -lm
mv -f "$TMP" "$OUT/brobot_nn.so"
file "$OUT/brobot_nn.so"
