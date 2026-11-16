#!/bin/bash
# Builds mlk2.so (Linux) and mlk2.dll (Windows, mingw-w64) from mlk2.c (movement model) and mlshop.c (S3 shop model)
# in the brotato-botplayer/mlk2-build container.
# Usage: native/mlk2/build_mlk2.sh OUTPUT_DIR
# Base code -O3 for x86-64 (no -march): the AVX2 and AVX-VNNI paths and the AVX2+FMA copy of the float math have the
# target attribute and are selected at run time,
# so the same library runs on any x86-64 CPU. -fno-math-errno: lrintf and sqrtf as instructions. DLL with no dependencies beyond KERNEL32 and msvcrt (-static-libgcc).
set -eu
OUT=${1:?output directory}
HERE=$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))
mkdir -p "$OUT"
OUT=$(cd "$OUT" && (pwd -W 2>/dev/null || pwd))
docker build -q -t brotato-botplayer/mlk2-build "$HERE" >/dev/null
MSYS_NO_PATHCONV=1 docker run --rm --cpus 1 --network none -v "$HERE:/src:ro" -v "$OUT:/out" brotato-botplayer/mlk2-build sh -c '
  set -e
  gcc -O3 -fno-math-errno -fPIC -shared -fvisibility=hidden -Wall -Wno-unused-function -o /out/mlk2.so mlk2.c mlshop.c -lm
  x86_64-w64-mingw32-gcc -O3 -fno-math-errno -shared -static-libgcc -Wall -Wno-unused-function -o /out/mlk2.dll mlk2.c mlshop.c -lm
  x86_64-w64-mingw32-strip /out/mlk2.dll
  test "$(head -c 2 /out/mlk2.dll)" = MZ
  file /out/mlk2.so /out/mlk2.dll
  x86_64-w64-mingw32-objdump -p /out/mlk2.dll | grep -E "DLL Name|mlk_|mls_" | sort -u'
