#!/bin/bash
# Mod zip for Godot Mod Loader: mods-unpacked/Brotato-Brobot/{manifest.json, mod_main.gd, bridge.gd, LICENSE}.
# Usage (from the repo directory): bash mod/build_mod.sh [output file, default dist/Brotato-Brobot.zip]
# The zip goes to <game directory>/mods/, Brobot.exe next to Brotato.exe or into the same mods/ directory.
# Workshop zip (the CPU program inside, mod_main.gd unpacks it to user://brobot/<version>/ at start):
#   WIN=<native/build_brobot_embed.sh output> LINUX=<directory with the Linux Brobot> COMMON=<directory with move_rl.nn,
#   move_rl_z2.nn, shop_rl.npz> VERSION=<x.y.z> bash mod/build_mod.sh <output>
# gives bin/windows/ (Python embeddable + scripts), bin/linux/Brobot, bin/common/ (weights), bin/VERSION and bin/STAMP;
# VERSION also goes to version_number in the manifest.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$R/dist/Brotato-Brobot.zip}
WIN=${WIN:-}; LINUX=${LINUX:-}; COMMON=${COMMON:-}
VERSION=${VERSION:-}
T=$(mktemp -d)
D=$T/mods-unpacked/Brotato-Brobot
mkdir -p "$D" "$(dirname "$OUT")"
# BRIDGE: the bridge.gd to pack (package_release.sh passes its copy with the package version stamp)
cp "$R/mod/manifest.json" "$R/mod/mod_main.gd" "${BRIDGE:-$R/godot/bridge.gd}" "$R/LICENSE" "$D/"
if [ -n "$VERSION" ]; then
  [[ $VERSION =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "VERSION: x.y.z (got $VERSION)" >&2; exit 1; }
  sed -i "s/\"version_number\": \"[^\"]*\"/\"version_number\": \"$VERSION\"/" "$D/manifest.json"
fi
if [ -n "$WIN$LINUX$COMMON" ]; then
  [ -n "$VERSION" ] && [ -n "$WIN" ] && [ -n "$LINUX" ] && [ -n "$COMMON" ] || { echo "Workshop zip: WIN, LINUX, COMMON and VERSION" >&2; exit 1; }
  [ -f "$WIN/python/pythonw.exe" ] && [ -f "$WIN/app/native/brobot_main.py" ] && [ -f "$WIN/app/harness/brobot_nn.dll" ] \
    || { echo "WIN: not a build_brobot_embed.sh output: $WIN" >&2; exit 1; }
  [ -f "$LINUX/Brobot" ] || { echo "LINUX: no Brobot in $LINUX" >&2; exit 1; }
  for f in move_rl.nn shop_rl.npz; do [ -f "$COMMON/$f" ] || { echo "COMMON: no $f in $COMMON" >&2; exit 1; }; done
  mkdir -p "$D/bin/windows" "$D/bin/linux" "$D/bin/common"
  cp -r "$WIN/python" "$WIN/app" "$D/bin/windows/"
  find "$D/bin/windows" -name __pycache__ -prune -exec rm -r {} +
  cp "$LINUX/Brobot" "$D/bin/linux/Brobot"
  cp "$COMMON"/move_rl*.nn "$COMMON/shop_rl.npz" "$D/bin/common/"
  if [ -f "$COMMON/nets.sha256" ]; then cp "$COMMON/nets.sha256" "$D/bin/common/"; fi
  printf '%s\n' "$VERSION" > "$D/bin/VERSION"
  # identity of the bin/ contents: the mod skips the per-file sha256 check while <copy>/.ok holds it (STAMP=0: no
  # stamp, the mod compares every file at each start, as up to v1.2.19)
  if [ "${STAMP:-1}" != 0 ]; then
    (cd "$D/bin" && find . -type f | LC_ALL=C sort | tr "\n" "\0" | xargs -0 sha256sum | sha256sum | cut -c1-64) > "$T/stamp"
    mv "$T/stamp" "$D/bin/STAMP"
  fi
fi
rm -f "$OUT"
# paths in the zip with a / slash (Godot does not read zips with \ from Compress-Archive)
(cd "$T" && python3 -m zipfile -c "$OUT" mods-unpacked 2>/dev/null || python -m zipfile -c "$OUT" mods-unpacked)
rm -rf "$T"
echo "$OUT"
