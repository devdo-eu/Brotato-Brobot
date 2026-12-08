#!/bin/bash
# Mod zip for Godot Mod Loader: mods-unpacked/Brotato-Brobot/{manifest.json, mod_main.gd, bridge.gd}.
# Usage (from the repo directory): bash mod/build_mod.sh [output file, default dist/Brotato-Brobot.zip]
# The zip goes to <game directory>/mods/, Brobot.exe next to Brotato.exe or into the same mods/ directory.
# Workshop zip: BIN=<directory> VERSION=<x.y.z> bash mod/build_mod.sh <output>. The files of BIN (Brobot.exe, the Linux
# Brobot-linux, move_rl.nn, move_rl_z2.nn, shop_rl.npz) go to bin/ in the zip with bin/VERSION; mod_main.gd copies them to
# user://brobot/<version>/ at start. VERSION also goes to version_number in the manifest.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$R/dist/Brotato-Brobot.zip}
BIN=${BIN:-}
VERSION=${VERSION:-}
T=$(mktemp -d)
D=$T/mods-unpacked/Brotato-Brobot
mkdir -p "$D" "$(dirname "$OUT")"
# BRIDGE: the bridge.gd to pack (package_release.sh passes its copy with the package version stamp)
cp "$R/mod/manifest.json" "$R/mod/mod_main.gd" "${BRIDGE:-$R/godot/bridge.gd}" "$D/"
if [ -n "$VERSION" ]; then
  [[ $VERSION =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "VERSION: x.y.z (got $VERSION)" >&2; exit 1; }
  sed -i "s/\"version_number\": \"[^\"]*\"/\"version_number\": \"$VERSION\"/" "$D/manifest.json"
fi
if [ -n "$BIN" ]; then
  [ -n "$VERSION" ] || { echo "BIN needs VERSION" >&2; exit 1; }
  for f in Brobot.exe Brobot-linux move_rl.nn shop_rl.npz; do [ -f "$BIN/$f" ] || { echo "BIN: no $f in $BIN" >&2; exit 1; }; done
  mkdir -p "$D/bin"
  cp "$BIN"/* "$D/bin/"
  printf '%s\n' "$VERSION" > "$D/bin/VERSION"
fi
rm -f "$OUT"
# paths in the zip with a / slash (Godot does not read zips with \ from Compress-Archive)
(cd "$T" && python3 -m zipfile -c "$OUT" mods-unpacked 2>/dev/null || python -m zipfile -c "$OUT" mods-unpacked)
rm -rf "$T"
echo "$OUT"
