#!/bin/bash
# Mod zip for Godot Mod Loader: mods-unpacked/Brotato-BotPlayer/{manifest.json, mod_main.gd, bridge.gd}.
# Usage (from the repo directory): bash mod/build_mod.sh [output file, default dist/Brotato-BotPlayer.zip]
# The zip goes to <game directory>/mods/, BotPlayer.exe next to Brotato.exe or into the same mods/ directory.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$R/dist/Brotato-BotPlayer.zip}
T=$(mktemp -d)
D=$T/mods-unpacked/Brotato-BotPlayer
mkdir -p "$D" "$(dirname "$OUT")"
# BRIDGE: the bridge.gd to pack (package_release.sh passes its copy with the package version stamp)
cp "$R/mod/manifest.json" "$R/mod/mod_main.gd" "${BRIDGE:-$R/godot/bridge.gd}" "$D/"
rm -f "$OUT"
# paths in the zip with a / slash (Godot does not read zips with \ from Compress-Archive)
(cd "$T" && python3 -m zipfile -c "$OUT" mods-unpacked 2>/dev/null || python -m zipfile -c "$OUT" mods-unpacked)
rm -rf "$T"
echo "$OUT"
