#!/bin/bash
# GitHub Release package: Brotato-BotPlayer-<version>.zip with BotPlayer.exe (heur2.exe up to v1.2.7), the RL weights move_rl.mlk2 and shop_rl.npz,
# the launcher (start_botplayer.ps1 and Start Brotato BotPlayer.bat), the bridge, the mod zip, README_INSTALL.txt and
# LICENSE, plus SHA256SUMS.txt (zip, the exe, the two RL weight files and the training weights asset when given).
# move_rl.mlk2 and shop_rl.npz must be next to the exe and match the sha256 pinned in native/move_rl.txt.
# Usage (Git Bash, from the repo root, after ML=... native/build_heur2.sh):
#   native/package_release.sh <version> <directory with BotPlayer.exe or heur2.exe> [move_rl.npz]
# The package goes to the same directory as the exe. The training weights (.npz) are a separate asset, never inside the zip.
set -eu
V=$1
B=$(cd "$2" && pwd)
NPZ=${3:-}
R=$(cd "$(dirname "$0")/.." && pwd)
# the CPU player exe: BotPlayer.exe, or heur2.exe until the build is renamed (packaged under the same name)
EXE=BotPlayer.exe; [ -f "$B/$EXE" ] || EXE=heur2.exe
[ -f "$B/$EXE" ] || { echo "no BotPlayer.exe or heur2.exe in $B" >&2; exit 1; }
PIN=$(sed -n 's/^mlk2 //p' "$R/native/move_rl.txt")
GOT=$( [ -f "$B/move_rl.mlk2" ] && sha256sum < "$B/move_rl.mlk2" | cut -c1-64 || echo missing)
[ "$GOT" = "$PIN" ] || { echo "move_rl.mlk2 in $B: sha256 $GOT, pinned $PIN" >&2; exit 1; }
PIN=$(sed -n 's/^shop //p' "$R/native/move_rl.txt")
GOT=$( [ -f "$B/shop_rl.npz" ] && sha256sum < "$B/shop_rl.npz" | cut -c1-64 || echo missing)
[ "$GOT" = "$PIN" ] || { echo "shop_rl.npz in $B: sha256 $GOT, pinned $PIN" >&2; exit 1; }
N=Brotato-BotPlayer-$V
T=$(mktemp -d)
P=$T/$N
mkdir -p "$P/godot" "$P/mod"
cp "$B/$EXE" "$B/move_rl.mlk2" "$B/shop_rl.npz" "$P/"
cp "$R/native/start_botplayer.ps1" "$R/native/Start Brotato BotPlayer.bat" "$P/"
cp "$R/godot/bridge.gd" "$P/godot/"
# package version stamp in the bridge (the launcher compares it with VERSION: mixed package check)
n=$(grep -c '^const PACKAGE_VERSION := "dev"$' "$P/godot/bridge.gd" || true)
[ "$n" = 1 ] || { echo "godot/bridge.gd: expected one PACKAGE_VERSION \"dev\" line, found $n" >&2; exit 1; }
sed -i "s/^const PACKAGE_VERSION := \"dev\"\$/const PACKAGE_VERSION := \"$V\"/" "$P/godot/bridge.gd"
cp "$R/native/README_INSTALL.txt" "$R/LICENSE" "$P/"
# package version for the launcher's update check (compared with the tag of the latest GitHub release)
printf '%s\n' "$V" > "$P/VERSION"
BRIDGE="$P/godot/bridge.gd" bash "$R/mod/build_mod.sh" "$P/mod/Brotato-BotPlayer.zip" > /dev/null
# text files and the launcher with CRLF (Notepad, Windows PowerShell)
for f in README_INSTALL.txt LICENSE start_botplayer.ps1 "Start Brotato BotPlayer.bat"; do sed -i 's/\r$//; s/$/\r/' "$P/$f"; done
# sha256 of every file in the package (the launcher checks them before the start: mixed package check)
(cd "$P" && find . -type f ! -name MANIFEST.sha256 | sed 's#^\./##' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 sha256sum -b > MANIFEST.sha256)
rm -f "$B/$N.zip"
(cd "$T" && python3 -m zipfile -c "$B/$N.zip" "$N" 2>/dev/null || python -m zipfile -c "$B/$N.zip" "$N")
rm -rf "$T"
cd "$B"
files=("$N.zip" "$EXE" move_rl.mlk2 shop_rl.npz)
if [ -n "$NPZ" ]; then
  cp "$NPZ" "$B/move_rl.npz"
  files+=(move_rl.npz)
fi
sha256sum "${files[@]}" > SHA256SUMS.txt
for f in "${files[@]}"; do printf '%s  %s bytes  md5 %s\n' "$f" "$(stat -c %s "$f")" "$(md5sum < "$f" | cut -c1-32)"; done
cat SHA256SUMS.txt
