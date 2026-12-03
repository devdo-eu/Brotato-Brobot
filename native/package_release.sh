#!/bin/bash
# GitHub Release package: Brotato-BotPlayer-<version>.zip with BotPlayer.exe, the RL weights move_rl.nn, move_rl_z2.nn and shop_rl.npz,
# the launcher (start_botplayer.ps1 and Start Brotato BotPlayer.bat), the bridge, the mod zip, README_INSTALL.txt and
# LICENSE, plus SHA256SUMS.txt (zip, the exe, the RL weight files and the training weights asset when given).
# move_rl.nn, shop_rl.npz (and move_rl_z2.nn with a botplayer_nn_z2 line) must be next to the exe and match the sha256 pinned in native/move_rl.txt.
# Usage (Git Bash, from the repo root, after ML=... native/build_botplayer.sh):
#   native/package_release.sh <version> <directory with BotPlayer.exe or BotPlayer.exe> [move_rl.npz]
# The package goes to the same directory as the exe. The training weights (.npz) are a separate asset, never inside the zip.
# LINUX=<directory with the Linux BotPlayer> (native/build_botplayer_linux.sh): also Brotato-BotPlayer-<version>-linux.tar.gz
# (experimental) with the same weights, bridge and mod and start_botplayer.sh in place of the Windows launcher.
set -eu
V=$1
B=$(cd "$2" && pwd)
NPZ=${3:-}
R=$(cd "$(dirname "$0")/.." && pwd)
EXE=BotPlayer.exe
[ -f "$B/$EXE" ] || { echo "no BotPlayer.exe in $B" >&2; exit 1; }
LINUX=${LINUX:-}
[ -z "$LINUX" ] || [ -f "$LINUX/BotPlayer" ] || { echo "LINUX: no BotPlayer in $LINUX" >&2; exit 1; }
PIN=$(sed -n 's/^botplayer_nn //p' "$R/native/move_rl.txt")
GOT=$( [ -f "$B/move_rl.nn" ] && sha256sum < "$B/move_rl.nn" | cut -c1-64 || echo missing)
[ "$GOT" = "$PIN" ] || { echo "move_rl.nn in $B: sha256 $GOT, pinned $PIN" >&2; exit 1; }
PIN=$(sed -n 's/^shop //p' "$R/native/move_rl.txt")
GOT=$( [ -f "$B/shop_rl.npz" ] && sha256sum < "$B/shop_rl.npz" | cut -c1-64 || echo missing)
[ "$GOT" = "$PIN" ] || { echo "shop_rl.npz in $B: sha256 $GOT, pinned $PIN" >&2; exit 1; }
# zone 2 RL net (v1.2.15, policies.RLMove.ZONE_W): move_rl_z2.nn next to the exe when move_rl.txt has a botplayer_nn_z2 line
Z2=$(sed -n 's/^botplayer_nn_z2 //p' "$R/native/move_rl.txt")
if [ -n "$Z2" ]; then
  GOT=$( [ -f "$B/move_rl_z2.nn" ] && sha256sum < "$B/move_rl_z2.nn" | cut -c1-64 || echo missing)
  [ "$GOT" = "$Z2" ] || { echo "move_rl_z2.nn in $B: sha256 $GOT, pinned $Z2" >&2; exit 1; }
fi
N=Brotato-BotPlayer-$V
T=$(mktemp -d)
P=$T/$N
mkdir -p "$P/godot" "$P/mod"
cp "$B/$EXE" "$B/move_rl.nn" "$B/shop_rl.npz" "$P/"
[ -z "$Z2" ] || cp "$B/move_rl_z2.nn" "$P/"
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
files=("$N.zip" "$EXE" move_rl.nn shop_rl.npz)
[ -z "$Z2" ] || files+=(move_rl_z2.nn)
if [ -n "$LINUX" ]; then
  # Linux package: the same tree with BotPlayer and start_botplayer.sh (LF) in place of the exe and the Windows launcher
  L=$T/$N-linux
  cp -r "$P" "$L"
  rm -f "$L/$EXE" "$L/start_botplayer.ps1" "$L/Start Brotato BotPlayer.bat" "$L/MANIFEST.sha256"
  cp "$LINUX/BotPlayer" "$R/native/start_botplayer.sh" "$L/"
  for f in README_INSTALL.txt LICENSE; do sed -i 's/\r$//' "$L/$f"; done
  chmod 755 "$L/BotPlayer" "$L/start_botplayer.sh"
  (cd "$L" && find . -type f ! -name MANIFEST.sha256 | sed 's#^\./##' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 sha256sum -b > MANIFEST.sha256)
  rm -f "$B/$N-linux.tar.gz"
  (cd "$T" && tar --owner=0 --group=0 -czf "$B/$N-linux.tar.gz" "$N-linux")
  cp "$LINUX/BotPlayer" "$B/BotPlayer-linux"
  files+=("$N-linux.tar.gz" BotPlayer-linux)
fi
rm -rf "$T"
cd "$B"
if [ -n "$NPZ" ]; then
  cp "$NPZ" "$B/move_rl.npz"
  files+=(move_rl.npz)
fi
sha256sum "${files[@]}" > SHA256SUMS.txt
for f in "${files[@]}"; do printf '%s  %s bytes  md5 %s\n' "$f" "$(stat -c %s "$f")" "$(md5sum < "$f" | cut -c1-32)"; done
cat SHA256SUMS.txt
