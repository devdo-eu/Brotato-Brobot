#!/bin/bash
# GitHub Release package (since v1.2.19 no executable of ours on Windows):
#   Brotato-Brobot-<version>.zip         Windows: python\ (the official Python embeddable package, native/build_brobot_embed.sh),
#                                        app\ (brobot_main.py, harness modules, brobot_nn.dll, the RL weights), the
#                                        launcher (start_brobot.ps1, Start Brotato Brobot.bat), godot\bridge.gd,
#                                        README_INSTALL.txt, LICENSE, VERSION, MANIFEST.sha256
#   Brotato-Brobot-<version>-linux.tar.gz  Linux: Brobot, the weights, start_brobot.sh and the same bridge and texts
#   Brotato-Brobot-mod-<version>.zip     Godot Mod Loader / Steam Workshop mod with the CPU program for both systems
#                                        inside (mod/build_mod.sh WIN= LINUX= COMMON=); the mod unpacks it by itself
# plus SHA256SUMS.txt (the three packages, Brobot-linux, the RL weight files and the training weights asset when given).
# Usage (from the repo root, in a Linux container: the zips are written with python3 -m zipfile):
#   WIN=<build_brobot_embed.sh output> LINUX=<directory with the Linux Brobot> \
#   native/package_release.sh <version> <directory with move_rl.nn, move_rl_z2.nn, shop_rl.npz> [move_rl.npz]
# The zone nets move_rl_z2.nn (jungle) and move_rl_z1.nn (abyss) are optional.
# The weights must match the sha256 pinned in native/move_rl.txt. The packages go to the weights directory.
# At the end native/check_package_nets.py loads the nets of the three packages (Linux x86-64) and compares them with the dims
# lines of that file; when they differ, the packages are deleted and the exit code is 1.
set -eu
V=$1
B=$(cd "$2" && pwd)
NPZ=${3:-}
R=$(cd "$(dirname "$0")/.." && pwd)
WIN=${WIN:?WIN: native/build_brobot_embed.sh output}
LINUX=${LINUX:?LINUX: directory with the Linux Brobot}
[ -f "$WIN/python/pythonw.exe" ] && [ -f "$WIN/app/native/brobot_main.py" ] && [ -f "$WIN/app/harness/brobot_nn.dll" ] \
  || { echo "WIN: not a build_brobot_embed.sh output: $WIN" >&2; exit 1; }
[ -f "$LINUX/Brobot" ] || { echo "LINUX: no Brobot in $LINUX" >&2; exit 1; }
pin() {  # pin <line key in move_rl.txt> <file>
  local want got
  want=$(sed -n "s/^$1 //p" "$R/native/move_rl.txt")
  [ -n "$want" ] || return 0
  got=$( [ -f "$B/$2" ] && sha256sum < "$B/$2" | cut -c1-64 || echo missing)
  [ "$got" = "$want" ] || { echo "$2 in $B: sha256 $got, pinned $want" >&2; exit 1; }
}
pin brobot_nn move_rl.nn; pin shop shop_rl.npz; pin brobot_nn_z2 move_rl_z2.nn; pin brobot_nn_z1 move_rl_z1.nn
W=(move_rl.nn shop_rl.npz)
# zone nets: a file without a line in move_rl.txt is an error, so an unpinned net cannot get into a package
for z in 2 1; do
  [ -f "$B/move_rl_z$z.nn" ] || continue
  grep -q "^brobot_nn_z$z " "$R/native/move_rl.txt" || { echo "move_rl_z$z.nn in $B, but no brobot_nn_z$z line in native/move_rl.txt" >&2; exit 1; }
  W+=("move_rl_z$z.nn")
done
N=Brotato-Brobot-$V
T=$(mktemp -d)
# sha256 of the nets for the player process (harness/nn_move.py read_net): a damaged net is refused and named in the game
(cd "$B" && sha256sum "${W[@]}") > "$T/nets.sha256"
# the bridge with the package version stamp (the launcher compares it with VERSION: mixed package check)
cp "$R/godot/bridge.gd" "$T/bridge.gd"
n=$(grep -c '^const PACKAGE_VERSION := "dev"$' "$T/bridge.gd" || true)
[ "$n" = 1 ] || { echo "godot/bridge.gd: expected one PACKAGE_VERSION \"dev\" line, found $n" >&2; exit 1; }
sed -i "s/^const PACKAGE_VERSION := \"dev\"\$/const PACKAGE_VERSION := \"$V\"/" "$T/bridge.gd"
# Windows package
P=$T/$N
mkdir -p "$P/godot"
cp -r "$WIN/python" "$WIN/app" "$P/"
find "$P/app" -name __pycache__ -prune -exec rm -r {} +
for f in "${W[@]}"; do cp "$B/$f" "$P/app/harness/"; done
cp "$T/nets.sha256" "$P/app/harness/"
cp "$R/native/start_brobot.ps1" "$R/native/Start Brotato Brobot.bat" "$P/"
cp "$T/bridge.gd" "$P/godot/"
cp "$R/native/README_INSTALL.txt" "$R/LICENSE" "$P/"
# package version for the launcher's update check (compared with the tag of the latest GitHub release)
printf '%s\n' "$V" > "$P/VERSION"
# text files and the launcher with CRLF (Notepad, Windows PowerShell)
for f in README_INSTALL.txt LICENSE start_brobot.ps1 "Start Brotato Brobot.bat"; do sed -i 's/\r$//; s/$/\r/' "$P/$f"; done
# sha256 of every file in the package (the launcher checks them before the start: mixed package check)
(cd "$P" && find . -type f ! -name MANIFEST.sha256 | sed 's#^\./##' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 sha256sum -b > MANIFEST.sha256)
rm -f "$B/$N.zip"
(cd "$T" && python3 -m zipfile -c "$B/$N.zip" "$N")
# Linux package: Brobot, the weights next to it, start_brobot.sh (LF), the same bridge and texts
L=$T/$N-linux
mkdir -p "$L/godot"
cp "$LINUX/Brobot" "$R/native/start_brobot.sh" "$R/native/README_INSTALL.txt" "$R/LICENSE" "$L/"
for f in "${W[@]}"; do cp "$B/$f" "$L/"; done
cp "$T/nets.sha256" "$L/"
cp "$T/bridge.gd" "$L/godot/"
printf '%s\n' "$V" > "$L/VERSION"
for f in README_INSTALL.txt LICENSE; do sed -i 's/\r$//' "$L/$f"; done
chmod 755 "$L/Brobot" "$L/start_brobot.sh"
(cd "$L" && find . -type f ! -name MANIFEST.sha256 | sed 's#^\./##' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 sha256sum -b > MANIFEST.sha256)
rm -f "$B/$N-linux.tar.gz"
(cd "$T" && tar --owner=0 --group=0 -czf "$B/$N-linux.tar.gz" "$N-linux")
cp "$LINUX/Brobot" "$B/Brobot-linux"
# mod zip (Mod Loader, Steam Workshop): both systems and the weights inside
mkdir -p "$T/common"; for f in "${W[@]}"; do cp "$B/$f" "$T/common/"; done
cp "$T/nets.sha256" "$T/common/"
BRIDGE="$T/bridge.gd" WIN="$WIN" LINUX="$LINUX" COMMON="$T/common" VERSION="$V" bash "$R/mod/build_mod.sh" "$B/Brotato-Brobot-mod-$V.zip" > /dev/null
# every net of the finished packages loads in their kernel with the dimensions of the dims lines in move_rl.txt
python3 "$R/native/check_package_nets.py" "$B/$N.zip" "$B/$N-linux.tar.gz" "$B/Brotato-Brobot-mod-$V.zip" \
  || { rm -f "$B/$N.zip" "$B/$N-linux.tar.gz" "$B/Brotato-Brobot-mod-$V.zip"; echo "package nets: no packages written" >&2; exit 1; }
rm -rf "$T"
cd "$B"
files=("$N.zip" "$N-linux.tar.gz" "Brotato-Brobot-mod-$V.zip" Brobot-linux "${W[@]}")
if [ -n "$NPZ" ]; then
  cp "$NPZ" "$B/move_rl.npz"
  files+=(move_rl.npz)
fi
sha256sum "${files[@]}" > SHA256SUMS.txt
for f in "${files[@]}"; do printf '%s  %s bytes  md5 %s\n' "$f" "$(stat -c %s "$f")" "$(md5sum < "$f" | cut -c1-32)"; done
cat SHA256SUMS.txt
