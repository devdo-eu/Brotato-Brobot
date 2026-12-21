#!/bin/bash
# Brobot.exe via PyInstaller under Wine (image from native/Dockerfile). Harness code from the repo read-only,
# the result by default in dist/ in the repo directory.
# Usage (Git Bash, from the repo root): native/build_brobot.sh [output directory] [onefile|onedir]
# ML=DIRECTORY (optional): exe with the network kernel for the RL movement and shop models (--policy rl): brobot_nn.dll and optionally move.nn
# from DIRECTORY go into the bundle (native/nn/build_nn.sh, nn_move.py export); the commit in the exe gets +ml.
set -eu
OUT=${1:-$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))/dist}
MODE=${2:-onefile}
REPO=$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))
mkdir -p "$OUT"
# the code commit (with +dirty on changes in harness/, native/ or ml/) goes into the exe and summary.json (harness_commit brobot_...)
COMMIT=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- harness native ml || echo +dirty)
ML=${ML:-}
MLV=(); MLA=""
if [ -n "$ML" ]; then
  [ -f "$ML/brobot_nn.dll" ] || { echo "ML: no $ML/brobot_nn.dll"; exit 1; }
  ML=$(cd "$ML" && (pwd -W 2>/dev/null || pwd))
  MLV=(-v "$ML:/ml:ro"); MLA="--add-binary 'Z:/ml/brobot_nn.dll;.'"
  # move.nn (default weights of the nn movement) is bundled only when it is in DIRECTORY; the --policy rl weights (move_rl.nn) sit next to the exe
  [ -f "$ML/move.nn" ] && MLA="$MLA --add-data 'Z:/ml/move.nn;.'"
fi
# Brobot.exe: icon native/brobot.ico and PE version info; BP_VERSION (four numbers, default 0.0.0.0 for a local
# build; the release passes its version, e.g. 1.2.8.0) and BP_PRODUCT (ProductName) from the environment. The PyInstaller
# version file is written to the output directory and removed after the build.
BP_VERSION=${BP_VERSION:-0.0.0.0}
BP_PRODUCT=${BP_PRODUCT:-Brotato Brobot}
# BP_COMPANY: CompanyName in the PE version info (the author by default; an empty value leaves it blank)
BP_COMPANY=${BP_COMPANY-Grzegorz Maciaszek}
[[ $BP_VERSION =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "BP_VERSION: four numbers, e.g. 1.2.8.0 (got $BP_VERSION)"; exit 1; }
VT=${BP_VERSION//./, }
VF="$OUT/.brobot_version.txt"
cat > "$VF" <<VEOF
VSVersionInfo(
  ffi=FixedFileInfo(filevers=($VT), prodvers=($VT), mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', '$BP_COMPANY'),
      StringStruct('FileDescription', 'CPU player for Brotato co-op'),
      StringStruct('FileVersion', '$BP_VERSION'),
      StringStruct('InternalName', 'Brobot'),
      StringStruct('OriginalFilename', 'Brobot.exe'),
      StringStruct('ProductName', '$BP_PRODUCT'),
      StringStruct('ProductVersion', '$BP_VERSION')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
VEOF
# BUILD_CA (optional): a PEM bundle for the downloads in the image build (TLS-intercepting proxy), see native/Dockerfile
SEC=(); [ -n "${BUILD_CA:-}" ] && SEC=(--secret "id=ca,src=$BUILD_CA")
DOCKER_BUILDKIT=1 docker build "${SEC[@]}" -t brotato-brobot/brobot-win "$REPO/native"
MSYS_NO_PATHCONV=1 docker run --rm --cpus 4 --memory 6g --network none -v "$REPO:/src:ro" -v "$OUT:/out" "${MLV[@]}" brotato-brobot/brobot-win \
  sh -c "mkdir -p /wine/drive_c/build && echo $COMMIT${ML:++ml} > /wine/drive_c/build/brobot_commit.txt \
    && wine C:/Python312/python.exe -m PyInstaller --add-data 'C:/build/brobot_commit.txt;.' $MLA --noconfirm --clean --$MODE --noconsole --name Brobot --icon Z:/src/native/brobot.ico --version-file Z:/out/.brobot_version.txt \
    --paths Z:/src/harness --workpath C:/build/work --specpath C:/build --distpath Z:/out Z:/src/native/brobot_main.py \
    && wineserver -w"
rm -f "$VF"
# Brobot.exe.src: commit, source hash (src_hash.sh) and exe md5
case $COMMIT in *+dirty) SRC=dirty;; *) SRC=$("$REPO/native/src_hash.sh" "$COMMIT");; esac
# ml 1: exe with the brobot_nn kernel (ML=...); without it --policy rl plays helper
printf 'commit %s\nsrc %s\nmd5 %s\nml %s\n' "$COMMIT" "$SRC" "$(md5sum < "$OUT/Brobot.exe" | cut -c1-32)" "$([ -n "$ML" ] && echo 1 || echo 0)" > "$OUT/Brobot.exe.src"
cat "$OUT/Brobot.exe.src"
ls -la "$OUT"
