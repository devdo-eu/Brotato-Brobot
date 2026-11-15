#!/bin/bash
# heur2.exe via PyInstaller under Wine (image from native/Dockerfile). Harness code from the repo read-only,
# the result by default in dist/ in the repo directory.
# Usage (Git Bash, from the repo root): native/build_heur2.sh [output directory] [onefile|onedir]
set -eu
OUT=${1:-$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))/dist}
MODE=${2:-onefile}
REPO=$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))
mkdir -p "$OUT"
# the code commit (with +dirty on changes in harness/ or native/) goes into the exe and summary.json (harness_commit heur2exe_...)
COMMIT=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- harness native || echo +dirty)
docker build -t brotato-botplayer/heur2-win "$REPO/native"
MSYS_NO_PATHCONV=1 docker run --rm --cpus 4 --memory 6g --network none -v "$REPO:/src:ro" -v "$OUT:/out" brotato-botplayer/heur2-win \
  sh -c "mkdir -p /wine/drive_c/build && echo $COMMIT > /wine/drive_c/build/heur2_commit.txt \
    && wine C:/Python312/python.exe -m PyInstaller --add-data 'C:/build/heur2_commit.txt;.' --noconfirm --clean --$MODE --noconsole --name heur2 \
    --paths Z:/src/harness --workpath C:/build/work --specpath C:/build --distpath Z:/out Z:/src/native/heur2_main.py \
    && wineserver -w"
# heur2.exe.src: commit, source hash (src_hash.sh) and exe md5
case $COMMIT in *+dirty) SRC=dirty;; *) SRC=$("$REPO/native/src_hash.sh" "$COMMIT");; esac
printf 'commit %s\nsrc %s\nmd5 %s\n' "$COMMIT" "$SRC" "$(md5sum < "$OUT/heur2.exe" | cut -c1-32)" > "$OUT/heur2.exe.src"
cat "$OUT/heur2.exe.src"
ls -la "$OUT"
