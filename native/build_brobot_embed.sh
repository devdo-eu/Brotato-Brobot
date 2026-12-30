#!/bin/bash
# Windows part of the Workshop package without an executable of our own: the official Python embeddable package
# (native/python_embed.txt, sha256 checked) plus brobot_main.py, the harness modules and the network kernel
# brobot_nn.dll. The bridge starts python/pythonw.exe app/native/brobot_main.py (mod/mod_main.gd, bridge _cpu_exe_path).
# Layout of OUTPUT:
#   python/                  the embeddable package cut down to native/python_keep.txt (native/slim_embed.py: kept
#                            files byte for byte, the stdlib zip with only the listed modules) and python313._pth
#                            (paths: the stdlib zip and ".")
#   app/native/              brobot_main.py, brobot_commit.txt (commit, +ml)
#   app/harness/             the harness modules Brobot runs (no tests, tools or numpy models), brobot_nn.dll
# The RL weights are not here: the mod puts bin/common/ into app/harness/ (module directory, nn_move.rl_weights).
# Usage (Git Bash, from the repo root): ML=<directory with brobot_nn.dll> native/build_brobot_embed.sh OUTPUT [EMBED_ZIP]
#   EMBED_ZIP: a downloaded python-<version>-embed-amd64.zip; without it the script downloads it from python.org.
#   NAME: name of the helper container (default brobot-embed). BUILD_CA: CA bundle for the download (proxy).
set -eu
OUT=$1
ZIP=${2:-}
REPO=$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))
ML=${ML:?ML: directory with brobot_nn.dll}
[ -f "$ML/brobot_nn.dll" ] || { echo "ML: no $ML/brobot_nn.dll" >&2; exit 1; }
[ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && { echo "OUTPUT $OUT is not empty" >&2; exit 1; }
mkdir -p "$OUT"
V=$(sed -n 's/^version //p' "$REPO/native/python_embed.txt")
URL=$(sed -n 's/^url //p' "$REPO/native/python_embed.txt")
SHA=$(sed -n 's/^sha256 //p' "$REPO/native/python_embed.txt")
COMMIT=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- harness native ml || echo +dirty)
w() { (cd "$1" && (pwd -W 2>/dev/null || pwd)); }
ZV=(); [ -n "$ZIP" ] && ZV=(-v "$(w "$(dirname "$ZIP")")/$(basename "$ZIP"):/embed.zip:ro")
CAV=(); [ -n "${BUILD_CA:-}" ] && CAV=(-v "$BUILD_CA:/ca.crt:ro")
NET=(--network none); [ -z "$ZIP" ] && NET=()
MSYS_NO_PATHCONV=1 docker run --rm --name "${NAME:-brobot-embed}" --cpus 1 --memory 1g "${NET[@]}" \
  -v "$REPO:/src:ro" -v "$(w "$ML"):/ml:ro" -v "$(w "$OUT"):/out" "${ZV[@]}" "${CAV[@]}" python:3.12-slim bash -c '
set -eu
Z=/embed.zip
if [ ! -f $Z ]; then
  [ -f /ca.crt ] && export SSL_CERT_FILE=/ca.crt
  python -I -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], \"/tmp/e.zip\")" "'"$URL"'"
  Z=/tmp/e.zip
fi
echo "'"$SHA"'  $Z" | sha256sum -c -
mkdir -p /out/python /out/app/native /out/app/harness
python -I -m zipfile -e $Z /out/python
P=$(ls /out/python/python3*._pth)
printf "%s\n.\n" "$(basename "$P" ._pth).zip" > "$P"
python -I /src/native/slim_embed.py /out/python /src/native/python_keep.txt
cp /src/native/brobot_main.py /out/app/native/
echo "'"$COMMIT"'+ml" > /out/app/native/brobot_commit.txt
for f in /src/harness/*.py; do case $(basename $f) in test_*|watchfeed.py|mlmodel.py|shop_model.py) ;; *) cp $f /out/app/harness/;; esac; done
cp /ml/brobot_nn.dll /out/app/harness/
echo "python '"$V"': $(ls /out/python | wc -l) files, _pth:"; cat "$P"
'
echo "$OUT: Python $V, app $COMMIT"
