#!/bin/bash
# BotPlayer for Linux and Steam Deck (experimental) via PyInstaller in python:3.12-slim-bullseye (Debian 11, glibc 2.31,
# the same as Steam Linux Runtime 3.0): the binary needs glibc 2.30 or newer, botplayer_nn.so 2.27.
# Usage (Git Bash or Linux, from the repo root): ML=<directory with botplayer_nn.so> native/build_botplayer_linux.sh [output directory]
# botplayer_nn.so comes from native/nn/build_nn.sh (the same build as botplayer_nn.dll). PIP_CA (optional): a CA bundle
# file for pip behind a TLS-inspecting proxy or antivirus.
set -eu
OUT=${1:-$(cd "$(dirname "$0")/.." && pwd)/dist_linux}
REPO=$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))
ML=${ML:?ML=<directory with botplayer_nn.so>}
[ -f "$ML/botplayer_nn.so" ] || { echo "ML: no $ML/botplayer_nn.so"; exit 1; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && (pwd -W 2>/dev/null || pwd)); ML=$(cd "$ML" && (pwd -W 2>/dev/null || pwd))
COMMIT=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- harness native || echo +dirty)
CA=(); [ -n "${PIP_CA:-}" ] && CA=(-v "$(cd "$(dirname "$PIP_CA")" && (pwd -W 2>/dev/null || pwd))/$(basename "$PIP_CA"):/ca.crt:ro")
MSYS_NO_PATHCONV=1 docker run --rm --cpus 1 --memory 4g -e COMMIT="$COMMIT" "${CA[@]}" -v "$REPO:/src:ro" -v "$ML:/ml:ro" \
  -v "$OUT:/out" python:3.12-slim-bullseye bash -c '
  set -eu
  # the bullseye-security pool no longer serves the image glibc; binutils (objdump for PyInstaller) is in the main pool
  sed -i "/security/d" /etc/apt/sources.list
  apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends binutils >/dev/null
  if [ -f /ca.crt ]; then cat /etc/ssl/certs/ca-certificates.crt /ca.crt > /tmp/ca.crt; export PIP_CERT=/tmp/ca.crt; fi
  pip install -q --root-user-action=ignore pyinstaller==6.11.1
  mkdir -p /b && echo "$COMMIT+ml+linux" > /b/botplayer_commit.txt
  cd /b && pyinstaller --noconfirm --clean --onefile --name BotPlayer --add-data /b/botplayer_commit.txt:. \
    --add-binary /ml/botplayer_nn.so:. --paths /src/harness --workpath /b/work --specpath /b --distpath /out \
    /src/native/botplayer_main.py > /out/pyinstaller.log 2>&1 || { tail -20 /out/pyinstaller.log; exit 1; }
  echo "max GLIBC: $(objdump -T /out/BotPlayer /ml/botplayer_nn.so | grep -o "GLIBC_[0-9.]*" | sort -V | tail -1)"
  printf "commit %s\nmd5 %s\n" "$COMMIT" "$(md5sum < /out/BotPlayer | cut -c1-32)" > /out/BotPlayer.src
  cat /out/BotPlayer.src'
