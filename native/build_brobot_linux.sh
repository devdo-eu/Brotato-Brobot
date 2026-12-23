#!/bin/bash
# Brobot for Linux and Steam Deck (experimental) via PyInstaller in python:3.12-slim-bullseye (Debian 11, glibc 2.31,
# the same as Steam Linux Runtime 3.0): the binary needs glibc 2.30 or newer, brobot_nn.so 2.27.
# Usage (Git Bash or Linux, from the repo root): ML=<directory with brobot_nn.so> native/build_brobot_linux.sh [output directory]
# brobot_nn.so comes from native/nn/build_nn.sh (the same build as brobot_nn.dll). PIP_CA (optional): a CA bundle
# file for pip behind a TLS-inspecting proxy or antivirus. NAME: name of the build container (default brobot-linux).
set -eu
# Modules left out of the binary, as for the Windows package (native/python_keep.txt): stdlib packages the bot never
# reaches and optional C modules with a fallback (hashlib uses the built-in _sha2 without _hashlib; zipfile and shutil
# work without bz2 and lzma). This drops libssl, libcrypto, libbz2 and liblzma from the binary. excluded.txt next to
# the binary lists the importers of the excluded modules (PyInstaller warn file); they must all be optional or delayed.
# unicodedata and the CJK codecs stay: traceback needs unicodedata for a source line with non-ASCII characters, and
# Python needs the codec of a non-UTF-8 locale (e.g. ja_JP.eucJP) to start.
EXCLUDE="_ssl ssl _hashlib _bz2 bz2 _lzma lzma asyncio concurrent multiprocessing email http xml xmlrpc unittest
  doctest pdb pydoc pydoc_data _pyrepl csv _csv tarfile sqlite3 _sqlite3 zoneinfo _zoneinfo"
OUT=${1:-$(cd "$(dirname "$0")/.." && pwd)/dist_linux}
REPO=$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))
ML=${ML:?ML=<directory with brobot_nn.so>}
[ -f "$ML/brobot_nn.so" ] || { echo "ML: no $ML/brobot_nn.so"; exit 1; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && (pwd -W 2>/dev/null || pwd)); ML=$(cd "$ML" && (pwd -W 2>/dev/null || pwd))
COMMIT=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- harness native ml || echo +dirty)
CA=(); [ -n "${PIP_CA:-}" ] && CA=(-v "$(cd "$(dirname "$PIP_CA")" && (pwd -W 2>/dev/null || pwd))/$(basename "$PIP_CA"):/ca.crt:ro")
MSYS_NO_PATHCONV=1 docker run --rm --name "${NAME:-brobot-linux}" --cpus 1 --memory 4g -e COMMIT="$COMMIT" -e EXCLUDE="$EXCLUDE" \
  "${CA[@]}" -v "$REPO:/src:ro" -v "$ML:/ml:ro" \
  -v "$OUT:/out" python:3.12-slim-bullseye bash -c '
  set -eu
  # the bullseye-security pool no longer serves the image glibc; binutils (objdump for PyInstaller) is in the main pool
  sed -i "/security/d" /etc/apt/sources.list
  apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends binutils >/dev/null
  if [ -f /ca.crt ]; then cat /etc/ssl/certs/ca-certificates.crt /ca.crt > /tmp/ca.crt; export PIP_CERT=/tmp/ca.crt; fi
  pip install -q --root-user-action=ignore pyinstaller==6.11.1
  mkdir -p /b && echo "$COMMIT+ml+linux" > /b/brobot_commit.txt
  X=""; for m in $EXCLUDE; do X="$X --exclude-module $m"; done
  cd /b && pyinstaller --noconfirm --clean --onefile --name Brobot $X --add-data /b/brobot_commit.txt:. \
    --add-binary /ml/brobot_nn.so:. --paths /src/harness --workpath /b/work --specpath /b --distpath /out \
    /src/native/brobot_main.py > /out/pyinstaller.log 2>&1 || { tail -20 /out/pyinstaller.log; exit 1; }
  cat /b/work/warn-Brobot.txt /b/work/*/warn-Brobot.txt 2>/dev/null | grep -E "^(excluded|missing) module named" > /out/excluded.txt || true
  echo "excluded/missing modules: $(wc -l < /out/excluded.txt), top-level importers: $(grep -c "(top-level)" /out/excluded.txt || true)"
  echo "max GLIBC: $(objdump -T /out/Brobot /ml/brobot_nn.so | grep -o "GLIBC_[0-9.]*" | sort -V | tail -1)"
  printf "commit %s\nmd5 %s\n" "$COMMIT" "$(md5sum < /out/Brobot | cut -c1-32)" > /out/Brobot.src
  cat /out/Brobot.src'
