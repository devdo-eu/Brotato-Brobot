#!/bin/bash
# Hash of the BotPlayer.exe sources for revision REV: the harness tree and the file native/heur2_main.py (what
# PyInstaller packs in build_heur2.sh). The same hash = the same decision code in the exe. Used by build_heur2.sh (the file
# BotPlayer.exe.src next to the exe), .
# Usage: native/src_hash.sh [REV]   (default HEAD); prints 12 characters
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
git -C "$R" rev-parse "${1:-HEAD}:harness" "${1:-HEAD}:native/heur2_main.py" | sha1sum | cut -c1-12
