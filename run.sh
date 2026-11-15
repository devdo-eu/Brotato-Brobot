#!/bin/bash
# One Brotato game in a container.
# Usage: run.sh <output directory under runs/> [run.py arguments, e.g. --seed 3 --move-policy heur]
# Image: docker build -f Dockerfile -t brotato-botplayer/harness . (from the repo root)
# BROTATO_GAME: directory with Brotato.pck from your own copy of the game; BROTATO_GODOT: directory with Godot_v3.7-dev1_linux_server.64;
# BROTATO_SAVE (optional): directory with your save_v3_*.json (e.g. %APPDATA%\Brotato\<id>). Games play only what that
# save has unlocked; without it the game starts from a fresh profile (danger 0, base zone, default characters).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
GAME="${BROTATO_GAME:?set BROTATO_GAME}"
GODOT="${BROTATO_GODOT:?set BROTATO_GODOT}"
SAVE=()
[ -n "$BROTATO_SAVE" ] && SAVE=(-v "$BROTATO_SAVE:/save:ro")
NAME="$1"; shift
OUT="$HERE/runs/$NAME"
mkdir -p "$OUT"
COMMIT="$(git -C "$HERE" rev-parse --short HEAD)$([ -z "$(git -C "$HERE" status --porcelain -- .)" ] || echo -dirty)"
# No network, unless the game queries a model (Ollama on the host via host.docker.internal).
NET=(--network none)
if [[ " $* " == *" --move-policy model "* ]]; then
  NET=(--add-host host.docker.internal:host-gateway -e OLLAMA_URL="${OLLAMA_URL:-http://host.docker.internal:11434}")
fi
MSYS_NO_PATHCONV=1 docker run --rm "${NET[@]}" --name "bro_${NAME//\//_}" \
  -e HARNESS_COMMIT="$COMMIT" \
  -v "$GAME:/game:ro" -v "$GODOT:/godot:ro" "${SAVE[@]}" -v "$OUT:/out" \
  brotato-botplayer/harness --out /out "$@"
