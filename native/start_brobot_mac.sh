#!/bin/bash
# macOS counterpart of start_brobot.sh: starts Brotato with CPU players from your own copy of the Steam game
# (Brotato.app). It runs from a git clone of Brotato-Brobot: the bridge is loaded from godot/bridge.gd of the clone and
# Brobot is the Python source of the clone (brobot_main.py), started through a tiny native starter (see
# brobot_mac_prebind.c for why). The game files are copied into a work folder (default ~/BrotatoBrobot/mac) and the
# bridge is loaded as an autoload from an override.cfg written with the current path (absolute, because Godot 3 does
# not accept a relative autoload path to a file outside the pck). The original game directory is only read; nothing is
# written to the Steam library or to save files. The game uses your normal profile and the mod unlocks nothing.
# No files are written by the CPU players unless --log is given; with --log the CPU logs go to ~/BrotatoBrobot/runs
#
# By default the game is the Steam one: without --game-dir the script looks for
# ~/Library/Application Support/Steam/steamapps/common/Brotato and in the libraries listed in
# steamapps/libraryfolders.vdf. A game directory is valid when it has Brotato.app/Contents/MacOS/Brotato and
# Brotato.app/Contents/Resources/Brotato.pck.
#
# Work folder layout (the game files are copied from the game directory, a copy is refreshed when the source changes):
#   Brotato.app                                   copy of the game (clone files on APFS, so it takes no extra space)
#   Brotato.app/Contents/MacOS/Brobot             the native starter of the CPU player process, built here with clang
#   Brotato.pck                                   copy of the game pck (--main-pack points at it)
#   steam_data.json                               from your game directory when it is there
#   override.cfg                                  written by this script (only the bridge autoload)
#   steam_appid.txt                               1942280, unless --no-steam (the game runs with this folder as its
#                                                 working directory, which is where Steamworks looks for it)
#   .source .version .starter                     bookkeeping of this script
# The work folder must be outside the game directory, the Steam folder, the save folder and this clone.
#
# Usage: ./start_brobot_mac.sh [--game-dir DIR] [--no-steam] [--log] [--port 47770] [--cpu-policy helper|rl]
#   [--work-dir DIR] [--python PATH] [--prepare-only] [--no-update-check] [-- extra game arguments]
# Needs Python 3.13 (python.org installer or Homebrew) and the Xcode command line tools (clang).
# No network call; to update: git pull. (--no-update-check is accepted and does nothing.)
set -u
DIR=$(cd "$(dirname "$0")" && pwd -P)
REPO=$(cd "$DIR/.." && pwd -P)
GAME_DIR=""; NO_STEAM=0; LOG=0; PORT=47770; CPU_POLICY=helper; WORK=""; PY=""; PREPARE_ONLY=0
EXTRA=()
STEAM_ROOT="$HOME/Library/Application Support/Steam"
SAVE_DIR="$HOME/Library/Application Support/Brotato"
case "${LANG:-}" in pl*) PL=1 ;; *) PL=0 ;; esac
T() { if [ "$PL" = 1 ]; then printf '%s' "$1"; else printf '%s' "$2"; fi; }
# message to the user, on stderr only (no dialogs)
say() { echo "Brotato-Brobot: $1" >&2; }
fail() { say "$1"; exit 1; }
need_value() { [ "$1" -ge 2 ] || fail "$(T "Opcja $2 wymaga wartości" "Option $2 needs a value")"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --game-dir) need_value $# "$1"; GAME_DIR=$2; shift 2 ;;
        --no-steam) NO_STEAM=1; shift ;;
        --log) LOG=1; shift ;;
        --port) need_value $# "$1"; PORT=$2; shift 2 ;;
        --cpu-policy) need_value $# "$1"; CPU_POLICY=$2; shift 2 ;;
        --work-dir) need_value $# "$1"; WORK=$2; shift 2 ;;
        --python) need_value $# "$1"; PY=$2; shift 2 ;;
        --prepare-only) PREPARE_ONLY=1; shift ;;
        --no-update-check) shift ;;
        --) shift; [ $# -gt 0 ] && EXTRA=("$@"); break ;;
        *) fail "$(T "Nieznana opcja: $1" "Unknown option: $1")" ;;
    esac
done
case "$CPU_POLICY" in helper|rl) ;; *) fail "--cpu-policy: helper | rl" ;; esac
case "$PORT" in ''|*[!0-9]*) fail "--port: 1-65535" ;; esac
[ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || fail "--port: 1-65535"

# Python 3.13 or newer
py_ok() { [ -x "$1" ] && [ "$("$1" -c 'import sys; print(sys.version_info >= (3,13))' 2>/dev/null)" = True ]; }
if [ -n "$PY" ]; then
    [ -x "$PY" ] || fail "$(T "Brak pliku Pythona: $PY" "Python not found: $PY")"
    py_ok "$PY" || say "$(T "Python $PY jest starszy niż 3.13: nie testowano." "Python $PY is older "\
"than 3.13: not tested.")"
else
    for c in /usr/local/bin/python3 /opt/homebrew/bin/python3 "$(command -v python3 2>/dev/null)"; do
        [ -n "$c" ] && py_ok "$c" && { PY=$c; break; }
    done
    [ -n "$PY" ] || fail "$(T "Brak Pythona 3.13 lub nowszego. Zainstaluj go z python.org (downloads/macos) "\
"albo podaj --python <plik>." "Python 3.13 or newer not found. Install it from python.org (downloads/macos) "\
"or pass --python <file>.")"
fi
SHIM="$DIR/brobot_mac.py"
ENTRY="$DIR/brobot_main.py"
BRIDGE="$REPO/godot/bridge.gd"
for f in "$SHIM" "$ENTRY" "$DIR/brobot_mac_prebind.c" "$BRIDGE"; do
    [ -f "$f" ] || fail "$(T "Brak pliku: $f" "Missing file: $f")"
done
case "$REPO" in *'"'*) fail "$(T "Ścieżka repozytorium nie może zawierać znaku \"" "The repository "\
"path must not contain a \" character")" ;; esac

# a game directory is valid when it has the executable and the pck of the Steam build
valid_game() {
    [ -f "$1/Brotato.app/Contents/MacOS/Brotato" ] && [ -f "$1/Brotato.app/Contents/Resources/Brotato.pck" ]
}

find_steam_game() {
    local libs="" l
    libs="$STEAM_ROOT"
    if [ -f "$STEAM_ROOT/steamapps/libraryfolders.vdf" ]; then
        libs="$libs
$(sed -n 's/^[[:space:]]*"path"[[:space:]]*"\(.*\)".*/\1/p' "$STEAM_ROOT/steamapps/libraryfolders.vdf")"
    fi
    while IFS= read -r l; do
        [ -n "$l" ] || continue
        if valid_game "$l/steamapps/common/Brotato"; then echo "$l/steamapps/common/Brotato"; return; fi
    done <<< "$libs"
}

if [ -z "$GAME_DIR" ]; then
    GAME_DIR=$(find_steam_game)
    [ -n "$GAME_DIR" ] || fail "$(T "Nie znaleziono Brotato w bibliotekach Steama: podaj --game-dir "\
"<katalog gry>" "Brotato not found in the Steam libraries: pass --game-dir <game directory>")"
fi
valid_game "$GAME_DIR" || fail "$(T "To nie jest katalog gry (brak Brotato.app/Contents/MacOS/Brotato "\
"albo Brotato.pck): $GAME_DIR. Podaj --game-dir <katalog gry>" "Not a game directory "\
"(Brotato.app/Contents/MacOS/Brotato "\
"or Brotato.pck missing): $GAME_DIR. Pass --game-dir <game directory>")"
GAME_DIR=$(cd "$GAME_DIR" && pwd -P)
SRC_APP="$GAME_DIR/Brotato.app"
SRC_EXE="$SRC_APP/Contents/MacOS/Brotato"
SRC_PCK="$SRC_APP/Contents/Resources/Brotato.pck"
SRC_JSON="$GAME_DIR/steam_data.json"

# work folder: absolute, and never inside a place this script must not write to (checked before anything is created)
[ -n "$WORK" ] || WORK="$HOME/BrotatoBrobot/mac"
case "$WORK" in /*) ;; *) WORK="$PWD/$WORK" ;; esac
WORK=${WORK%/}
case "$WORK" in
    *'"'*|*$'\n'*) fail "$(T "Ścieżka folderu roboczego nie może zawierać znaku \" ani nowej linii" "The "\
"work folder path must not contain a \" character or a newline")" ;;
esac
if "$PY" -E "$SHIM" --inside "$WORK" "$GAME_DIR" "$STEAM_ROOT" "$SAVE_DIR" "$REPO"; then
    fail "$(T "Folder roboczy nie może leżeć w katalogu gry, Steama, zapisów gry ani w repozytorium: "\
"$WORK" "The work folder must not be inside the game directory, the Steam folder, the save folder "\
"or the repository: $WORK")"
fi
mkdir -p "$WORK" || fail "$(T "Nie można utworzyć folderu: $WORK" "Cannot create the folder: $WORK")"

fstamp() { stat -f '%m %z' "$1" 2>/dev/null; }
STAMP="exe $(fstamp "$SRC_EXE") pck $(fstamp "$SRC_PCK")"
[ -f "$SRC_JSON" ] && STAMP="$STAMP json $(fstamp "$SRC_JSON")"
rm_if() { local x; for x in "$@"; do if [ -e "$x" ] || [ -L "$x" ]; then rm -r "$x"; fi; done; }
# copied when the source changed (modification time and size) or the copy is missing; the source is only read
if [ "$(cat "$WORK/.source" 2>/dev/null)" != "$STAMP" ] || [ ! -d "$WORK/Brotato.app" ] ||
   [ ! -f "$WORK/Brotato.pck" ]; then
    say "$(T "Kopiuję pliki gry do $WORK ..." "Copying the game files to $WORK ...")"
    rm_if "$WORK/.source" "$WORK/Brotato.app" "$WORK/Brotato.pck" "$WORK/steam_data.json"
    { cp -cR "$SRC_APP" "$WORK/Brotato.app" 2>/dev/null ||
        { rm_if "$WORK/Brotato.app"; cp -R "$SRC_APP" "$WORK/Brotato.app"; }; } ||
        fail "$(T "Kopiowanie nie powiodło się: $SRC_APP" "Copy failed: $SRC_APP")"
    { cp -c "$SRC_PCK" "$WORK/Brotato.pck" 2>/dev/null || cp "$SRC_PCK" "$WORK/Brotato.pck"; } ||
        fail "$(T "Kopiowanie nie powiodło się: $SRC_PCK" "Copy failed: $SRC_PCK")"
    if [ -f "$SRC_JSON" ]; then cp "$SRC_JSON" "$WORK/steam_data.json" || fail "$(T "Kopiowanie nie "\
"powiodło się: $SRC_JSON" "Copy failed: $SRC_JSON")"; fi
    printf '%s' "$STAMP" > "$WORK/.source"
fi

# game version from the pck (game 1.2.x is required), cached by the stamp of the source
if [ "$(sed -n 1p "$WORK/.version" 2>/dev/null)" = "$STAMP" ]; then
    gv=$(sed -n 2p "$WORK/.version")
else
    gv=$("$PY" -E "$SHIM" --game-version "$WORK/Brotato.pck")
    printf '%s\n%s\n' "$STAMP" "$gv" > "$WORK/.version"
fi
if [ -n "$gv" ]; then
    gminor=${gv#*.}; gminor=${gminor%%.*}
    if [ "${gv%%.*}" -lt 1 ] || { [ "${gv%%.*}" = 1 ] && [ "$gminor" -lt 2 ]; }; then
        fail "$(T "Brotato $gv nie jest obsługiwane: wymagana wersja 1.2.x. Steam: zaktualizuj grę "\
"i wyłącz betę." "Brotato $gv is not supported: game version 1.2.x is required. Steam: update the "\
"game and leave any beta.")"
    fi
fi

# Steamworks reads steam_appid.txt from the working directory of the game (the work folder), not from next to the exe
rm_if "$WORK/Brotato.app/Contents/MacOS/steam_appid.txt"
if [ "$NO_STEAM" = 1 ]; then rm_if "$WORK/steam_appid.txt"; else printf '1942280' > "$WORK/steam_appid.txt"; fi
# override.cfg (Godot reads it from the --main-pack directory) is rewritten on every start: the bridge path follows
# the clone
printf '[autoload]\n\nBridge="*%s"\n' "$BRIDGE" > "$WORK/override.cfg"

# the native starter: the bridge looks for Brobot next to the game executable
for f in "$PY" "$SHIM" "$ENTRY"; do
    case "$f" in *'"'*|*'\'*) fail "$(T "Ścieżka nie może zawierać znaku \" ani \\: $f" "The path "\
"must not contain a \" or \\ character: $f")" ;; esac
done
STARTER="$WORK/Brotato.app/Contents/MacOS/Brobot"
STARTER_ID="$PY|$SHIM|$ENTRY|$(fstamp "$DIR/brobot_mac_prebind.c")"
if [ ! -x "$STARTER" ] || [ "$(cat "$WORK/.starter" 2>/dev/null)" != "$STARTER_ID" ]; then
    command -v clang >/dev/null 2>&1 || fail "$(T "Brak kompilatora clang: zainstaluj narzędzia wiersza "\
"poleceń Xcode: xcode-select --install" "clang not found: install the Xcode command line tools: xcode-select "\
"--install")"
    rm_if "$WORK/.starter"
    clang -O2 -Wall "-DPYTHON=\"$PY\"" "-DSHIM=\"$SHIM\"" "-DENTRY=\"$ENTRY\"" \
        -o "$STARTER.tmp" "$DIR/brobot_mac_prebind.c" ||
        { rm_if "$STARTER.tmp"; fail "$(T "Kompilacja startera Brobot nie powiodła się" "Compiling "\
"the Brobot starter failed")"; }
    chmod 755 "$STARTER.tmp" && mv -f "$STARTER.tmp" "$STARTER" || fail "$(T "Nie można zapisać startera: "\
"$STARTER" "Cannot write the starter: $STARTER")"
    printf '%s' "$STARTER_ID" > "$WORK/.starter"
fi
chmod u+x "$WORK/Brotato.app/Contents/MacOS/Brotato" 2>/dev/null

# a free block of ports for the bridge (it uses port + (device - 12) for each CPU player, up to 4)
fp=$("$PY" -E "$SHIM" --free-port "$PORT" 4) || fail "$(T "Brak wolnych portów od $PORT. Podaj inny "\
"--port." "No free ports from $PORT. Pass another --port.")"
if [ "$fp" != "$PORT" ]; then
    say "$(T "Port $PORT jest zajęty: używam $fp" "Port $PORT is busy: using $fp")"
    PORT=$fp
fi
gargs=(--main-pack "$WORK/Brotato.pck" --bridge-cpu=1 "--bridge-port=$PORT" --bridge-async-q=1 --bridge-enemy-cache=1
       --bridge-json-thread=1 --bridge-cpu-matrix=1 "--bridge-cpu-policy=$CPU_POLICY")
[ "$LOG" = 1 ] && gargs+=(--bridge-cpu-log=1)
if [ ${#EXTRA[@]} -gt 0 ]; then gargs+=("${EXTRA[@]}"); fi
GAME="$WORK/Brotato.app/Contents/MacOS/Brotato"
if [ "$PREPARE_ONLY" = 1 ]; then
    printf 'game: %q' "$GAME"
    printf ' %q' "${gargs[@]}"
    printf '\n'
    exit 0
fi

cd "$WORK" || exit 1
"$GAME" "${gargs[@]}" &
game=$!
echo "$(T "Gra działa. Skrypt skończy się po wyjściu z gry." "The game is running. The script ends "\
"when you quit the game.")"
wait "$game"
rc=$?
# CPU player processes end by themselves about 5 s after the game (--game-pid from the bridge); after 8 s the ones
# still running from this clone's starter are stopped
cpu_pids() {
    ps -axo pid=,command= | D="$DIR" awk '
        { n = split($2, a, "/"); b = a[n] }
        b ~ /^[Pp]ython/ && index($0, " " ENVIRON["D"] "/brobot_mac.py " ENVIRON["D"] "/brobot_main.py") { print $1 }'
}
i=0
while [ $i -lt 8 ] && [ -n "$(cpu_pids)" ]; do sleep 1; i=$((i + 1)); done
pids=$(cpu_pids)
if [ -n "$pids" ]; then
    kill $pids 2>/dev/null
    while [ $i -lt 10 ] && [ -n "$(cpu_pids)" ]; do sleep 1; i=$((i + 1)); done
fi
echo "$(T "Gra zakończona." "Game closed.")"
exit $rc
