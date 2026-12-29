#!/bin/bash
# macOS counterpart of start_brobot.sh: starts Brotato with CPU players from your own copy of the Steam game
# (Brotato.app). It runs from a git clone of Brotato-Brobot: the bridge is loaded from godot/bridge.gd of the clone and
# Brobot is the Python source of the clone (brobot_main.py), started by a small script `Brobot` that this launcher
# writes next to the game executable and that runs brobot_main.py from the clone with the chosen python. The game
# files are copied into a work folder (default ~/BrotatoBrobot/mac) and the
# bridge is loaded as an autoload from an override.cfg written with the current path (absolute, because Godot 3 does
# not accept a relative autoload path to a file outside the pck). The original game directory is only read; nothing is
# written to the Steam library or to save files. The game uses your normal profile and the mod unlocks nothing.
# No files are written by the CPU players unless --log is given; with --log the CPU logs go to ~/BrotatoBrobot/runs
# Ctrl+C (also TERM and HUP) while the game runs stops the game and the CPU players of this launch and ends the script
# with 130 (INT), 143 (TERM) or 129 (HUP). Only the CPU processes started for this game are stopped: the Brobot
# script records its pid in $WORK/.cpu_pids, and a pid is signalled only while its command line is this clone's
# brobot_main.py.
# --headless is a developer/test option, not for normal play: the game runs without a window (--no-window), without
# Steam (no steam_appid.txt) and on the LOCAL platform (godot/platform_local.gd is added to override.cfg before the
# bridge, the way harness/run.py does it for headless games; no DLC). The game then keeps its user data in
# ~/Library/Application Support/Brotato like a non-Steam copy; run it with HOME=<dir> to keep that apart.
#
# By default the game is the Steam one: without --game-dir the script looks for
# ~/Library/Application Support/Steam/steamapps/common/Brotato and in the libraries listed in
# steamapps/libraryfolders.vdf. A game directory is valid when it has Brotato.app/Contents/MacOS/Brotato and
# Brotato.app/Contents/Resources/Brotato.pck.
#
# Work folder layout (the game files are copied from the game directory, a copy is refreshed when the source changes):
#   Brotato.app                                   copy of the game (clone files on APFS, so it takes no extra space)
#   Brotato.app/Contents/MacOS/Brobot             the script that starts brobot_main.py (written here)
#   Brotato.pck                                   copy of the game pck (--main-pack points at it)
#   steam_data.json                               from your game directory when it is there
#   override.cfg                                  written by this script (the bridge autoload; with --headless also
#                                                 the Platform autoload)
#   steam_appid.txt                               1942280, unless --no-steam (the game runs with this folder as its
#                                                 working directory, which is where Steamworks looks for it)
#   rl/                                           the RL kernel brobot_nn.so (built here by nn/build_nn_mac.sh) and the
#                                                 checked copies of the RL weights (see below)
#   .source .version .kernel .cpu_pids .launch    bookkeeping of this script (.cpu_pids: the pids of the CPU players
#                                                 started for the current game, written by the Brobot script; .launch:
#                                                 the pid of the launcher that uses the work folder now)
# One launch per work folder at a time: a second one is refused; a lock left by a killed launcher is taken over.
# The work folder path must not contain ", $, ` or a newline (the bridge passes it through a shell when it runs
# chmod on the Brobot script). It must be outside the game directory, the Steam folder, the save folder and this
# clone, and the RL weights folder must not be the work folder or inside it (the launcher replaces the files in
# $WORK/rl). These checks go by file identity: links and a different letter case on a case-insensitive volume
# count. $WORK/rl must not be a symbolic link and must not be the weights folder.
#
# RL weights (--cpu-policy rl): downloaded by you from https://github.com/devdo-eu/Brotato-Brobot/releases into
# --rl-dir (default ~/BrotatoBrobot/rl, outside the clone): move_rl.nn, shop_rl.npz and, when present, the zone nets
# move_rl_z1.nn and move_rl_z2.nn.
# Each file is used only when its sha256 matches native/move_rl.txt; a missing or mismatching file gives a warning and
# the CPU players use the Helper instead. The kernel is built once (clang) and rebuilt when the nn sources change.
# The folder --rl-dir is only read; it must not be the work folder or inside it (by file identity: links count).
#
# Usage: ./start_brobot_mac.sh [--game-dir DIR] [--no-steam] [--headless] [--log] [--port 47770]
#   [--cpu-policy helper|rl] [--work-dir DIR] [--rl-dir DIR] [--python PATH] [--prepare-only] [--no-update-check]
#   [-- extra game arguments]
# Needs Python 3.13 (python.org installer or Homebrew) and the Xcode command line tools (clang, only for RL CPUs).
# No network call; to update: git pull. (--no-update-check is accepted and does nothing.)
set -u
DIR=$(cd "$(dirname "$0")" && pwd -P)
REPO=$(cd "$DIR/.." && pwd -P)
GAME_DIR=""; NO_STEAM=0; LOG=0; PORT=47770; CPU_POLICY=helper; WORK=""; RL_DIR=""; PY=""; PREPARE_ONLY=0; HEADLESS=0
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
        --headless) HEADLESS=1; NO_STEAM=1; shift ;;
        --log) LOG=1; shift ;;
        --port) need_value $# "$1"; PORT=$2; shift 2 ;;
        --cpu-policy) need_value $# "$1"; CPU_POLICY=$2; shift 2 ;;
        --work-dir) need_value $# "$1"; WORK=$2; shift 2 ;;
        --rl-dir) need_value $# "$1"; RL_DIR=$2; shift 2 ;;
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
PLATFORM="$REPO/godot/platform_local.gd"
need_files=("$SHIM" "$ENTRY" "$BRIDGE")
[ "$HEADLESS" = 1 ] && need_files+=("$PLATFORM")
for f in "${need_files[@]}"; do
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
# no $ or backtick either: the bridge makes the Brobot script executable with Godot's OS.execute("chmod", ...),
# which on macOS runs the command through a shell with the path in double quotes
case "$WORK" in
    *'"'*|*'$'*|*'`'*|*$'\n'*) fail "$(T "Ścieżka folderu roboczego nie może zawierać znaków \", \$, \` ani nowej "\
"linii: $WORK" "The work folder path must not contain a \", \$ or \` character or a newline: $WORK")" ;;
esac
if "$PY" -E "$SHIM" --inside "$WORK" "$GAME_DIR" "$STEAM_ROOT" "$SAVE_DIR" "$REPO"; then
    fail "$(T "Folder roboczy nie może leżeć w katalogu gry, Steama, zapisów gry ani w repozytorium: "\
"$WORK" "The work folder must not be inside the game directory, the Steam folder, the save folder "\
"or the repository: $WORK")"
fi

# RL weights folder: absolute, with the same restrictions (it is only read, never created)
[ -n "$RL_DIR" ] || RL_DIR="$HOME/BrotatoBrobot/rl"
case "$RL_DIR" in /*) ;; *) RL_DIR="$PWD/$RL_DIR" ;; esac
RL_DIR=${RL_DIR%/}
case "$RL_DIR" in
    *'"'*|*$'\n'*) fail "$(T "Ścieżka folderu wag RL nie może zawierać znaku \" ani nowej linii" "The "\
"RL weights folder path must not contain a \" character or a newline")" ;;
esac
if "$PY" -E "$SHIM" --inside "$RL_DIR" "$GAME_DIR" "$STEAM_ROOT" "$SAVE_DIR" "$REPO"; then
    fail "$(T "Folder wag RL nie może leżeć w katalogu gry, Steama, zapisów gry ani w repozytorium: "\
"$RL_DIR" "The RL weights folder must not be inside the game directory, the Steam folder, the save folder "\
"or the repository: $RL_DIR")"
fi
if "$PY" -E "$SHIM" --inside "$RL_DIR" "$WORK"; then
    fail "$(T "Folder wag RL nie może być folderem roboczym ani leżeć w nim (skrypt podmienia pliki w "\
"$WORK/rl): $RL_DIR leży w $WORK. Podaj inny --rl-dir lub --work-dir." "The RL weights folder must not be the "\
"work folder or inside it (the launcher replaces files in $WORK/rl): $RL_DIR is inside $WORK. Pass another "\
"--rl-dir or --work-dir.")"
fi
if [ -L "$WORK/rl" ]; then
    fail "$(T "$WORK/rl jest linkiem symbolicznym: skrypt podmienia pliki w $WORK/rl, więc musi to być zwykły "\
"folder. Usuń link; wagi trzymaj w --rl-dir." "$WORK/rl is a symbolic link: the launcher replaces files in "\
"$WORK/rl, so it must be a plain folder. Remove the link; keep the weights in --rl-dir.")"
fi
if [ "$WORK/rl" -ef "$RL_DIR" ]; then
    fail "$(T "$WORK/rl i folder wag RL $RL_DIR to ten sam folder (skrypt podmienia pliki w $WORK/rl). Podaj "\
"inny --rl-dir lub --work-dir." "$WORK/rl and the RL weights folder $RL_DIR are the same folder (the launcher "\
"replaces files in $WORK/rl). Pass another --rl-dir or --work-dir.")"
fi
mkdir -p "$WORK" || fail "$(T "Nie można utworzyć folderu: $WORK" "Cannot create the folder: $WORK")"

# one launch per work folder: $LOCK holds the pid of its launcher. Taken before anything in the folder is written,
# copied or removed, and released on every exit after that. noclobber makes the creation atomic.
LOCK="$WORK/.launch"
take_lock() { ( set -o noclobber; echo $$ > "$LOCK" ) 2>/dev/null; }
# live only when the pid runs and is a launcher (a reused pid of another program does not hold the lock)
lock_live() {
    case "$1" in ''|*[!0-9]*) return 1 ;; esac
    [ "$1" != "$$" ] && kill -0 "$1" 2>/dev/null || return 1
    case "$(ps -ww -o command= -p "$1" 2>/dev/null)" in *start_brobot_mac.sh*) return 0 ;; esac
    return 1
}
busy() {
    fail "$(T "Inne uruchomienie używa folderu roboczego $WORK (pid skryptu $1). Najpierw zamknij tamtą grę albo "\
"podaj inny --work-dir." "Another launch uses the work folder $WORK (launcher pid $1). Quit that game first or "\
"pass another --work-dir.")"
}
if ! take_lock; then
    owner=$(cat "$LOCK" 2>/dev/null)
    # an empty file: another launcher may have created it and not written its pid yet
    [ -n "$owner" ] || { sleep 1; owner=$(cat "$LOCK" 2>/dev/null); }
    lock_live "$owner" && busy "$owner"
    rm -f "$LOCK"
    if ! take_lock; then
        [ -e "$LOCK" ] || fail "$(T "Nie można zapisać pliku: $LOCK" "Cannot write the file: $LOCK")"
        busy "$(cat "$LOCK" 2>/dev/null)"
    fi
fi
unlock() { [ "$(cat "$LOCK" 2>/dev/null)" = "$$" ] && rm -f "$LOCK"; }
trap unlock EXIT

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
if [ "$HEADLESS" = 1 ]; then
    printf '[autoload]\n\nPlatform="*%s"\nBridge="*%s"\n' "$PLATFORM" "$BRIDGE" > "$WORK/override.cfg"
else
    printf '[autoload]\n\nBridge="*%s"\n' "$BRIDGE" > "$WORK/override.cfg"
fi

# Brobot: the bridge looks for it next to the game executable; a plain script, rewritten when its text changes.
# The paths are written shell-quoted (printf %q), so a $, a backtick or $(...) in a path stays literal when the script
# runs; the " and \ refusals below stay because they also protect override.cfg.
for f in "$PY" "$ENTRY" "$WORK"; do
    case "$f" in *'"'*|*'\'*) fail "$(T "Ścieżka nie może zawierać znaku \" ani \\: $f" "The path "\
"must not contain a \" or \\ character: $f")" ;; esac
done
STARTER="$WORK/Brotato.app/Contents/MacOS/Brobot"
CPU_PIDS="$WORK/.cpu_pids"
STARTER_TEXT=$(printf '#!/bin/bash\necho $$ >> %q\nexec %q -E %q "$@"\n' "$CPU_PIDS" "$PY" "$ENTRY"; echo x)
STARTER_TEXT=${STARTER_TEXT%x}
rm_if "$WORK/.starter"
if [ ! -x "$STARTER" ] || [ "$(cat "$STARTER"; echo x)" != "${STARTER_TEXT}x" ]; then
    printf '%s' "$STARTER_TEXT" > "$STARTER.tmp" && chmod 755 "$STARTER.tmp" && mv -f "$STARTER.tmp" "$STARTER" ||
        fail "$(T "Nie można zapisać skryptu: $STARTER" "Cannot write the script: $STARTER")"
fi
chmod u+x "$WORK/Brotato.app/Contents/MacOS/Brotato" 2>/dev/null

# RL weights and kernel (only for --cpu-policy rl in practice, but prepared whenever the files are there). Every weight
# file is copied into $WORK/rl and checked there against native/move_rl.txt, so the file that is checked is the file
# that is used; Brobot looks for move_rl_z<zone>.nn next to move_rl.nn, hence the old copies are removed on every start.
unset BROBOT_NN_LIB BROBOT_NN_RL_WEIGHTS MLSHOP_RL_WEIGHTS
RL_URL="https://github.com/devdo-eu/Brotato-Brobot/releases"
RL_WORK="$WORK/rl"
RL_PINS="$DIR/move_rl.txt"
mkdir -p "$RL_WORK" || fail "$(T "Nie można utworzyć folderu: $RL_WORK" "Cannot create the folder: $RL_WORK")"
rm_if "$RL_WORK/move_rl.nn" "$RL_WORK/move_rl_z1.nn" "$RL_WORK/move_rl_z2.nn" "$RL_WORK/shop_rl.npz"
rl_pin() { sed -n "s/^$1 \([0-9a-fA-F]\{64\}\)[[:space:]]*\$/\1/p" "$RL_PINS" 2>/dev/null | sed -n 1p; }
# rl_stage FILE PIN-KEY REQUIRED: 0 when FILE passed the check and is staged
rl_stage() {
    local f=$1 pin got
    pin=$(rl_pin "$2")
    if [ -z "$pin" ]; then
        [ "$3" = 1 ] && say "$(T "$f: brak sumy sha256 w native/move_rl.txt, plik nie jest używany" "$f: no sha256 "\
"in native/move_rl.txt, not used")"
        return 1
    fi
    if [ ! -f "$RL_DIR/$f" ]; then
        if [ "$f" = move_rl.nn ] || [ -d "$RL_DIR" ]; then
            local extra=""
            if [ "$f" = move_rl.nn ] && [ "$CPU_POLICY" = rl ]; then
                extra="$(T "; procesory RL będą grać jak Helper" "; RL CPUs will play like Helper")"
            fi
            say "$(T "Brak wag RL: $RL_DIR/$f (pobierz z $RL_URL)" "RL weights not found: $RL_DIR/$f (download "\
"from $RL_URL)")$extra"
        fi
        return 1
    fi
    { cp -c "$RL_DIR/$f" "$RL_WORK/$f" 2>/dev/null || cp "$RL_DIR/$f" "$RL_WORK/$f"; } || {
        rm_if "$RL_WORK/$f"
        say "$(T "$f: kopiowanie nie powiodło się, plik nie jest używany" "$f: copy failed, not used")"
        return 1
    }
    got=$(shasum -a 256 "$RL_WORK/$f" | cut -d' ' -f1)
    if [ "$got" != "$(printf '%s' "$pin" | tr 'A-F' 'a-f')" ]; then
        rm_if "$RL_WORK/$f"
        say "$(T "$f: suma sha256 nie zgadza się z native/move_rl.txt, plik nie jest używany ($RL_URL)" "$f: "\
"sha256 does not match native/move_rl.txt, not used ($RL_URL)")"
        return 1
    fi
    return 0
}
RL_ENV=()
RL_OK=0
rl_stage move_rl.nn brobot_nn 1 && { RL_ENV+=("BROBOT_NN_RL_WEIGHTS=$RL_WORK/move_rl.nn"); RL_OK=1; }
rl_stage shop_rl.npz shop 1 && { RL_ENV+=("MLSHOP_RL_WEIGHTS=$RL_WORK/shop_rl.npz"); RL_OK=1; }
# a zone file is used by Brobot when it is next to move_rl.nn; it is checked and copied only when its pin is listed
for z in 1 2; do
    [ -n "$(rl_pin brobot_nn_z$z)" ] && { rl_stage move_rl_z$z.nn brobot_nn_z$z 0 && RL_OK=1; }
done
if [ "$RL_OK" = 1 ]; then
    NN_ID=$(cd "$DIR/nn" && shasum -a 256 nn_move.c nn_fast*.h nn_shop.c nn_state.c build_nn_mac.sh | cut -d' ' -f1 | tr '\n' ' ')
    if [ ! -f "$RL_WORK/brobot_nn.so" ] || [ "$(cat "$WORK/.kernel" 2>/dev/null)" != "$NN_ID" ]; then
        command -v clang >/dev/null 2>&1 || fail "$(T "Brak kompilatora clang: zainstaluj narzędzia wiersza "\
"poleceń Xcode: xcode-select --install" "clang not found: install the Xcode command line tools: xcode-select "\
"--install")"
        rm_if "$WORK/.kernel"
        if bash "$DIR/nn/build_nn_mac.sh" "$RL_WORK" >/dev/null; then
            printf '%s' "$NN_ID" > "$WORK/.kernel"
        else
            RL_OK=0
            say "$(T "Kompilacja jądra RL nie powiodła się: procesory RL będą grać jak Helper" "Building the RL "\
"kernel failed: RL CPUs will play like Helper")"
        fi
    fi
fi
if [ "$RL_OK" = 1 ]; then
    RL_ENV+=("BROBOT_NN_LIB=$RL_WORK/brobot_nn.so")
    for e in "${RL_ENV[@]}"; do export "$e"; done
fi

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
[ "$HEADLESS" = 1 ] && gargs+=(--no-window)
if [ ${#EXTRA[@]} -gt 0 ]; then gargs+=("${EXTRA[@]}"); fi
GAME="$WORK/Brotato.app/Contents/MacOS/Brotato"
if [ "$PREPARE_ONLY" = 1 ]; then
    if [ "$RL_OK" = 1 ]; then
        for e in "${RL_ENV[@]}"; do printf 'env: %s=%q\n' "${e%%=*}" "${e#*=}"; done | sort
    fi
    printf 'game: %q' "$GAME"
    printf ' %q' "${gargs[@]}"
    printf '\n'
    exit 0
fi

cd "$WORK" || exit 1

# CPU player processes of this launch: the pids the Brobot script wrote to $CPU_PIDS, listed only while the process
# runs and its command line is this clone's brobot_main.py (a reused pid of another program is never signalled)
cpu_pids() {
    local p cmd
    [ -f "$CPU_PIDS" ] || return 0
    while IFS= read -r p; do
        case "$p" in ''|*[!0-9]*) continue ;; esac
        kill -0 "$p" 2>/dev/null || continue
        cmd=$(ps -o command= -p "$p" 2>/dev/null)
        case "$cmd" in
            *" -E $ENTRY"|*" -E $ENTRY "*) echo "$p" ;;
        esac
    done < "$CPU_PIDS"
}
# On macOS Brobot ends by itself about 5 s after the game process is gone (--game-pid from the bridge), with and
# without --log. cleanup wait: after up to 8 s the ones still running are stopped (TERM) and given until 10 s in
# total; cleanup now (after a signal) stops them at once and waits up to 4 s.
cleanup() {
    local i=0 pids
    if [ "$1" = wait ]; then
        while [ $i -lt 8 ] && [ -n "$(cpu_pids)" ]; do sleep 1; i=$((i + 1)); done
    else
        i=6
    fi
    pids=$(cpu_pids)
    if [ -n "$pids" ]; then
        kill $pids 2>/dev/null
        while [ $i -lt 10 ] && [ -n "$(cpu_pids)" ]; do sleep 1; i=$((i + 1)); done
    fi
}
# Ctrl+C, TERM or HUP while the game runs: stop the game (KILL after 5 s), then this launch's CPU players
on_signal() {
    local n=0
    trap '' INT TERM HUP
    if [ -n "$game" ]; then
        kill -TERM "$game" 2>/dev/null
        while [ $n -lt 20 ] && kill -0 "$game" 2>/dev/null; do sleep 0.25; n=$((n + 1)); done
        kill -0 "$game" 2>/dev/null && kill -KILL "$game" 2>/dev/null
        wait "$game" 2>/dev/null
    fi
    cleanup now
    echo "$(T "Gra zakończona." "Game closed.")"
    case "$1" in INT) exit 130 ;; TERM) exit 143 ;; *) exit 129 ;; esac
}

: > "$CPU_PIDS"
game=""
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP
"$GAME" "${gargs[@]}" &
game=$!
echo "$(T "Gra działa. Skrypt skończy się po wyjściu z gry." "The game is running. The script ends "\
"when you quit the game.")"
wait "$game"
rc=$?
trap - INT TERM HUP
cleanup wait
echo "$(T "Gra zakończona." "Game closed.")"
exit $rc
