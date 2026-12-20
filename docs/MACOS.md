# macOS (experimental)

On macOS Brobot runs from a git clone with the launcher `native/start_brobot_mac.sh`. There is no release package for
macOS yet. The launcher copies your Steam copy of Brotato to a work folder, builds a small native starter for the CPU
player process and starts the game. Reports are welcome in the issues.

## Requirements

- Brotato 1.2.x, the Steam version for macOS (`Brotato.app`), installed and started once;
- Python 3.13 (tested: 3.13.5 from the python.org installer). macOS's own `/usr/bin/python3` (3.9.6) is not
  supported: two of Brobot's own tests (`test_brobot_main.py`, `test_native_guard.py`) already fail with it. No pip
  packages are needed;
- `clang`, from Xcode (tested) or the Xcode command line tools (`xcode-select --install`).

## Install and start

1. Install Python 3.13 from python.org.
2. Install Xcode or the command line tools. The launcher prints `xcode-select --install` when `clang` is missing.
3. In Terminal: `git clone https://github.com/devdo-eu/Brotato-Brobot.git`
4. `cd Brotato-Brobot`
5. `native/start_brobot_mac.sh`

The first start copies the game to `~/BrotatoBrobot/mac`, builds the starter and starts the game. The script ends when
you quit the game. To update, run `git pull` in the clone; the launcher makes no network call.

## Launcher options

| Option | Meaning |
| --- | --- |
| `--game-dir DIR` | The game directory (the one holding `Brotato.app`). Default: the Steam libraries. |
| `--no-steam` | Do not write `steam_appid.txt`, for a copy of the game that is not from Steam (not tested). |
| `--headless` | Developer/test option: no window, no Steam, LOCAL platform. See "Headless test games". |
| `--log` | Write the CPU logs to `~/BrotatoBrobot/runs`. |
| `--port N` | First port for the bridge (default 47770). Busy ports are skipped; 4 free in a row are needed. |
| `--cpu-policy helper\|rl` | CPU player type. See "RL CPUs" for `rl`. |
| `--rl-dir DIR` | Folder with the RL weights (default `~/BrotatoBrobot/rl`). Only read. See "RL CPUs". |
| `--work-dir DIR` | Work folder (default `~/BrotatoBrobot/mac`). Not inside the game, Steam, save or clone folder. |
| `--python PATH` | Use this Python instead of searching for 3.13 or newer. |
| `--prepare-only` | Prepare the work folder and print the game command, but do not start the game. |
| `--no-update-check` | Accepted and does nothing. |
| `-- ARGS` | Everything after `--` goes to the game, for example `--bridge-cpu-test=1`. |

The launcher looks for Python in `/usr/local/bin/python3` (python.org installer), then `/opt/homebrew/bin/python3`,
then `python3` on `PATH`.

The work folder holds:

- `Brotato.app`: the copy of the game, with the `Brobot` starter in `Contents/MacOS`;
- `Brotato.pck`: the copy of the game pack;
- `rl/`: the RL kernel `brobot_nn.so` built by the launcher and the checked copies of the RL weights;
- `override.cfg`, `steam_appid.txt`, `steam_data.json`: described below;
- `.source`, `.version`, `.starter`, `.kernel`: bookkeeping of the launcher.

## RL CPUs

RL CPU players (`+ CPU RL` in the game, `--cpu-policy rl` for the test walk) need the RL weights, which are not in
the git clone. Download `move_rl.nn`, `shop_rl.npz` and `move_rl_z2.nn` from the
[release page](https://github.com/devdo-eu/Brotato-Brobot/releases) of the Brobot version you cloned, check them
with `shasum -a 256` against the `brobot_nn`, `shop` and `brobot_nn_z2` lines of `native/move_rl.txt`, and put them
in `~/BrotatoBrobot/rl` (or pass `--rl-dir DIR`).

- At every start the launcher copies the weights to `rl/` in the work folder and uses a file only when its sha256
  matches `native/move_rl.txt`. A missing or mismatching file gives one warning line with the release page, and
  the game starts anyway; RL CPUs then play like Helper (Brobot's own fallback).
- At the first start with checked weights the launcher builds the RL kernel `rl/brobot_nn.so` with `clang`
  (`native/nn/build_nn_mac.sh`). It is rebuilt only when the kernel sources change.
- On Apple Silicon the kernel runs its portable scalar code; the AVX2 and AVX-VNNI code is built only for x86-64.
  In the headless test game below an RL move decision took a median 16.5 ms (95th percentile 37.6 ms) on an M1.
- To build the kernel by hand: `native/nn/build_nn_mac.sh OUT_DIR` writes `OUT_DIR/brobot_nn.so` for the Mac's
  own architecture (arm64 tested; an Intel Mac build is not tested).

## Headless test games

`--headless` is a developer/test option, not for normal play. The game runs without a window (`--no-window`),
without Steam (no `steam_appid.txt`) and on the LOCAL platform: `override.cfg` also loads `godot/platform_local.gd`,
as `harness/run.py` does for headless games. The LOCAL platform owns no DLC. The game then keeps its user data in
`~/Library/Application Support/Brotato`, like a copy that is not from Steam; start it with `HOME=<dir>` to keep
that apart from your own data. With `HOME` changed the launcher no longer finds the Steam library, so pass
`--game-dir` with the path written out with your real home, for example
`--game-dir "/Users/<you>/Library/Application Support/Steam/steamapps/common/Brotato"`. Without `--headless` the
launcher behaves exactly as described above.

## How it works on macOS

- The game directory is only read. The files are copied (APFS clone when possible, so the copy takes almost no disk
  space) and refreshed when the original changes. Saves are the normal ones.
- `override.cfg` loads `godot/bridge.gd` of the clone as an autoload. Godot reads it from the folder of the
  `--main-pack` file, so the pack is copied next to it. It is rewritten on every start.
- `steam_appid.txt` is written to the work folder. Steamworks reads it from the working directory of the game, not
  from next to the executable, so the launcher starts the game with the work folder as its working directory.
- The bridge looks for `Brobot` next to the game executable. Here it is a small C program
  (`native/brobot_mac_prebind.c`) built with `clang`. It listens on the port first and then starts
  `native/brobot_mac.py`, which runs `native/brobot_main.py` from the clone.
- The game uses its own fullscreen setting from Options. The launcher does not change it.
- CPU logs (`--log`) go to `~/BrotatoBrobot/runs/<time>_p<port>_<pid>/`.
- CPU player processes end by themselves about 5 s after the game; the launcher stops any that are left after 8 s.

## What was tested

One Mac: macOS 27.2.1, Apple M1 (arm64), Brotato 1.2.0.7 from Steam, Steam running and logged in, no DLC. Python was
the python.org installer's 3.13.5. Brobot's own tests from [BUILDING.md](BUILDING.md) (4 harness and 3 native
scripts) and `native/test_start_brobot_mac.py` pass with it.

- Launcher: from a git clone, `native/start_brobot_mac.sh` found the game in the Steam library, copied it (under a
  second), built the starter and started the game. The title menu appeared, with the bridge loaded and Steam
  initialised. Quitting the game ended the launcher with exit code 0 and left no Brobot process.
- Bridge test walk, `native/start_brobot_mac.sh --log -- --bridge-cpu-test=1 --bridge-cpu-test-waves=2
  --bridge-cpu-test-runs=1 --bridge-cpu-test-cpus=helper --bridge-cpu-test-humans=1 --bridge-danger=0
  --bridge-solo=none`: one stand-in human and one Helper CPU played 2 waves in 63 s, with 450 CPU move decisions
  and no `SCRIPT ERROR`. This is a real run in your profile, so the game may offer "Resume" for it afterwards.
- RL kernel: `native/nn/build_nn_mac.sh` built an arm64 `brobot_nn.so`. With it and the v1.2.18 release weights,
  `native/test_rl_fallback.py` and `native/nn/test_nn_move.py` pass on game states recorded on the same Mac (the
  scalar path chose the same moves as the reference in all tested states).
- RL headless test game: `HOME=<test dir> native/start_brobot_mac.sh --headless --game-dir
  "<Steam library>/steamapps/common/Brotato" --cpu-policy rl --log --rl-dir DIR -- --bridge-cpu-test=1
  --bridge-cpu-test-waves=8 --bridge-cpu-test-runs=1 --bridge-cpu-test-cpus=rl --bridge-cpu-test-humans=1
  --bridge-danger=0 --bridge-solo=none`: one stand-in human and one RL CPU played 8 waves
  in 336 s. The CPU log showed `NNMove: ... path=scalar` and no `unavailable` line, the RL shop weights in the run
  summary matched `native/move_rl.txt`, and the CPU made 3000 RL move decisions (median 16.5 ms, 95th percentile
  37.6 ms, max 66 ms) and 48 shop decisions, with no `SCRIPT ERROR`. The Steam library was unchanged and no game or
  Brobot process was left.

## Not tested

Intel Macs, other macOS versions, GOG, Epic and itch copies (`--game-dir`, `--no-steam`), a controller, RL CPUs in a
normal (windowed, Steam) game, `--headless` with a copy that is not from Steam, Steam Input and the Steam overlay,
more than one CPU through the launcher, the Mod Loader zip on macOS, `git pull` updates, Homebrew Python, any Python
other than 3.13.5, and the command line tools without Xcode.

## Known problems

- On macOS a non-blocking connect to a localhost port with no listener yet can report success (the next `connect()`
  returns `EISCONN`), and Godot 3 takes that as connected. The bridge then sends `hello` before Python listens and
  restarts Brobot on the next port. A shell script as `Brobot` lost this race every time. That is why the starter is a
  C program that listens first. A fix in the bridge would make it unnecessary.
- macOS lets a `127.0.0.1` bind with `SO_REUSEADDR` succeed next to another program's wildcard listener. On the test
  Mac another program listened on `*:7777-7779`, and the harness's default port 7777 lost the game's connection to
  it. The launcher skips busy ports from 47770; with the harness pass `--port`.
- The game prints `ERROR: Can't open workshop folder .../workshop/content/1942280`, because the copy is not in a Steam
  library and Workshop mods are not loaded. It also prints a few Godot exit messages. Both are harmless.
