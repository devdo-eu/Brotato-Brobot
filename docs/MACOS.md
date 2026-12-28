# macOS (experimental)

On macOS Brobot runs from a git clone with the launcher `native/start_brobot_mac.sh`. There is no release package for
macOS yet. The launcher copies your Steam copy of Brotato to a work folder, writes a small script that starts Brobot
(the CPU player process) and starts the game. Reports are welcome in the issues.

## Requirements

- Brotato 1.2.x, the Steam version for macOS (`Brotato.app`), installed and started once;
- Python 3.13 (tested: 3.13.5 from the python.org installer). macOS's own `/usr/bin/python3` (3.9.6) is not
  supported: two of Brobot's own tests (`test_brobot_main.py`, `test_native_guard.py`) already fail with it. No pip
  packages are needed;
- `clang`, only for RL CPUs (the RL kernel), from Xcode (tested) or the Xcode command line tools
  (`xcode-select --install`).

## Install and start

1. Install Python 3.13 from python.org.
2. Optional, for RL CPUs: install Xcode or the command line tools. The launcher prints `xcode-select --install`
   when `clang` is missing.
3. In Terminal: `git clone https://github.com/devdo-eu/Brotato-Brobot.git`
4. `cd Brotato-Brobot`
5. `native/start_brobot_mac.sh`

The first start copies the game to `~/BrotatoBrobot/mac`, writes the `Brobot` script and starts the game. The
script ends when you quit the game. Ctrl+C in the Terminal stops the game and its CPU players (exit code 130).
To update, run `git pull` in the clone; the launcher makes no network call.

## Launcher options

| Option | Meaning |
| --- | --- |
| `--game-dir DIR` | The game directory (the one holding `Brotato.app`). Default: the Steam libraries. |
| `--no-steam` | Do not write `steam_appid.txt`, for a copy of the game that is not from Steam (not tested). |
| `--headless` | Developer/test option: no window, no Steam, LOCAL platform. See "Headless test games". |
| `--log` | Write the CPU logs to `~/BrotatoBrobot/runs`. |
| `--port N` | First port for the bridge (default 47770). Busy ports are skipped; 4 free in a row are needed. |
| `--cpu-policy helper\|rl` | CPU player type. See "RL CPUs" for `rl`. |
| `--rl-dir DIR` | RL weights folder (default `~/BrotatoBrobot/rl`). Only read. Not the work folder or inside it. |
| `--work-dir DIR` | Work folder (default `~/BrotatoBrobot/mac`). Not in the game, Steam, save or clone folder; no `"`, `$`, backtick. |
| `--python PATH` | Use this Python instead of searching for 3.13 or newer. |
| `--prepare-only` | Prepare the work folder and print the game command, but do not start the game. |
| `--no-update-check` | Accepted and does nothing. |
| `-- ARGS` | Everything after `--` goes to the game, for example `--bridge-cpu-test=1`. |

The launcher looks for Python in `/usr/local/bin/python3` (python.org installer), then `/opt/homebrew/bin/python3`,
then `python3` on `PATH`.

The work folder holds:

- `Brotato.app`: the copy of the game, with the `Brobot` script in `Contents/MacOS`;
- `Brotato.pck`: the copy of the game pack;
- `rl/`: the RL kernel `brobot_nn.so` built by the launcher and the checked copies of the RL weights;
- `override.cfg`, `steam_appid.txt`, `steam_data.json`: described below;
- `.source`, `.version`, `.kernel`, `.cpu_pids`: bookkeeping of the launcher (`.cpu_pids` holds the pids of the CPU
  players of the current game);
- `.launch`: a lock file with the pid of the launcher, kept while the launcher runs.

One launch per work folder: a second launch on the same work folder is refused with a message until the first one
ends. A lock left by a launcher that was killed is taken over.

## RL CPUs

RL CPU players (`+ CPU RL` in the game, `--cpu-policy rl` for the test walk) need the RL weights, which are not in
the git clone. Download `move_rl.nn`, `shop_rl.npz`, `move_rl_z1.nn` (since v1.3.0) and `move_rl_z2.nn` from the
[release page](https://github.com/devdo-eu/Brotato-Brobot/releases) of the Brobot version you cloned, check them
with `shasum -a 256` against the `brobot_nn`, `shop`, `brobot_nn_z1` and `brobot_nn_z2` lines of
`native/move_rl.txt`, and put them in `~/BrotatoBrobot/rl` (or pass `--rl-dir DIR`).

- At every start the launcher copies the weights to `rl/` in the work folder and uses a file only when its sha256
  matches `native/move_rl.txt`. A missing or mismatching file gives one warning line with the release page, and
  the game starts anyway; RL CPUs then play like Helper (Brobot's own fallback).
- At the first start with checked weights the launcher builds the RL kernel `rl/brobot_nn.so` with `clang`
  (`native/nn/build_nn_mac.sh`). It is rebuilt only when the kernel sources change.
- On Apple Silicon the kernel uses NEON products for nets with 15-bit activations (since v1.3.0 the base map net), with
  the sdot instructions, which every Apple M chip has; the log line is `NNMove: ... path=neon-dotprod`. The logits are
  bit for bit those of the portable scalar path of the same build, so the moves do not change. Nets with 8-bit
  activations (the abyss and jungle nets) run the portable C code (`path=scalar`). Up to v1.2.22 the kernel ran only
  the portable code, with 15 bits: in a 2-wave headless test game an RL move decision took a median 8.4 ms (95th
  percentile 14.8 ms, max 24 ms) on an M1. The 8-bit nets need less: on an x86-64 PC forced to the portable code, a
  decision takes 0.57-0.60 of the time of the v1.2.22 kernel and nets. The v1.3.0 times on a Mac are not measured yet.
- `native/nn/time_nn_mac.sh [RL_DIR]` builds the kernel in a temporary folder and times the scalar path against the
  NEON paths on synthetic states, with a bit-for-bit check of the logits (exit code 0 when they match). Its output
  has no host name, user or path.
- The weights folder must not be the work folder or inside it: the launcher replaces the copies in `rl/` of the work
  folder on every start. With `--work-dir ~/BrotatoBrobot` pass another `--rl-dir`, or keep the default work folder.
  The check goes by file identity (device and inode of the existing folders), so a link or, on a case-insensitive
  volume (the APFS default), a different letter case (`~/BrotatoBrobot`, `~/brotatobrobot`) is the same folder. The
  work folder rule (not inside the game, Steam, save or clone folder) uses the same check.
- `rl/` in the work folder must be a plain folder: the launcher refuses to start when it is a symbolic link or the
  same folder as `--rl-dir`.
- `build_nn_mac.sh` builds with `-ffp-contract=off`, so clang does not fuse multiply-adds on arm64 as it does by
  default (87 fused instructions in the build without the option, 0 with it). With the release weights the two builds
  made the same decision in all 223 move states and 72 shop decisions recorded on the test Mac (move logits differed
  by at most 0.0032), and `native/nn/test_nn_move.py` and `native/test_rl_fallback.py` pass with the new build.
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
- The bridge looks for `Brobot` next to the game executable. The launcher writes it as a small script that records its
  pid in `<work>/.cpu_pids` and runs `native/brobot_main.py` from the clone with the chosen Python. It is rewritten
  when the Python or the clone path changes. The paths in it are written shell-quoted (`printf %q`), so `$`,
  backticks and `$(...)` in the Python or clone path stay literal. The work folder path must not contain `"`, `$`, a
  backtick or a newline: the bridge runs `chmod` on the script through Godot's `OS.execute`, which on macOS passes
  the path through a shell (up to v1.2.20 without escaping it; since v1.2.21 the bridge escapes it, and the launcher
  still refuses such paths). A path with `\` is refused too. The bridge in v1.2.19 and newer connects again on the
  same port while the started Brobot is still starting (`--bridge-cpu-hs-same`, on by default on macOS), which a
  plain script needs there.
- The game uses its own fullscreen setting from Options. The launcher does not change it.
- CPU logs (`--log`) go to `~/BrotatoBrobot/runs/<time>_p<port>_<pid>/`.
- CPU players end when the game closes the connection, and at the latest about 5 s after the game process is gone
  (`--game-pid`, kqueue). After 8 s the launcher stops those of this game that are left: only processes whose pid
  the Brobot script recorded and whose command line is this clone's `brobot_main.py`. This holds with and without
  `--log`: Brobot's own `main()` on other systems starts the game-pid watch only with `--log`; on macOS it is
  started in both modes. When the watch starts, only "process not found" (ESRCH) counts as the game being gone; any
  other kqueue error gives one log line, and Brobot then ends when the game closes the connection, as on Linux.
- Ctrl+C, TERM or HUP while the game runs: the launcher stops the game (TERM, KILL after 5 s), stops the CPU players
  of this launch and exits 130 (INT), 143 (TERM) or 129 (HUP). A signal that comes before the game has started is
  handled too; only the CPU players of this launch are then stopped.

## What was tested

One Mac: macOS 27.2.1, Apple M1 (arm64), Brotato 1.2.0.7 from Steam, Steam running and logged in, no DLC. Python
3.13.5 (python.org installer), Brobot v1.2.20. Brobot's own tests from [BUILDING.md](BUILDING.md) (4 harness and 3
native scripts), `native/test_start_brobot_mac.py`, `native/test_watch_game_mac.py` and
`native/nn/test_build_nn_mac.py` pass with it.

- Bridge test walk in the normal (windowed, Steam) game, `native/start_brobot_mac.sh --log -- --bridge-cpu-test=1
  --bridge-cpu-test-waves=2 --bridge-cpu-test-runs=1 --bridge-cpu-test-cpus=helper --bridge-cpu-test-humans=1
  --bridge-danger=0 --bridge-solo=none`: Steam initialised, one stand-in human and one Helper CPU played 2 waves.
  The bridge started Brobot once and connected 293 ms later (after one "connecting again on the same port"), with
  450 CPU move decisions and no `SCRIPT ERROR`. The launcher ended in 62 s with exit code 0 and no game or Brobot
  process was left. This is a real run in your profile, so the game may offer "Resume" for it afterwards.
- The same walk three times as a headless test game (`HOME=<test dir> ... --headless --game-dir ...`): each played 2
  waves, Brobot started once and connected after 268-271 ms, 450 CPU move decisions, no `SCRIPT ERROR`, exit
  code 0, launcher 59-62 s, nothing left running.
- RL kernel: `native/nn/build_nn_mac.sh` built an arm64 `brobot_nn.so`. With it and the v1.2.20 release weights (the
  same files as v1.2.18), `native/test_rl_fallback.py` and `native/nn/test_nn_move.py` pass on game states recorded
  on the same Mac (the scalar path chose the same moves as the reference in all tested states).
- RL headless test game: `HOME=<test dir> native/start_brobot_mac.sh --headless --game-dir
  "<Steam library>/steamapps/common/Brotato" --cpu-policy rl --log --rl-dir DIR -- --bridge-cpu-test=1
  --bridge-cpu-test-waves=2 --bridge-cpu-test-runs=1 --bridge-cpu-test-cpus=rl --bridge-cpu-test-humans=1
  --bridge-danger=0 --bridge-solo=none`: one stand-in human and one RL CPU played 2 waves in 60 s. The CPU log
  showed `NNMove: ... path=scalar` and no `unavailable` line, the RL shop weights in the run summary matched
  `native/move_rl.txt`, and the CPU made 450 RL move decisions (median 8.4 ms, 95th percentile 14.8 ms, max 24 ms)
  and 8 shop decisions, with no `SCRIPT ERROR`. In all runs the Steam library was unchanged.
- Ctrl+C: SIGINT to the launcher 25 s into the headless Helper walk ended it with exit code 130 within a second, and
  no game or Brobot process was left.
- Game crash without `--log`: the headless Helper walk started without `--log`; after the CPU connected, the
  launcher and the game were killed together (SIGKILL). In five runs Brobot was gone 0.1 s later (the game's
  connection closed) and no game or Brobot process was left.
- The scoped cleanup, the `--rl-dir` refusal and `--game-pid`: tested with stand-in processes in the test files
  above. `--game-pid` is tested with a stand-in game both through `watch_game` and through `brobot_main.py` without
  `--log` (Brobot still waiting for a connection ends within about 5 s of the stand-in being killed), and Brobot
  exiting while the watcher writes a log line ends normally. Also with stand-ins: the work folder lock (second
  launch, stale lock), a signal before the game starts, a kqueue error other than ESRCH and the path quoting.
- After the changes for the lock, the folder checks, the path quoting, the signal and kqueue handling and the RL
  build (same Mac and versions), a headless Helper walk and a headless RL walk (2 waves each) through the launcher
  each ended with exit code 0 and nothing left running. The launcher refused a symbolic-link `rl/` and a letter-case
  variant of the work folder as `--rl-dir` without changing the weights, and refused
  `--work-dir '/tmp/w$(touch /tmp/x)'` before creating anything (the `touch` did not run).

## Not tested

Brotato 1.2.0.8 (the launcher was tested with 1.2.0.7), Intel Macs, other macOS versions, GOG, Epic and itch copies
(`--game-dir`, `--no-steam`), a controller, RL CPUs in a normal (windowed, Steam) game, `--headless` with a copy that is
not from Steam, Steam Input and the Steam overlay, more than one CPU through the launcher, the Mod Loader zip on macOS,
`git pull` updates, Homebrew Python, any Python other than 3.13.5, the command line tools without Xcode, two games from
the same clone at once with different work folders (tested with stand-in processes only; the same work folder is
refused), and a normal start without the test walk on this version.

## Known problems

- Older Brobot versions (before v1.2.19) restarted Brobot on the next port on macOS, because a connect to a port
  with no listener yet can report success there. Use v1.2.19 or newer.
- macOS lets a `127.0.0.1` bind with `SO_REUSEADDR` succeed next to another program's wildcard listener. On the test
  Mac another program listened on `*:7777-7779`, and the harness's default port 7777 lost the game's connection to
  it. The launcher skips busy ports from 47770; with the harness pass `--port`.
- The game prints `ERROR: Can't open workshop folder .../workshop/content/1942280`, because the copy is not in a Steam
  library and Workshop mods are not loaded. It also prints a few Godot exit messages. Both are harmless.
