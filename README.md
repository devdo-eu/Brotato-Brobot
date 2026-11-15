# Brotato-BotPlayer

CPU teammates for Brotato co-op: add up to three bot players on the co-op character screen and play with them.

![Co-op shop with CPU teammates](docs/screenshot.png)

## Features

- **CPU players in co-op** — a GDScript mod (the bridge) adds up to three CPU players on the co-op character screen (F9, the gamepad View button or "+ CPU"); each CPU rejoins by itself after "New run"
- **Heuristic play** — `helper` movement (threat view with fog and camera limits, projectile prediction) and the `heur2` shop, level-up and crate policy, shipped as one Windows process `heur2.exe` per CPU
- **CPU panel** — on the shop and level-up screens, with a button that removes the selected CPU; a CPU without its process confirms by itself after about 5 s and the bridge restarts the process
- **Headless games in Docker** — `run.py` plays seeded games with any policy mix and writes per-step logs and summaries; `eval/` compares series in pairs by seed
- **Learned policies** — behaviour cloning, DAgger and PPO for movement and an experimental shop model, with numpy-only inference
- **No game files** — you bring your own copy of Brotato

## Quick start

```
git clone https://github.com/devdo-eu/Brotato-BotPlayer.git && cd Brotato-BotPlayer && bash native/build_heur2.sh
```

This writes `dist/heur2.exe`; then set up the game folder as described in [Playing with CPU teammates](#playing-with-cpu-teammates-windows).
Prebuilt `heur2.exe` builds will be published as `vX.Y` on [Releases](https://github.com/devdo-eu/Brotato-BotPlayer/releases).
`native/package_release.sh <version> dist [move_rl.npz]` packs a release zip (heur2.exe, launcher, bridge, mod zip,
`README_INSTALL.txt`) and writes `SHA256SUMS.txt`; the weights stay a separate asset.

The repository contains no game files. You need your own copy of Brotato with the Abyssal Terrors and Primal Dread
content; tested with game version 1.2.0.1; 1.2.0.3 checked by code review, live test pending.

## Repository layout

| path | what it is |
|---|---|
| `godot/bridge.gd` | the mod: autoload that adds CPU players to the co-op menu, sends state, applies decisions, CPU panel in shop and level-up screens |
| `godot/override.cfg` | autoload template used by the Docker harness |
| `mod/` | Godot Mod Loader packaging of the bridge (`manifest.json`, `mod_main.gd`, `build_mod.sh`) |
| `godot/platform_local.gd` | platform stub for headless games in Docker without Steam (no DLC) |
| `native/start_botplayer.ps1` | Windows launcher for a copy of your game: writes `override.cfg` with the bridge autoload, starts the game and warms up `heur2.exe` |
| `native/start_coop.ps1` | launcher for a release folder with `godot_brotato.exe` |
| `native/heur2_main.py`, `native/build_heur2.sh`, `native/Dockerfile` | the CPU process and its PyInstaller build under Wine |
| `harness/` | policies (`policies.py`: `helper` movement, `heur2` shop and others), state encoders, `run.py` for games in Docker |
| `harness/mlmodel.py`, `harness/encode.py` | numpy inference for the learned movement policy (`--move-policy ml`) |
| `harness/mlshop.py`, `harness/shopenc.py` | experimental learned shop model (`--shop-policy ml`) |
| `ml/` | training: behaviour cloning and DAgger (`train_bc.py`), PPO (`train_rl.py`), shop model (`shop_prep.py`, `shop_train.py`, `shop_dag.py`) |
| `eval/` | series evaluation: `coopeval.py` (paired co-op series), `winpairs.py` (paired wins and waves) |
| `docs/COOP_SCALING.md` | how the game scales enemies and materials with 1–4 players, and how the CPUs handle it |
| `Dockerfile`, `Dockerfile.ml`, `run.sh`, `coop_test.sh` | headless games in Docker |
| `Dockerfile.train` | PyTorch (CUDA) image for the training scripts in `ml/` |

## Playing with CPU teammates (Windows)

1. Build the CPU process (needs Docker; the build runs Windows Python 3.12 under Wine):
   ```
   bash native/build_heur2.sh            # writes dist/heur2.exe
   ```
2. Make a folder for the modded game (for example `C:\Games\BrotatoBotPlayer`) and put in it `dist/heur2.exe`,
   `godot/bridge.gd` (in a `godot` subfolder) and `native/start_botplayer.ps1`.
3. Start the game (Steam version: Steam must be running and you must own the game):
   ```
   powershell -ExecutionPolicy Bypass -File start_botplayer.ps1
   ```
   Without `-GameDir` the launcher finds Brotato in your Steam libraries (registry and `libraryfolders.vdf`, read
   only). For a copy from another store (GOG, Epic) pass the game directory and leave out Steam:
   ```
   powershell -ExecutionPolicy Bypass -File start_botplayer.ps1 -GameDir "<directory with Brotato.exe and Brotato.pck>" -NoSteam
   ```
   The launcher copies the game executable, its `.pck`, the `.dll` files and `steam_data.json` (when present) from
   the game directory into its own folder (nothing is written to the game directory) and copies them again when they
   change. On every start it writes an `override.cfg`
   with only the bridge autoload (by its absolute path) and, unless `-NoSteam`, a `steam_appid.txt` so that the Steam
   build starts from the copy. Then it starts the game with the `--bridge-*` options and runs `heur2.exe` once in the
   background so the first CPU joins quickly.

The modded game plays on your normal profile. It unlocks nothing, the launcher never
touches save files, and games with CPU teammates count toward your progress like any other game.

The bridge was tested with game version 1.2.0.1 (Steam); 1.2.0.3 checked by code review, live test pending. A live
test of `start_botplayer.ps1` is pending too. Other stores (GOG, Epic) should work, since the bridge does not depend on
the platform, but they have not been tested. DLC content is available only if you own it in your store.

Adding and removing CPU players, on the co-op character selection screen:

- add: F9, View on the gamepad of a player in the team, or the "+ CPU" button; a team has at most 4 players;
- remove: L3 removes the last added CPU; the "Remove (L3)" button in the CPU panel removes the selected one;
- a CPU always plays Well-Rounded and picks its own starting weapon; after "New run" it rejoins by itself;
- if `heur2.exe` stops, the CPU stands still with a message on screen and the bridge restarts the process;
  in the shop and on the level-up screen a CPU without its process confirms by itself after about 5 s.

The CPU players write no files by default. For a bug report start the launcher with `-Log`: each CPU then writes
its run log and game record to `%LOCALAPPDATA%\BrotatoBotPlayer\runs` (`heur2.exe --log`). The game keeps its own
log in its usual place.

## Games in Docker

`run.py` runs one headless game (Godot 3.7 Linux server build, mounted read-only together with your
`Brotato.pck`) and writes `summary.json`, `steps.jsonl.gz` and optional full states:

```
docker build -f Dockerfile -t brotato-botplayer/harness .
BROTATO_GAME=/path/with/Brotato.pck BROTATO_GODOT=/path/with/godot/server/bin BROTATO_SAVE=/path/to/save/dir \
  ./run.sh test1 --seed 3 --coop-players 2 --coop-policies helper,helper
```

Headless games play only what your own save allows. `BROTATO_SAVE` is the directory with your `save_v3_*.json`
(on Windows `%APPDATA%\Brotato\<id>`); it is mounted read-only and copied into the container, so the game never
writes to it. Without it the game starts from a fresh profile: danger 0, the base zone and the default characters
and shop pool. A character, zone or danger the save has not unlocked stops the game before the run: `godot.log`
shows `BRIDGE save: ... is not unlocked` and `summary.json` has `end_reason` `bridge_closed`.

`Dockerfile.ml` adds numpy and OpenBLAS for the `ml` policies. Headless games need a platform autoload; `run.py`
loads `godot/platform_local.gd`, which reports the LOCAL platform and owns no DLC, so DLC content is not available
in Docker.

Series are compared in pairs by seed with `eval/coopeval.py <reference> <series>` and `eval/winpairs.py`. The series
behind the policies in this repository were played at danger 6 with the full shop pool, DLC items and weapons
included, so reproducing their numbers needs a save with all of that content unlocked (and the DLC owned).

## Policies

- `helper` (movement) and `heur2` (shop, level-ups, crates): hand-written heuristics, the default for CPU
  teammates and the version shipped in `heur2.exe`.
- `ml` (movement): a small transformer trained by behaviour cloning on `helper` and then PPO; inference is
  numpy only, weights are a `.npz` file passed with `--model`.
- `ml` (shop): experimental; `heur2` stays the default.
- `human`: a stand-in for a human player (reaction lag, direction noise, random purchases) used to evaluate
  CPU teammates in mixed teams.

## Results

All series below were played headless in Docker at danger 6 (Nightmare), base zone, endless mode, with the full
shop pool and both DLC (Abyssal Terrors, Primal Dread), game build 26406319 (1.2.0.1). Each game is a whole co-op
team of the same policy.

Series are compared in pairs: the same seeds on the same machine. Wins (wave 20 reached) are compared with
a paired permutation test on the discordant pairs, the last wave without the wave-20 ceiling (endless) with a
paired t-test.
The RL movement model replaces `helper` when the uncapped difference has p < 0.1 and wins do not drop. A change
to `helper` itself needs wins at p < 0.05, a capped difference (waves cut at 20) of at least 0 in that team size
and no loss in the other team sizes.

| Team | Series | Games or pairs | Last wave, uncapped | Wins |
| --- | --- | --- | --- | --- |
| 2 CPU | `ml` u260 vs `helper` | 200 | 26.90 vs 26.25, Δ +0.65 (p 0.005) | 194/200 vs 186/200 (p 0.080) |
| 2 CPU | `helper` | 100 | 26.60 | 95/100 |
| 3 CPU | `helper` | 100 | 26.04 | 94/100 |
| 4 CPU | `helper` | 100 | 25.29 | 90/100 |

With 2 CPU, `ml` u260 meets the criterion: seeds 6001–6200, the capped difference is +0.07 (p 0.10). The `helper`
rows are reference series on fixed seeds (2 CPU: seeds 101–200; 3 and 4 CPU: seeds 1101–1200 on a second machine).
`ml` u260 against `helper` with 3 and 4 CPU (s1101–1160) is still running; its numbers will be added here.

The u260 weights (`move_rl.npz`, 12 737 563 bytes, sha256
`8c8aeac02e4762ed2ae36f82add4076a523fd3c7937888888c9a897e54dfbf12`) are not in the repository; they are meant to be
attached to the GitHub release. They are used by the Docker harness with `--move-policy ml --model <path>`
(`Dockerfile.ml`); `heur2.exe` and the launcher do not play `ml` yet.

## Tests

```
cd harness && python3 test_holes.py && python3 test_shot_pred.py && python3 test_proj_speed_step.py && python3 test_hc_per_wave.py
cd native && python3 test_heur2_main.py && python3 defaults_test.py && python3 test_native_guard.py
```

## License

MIT, see `LICENSE`. Brotato is a game by Blobfish; this project is not affiliated with or endorsed by its
developers and ships none of its files.
