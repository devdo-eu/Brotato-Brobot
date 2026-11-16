# Brotato-BotPlayer

CPU teammates for Brotato co-op: add up to three bot players on the co-op character screen and play with them.

![Co-op shop with CPU teammates](docs/screenshot.png)

## Features

- **CPU players in co-op** — a GDScript mod (the bridge) adds up to three CPU players on the co-op character screen ("+ CPU Helper", "+ CPU RL", F9 or the gamepad View button); each CPU rejoins by itself after "New run"
- **Two CPU types** — Helper: `helper` movement (threat view with fog and camera limits, projectile prediction) and the `heur2` shop; RL: movement from the model u430 trained with PPO and shop decisions from the S3 shop model, both run by a small C kernel (`mlk2`) with no numpy; level-ups and crates use `heur2` in both; one Windows process `heur2.exe` per CPU
- **CPU panel** — on the shop and level-up screens, with a button that removes the selected CPU; a CPU without its process confirms by itself after about 5 s and the bridge restarts the process
- **Headless games in Docker** — `run.py` plays seeded games with any policy mix and writes per-step logs and summaries; `eval/` compares series in pairs by seed
- **Learned policies** — behaviour cloning, DAgger and PPO for movement and a shop model, with numpy inference in Docker and a C kernel in `heur2.exe`
- **No game files** — you bring your own copy of Brotato

## Quick start

Download `Brotato-BotPlayer-1.0.zip` from
[release v1.0](https://github.com/devdo-eu/Brotato-BotPlayer/releases/tag/v1.0), unpack it into a folder of your
choice and start the game with the launcher in that folder (no Docker or Python needed):

```
powershell -ExecutionPolicy Bypass -File start_botplayer.ps1
```

Details are in [Playing with CPU teammates](#playing-with-cpu-teammates-windows); building `heur2.exe` yourself is
described in [Building from source](#building-from-source-needs-docker).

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
| `harness/mlkc.py`, `native/mlk2/` | the same movement model through the C kernel `mlk2` (int8, AVX2 and AVX-VNNI paths), used by `heur2.exe --policy rl`; `build_mlk2.sh` builds `mlk2.dll` and `mlk2.so` in Docker |
| `native/move_rl.txt` | sha256 of the RL CPU weights (u430 `.npz`, the exported `move_rl.mlk2` and the shop weights `shop_rl.npz`) |
| `harness/mlshop.py`, `harness/shopenc.py` | learned shop model S3 (`--shop-policy ml`, numpy) |
| `harness/mlshopc.py`, `native/mlk2/mlshop.c` | the same shop model through the C kernel in `mlk2` without numpy, used by the RL CPU in `heur2.exe` |
| `ml/` | training: behaviour cloning and DAgger (`train_bc.py`), PPO (`train_rl.py`), shop model (`shop_prep.py`, `shop_train.py`, `shop_dag.py`) |
| `eval/` | series evaluation: `coopeval.py` (paired co-op series), `winpairs.py` (paired wins and waves) |
| `docs/COOP_SCALING.md` | how the game scales enemies and materials with 1–4 players, and how the CPUs handle it |
| `Dockerfile`, `Dockerfile.ml`, `run.sh`, `coop_test.sh` | headless games in Docker |
| `Dockerfile.train` | PyTorch (CUDA) image for the training scripts in `ml/` |

## Playing with CPU teammates (Windows)

1. Download `Brotato-BotPlayer-1.0.zip` from
   [release v1.0](https://github.com/devdo-eu/Brotato-BotPlayer/releases/tag/v1.0) and unpack it into a folder for
   the modded game (for example `C:\Games\BrotatoBotPlayer`). It has `heur2.exe`, the RL weights `move_rl.mlk2` and
   `shop_rl.npz` (next to `heur2.exe`), `godot/bridge.gd`, `start_botplayer.ps1`, the mod zip and
   `README_INSTALL.txt`. The release asset `SHA256SUMS.txt` has the sha256 of the zip, `heur2.exe` and the weight
   files (`Get-FileHash` in PowerShell).
2. Start the game (Steam version: Steam must be running and you must own the game):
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

- add: the "+ CPU Helper" or "+ CPU RL" button, or F9 or View on the gamepad of a player in the team; F9 and View
  add Helper, or RL when the launcher is started with `-CpuPolicy rl`; a team has at most 4 players;
- an RL CPU plays the model with any number of players (see [Results](#results));
- an RL CPU moves with the u430 model and buys with the S3 shop model; level-ups and crates are the same as Helper's;
- without `move_rl.mlk2` next to `heur2.exe`, or with a broken file or an exe built without `ML=...`, an RL CPU
  moves like Helper for the whole run; without `shop_rl.npz` (or with a broken file, or without `ML=...`) it buys
  like Helper for the whole run;
- remove: L3 removes the last added CPU; the "Remove (L3)" button in the CPU panel removes the selected one;
- a CPU always plays Well-Rounded and picks its own starting weapon; after "New run" it rejoins by itself;
- if `heur2.exe` stops, the CPU stands still with a message on screen and the bridge restarts the process;
  in the shop and on the level-up screen a CPU without its process confirms by itself after about 5 s.

The CPU players write no files by default. For a bug report start the launcher with `-Log`: each CPU then writes
its run log and game record to `%LOCALAPPDATA%\BrotatoBotPlayer\runs` (`heur2.exe --log`). The game keeps its own
log in its usual place.

### Building from source (needs Docker)

The build runs Windows Python 3.12 under Wine in Docker:

```
git clone https://github.com/devdo-eu/Brotato-BotPlayer.git && cd Brotato-BotPlayer
bash native/mlk2/build_mlk2.sh dist/ml                        # mlk2.dll and mlk2.so
ML=dist/ml bash native/build_heur2.sh                         # writes dist/heur2.exe
python3 harness/mlkc.py export move_rl.npz dist/move_rl.mlk2  # needs numpy (Dockerfile.ml)
cp shop_s3_int8.npz dist/shop_rl.npz                           # the S3 shop weights, used as they are
```

`move_rl.npz` (u430) and `shop_s3_int8.npz` are assets of the GitHub release (see [Results](#results));
`native/move_rl.txt` has the sha256 of all three weight files. Without `ML=...` the exe has only the Helper CPU. Put
`dist/heur2.exe`, `dist/move_rl.mlk2` and `dist/shop_rl.npz` (next to `heur2.exe`), `godot/bridge.gd` (in a `godot`
subfolder) and `native/start_botplayer.ps1` into one folder and start the game from it as in step 2 above.
`native/package_release.sh <version> dist [move_rl.npz]` packs that folder as a release zip (with the mod zip and
`README_INSTALL.txt`) and writes `SHA256SUMS.txt`; the movement training weights `.npz` stay a separate asset.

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
behind the policies in this repository were played at danger 6 with the full shop pool and both DLC. The Docker
harness of this repository has no DLC (see above), so those numbers cannot be reproduced with it, even with a save
that has all content unlocked; series played with it are comparable only with each other.

## Policies

- `helper` (movement) and `heur2` (shop, level-ups, crates): hand-written heuristics, the default for CPU
  teammates and the version shipped in `heur2.exe`.
- `ml` (movement): a small transformer trained by behaviour cloning on `helper` and then PPO; inference is
  numpy only, weights are a `.npz` file passed with `--model`. `mlc` is the same model through the `mlk2` kernel.
- `rl` (movement): `mlc` with the u430 weights (`move_rl.mlk2` next to `heur2.exe`); the "RL" CPU type of the
  bridge.
- `ml` (shop): the S3 shop model, see [the shop model](#shop-model-s3); `mlc` is the same model through the `mlk2`
  kernel, and `rl` is `mlc` with `shop_rl.npz` next to `heur2.exe` (the shop of the "RL" CPU type, chosen by
  `heur2.exe --policy rl`). `heur2` stays the default shop everywhere else.
- `human`: a stand-in for a human player (reaction lag, direction noise, random purchases) used to evaluate
  CPU teammates in mixed teams.

## Results

All series in this section were played headless in Docker at danger 6 (Nightmare), base zone, endless mode, with
the full shop pool and both DLC (Abyssal Terrors, Primal Dread), game build 26406319 (1.2.0.1). Each game is a whole
co-op team of the same policy. The Docker harness of this repository owns no DLC, so these numbers cannot be
reproduced with it; they are kept here as the record of how the shipped policies were chosen.

Series are compared in pairs: the same seeds on the same machine (the main machine or a second one, "Cube"). The
last wave without the wave-20 ceiling (endless) is compared with a paired t-test, wins (wave 20 survived) with a
paired permutation test on the discordant pairs.
The RL movement model replaces `helper` when the uncapped difference has p < 0.1 and wins do not drop. A change
to `helper` itself needs wins at p < 0.05, a capped difference (waves cut at 20) of at least 0 in that team size
and no loss in the other team sizes.

Reference series of `helper` (with DLC):

| Team | Machine | Seeds | Games | Last wave, uncapped | Wins |
| --- | --- | --- | --- | --- | --- |
| 2 CPU | main | 101–200 | 100 | 26.60 | 95/100 |
| 3 CPU | Cube | 1101–1200 | 100 | 26.04 | 94/100 |
| 4 CPU | Cube | 1101–1200 | 100 | 25.29 | 90/100 |

RL movement model u430 (`ml`) against `helper`, paired (with DLC):

| Team | Machine | Seeds | Pairs | Last wave, uncapped, `ml` vs `helper` | Wins `ml` / `helper` | Losses before wave 20 (on wave 18) |
| --- | --- | --- | --- | --- | --- | --- |
| 2 CPU | main | 6001–6200 | 200 | 26.98 vs 26.25, Δ +0.72 (paired permutation p 0.008) | 193 / 186 (McNemar p 0.19) | 7 / 14 (4 / 8) |
| 3 CPU | main | 101–220 | 120 | no paired `helper` series; against u390 below | | |
| 4 CPU | Cube | 1101–1220 | 120 | 25.37 vs 25.20, Δ +0.17 (paired permutation p 0.69) | 109 / 106 (McNemar p 0.69) | 11 / 14 (8 / 7) |

With 2 CPU u430 meets the criterion. With 4 CPU it is level with `helper`. With 3 CPU there is no paired `helper`
series for u430; the previous candidate u390 played 3 CPU on Cube (1101–1220, 120 pairs) against `helper`: 26.56 vs
26.12, Δ +0.43 (paired permutation p 0.20), wins 115 / 113 (McNemar p 0.77). u430 was chosen over u390, paired
(with DLC):

| Team | Machine | Seeds | Pairs | Last wave, uncapped, u430 vs u390 | Wins u430 / u390 | Losses before wave 20 (on wave 18) |
| --- | --- | --- | --- | --- | --- | --- |
| 2 CPU | main | 6001–6200 | 200 | 26.98 vs 26.80, Δ +0.17 (paired permutation p 0.56) | 193 / 187 (McNemar p 0.24) | 7 / 13 (4 / 9) |
| 3 CPU | main | 101–220 | 120 | 26.32 vs 26.28, Δ +0.04 (paired permutation p 0.92) | 113 / 114 (McNemar p 1.0) | 7 / 6 (7 / 5) |
| 4 CPU | Cube | 1101–1220 | 120 | 25.37 vs 25.43, Δ −0.07 (paired permutation p 0.86) | 109 / 108 (McNemar p 1.0) | 11 / 12 (8 / 5) |

Over all 440 pairs Δ is +0.07 (paired permutation p 0.69). The paired permutation tests use 20 000 draws on the
paired differences of the uncapped last wave; McNemar is exact.

The u430 weights (`move_rl.npz`, 12 738 398 bytes, sha256
`3faed5432e647c0e6eb2d910e74a3c7ecb17bcf7e8c1c8b8fee4f3a90ff7bd6e`) are not in the repository; they are meant to be
attached to the GitHub release. The Docker harness plays them with `--move-policy ml --model <path>`
(`Dockerfile.ml`). `heur2.exe --policy rl` plays them after `harness/mlkc.py export` as `move_rl.mlk2` (4 302 912
bytes, sha256 `a392f5dbb7a5c6c6e16ebba5dd43a92cc7da11ecf2108fdc66d9f9090a2940b5`, int8). On the 14 703 states of one
recorded game the exe chose the same direction as the Python kernel in every state; the int8 kernel differs from
the fp32 numpy model in 113 states (0.77%).

### Shop model S3

The default shop is `heur2`. `--shop-policy ml --model shop_s3_int8.npz` lets a small set-transformer (2 layers,
d 64, `harness/mlshop.py`, numpy, `Dockerfile.ml`) make the shop-loop decisions (buy, lock, reroll, go, discard);
level-ups, crates and the starting weapon stay with `heur2`. It was trained by behaviour cloning on `heur2` with a
DAgger relabel (`ml/shop_prep.py`, `ml/shop_train.py`, `ml/shop_dag.py`). The RL CPU in `heur2.exe` buys with it
through the C kernel (`harness/mlshopc.py`, `native/mlk2/mlshop.c`, weights `shop_rl.npz`); the Helper CPU keeps
`heur2`. On 1116 shop, level-up and crate messages from 64 native games the C kernel gave the same answers as the
numpy model (largest logit difference 1.1e-5, about 3.6 ms per decision; `native/test_shop_s3.py`).

All CPUs play `helper` movement; paired series against the same team with the `heur2` shop, all on Cube, with both
DLC and the full shop pool under the same conditions as above (not reproducible with the Docker harness here):

| Players | Seeds | Pairs | Wins `ml` / `heur2` | Team DPS after shop 15, `ml` / `heur2` |
| --- | --- | --- | --- | --- |
| 2 CPU | 101–200 | 100 | 94 / 89 | 1.061 (median 1906.9 vs 1797.0) |
| 4 CPU | 1101–1200 | 100 | 85 / 85 | 0.999 (median 1608.6 vs 1609.5) |

The uncapped last wave differed by +0.22 with 2 CPU (p 0.56) and −0.33 with 4 CPU (p 0.49), paired permutation.
The model matches `heur2` within these thresholds (wins and DPS at least 0.95 of `heur2`); it does not beat it.
These series use `helper` movement; the u430 results above use the `heur2` shop.

The RL CPU type with the earlier movement model u260 and the S3 shop (`heur2.exe --policy rl` with those weights)
was measured with 2 CPU on main, seeds 6001–6200, 200 pairs, with DLC:

| Against | Last wave, uncapped, RL vs the other | Wins RL / the other | Losses before wave 20 |
| --- | --- | --- | --- |
| `helper` (`heur2` shop) | 26.68 vs 26.25, Δ +0.42 (paired permutation p 0.085) | 192 / 186 (McNemar p 0.26) | 8 / 14 |
| u260 movement with the `heur2` shop | Δ −0.22 (paired permutation p 0.30) | 192 / 194 (McNemar p 0.77) | 8 / 6 |

With u260 movement the S3 shop gave no measurable difference from the `heur2` shop.

The weights (`shop_s3_int8.npz`, 152 366 bytes, sha256
`94f35dda82e5ee52ad2c7001f5827400df1c4d8efa9c6f75ddae132c5dc9f24f`, int8 matrices with per-row scales) are not in the
repository; they are meant to be attached to the GitHub release (`ml/shop_s3.txt`), and the release zip carries them
as `shop_rl.npz` (pinned in `native/move_rl.txt`).

## Tests

```
cd harness && python3 test_holes.py && python3 test_shot_pred.py && python3 test_proj_speed_step.py && python3 test_hc_per_wave.py
cd native && python3 test_heur2_main.py && python3 defaults_test.py && python3 test_native_guard.py
MLK2_LIB=dist/ml/mlk2.so MLK2_RL_TEST=<move_rl.mlk2> python3 native/test_rl_fallback.py <game dir with states.jsonl.gz>
MLK2_LIB=dist/ml/mlk2.so python3 native/test_shop_s3.py shop_s3_int8.npz <game dirs with msgs.jsonl.gz>
```

`test_rl_fallback.py` checks that an RL CPU without weights, or with broken ones, moves like Helper, and with
`MLK2_RL_TEST` that it plays the model in a team of 4. `test_shop_s3.py` (image `Dockerfile.ml`) compares the C shop
kernel with the numpy model and checks that the RL shop without weights, or with broken ones, buys like `heur2`.

## License

MIT, see `LICENSE`. Brotato is a game by Blobfish; this project is not affiliated with or endorsed by its
developers and ships none of its files.
