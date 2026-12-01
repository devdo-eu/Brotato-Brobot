# Building from source

The release zip is all you need to play. This page is for building `BotPlayer.exe` and the package yourself.

## Build (needs Docker)

The build runs Windows Python 3.12 under Wine in Docker:

```
git clone https://github.com/devdo-eu/Brotato-BotPlayer.git && cd Brotato-BotPlayer
bash native/mlk2/build_mlk2.sh dist/ml                        # mlk2.dll and mlk2.so
ML=dist/ml bash native/build_heur2.sh                         # writes dist/BotPlayer.exe
python3 harness/mlkc.py export move_rl.npz dist/move_rl.mlk2  # needs numpy (Dockerfile.ml)
cp shop_s4d_int8.npz dist/shop_rl.npz                          # the S4d shop weights, used as they are
```

`move_rl.npz` (farh u40 since v1.2.13) and `shop_s4d_int8.npz` are assets of the GitHub release (see [RESULTS.md](RESULTS.md));
`native/move_rl.txt` has the sha256 of all three weight files. Without `ML=...` the exe has only the Helper CPU.
The exe gets the icon `native/botplayer.ico` (drawn by `native/botplayer_icon.py`) and Windows version info from
`BP_VERSION` (four numbers, default `0.0.0.0`; a release passes its own, e.g. `BP_VERSION=1.2.8.0`) and `BP_PRODUCT`.
Up to v1.2.7 the exe was called `heur2.exe`; the launcher and the bridge still find it when `BotPlayer.exe` is missing.

Put `dist/BotPlayer.exe`, `dist/move_rl.mlk2` and `dist/shop_rl.npz` (next to `BotPlayer.exe`), `godot/bridge.gd` (in a
`godot` subfolder) and `native/start_botplayer.ps1` into one folder and start the game from it as described in
[PLAYING.md](PLAYING.md).

`native/package_release.sh <version> dist [move_rl.npz]` packs that folder as a release zip (with the mod zip,
`README_INSTALL.txt` and `LICENSE`) and writes `SHA256SUMS.txt` (zip, `BotPlayer.exe`, the weight files); the movement
training weights `.npz` stay a separate asset. It refuses weights whose sha256 differs from `native/move_rl.txt`.

## Repository layout

| path | what it is |
|---|---|
| `godot/bridge.gd` | the mod: autoload that adds CPU players to the co-op menu, sends state, applies decisions, CPU panel in shop and level-up screens, the CPU terminal mark |
| `godot/override.cfg` | autoload template used by the Docker harness |
| `mod/` | Godot Mod Loader packaging of the bridge (`manifest.json`, `mod_main.gd`, `build_mod.sh`) |
| `godot/platform_local.gd` | platform stub for headless games in Docker without Steam (no DLC) |
| `native/start_botplayer.ps1` | Windows launcher for a copy of your game: writes `override.cfg` with the bridge autoload, starts the game and warms up `BotPlayer.exe` |
| `native/Start Brotato BotPlayer.bat` | double-click shortcut in the release zip: runs `start_botplayer.ps1` with PowerShell, passes its options, pauses after a start error |
| `native/start_coop.ps1` | launcher for a release folder with `godot_brotato.exe` |
| `native/heur2_main.py`, `native/build_heur2.sh`, `native/Dockerfile` | the CPU process and its PyInstaller build under Wine |
| `harness/` | policies (`policies.py`: `helper` movement, `heur2` shop and others), state encoders, `run.py` for games in Docker |
| `harness/mlmodel.py`, `harness/encode.py` | numpy inference for the learned movement policy (`--move-policy ml`) |
| `harness/mlkc.py`, `native/mlk2/` | the same movement model through the C kernel `mlk2` (int8, AVX2 and AVX-VNNI paths), used by `BotPlayer.exe --policy rl`; `build_mlk2.sh` builds `mlk2.dll` and `mlk2.so` in Docker |
| `native/move_rl.txt` | sha256 of the RL CPU weights (farh u40 `.npz`, the exported `move_rl.mlk2` and the shop weights `shop_rl.npz`) |
| `harness/mlshop.py`, `harness/shopenc.py` | learned shop model S3/S4d (`--shop-policy ml`, numpy; S4d also level-ups and crates) |
| `harness/mlshopc.py`, `native/mlk2/mlshop.c` | the same shop model through the C kernel in `mlk2` without numpy, used by the RL CPU in `BotPlayer.exe` |
| `ml/` | training: behaviour cloning and DAgger (`train_bc.py`), PPO (`train_rl.py`), shop model (`shop_prep.py`, `shop_train.py`, `shop_dag.py`) |
| `eval/` | series evaluation: `coopeval.py` (paired co-op series), `winpairs.py` (paired wins and waves) |
| `docs/COOP_SCALING.md` | how the game scales enemies and materials with 1–4 players, and how the CPUs handle it |
| `Dockerfile`, `Dockerfile.ml`, `run.sh`, `coop_test.sh` | headless games in Docker ([HARNESS.md](HARNESS.md)) |
| `Dockerfile.train` | PyTorch (CUDA) image for the training scripts in `ml/` |

## Tests

```
cd harness && python3 test_holes.py && python3 test_shot_pred.py && python3 test_proj_speed_step.py && python3 test_hc_per_wave.py
cd native && python3 test_heur2_main.py && python3 defaults_test.py && python3 test_native_guard.py
MLK2_LIB=dist/ml/mlk2.so MLK2_RL_TEST=<move_rl.mlk2> python3 native/test_rl_fallback.py <game dir with states.jsonl.gz>
MLK2_LIB=dist/ml/mlk2.so python3 native/test_shop_s3.py shop_s3_int8.npz <game dirs with msgs.jsonl.gz>
MLK2_LIB=dist/ml/mlk2.so python3 native/test_shop_s4.py shop_s4d_int8.npz <CPU player dirs with teacher.jsonl.gz>
```

`test_rl_fallback.py` checks that an RL CPU without weights, or with broken ones, moves like Helper, and with
`MLK2_RL_TEST` that it plays the model in a team of 4. `test_shop_s3.py` (image `Dockerfile.ml`) compares the C shop
kernel with the numpy model and checks that the RL shop without weights, or with broken ones, buys like `heur2`.
`test_shop_s4.py` does the same for the S4d weights on shop, level-up and crate states, and also checks that the
model rerolls level-ups.
