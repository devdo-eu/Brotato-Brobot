# Building from source

The release zip is all you need to play. This page is for building `BotPlayer.exe` and the package yourself.

## Build (needs Docker)

The build runs Windows Python 3.12 under Wine in Docker:

```
git clone https://github.com/devdo-eu/Brotato-BotPlayer.git && cd Brotato-BotPlayer
bash native/nn/build_nn.sh dist/ml                        # botplayer_nn.dll and botplayer_nn.so
ML=dist/ml bash native/build_botplayer.sh                         # writes dist/BotPlayer.exe
python3 harness/nn_move.py export move_rl.npz dist/move_rl.nn  # needs numpy (Dockerfile.ml)
cp shop_rl_v2_int8.npz dist/shop_rl.npz                          # the S4d shop weights, used as they are
```

`move_rl.npz` (RL movement model v3 since v1.2.13) and `shop_rl_v2_int8.npz` are assets of the GitHub release (see [RESULTS.md](RESULTS.md));
`native/move_rl.txt` has the sha256 of all three weight files. Without `ML=...` the exe has only the Helper CPU.
The exe gets the icon `native/botplayer.ico` (drawn by `native/botplayer_icon.py`) and Windows version info from
`BP_VERSION` (four numbers, default `0.0.0.0`; a release passes its own, e.g. `BP_VERSION=1.2.8.0`) and `BP_PRODUCT`.

Put `dist/BotPlayer.exe`, `dist/move_rl.nn` and `dist/shop_rl.npz` (next to `BotPlayer.exe`), `godot/bridge.gd` (in a
`godot` subfolder) and `native/start_botplayer.ps1` into one folder and start the game from it as described in
[PLAYING.md](PLAYING.md).

`native/package_release.sh <version> dist [move_rl.npz]` packs that folder as a release zip (with the mod zip,
`README_INSTALL.txt` and `LICENSE`) and writes `SHA256SUMS.txt` (zip, `BotPlayer.exe`, the weight files); the movement
training weights `.npz` stay a separate asset. It refuses weights whose sha256 differs from `native/move_rl.txt`.

Linux (experimental, see [LINUX.md](LINUX.md)): `ML=dist/ml bash native/build_botplayer_linux.sh dist_linux` builds the
`BotPlayer` binary in `python:3.12-slim-bullseye` (`PIP_CA=<file>` adds a CA bundle for pip behind a TLS-inspecting
proxy). `LINUX=dist_linux native/package_release.sh <version> dist` then also writes
`Brotato-BotPlayer-<version>-linux.tar.gz` (the same files with `BotPlayer` and `start_botplayer.sh`) and adds it and
`BotPlayer-linux` to `SHA256SUMS.txt`.

## Repository layout

| path | what it is |
|---|---|
| `godot/bridge.gd` | the mod: autoload that adds CPU players to the co-op menu, sends state, applies decisions, CPU panel in shop and level-up screens, the CPU terminal mark |
| `godot/override.cfg` | autoload template used by the Docker harness |
| `mod/` | Godot Mod Loader packaging of the bridge (`manifest.json`, `mod_main.gd`, `build_mod.sh`) |
| `godot/platform_local.gd` | platform stub for headless games in Docker without Steam (no DLC) |
| `native/start_botplayer.ps1` | Windows launcher for a copy of your game: writes `override.cfg` with the bridge autoload, starts the game and warms up `BotPlayer.exe` |
| `native/Start Brotato BotPlayer.bat` | double-click shortcut in the release zip: runs `start_botplayer.ps1` with PowerShell, passes its options, pauses after a start error |
| `native/start_botplayer.sh` | Linux and Steam Deck launcher, the counterpart of `start_botplayer.ps1` |
| `native/start_coop.ps1` | launcher for a release folder with `godot_brotato.exe` |
| `native/botplayer_main.py`, `native/build_botplayer.sh`, `native/Dockerfile` | the CPU process and its PyInstaller build under Wine |
| `harness/` | policies (`policies.py`: `helper` movement, `helper_shop` and others), state encoders, `run.py` for games in Docker |
| `harness/mlmodel.py`, `harness/encode.py` | numpy inference for the learned movement policy (`--move-policy ml`) |
| `harness/nn_move.py`, `native/nn/` | the same movement model through the C kernel `botplayer_nn` (int8, AVX2 and AVX-VNNI paths), used by `BotPlayer.exe --policy rl`; `build_nn.sh` builds `botplayer_nn.dll` and `botplayer_nn.so` in Docker |
| `native/move_rl.txt` | sha256 of the RL CPU weights (RL movement model v3 `.npz`, the exported `move_rl.nn` and the shop weights `shop_rl.npz`) |
| `harness/shop_model.py`, `harness/shop_encode.py` | learned shop model S3/S4d (`--shop-policy ml`, numpy; S4d also level-ups and crates) |
| `harness/nn_shop.py`, `native/nn/nn_shop.c` | the same shop model through the C kernel in `botplayer_nn` without numpy, used by the RL CPU in `BotPlayer.exe` |
| `ml/` | training: behaviour cloning and DAgger (`train_bc.py`), PPO (`train_rl.py`), shop model (`shop_prep.py`, `shop_train.py`, `shop_dag.py`) |
| `eval/` | series evaluation: `coopeval.py` (paired co-op series), `winpairs.py` (paired wins and waves) |
| `docs/COOP_SCALING.md` | how the game scales enemies and materials with 1–4 players, and how the CPUs handle it |
| `Dockerfile`, `Dockerfile.ml`, `run.sh`, `coop_test.sh` | headless games in Docker ([HARNESS.md](HARNESS.md)) |
| `Dockerfile.train` | PyTorch (CUDA) image for the training scripts in `ml/` |

## Tests

```
cd harness && python3 test_holes.py && python3 test_shot_pred.py && python3 test_proj_speed_step.py && python3 test_hc_per_wave.py
cd native && python3 test_botplayer_main.py && python3 defaults_test.py && python3 test_native_guard.py
BOTPLAYER_NN_LIB=dist/ml/botplayer_nn.so BOTPLAYER_NN_RL_TEST=<move_rl.nn> python3 native/test_rl_fallback.py <game dir with states.jsonl.gz>
BOTPLAYER_NN_LIB=dist/ml/botplayer_nn.so python3 native/test_shop_s3.py shop_rl_v1_int8.npz <game dirs with msgs.jsonl.gz>
BOTPLAYER_NN_LIB=dist/ml/botplayer_nn.so python3 native/test_shop_s4.py shop_rl_v2_int8.npz <CPU player dirs with teacher.jsonl.gz>
```

`test_rl_fallback.py` checks that an RL CPU without weights, or with broken ones, moves like Helper, and with
`BOTPLAYER_NN_RL_TEST` that it plays the model in a team of 4. `test_shop_s3.py` (image `Dockerfile.ml`) compares the C shop
kernel with the numpy model and checks that the RL shop without weights, or with broken ones, buys like `helper_shop`.
`test_shop_s4.py` does the same for the S4d weights on shop, level-up and crate states, and also checks that the
model rerolls level-ups.
