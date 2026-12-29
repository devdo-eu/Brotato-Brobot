# Building from source

The release zip is all you need to play. This page is for building the CPU program and the packages yourself.

## Build (needs Docker)

Since v1.2.19 the Windows package runs the CPU player on the official Python embeddable package from python.org
(`native/python_embed.txt` pins its version, URL and sha256); no .exe of ours is built for a release. Since v1.2.22 the
package keeps only the files and stdlib modules listed in `native/python_keep.txt` (`native/slim_embed.py`; the kept
files are not changed, so their signatures stay valid), and the Linux binary leaves out the modules in `EXCLUDE` of
`native/build_brobot_linux.sh`; `native/test_slim_embed.py` checks the cut-down Python (run it with its
`python/pythonw.exe`, e.g. under Wine). The build:

```
git clone https://github.com/devdo-eu/Brotato-Brobot.git && cd Brotato-Brobot
bash native/nn/build_nn.sh dist/ml                        # brobot_nn.dll and brobot_nn.so
ML=dist/ml bash native/build_brobot_embed.sh dist_win          # python/ and app/ for Windows (downloads the embeddable zip)
ML=dist/ml bash native/build_brobot_linux.sh dist_linux        # the Linux Brobot binary
cp move_rl.nn move_rl_z1.nn move_rl_z2.nn shop_rl.npz dist/     # the RL weights from the GitHub release, used as they are
```

`move_rl.nn`, `move_rl_z1.nn` (abyss net, since v1.3.0), `move_rl_z2.nn` (jungle net) and `shop_rl.npz` (S4d shop) are
assets of the GitHub release (see [RESULTS.md](RESULTS.md)); `native/move_rl.txt` has the sha256 of the weight files.
`move_rl.npz`, also an asset, holds the training weights of RL movement model v3; up to v1.2.22 `move_rl.nn` was its
int8 export (`python3 harness/nn_move.py export move_rl.npz move_rl.nn`, needs numpy), since v1.3.0 it is the packed
-1/0/1 net trained from v3. A zone net missing from `dist` is left out of the package (its lines in `native/move_rl.txt`
have to go too) and an RL CPU plays the base map net in that zone. Without `ML=...` only the Helper CPU works.

The Linux binary is built in `python:3.12-slim-bullseye` (`PIP_CA=<file>` adds a CA bundle for pip behind a
TLS-inspecting proxy), see [LINUX.md](LINUX.md).

`WIN=dist_win LINUX=dist_linux native/package_release.sh <version> dist [move_rl.npz]` (in a Linux container: the zips
are written with `python3 -m zipfile`) writes three packages into `dist`: the Windows zip (`python\`, `app\` with the
weights, the launcher, `godot\bridge.gd`), `Brotato-Brobot-<version>-linux.tar.gz` (`Brobot`, the weights,
`start_brobot.sh`) and the Godot Mod Loader / Steam Workshop mod `Brotato-Brobot-mod-<version>.zip`
(`mod/build_mod.sh`: both systems inside, unpacked by the mod into `user://brobot/<version>/`), plus `SHA256SUMS.txt`.
The movement training weights `.npz` stay a separate asset. It refuses weights whose sha256 differs from
`native/move_rl.txt`. At the end `native/check_package_nets.py` takes the nets and the kernel out of the
three packages, loads every net and compares its width, layers, heads, input columns, activation bits and number of full
layers with the `dims` lines of that file; when they differ, no package is left. Each package gets `nets.sha256` next to the
weights: `harness/nn_move.py` (`read_net`) checks a net file against its line there when it loads it.

`native/build_brobot.sh` still builds the PyInstaller `Brobot.exe` of v1.2.18 and earlier (Windows Python 3.12 under
Wine); the bridge uses it when a folder has it and no `python\pythonw.exe`.

## Repository layout

| path | what it is |
|---|---|
| `godot/bridge.gd` | the mod: autoload that adds CPU players to the co-op menu, sends state, applies decisions, CPU panel in shop and level-up screens, the CPU terminal mark |
| `godot/override.cfg` | autoload template used by the Docker harness |
| `mod/` | Godot Mod Loader packaging of the bridge (`manifest.json`, `mod_main.gd`, `build_mod.sh`) |
| `godot/platform_local.gd` | platform stub for headless games in Docker without Steam (no DLC) |
| `native/start_brobot.ps1` | Windows launcher for a copy of your game: writes `override.cfg` with the bridge autoload, starts the game and warms up the CPU player (`python\pythonw.exe app\native\brobot_main.py`) |
| `native/Start Brotato Brobot.bat` | double-click shortcut in the release zip: runs `start_brobot.ps1` with PowerShell, passes its options, pauses after a start error |
| `native/start_brobot.sh` | Linux and Steam Deck launcher, the counterpart of `start_brobot.ps1` |
| `native/start_brobot_mac.sh`, `native/brobot_mac.py`, `native/nn/build_nn_mac.sh`, `native/nn/time_nn_mac.sh` | macOS launcher for a git clone, its helper, the RL kernel build with `clang` and its timing (`native/nn/nn_time.py`) ([MACOS.md](MACOS.md)) |
| `native/start_coop.ps1` | launcher for a release folder with `godot_brotato.exe` |
| `native/brobot_main.py`, `native/build_brobot_embed.sh`, `native/python_embed.txt` | the CPU process and its Windows build on the official Python embeddable package |
| `native/python_keep.txt`, `native/slim_embed.py`, `native/check_keep_deps.py`, `native/test_slim_embed.py` | the files and stdlib modules kept from the embeddable package, the script that cuts it down, the import check of the list (run with the full package), the test of the cut-down Python |
| `native/build_brobot.sh`, `native/Dockerfile` | the PyInstaller `Brobot.exe` build under Wine (v1.2.18 and earlier) |
| `harness/` | policies (`policies.py`: `helper` movement, `helper_shop` and others), state encoders, `run.py` for games in Docker |
| `harness/mlmodel.py`, `harness/encode.py` | numpy inference for the learned movement policy (`--move-policy ml`) |
| `harness/nn_move.py`, `native/nn/` | the same movement model through the C kernel `brobot_nn` (int8 and packed -1/0/1 or 4-bit weights; AVX2, AVX-VNNI and NEON paths), used by the RL CPU (`--policy rl`); `build_nn.sh` builds `brobot_nn.dll` and `brobot_nn.so` in Docker |
| `native/nn/nn_state.c`, `native/nn/test_nn_state.py` | the text of a game state straight to the input of the movement model, for the RL CPU in the game (training uses `harness/encode.py`); the test compares both byte for byte |
| `native/move_rl.txt` | sha256 of the RL CPU weights (base map net `move_rl.nn`, abyss net `move_rl_z1.nn`, jungle net `move_rl_z2.nn`, shop weights `shop_rl.npz`, RL movement model v3 `.npz`) |
| `harness/shop_model.py`, `harness/shop_encode.py` | learned shop model S3/S4d (`--shop-policy ml`, numpy; S4d also level-ups and crates) |
| `harness/nn_shop.py`, `native/nn/nn_shop.c` | the same shop model through the C kernel in `brobot_nn` without numpy, used by the RL CPU |
| `ml/` | training: behaviour cloning and DAgger (`train_bc.py`), PPO (`train_rl.py`), shop model (`shop_prep.py`, `shop_train.py`, `shop_dag.py`) |
| `eval/` | series evaluation: `coopeval.py` (paired co-op series), `winpairs.py` (paired wins and waves) |
| `docs/COOP_SCALING.md` | how the game scales enemies and materials with 1–4 players, and how the CPUs handle it |
| `Dockerfile`, `Dockerfile.ml`, `run.sh`, `coop_test.sh` | headless games in Docker ([HARNESS.md](HARNESS.md)) |
| `Dockerfile.train` | PyTorch (CUDA) image for the training scripts in `ml/` |

## Tests

```
cd harness && python3 test_encode_ext.py && python3 test_encode_full.py && python3 test_holes.py && python3 test_shot_pred.py && python3 test_proj_speed_step.py && python3 test_hc_per_wave.py
cd native && python3 test_brobot_main.py && python3 defaults_test.py && python3 test_native_guard.py
BROBOT_NN_LIB=dist/ml/brobot_nn.so BROBOT_NN_RL_TEST=<move_rl.nn> python3 native/test_rl_fallback.py <game dir with states.jsonl.gz>
BROBOT_NN_LIB=dist/ml/brobot_nn.so python3 native/test_shop_s3.py shop_rl_v1_int8.npz <game dirs with msgs.jsonl.gz>
BROBOT_NN_LIB=dist/ml/brobot_nn.so python3 native/test_shop_s4.py shop_rl_v2_int8.npz <CPU player dirs with teacher.jsonl.gz>
BROBOT_NN_LIB=dist/ml/brobot_nn.so python3 native/test_shop_file.py shop_rl.npz
BROBOT_NN_LIB=dist/ml/brobot_nn.so python3 native/test_net_files.py <dir with the four net files> <game dirs with states.jsonl.gz>
BROBOT_NN_LIB=dist/ml/brobot_nn.so python3 native/test_package_nets.py <dir with the net files>
python3 native/nn/test_nn_state.py --lib dist/ml/brobot_nn.so --n 200 <states.jsonl.gz files>
BROBOT_NN_LIB=dist/ml/brobot_nn.so BROBOT_NN_RL_WEIGHTS=<move_rl.nn> python3 native/test_move_text.py <zone>:<states.jsonl.gz>
python3 native/test_start_brobot_mac.py && python3 native/test_watch_game_mac.py && python3 native/nn/test_build_nn_mac.py   # macOS
```

`test_rl_fallback.py` checks that an RL CPU without weights, or with broken ones, moves like Helper, and with
`BROBOT_NN_RL_TEST` that it plays the model in a team of 4, refuses a zone net of an unknown input width and loads one of
the extended layout. `test_encode_ext.py` checks that layout (`encode(ext=True)`, F 48, used by the abyss net).
`test_holes.py` checks the hole layout as well (`encode(hole=True)`, F 51), `test_encode_full.py` the full one
(`encode(full=True)`, F 69, used by the jungle net since v1.3.1).
`test_shop_s3.py` (image `Dockerfile.ml`) compares the C shop kernel with the numpy model and checks that the RL shop
without weights, or with broken ones, buys like `helper_shop`. `test_shop_s4.py` does the same for the S4d weights on
shop, level-up and crate states, and also checks that the model rerolls level-ups. `test_net_files.py`
runs the CPU player program with every net file cut, with one flipped bit and missing, and checks what it tells the
bridge and that it moves like Helper or plays the base net. `test_package_nets.py`
feeds `check_package_nets.py` small packages with a missing, unlisted, cut or swapped net and with one repacked in a format
version that forgets its activation bits and full layers. `test_shop_file.py`
loads 1500 randomly damaged copies of the shop weights and copies with damaged zip headers; the RL shop must fall back to
`helper_shop` with a log line and never raise. `test_nn_state.py` compares the input of the movement model made by the
kernel from the text of a state with the one from Python, in the four layouts, and feeds it damaged texts;
`test_move_text.py` compares both ways in the player program: the directions of
whole games and the answers, logs and summary of `run.py`.
