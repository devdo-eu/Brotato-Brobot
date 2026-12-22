# Games in Docker, policies and training

## Headless games

`run.py` runs one headless game (the Godot 3.7-dev1 Linux server build `Godot_v3.7-dev1_linux_server.64` in
`BROTATO_GODOT`, mounted read-only together with your `Brotato.pck`) and writes `summary.json`, `steps.jsonl.gz` and
optional full states:

```
docker build -f Dockerfile -t brotato-brobot/harness .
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

Movement (`--move-policy`):
- `helper`: hand-written heuristics, the Helper CPU and the default for CPU teammates in the CPU player program
  (`native/brobot_main.py`);
- `solo`: the single-player heuristic `helper` is built on;
- `nn`: the learned movement model (a small transformer trained by behaviour cloning on `helper` and then PPO),
  numpy inference, weights as a `.npz` file passed with `--model`;
- `rl`: the same model through the `brobot_nn` C kernel with `move_rl.nn` next to the CPU player program, RL
  movement model v3 since v1.2.13 (v2 before); the program sets `--move-set FAR_FROM_VIEW=1 FAR_MAX=48`, which these
  weights need; the RL CPU of the bridge;
- `human`: a stand-in for a human player (reaction lag, direction noise) used to evaluate CPU teammates in mixed teams;
- `stand`, `random`: baselines.

Shop, level-ups and crates (`--shop-policy`):
- `helper_shop`: hand-written heuristics, the default everywhere; it prices the Primal Dread items from the game code
  (`PD_VAL`, on by default, see [RESULTS.md](RESULTS.md#primal-dread-item-pricing-in-helper_shop-pd_val));
- `nn`: the learned shop model (numpy), see [RESULTS.md](RESULTS.md#shop-model-s3);
- `rl`: the shop model through the C kernel with `shop_rl.npz` next to the CPU player program, the shop of the RL
  CPU (`--policy rl`);
- `human`: random purchases of the human stand-in; `random`: baseline.

## Training

The scripts in `ml/` run in the PyTorch (CUDA) image `Dockerfile.train`: behaviour cloning and DAgger on `helper`
(`train_bc.py`), PPO on the co-op games (`train_rl.py`) and the shop model (`shop_prep.py`, `shop_train.py`,
`shop_dag.py`). `harness/nn_move.py export` turns movement weights into the int8 `move_rl.nn` used by the CPU player
program.
