# Games in Docker, policies and training

## Headless games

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
  teammates and the version shipped in `BotPlayer.exe`.
- `ml` (movement): a small transformer trained by behaviour cloning on `helper` and then PPO; inference is
  numpy only, weights are a `.npz` file passed with `--model`. `mlc` is the same model through the `mlk2` kernel.
- `rl` (movement): `mlc` with the farh u40 weights since v1.2.13 (u440 before; `move_rl.mlk2` next to `BotPlayer.exe`,
  with `--move-set FAR_HONEST=1 FAR_K=48` set by `BotPlayer.exe`); the "RL" CPU type of the bridge.
- `ml` (shop): the S3 shop model, see [RESULTS.md](RESULTS.md#shop-model-s3); `mlc` is the same model through the
  `mlk2` kernel, and `rl` is `mlc` with `shop_rl.npz` next to `BotPlayer.exe` (the shop of the "RL" CPU type, chosen by
  `BotPlayer.exe --policy rl`). `heur2` stays the default shop everywhere else. `heur2` prices the Primal Dread items
  from the game code (`PD_VAL`, on by default, see [RESULTS.md](RESULTS.md#primal-dread-item-pricing-in-the-heur2-shop-pd_val)).
- `human`: a stand-in for a human player (reaction lag, direction noise, random purchases) used to evaluate
  CPU teammates in mixed teams.

## Training

The scripts in `ml/` run in the PyTorch (CUDA) image `Dockerfile.train`: behaviour cloning and DAgger on `helper`
(`train_bc.py`), PPO on the co-op games (`train_rl.py`) and the shop model (`shop_prep.py`, `shop_train.py`,
`shop_dag.py`). `harness/mlkc.py export` turns movement weights into the int8 `move_rl.mlk2` used by `BotPlayer.exe`.
