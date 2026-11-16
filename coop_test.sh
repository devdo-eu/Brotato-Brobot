#!/bin/bash
# CPU mode test (co-op from the menu) in the brotato-botplayer/harness container, no human: the bridge with --bridge-cpu-test=1 walks through
# the menu by itself (co-op, human players stand still, CPUs from the CPUS list, danger 6), and the run ends after WAVES waves. With RUNS > 1 the bridge
# returns to character selection like "New run", the CPUs stay in the team and connect to the following harnesses. Each CPU k (k from 0,
# device 12+k) has its own harness on port 7777+k with the variant's movement policy (heur2 = heur2br, heur3 = heur3, helper = helper), in a
# loop: when a run ends or the connection drops (CPU removed), the next one starts. heur2 as heur2.exe (heur2br + heur2,
# --fog-honest, --view-honest, R 250, --puddle-k 0; native/heur2_main.py DEFAULTS) via run.py --external-game; the game runs without --fixed-fps (real time).
# Results in /out/cpu<k>/run<i>, harness logs in /out/cpu<k>/harness<i>.log, game log in /out/godot.log.
# Usage (host):
# MSYS_NO_PATHCONV=1 docker run --rm --network none --cpus 4 --entrypoint bash \
# -v <game>:/game:ro -v <godot bin>:/godot:ro -v <save dir>:/save:ro -v <result>:/out -v <repo>:/b:ro brotato-botplayer/harness \
# /b/coop_test.sh [WAVES=3] [RUNS=1] [ZONE=""] [CPUS=heur2] [HUMANS=1] [REMOVE=0] [KILL=-1] [ABORT=""]
# /save: directory with your save_v3_*.json; the menu offers only what it has unlocked (danger 6 and the DLC zones need it).
# ZONE: zone from the menu (1 = abyss, 2 = jungle), CPUS: comma-separated variants (1–3), HUMANS: 1 or 2
# (keyboard 7 and debug device 8), REMOVE=1: the second CPU leaves and rejoins at character selection,
# KILL: CPU device (12–14) killed 5 s into wave 1, ABORT: quit, restart or restart-retries at 10 s of wave 2,
# restart-shop 2 s into the shop after wave 1 (once).
# EXTRA (environment variable): extra game arguments, e.g. --bridge-cpu-test-manual-aim=1
# BRIDGE_GD (environment variable): path of another bridge.gd in the container, e.g. a version without the fix (reproduction test)
# DUMP (environment variable, docker -e DUMP=20): full state every DUMP-th movement step in /out/cpu<k>/run<i>/states.jsonl.gz
# DUMPMSG (environment variable, -e DUMPMSG=1): the remaining bridge messages (meta, start, shop, upgrade, item_box, end) in
# /out/cpu<k>/run<i>/msgs.jsonl.gz (native/state_cmp.py)
# LOGAL (docker -e LOGAL=1): run.py --log-allies, the al field with humans in the steps as in the native release
set -u
WAVES=${1:-3}
RUNS=${2:-1}
ZONE=${3:-}
CPUS=${4:-heur2}
HUMANS=${5:-1}
REMOVE=${6:-0}
KILL=${7:--1}
ABORT=${8:-}
W=/tmp/g
mkdir -p $W/godot /out
cp /godot/Godot_v3.7-dev1_linux_server.64 $W/godot_bin && chmod 755 $W/godot_bin
cp /game/Brotato.pck $W/Brotato.pck
cp /b/godot/bridge.gd /b/godot/platform_local.gd $W/godot/
export XDG_DATA_HOME=$W/data
mkdir -p $W/data/Brotato/user
[ -d /save ] && cp /save/*.json $W/data/Brotato/user/ 2>/dev/null
[ -n "${BRIDGE_GD:-}" ] && cp "$BRIDGE_GD" $W/godot/bridge.gd
cp /b/godot/override.cfg $W/override.cfg
IFS=, read -ra V <<< "$CPUS"
for k in "${!V[@]}"; do
  # rl: policies.RLMove through mlk2; in the container -e MLK2_LIB=... and -e MLK2_RL_WEIGHTS=...
  case "${V[$k]}" in heur3) MP=heur3 ;; helper) MP=helper ;; rl) MP=rl ;; *) MP=heur2br ;; esac
  mkdir -p /out/cpu$k
  (
    i=1
    while [ ! -f $W/stop ]; do
      PYTHONPATH=/app/harness python3 -u /b/harness/run.py --external-game --port $((7777 + k)) --accept-s 900 \
        --out /out/cpu$k/run$i --move-policy $MP --shop-policy heur2 --start-policy shop --danger 6 --fog-honest \
        --view-honest --puddle-k 0 ${DUMP:+--dump-states $DUMP} ${DUMPMSG:+--dump-msgs} ${LOGAL:+--log-allies} > /out/cpu$k/harness$i.log 2>&1
      echo "harness $i exit $?" >> /out/cpu$k/harness$i.log
      i=$((i + 1))
    done
  ) &
done
sleep 2
cd $W && timeout $((300 + 300 * RUNS)) stdbuf -oL -eL ./godot_bin --main-pack $W/Brotato.pck --bridge-cpu=1 --bridge-cpu-test=1 \
  --bridge-cpu-test-waves="$WAVES" --bridge-cpu-test-runs="$RUNS" --bridge-cpu-test-cpus="$CPUS" \
  --bridge-cpu-test-humans="$HUMANS" --bridge-cpu-test-remove="$REMOVE" --bridge-cpu-test-kill="$KILL" --bridge-cpu-test-abort="$ABORT" --bridge-danger=6 --bridge-heur2=none \
  ${ZONE:+--bridge-cpu-test-zone=$ZONE} ${EXTRA:-} > /out/godot.log 2>&1
echo "godot exit $?" >> /out/godot.log
# harnesses after the game ends: write the summary of the last runs, then end the loop
sleep 5
touch $W/stop
pkill -f /b/harness/run.py
wait
