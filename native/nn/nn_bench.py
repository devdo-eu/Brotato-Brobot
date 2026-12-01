"""Timing of botplayer_nn against numpy fp32 (mlmodel.forward) on game states.

Container brotato-botplayer/ml, 1 core; HARNESS pointing at the encode.py that matches the model; library from build_nn.sh, games with states.jsonl.gz (--dump-states):
  python3 nn_bench.py --lib /k/botplayer_nn.so --model /m/snap.npz --games '/g/s*/p*' --ng 4 --every 3 --paths 2,1
State through kinematics.honest_view and threat_view (250) as in run.py with --view-honest --fog-honest; prev_dir from the fp32 argmax.
Prints JSON: time (mean, p50, p95, p99, max in ms) of encoding, numpy and each path, the share of decisions that take
over 16.7 ms with encoding (1 physics frame at 60/s) and argmax agreement with fp32.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse  # noqa: E402
import glob  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# HARNESS: directory with encode.py and mlmodel.py that match the model (e.g. another worktree), defaults to this repo's harness
sys.path.insert(0, os.environ.get("HARNESS", os.path.join(HERE, "..", "..", "harness")))
sys.path.insert(0, HERE)
import encode  # noqa: E402
import kinematics  # noqa: E402
import mlmodel  # noqa: E402
from nn_tool import PATHS, NNRef  # noqa: E402


def argmax(lg):
    return int(max(range(9), key=lambda k: (float(lg[k]), -k)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--games", required=True)
    ap.add_argument("--ng", type=int, default=4)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--pick", type=int, default=0)
    ap.add_argument("--paths", default="2,1")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    games = sorted(glob.glob(os.path.join(a.games, "states.jsonl.gz")))
    random.Random(a.pick).shuffle(games)
    V = []
    for g in games:
        try:
            with gzip.open(g, "rt") as fh:
                V.append((g, [json.loads(x) for i, x in enumerate(fh) if i % a.every == 0]))
        except (EOFError, OSError):  # game still being written
            continue
        if len(V) >= a.ng:
            break
    W = mlmodel.load(a.model)
    K = NNRef(a.lib, a.model)
    paths = [p for p in (int(x) for x in a.paths.split(",")) if K.force(p) == p]
    T = {"enc": [], "np32": []}
    T.update({PATHS[p]: [] for p in paths})
    eq = {PATHS[p]: 0 for p in paths}
    wave, n = [], 0
    for g, rows in V:
        prev = 0
        for r in rows:
            v = kinematics.threat_view(kinematics.honest_view(r["state"], True, True), 250.0)
            t0 = time.perf_counter()
            e = encode.encode(v, prev)
            t1 = time.perf_counter()
            ref, _ = mlmodel.forward(W, *e)
            T["enc"].append(t1 - t0)
            T["np32"].append(time.perf_counter() - t1)
            dref = argmax(ref)
            for p in paths:
                K.force(p)
                t0 = time.perf_counter()
                lg = K.forward(*e)
                T[PATHS[p]].append(time.perf_counter() - t0)
                eq[PATHS[p]] += argmax(lg) == dref
            prev = dref
            wave.append(r["state"].get("wave", 0))
            n += 1
    K.force(-1)

    def q(x):
        return [round(float(y) * 1000, 3) for y in (np.mean(x), *np.percentile(x, [50, 95, 99]), np.max(x))]

    wv, enc = np.array(wave), np.array(T["enc"])
    res = {"tag": a.tag, "auto_path": PATHS[K.path], "games": ["/".join(g.split("/")[-3:-1]) for g, _ in V], "n": n}
    for k, x in T.items():
        x = np.array(x)
        res[k] = q(x)
        res[k + "_w15+"] = q(x[wv >= 15]) if (wv >= 15).any() else None
        if k != "enc":
            res[k + "+enc_over16.7"] = round(float(((x + enc) > 1 / 60).mean()), 5)
    for k, c in eq.items():
        res[k + "_argmax_eq"] = round(c / max(n, 1), 4)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
