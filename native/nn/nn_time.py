"""Timing of the brobot_nn product paths against the scalar path of the same library, with a bit-for-bit check.

No numpy: ctypes and harness/nn_move.py. States are synthetic (fixed seed, 2-64 tokens, half of the features zero,
the rest uniform in -1..1, category and type ids from the model dimensions), so no game data is needed. Every state is
run on every path in turn (paths alternate, the same state on each), after a warm-up. Prints one JSON line per model:
CPU architecture, the automatic path, time per path (mean, p50, p95, p99 in ms), mean speedup over the scalar path
and how many states gave logits and V bit for bit equal to the scalar path. Nothing else: no host name, user or
directory. On arm64 every path shares the float code outside the products, so all of them must match the scalar path
(exit code 1 otherwise); on x86-64 the AVX2 paths use the AVX2+FMA copy of that code and differ from scalar in the
last bits, which is expected (no check).

  python3 native/nn/nn_time.py --lib DIR/brobot_nn.so --weights move_rl.nn [--weights move_rl_z2.nn] [--states 2000]
"""
import argparse
import json
import os
import platform
import random
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "harness"))
import nn_move  # noqa: E402


def states(k, n, seed):
    r = random.Random(seed)
    S = []
    for _ in range(n):
        t = r.randint(2, 64)
        feat = [[0.0 if r.random() < 0.5 else r.uniform(-1.0, 1.0) for _ in range(k.F)] for _ in range(t)]
        S.append((feat, [r.randrange(k.n_cat) for _ in range(t)], [r.randrange(k.n_typ) for _ in range(t)]))
    return S


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def bits(lg, v):
    return struct.pack("<10f", *lg, v)


def run(lib, weights, n, warm, seed):
    k = nn_move.Mlkc(lib, weights)
    auto = k.lib.mlk_path()
    paths = [p for p in (2, 1) if p <= auto] + [0]
    S = states(k, n, seed)
    T = {p: [] for p in paths}
    ref, same = [], {p: 0 for p in paths}
    for i, e in enumerate(S[:warm] + S):
        out = {}
        for p in paths:
            k.lib.mlk_force(p)
            t0 = time.perf_counter()
            lg, v = k.forward_v(*e)
            dt = time.perf_counter() - t0
            out[p] = bits(lg, v)
            if i >= warm:
                T[p].append(dt * 1000.0)
        if i >= warm:
            for p in paths:
                same[p] += out[p] == out[0]
    k.lib.mlk_force(-1)
    res = {"model": os.path.basename(weights), "arch": platform.machine(), "auto_path": nn_move.PATHS.get(auto, "?"),
           "activation_bits": k.abits,
           "states": len(S), "warm": warm}
    m0 = sum(T[0]) / len(T[0])
    for p in paths:
        m = sum(T[p]) / len(T[p])
        res[nn_move.PATHS[p]] = {"mean_ms": round(m, 4), "p50": round(pct(T[p], 0.5), 4), "p95": round(pct(T[p], 0.95), 4),
                                 "p99": round(pct(T[p], 0.99), 4), "speedup_vs_scalar": round(m0 / m, 2),
                                 "bit_equal_to_scalar": f"{same[p]}/{len(S)}"}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--weights", action="append", required=True)
    ap.add_argument("--states", type=int, default=2000)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    bad = 0
    check = nn_move.ARM
    for w in a.weights:
        try:
            r = run(a.lib, w, a.states, a.warm, a.seed)
        except (OSError, ValueError) as e:  # missing library, damaged weights: one line without paths
            print(f"{os.path.basename(w)}: {type(e).__name__}: {str(e).replace(w, os.path.basename(w))[-200:]}"
                  .replace(os.path.expanduser("~"), "~"), file=sys.stderr)
            return 2
        print(json.dumps(r), flush=True)
        full = f"{r['states']}/{r['states']}"
        bad += check and sum(v["bit_equal_to_scalar"] != full for v in r.values() if isinstance(v, dict))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
