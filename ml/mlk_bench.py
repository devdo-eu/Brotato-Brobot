"""Measurement of the C kernel (mlk.c) against mlmodel.forward on test states from the train_bc cache.

Usage (image with gcc and numpy, 1 core):
  python mlk_bench.py --lib /tmp/mlk.so --model move_int8.npz --cache /o/cache_v2 --seeds s1061,s1062 --n 1500
Prints the time per decision (mean, p50, p95, p99, max) of the C kernel and numpy, argmax agreement and the time at n = 128.
"""
import argparse
import ctypes as C
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("HARNESS", "/w/harness"))
import mlmodel  # noqa: E402

fp = C.POINTER(C.c_float)
i8 = C.POINTER(C.c_int8)
i32 = C.POINTER(C.c_int32)


def ptr(a, t):
    return a.ctypes.data_as(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seeds", default="s1061,s1062")
    ap.add_argument("--n", type=int, default=1500)
    a = ap.parse_args()
    lib = C.CDLL(a.lib)
    z = np.load(a.model)
    assert str(z["fmt"]) == "int8", "C kernel takes int8 weights"
    d, L, H = (int(x) for x in z["cfg"])
    keep = []

    def f32(k):
        v = np.ascontiguousarray(z[k], dtype=np.float32)
        keep.append(v)
        return v

    def deq(k):  # matrices kept in float (embeddings, pi): dequantization like mlmodel.load
        v = np.ascontiguousarray((z[k + ".q"].astype(np.float32) * z[k + ".s"]).reshape(tuple(z[k + ".shape"])), np.float32)
        keep.append(v)
        return v

    def qT(k):
        q = np.ascontiguousarray(z[k + ".q"].reshape(tuple(z[k + ".shape"])).T, dtype=np.int8)
        s = np.ascontiguousarray(z[k + ".s"], dtype=np.float32)
        keep.extend([q, s])
        return ptr(q, i8), ptr(s, fp)

    inp, cat, typ, pi = deq("inp"), deq("cat"), deq("typ"), deq("pi")
    lib.mlk_set(d, L, H, inp.shape[0], cat.shape[0], typ.shape[0], ptr(inp, fp), ptr(cat, fp), ptr(typ, fp),
                ptr(pi, fp), ptr(f32("gf"), fp), ptr(f32("bf"), fp))
    for l in range(L):
        args = []
        for k in ("qkv", "o", "m1", "m2"):
            args.extend(qT(f"{k}{l}"))
        args += [ptr(f32(f"{k}{l}"), fp) for k in ("g1", "b1", "g2", "b2")]
        lib.mlk_set_layer(l, *args)
    W = mlmodel.load(a.model)
    logits = np.zeros(9, np.float32)
    S = []
    for s in a.seeds.split(","):
        for p in sorted(glob.glob(os.path.join(a.cache, f"*{s}_p*_t128_*.npz"))):
            D = dict(np.load(p))
            off = np.concatenate([[0], np.cumsum(D["lens"].astype(np.int64))[:-1]])
            for j in range(len(D["lens"])):
                o, k = int(off[j]), int(D["lens"][j])
                S.append((np.ascontiguousarray(D["feat"][o:o + k]), D["cat"][o:o + k].astype(np.int32),
                          D["typ"][o:o + k].astype(np.int32)))
    rng = np.random.default_rng(0)
    S = [S[i] for i in rng.choice(len(S), min(a.n, len(S)), replace=False)]
    tc, tn, eq, ntok = [], [], 0, []
    for f, c, t in S:
        t0 = time.perf_counter()
        lib.mlk_forward(ptr(f, fp), ptr(c, i32), ptr(t, i32), len(f), ptr(logits, fp))
        tc.append(time.perf_counter() - t0)
        dc = int(np.argmax(logits))
        t0 = time.perf_counter()
        ln_, _ = mlmodel.forward(W, f, c.astype(np.int64), t.astype(np.int64))
        tn.append(time.perf_counter() - t0)
        eq += dc == int(np.argmax(ln_))
        ntok.append(len(f))
    # worst case: 128 tokens (the longest state duplicated)
    f, c, t = max(S, key=lambda x: len(x[0]))
    rep = -(-128 // len(f))
    f, c, t = (np.ascontiguousarray(np.concatenate([x] * rep)[:128]) for x in (f, c, t))
    t128 = []
    for _ in range(50):
        t0 = time.perf_counter()
        lib.mlk_forward(ptr(f, fp), ptr(c, i32), ptr(t, i32), 128, ptr(logits, fp))
        t128.append(time.perf_counter() - t0)
    q = lambda v: {k: round(float(x) * 1000, 2) for k, x in
                   zip(("mean", "p50", "p95", "p99", "max"), (np.mean(v), *np.percentile(v, [50, 95, 99]), np.max(v)))}
    print(json.dumps({"model": a.model, "lib": a.lib, "d": d, "L": L, "n": len(S), "tok_p50_p95_max":
                      [int(np.percentile(ntok, 50)), int(np.percentile(ntok, 95)), int(max(ntok))],
                      "c_ms": q(tc), "numpy_ms": q(tn), "argmax_eq": round(eq / len(S), 4), "c128_ms": q(t128)}))


if __name__ == "__main__":
    main()
