"""Test of botplayer_nn.dll under Wine against botplayer_nn.so.

1. export (Linux, brotato-botplayer/ml with numpy): int8 weights as in NNRef, game states (encode.encode) and logits
   from botplayer_nn.so on every path into one file (JSON header + raw arrays):
     HARNESS=/f/harness python3 nn_wine_test.py export --lib /k/botplayer_nn.so --model /m/snap.npz \
       --games '/g/s*/p*' --n 300 --out /k/nn_case.bin
2. check (Windows Python under Wine in brotato-botplayer/botplayer-win, no numpy, ctypes only):
     wine C:/Python312/python.exe nn_wine_test.py check --lib Z:/k/botplayer_nn.dll --case Z:/k/nn_case.bin
   DLL loaded as in BotPlayer.exe (ctypes.CDLL), detected path, logits of every available path against the .so:
   max absolute difference and argmax agreement. Exit code 0 with difference <= --tol (default 1e-3) and matching argmax.
"""
import argparse
import ctypes as C
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TYPES = {"f4": (C.c_float, 4), "i1": (C.c_int8, 1), "i4": (C.c_int32, 4)}
PATHS = {2: "avxvnni", 1: "avx2", 0: "scalar"}


def export(a):
    import glob
    import gzip
    import random

    import numpy as np
    sys.path.insert(0, os.environ.get("HARNESS", os.path.join(HERE, "..", "..", "harness")))
    sys.path.insert(0, HERE)
    import encode
    import kinematics
    from nn_tool import NNRef, fl, int8_weights

    W = int8_weights(a.model)
    d, L, H = (int(x) for x in W["cfg"])
    arrs, meta = [], {"cfg": [d, L, H], "arrays": {}}

    def add(name, x, dt):
        x = np.ascontiguousarray(x, dtype={"f4": np.float32, "i1": np.int8, "i4": np.int32}[dt])
        meta["arrays"][name] = [dt, sum(len(b) for b in arrs), int(x.size), list(x.shape)]
        arrs.append(x.tobytes())

    for k in ("inp", "cat", "typ", "pi"):
        add(k, fl(W[k]), "f4")
    add("gf", W["gf"], "f4")
    add("bf", W["bf"], "f4")
    for l in range(L):
        for k in ("qkv", "o", "m1", "m2"):
            q, s = W[f"{k}{l}"]
            add(f"{k}{l}.qT", q.T, "i1")
            add(f"{k}{l}.s", s, "f4")
        for k in ("g1", "b1", "g2", "b2"):
            add(f"{k}{l}", W[f"{k}{l}"], "f4")
    games = sorted(glob.glob(os.path.join(a.games, "states.jsonl.gz")))
    random.Random(0).shuffle(games)
    S = []
    for g in games:
        try:
            with gzip.open(g, "rt") as fh:
                rows = [json.loads(x) for x in fh]
        except (EOFError, OSError):
            continue
        for r in rows[::max(1, len(rows) // a.n)]:
            v = kinematics.threat_view(kinematics.honest_view(r["state"], True, True), 250.0)
            S.append(encode.encode(v, 0))
        break
    S = S[:a.n]
    K = NNRef(a.lib, a.model)
    paths = [p for p in (2, 1, 0) if K.force(p) == p]
    meta["paths"], meta["states"] = paths, []
    for j, (f, c, t) in enumerate(S):
        add(f"s{j}.feat", np.asarray(f, np.float32), "f4")
        add(f"s{j}.cat", c, "i4")
        add(f"s{j}.typ", t, "i4")
        for p in paths:
            K.force(p)
            add(f"s{j}.lg{p}", K.forward(f, c, t), "f4")
        meta["states"].append(len(f))
    meta["F"] = int(np.asarray(S[0][0]).shape[1]) if np.asarray(S[0][0]).ndim == 2 else len(S[0][0][0])
    h = json.dumps(meta).encode()
    with open(a.out, "wb") as fh:
        fh.write(struct.pack("<I", len(h)) + h + b"".join(arrs))
    print(json.dumps({"out": a.out, "states": len(S), "paths": paths, "bytes": os.path.getsize(a.out)}))


def check(a):
    raw = open(a.case, "rb").read()
    hl = struct.unpack("<I", raw[:4])[0]
    meta = json.loads(raw[4:4 + hl])
    base = 4 + hl
    keep = []

    def arr(name):
        dt, off, n, _ = meta["arrays"][name]
        ct, sz = TYPES[dt]
        x = (ct * n).from_buffer_copy(raw, base + off)
        keep.append(x)
        return x

    def shape(name):
        return meta["arrays"][name][3]

    lib = C.CDLL(a.lib)
    lib.mlk_forward.restype = C.c_int
    auto = lib.mlk_path()
    d, L, H = meta["cfg"]
    lib.mlk_set(d, L, H, shape("inp")[0], shape("cat")[0], shape("typ")[0], arr("inp"), arr("cat"), arr("typ"),
                arr("pi"), arr("gf"), arr("bf"))
    for l in range(L):
        args = []
        for k in ("qkv", "o", "m1", "m2"):
            args += [arr(f"{k}{l}.qT"), arr(f"{k}{l}.s")]
        args += [arr(f"{k}{l}") for k in ("g1", "b1", "g2", "b2")]
        lib.mlk_set_layer(l, *args)
    lg = (C.c_float * 9)()
    res = {"auto_path": PATHS.get(auto, auto), "states": len(meta["states"])}
    ok = True
    for p in meta["paths"]:
        if lib.mlk_force(p) != p:
            res[PATHS[p]] = "not available on this CPU"
            continue
        dmax, eq = 0.0, 0
        for j, n in enumerate(meta["states"]):
            if lib.mlk_forward(arr(f"s{j}.feat"), arr(f"s{j}.cat"), arr(f"s{j}.typ"), n, lg) != 0:
                raise SystemExit(f"mlk_forward state {j}: error")
            ref = list(arr(f"s{j}.lg{p}"))
            got = list(lg)
            dmax = max(dmax, max(abs(x - y) for x, y in zip(got, ref)))
            eq += max(range(9), key=lambda k: (got[k], -k)) == max(range(9), key=lambda k: (ref[k], -k))
        res[PATHS[p]] = {"max_abs_diff": dmax, "argmax_eq": eq / len(meta["states"])}
        ok = ok and dmax <= a.tol and eq == len(meta["states"])
    lib.mlk_force(-1)
    res["ok"] = ok
    print(json.dumps(res))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--lib", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--games", required=True)
    e.add_argument("--n", type=int, default=300)
    e.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--lib", required=True)
    c.add_argument("--case", required=True)
    c.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    export(a) if a.cmd == "export" else check(a)


if __name__ == "__main__":
    main()
