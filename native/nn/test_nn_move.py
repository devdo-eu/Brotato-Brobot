"""Test of nn_move.py (.nn weights, no numpy) against NNRef (.npz weights through numpy) on game states.

Container brotato-botplayer/ml, HARNESS pointing at the encode.py that matches the model:
  HARNESS=/f/harness python3 test_nn_move.py --lib /k/botplayer_nn.so --npz /m/snap.npz --nn-weights /k/move.nn \
    --games '/g/s*/p*' --n 300
Exit code 0 when logits are bit-identical on every path, logits and V from .nn equal those from loading the .npz, V is close to fp32 and a file with a bad header or size is rejected.
"""
import argparse
import glob
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("HARNESS", os.path.join(HERE, "..", "..", "harness")))
sys.path.insert(0, os.path.join(HERE, "..", "..", "harness"))  # nn_move.py from this repo
sys.path.insert(0, HERE)
import encode  # noqa: E402
import kinematics  # noqa: E402
import nn_move  # noqa: E402
from nn_tool import NNRef  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--nn-weights", required=True)
    ap.add_argument("--games", required=True)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    S = []
    for g in sorted(glob.glob(os.path.join(a.games, "states.jsonl.gz"))):
        try:
            with gzip.open(g, "rt") as fh:
                rows = [json.loads(x) for x in fh]
        except (EOFError, OSError):
            continue
        for r in rows[::max(1, len(rows) // a.n)]:
            S.append(encode.encode(kinematics.threat_view(kinematics.honest_view(r["state"], True, True), 250.0), 0))
        break
    S = S[:a.n]
    ref = NNRef(a.lib, a.npz)  # first load (mlk_set with numpy pointers) ...
    R = {}
    for p in (2, 1, 0):
        if ref.force(p) == p:
            R[p] = [list(ref.forward(*e)) for e in S]
    k = nn_move.Mlkc(a.lib, a.nn_weights)  # ... then the .nn file (same library, kernel state replaced)
    res = {"states": len(S), "dims": [k.d, k.L, k.H, k.F, k.n_cat, k.n_typ], "auto_path": k.path}
    ok = True
    for p, rr in R.items():
        k.lib.mlk_force(p)
        diff = sum(1 for e, r in zip(S, rr) if [float(x) for x in k.forward(*e)] != [float(x) for x in r])
        res[nn_move.PATHS[p]] = {"diff_states": diff}
        ok = ok and diff == 0
    k.lib.mlk_force(-1)
    # value V: .nn file vs loading the .npz (same quantization, bit-identical) and vs fp32 (mlmodel, difference
    # from int8 quantization: absolute tolerance 0.05)
    import mlmodel
    W = mlmodel.load(a.npz)
    lv_file = [k.forward_v(*e) for e in S]
    kn = nn_move.Mlkc(a.lib, a.npz)
    lv_npz = [kn.forward_v(*e) for e in S]
    res["value"] = kn.has_value and k.has_value
    res["npz_vs_ref_diff"] = sum(1 for x, y in zip(lv_file, lv_npz) if x != y)
    dv = [abs(lv[1] - mlmodel.forward(W, *e)[1]) for lv, e in zip(lv_file, S)]
    res["v_vs_fp32_maxabs"] = round(max(dv), 5)
    ok = ok and res["value"] and res["npz_vs_ref_diff"] == 0 and max(dv) <= 0.05
    raw = open(a.nn_weights, "rb").read()
    for name, bad in (("magic", b"XLK2" + raw[4:]), ("size", raw[:-64])):
        rc = k.lib.mlk_load_mem(bad, len(bad))
        res[f"bad_{name}_rc"] = rc
        ok = ok and rc != 0
    res["ok"] = ok
    print(json.dumps(res))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
