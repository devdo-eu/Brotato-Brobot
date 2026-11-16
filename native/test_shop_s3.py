"""S3 shop in the C kernel against numpy: python3 native/test_shop_s3.py WEIGHTS.npz RUN_DIR... in the
brotato-botplayer/ml image, with MLK2_LIB pointing at an mlk2.so built with mlshop.c (native/mlk2/build_mlk2.sh).

On the shop messages of games (msgs.jsonl.gz from --dump-msgs) two fresh policies, MLShop (mlshop.py, numpy) and MLCShop
(mlshopc.py, C kernel), get the same shop, upgrade and item_box messages in order; it counts different answers and the
largest logit difference. Then RLShop without weights and with a broken file must answer like HeurShop2.
Exit code 0 on 0 differences, 1 on a difference.
"""
import gzip
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import mlshop  # noqa: E402
import mlshopc  # noqa: E402
import policies  # noqa: E402
import shopenc  # noqa: E402

KINDS = ("shop", "upgrade", "item_box")


def msgs(run_dir):
    with gzip.open(os.path.join(run_dir, "msgs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh]


def fresh(cls, ms, **kw):
    meta = next((m for m in ms if m.get("type") == "meta"), {})
    danger = int(meta.get("danger", 6))
    shop = cls(0, danger=danger, **kw)
    if hasattr(shop, "d6"):
        shop.d6 = danger >= 5
        shop.K_DPS = 1.0 if shop.d6 else policies.wvalue.K_DPS
    if meta.get("players"):
        shop.team_n = int(meta["players"])
    if hasattr(shop, "coop_index"):
        shop.coop_index(meta.get("cpu_index"))
    return shop


def answer(shop, m):
    t = m["type"]
    return shop.shop(m) if t == "shop" else shop.upgrade(m) if t == "upgrade" else shop.item_box(m)


def compare(ms, a, b, out, label):
    for m in ms:
        if m.get("type") not in KINDS:
            continue
        ra, rb = answer(a, m), answer(b, m)
        out[label + "_n"] += 1
        if ra != rb:
            out[label + "_diff"] += 1
            if len(out["examples"]) < 10:
                out["examples"].append({"cmp": label, "wave": m.get("inv", {}).get("wave"), "a": ra, "b": rb})


def main():
    model, runs = sys.argv[1], sys.argv[2:]
    W, Wc = mlshop.load(model), mlshopc.load(model)
    out = {"runs": len(runs), "ml_n": 0, "ml_diff": 0, "fb_n": 0, "fb_diff": 0, "shop_states": 0, "max_dlogit": 0.0,
           "c_ms": [], "examples": []}
    for r in runs:
        ms = msgs(r)
        # logits on every shop state (encode as in MLShop: rerolls 0, xr 0), without affecting the decisions
        for m in ms:
            if m.get("type") != "shop":
                continue
            cat, ids, X, tm, _ = shopenc.encode(m, 0, 2, W["vocab"], W.get("enc", 1), 0)
            ln, _ = mlshop.forward(W, cat, ids, X, tm)
            t0 = time.perf_counter()
            lc, _ = mlshopc.forward(Wc, cat, ids, X, tm)
            out["c_ms"].append((time.perf_counter() - t0) * 1000)
            out["shop_states"] += 1
            out["max_dlogit"] = max(out["max_dlogit"], max(abs(float(x) - y) for x, y in zip(ln, lc)))
        compare(ms, fresh(policies.MLShop, ms, model=model), fresh(policies.MLCShop, ms, model=model), out, "ml")
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "shop_rl.npz")
        with open(bad, "wb") as fh:
            fh.write(b"PK\x03\x04" + b"\0" * 64)
        for path in (os.path.join(td, "missing.npz"), bad):
            os.environ["MLSHOP_RL_WEIGHTS"] = path
            for r in runs[:3]:
                ms = msgs(r)
                rl = fresh(policies.RLShop, ms)
                if rl.use != "heur2":
                    out["fb_diff"] += 1
                compare(ms, rl, fresh(policies.HeurShop2, ms), out, "fb")
    c = sorted(out.pop("c_ms"))
    out["c_ms_p50"] = round(c[len(c) // 2], 3) if c else None
    out["c_ms_p99"] = round(c[int(len(c) * 0.99)], 3) if c else None
    print(json.dumps(out, ensure_ascii=False))
    sys.exit(0 if out["ml_diff"] == 0 and out["fb_diff"] == 0 and out["ml_n"] > 0 else 1)


if __name__ == "__main__":
    main()
