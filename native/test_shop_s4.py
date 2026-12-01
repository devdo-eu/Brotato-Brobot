"""S4 shop (enc 4: shop, upgrade, crate) in the C kernel against numpy: python3 native/test_shop_s4.py WEIGHTS.npz GAME...
in the brotato-botplayer/ml image, with BOTPLAYER_NN_LIB pointing at an botplayer_nn.so built with nn_shop.c (native/nn/build_nn.sh).

GAME is the directory of a CPU player with teacher.jsonl.gz (records t shop/upgrade/item_box with msg and reply) and
meta.json. On every state: shop_model.forward (numpy) logits against nn_shop.forward on the input of shop_encode.encode /
encode_up / encode_box (largest difference). Then fresh NNShop and NNShopKernel get the same messages in order and must
answer the same (also {"action": "reroll", "pick": i} on an upgrade and {"take": ...} on a crate). At the end RLShop
without weights and with a broken file answers like HelperShop (upgrade and crate from HelperShop too).
Exit code 0 on 0 differences, at least one upgrade reroll by the model and at least one crate; 1 otherwise.
"""
import gzip
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shop_model  # noqa: E402
import nn_shop  # noqa: E402
import policies  # noqa: E402
import shop_encode  # noqa: E402
from test_shop_s3 import answer, fresh, KINDS  # noqa: E402


def msgs(game):
    meta = json.load(open(os.path.join(game, "meta.json"), encoding="utf-8"))
    out = [dict(meta, type="meta")]
    with gzip.open(os.path.join(game, "teacher.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for x in fh:
            r = json.loads(x)
            if r.get("t") in KINDS and "msg" in r:
                out.append(dict(r["msg"], type=r["t"]))
    return out


def main():
    model, games = sys.argv[1], sys.argv[2:]
    W, Wc = shop_model.load(model), nn_shop.load(model)
    out = {"games": len(games), "enc": W.get("enc"), "enc_c": Wc.get("enc"), "states": {k: 0 for k in KINDS},
           "max_dlogit": {k: 0.0 for k in KINDS}, "rr_offered": 0, "n": {}, "diff": {}, "ml_rerolls": 0,
           "ml_box_take": 0, "ml_box_recycle": 0, "examples": []}
    for g in games:
        ms = msgs(g)
        team = int(ms[0].get("players") or 2)
        for m in ms[1:]:
            t = m["type"]
            if t == "shop":
                enc = shop_encode.encode(m, 0, team, W["vocab"], W.get("enc", 1), 0)
            elif t == "upgrade":
                enc = shop_encode.encode_up(m, team, W["vocab"], 0)
                out["rr_offered"] += enc[4][shop_encode.ACT_REROLL]
            else:
                enc = shop_encode.encode_box(m, team, W["vocab"])
            cat, ids, X, tm = enc[:4]
            ln, _ = shop_model.forward(W, cat, ids, X, tm)
            lc, _ = nn_shop.forward(Wc, cat, ids, X, tm)
            out["states"][t] += 1
            out["max_dlogit"][t] = max(out["max_dlogit"][t], max(abs(float(x) - y) for x, y in zip(ln, lc)))
        pairs = (("ml", fresh(policies.NNShop, ms, model=model), fresh(policies.NNShopKernel, ms, model=model)),)
        for label, a, b in pairs:
            for m in ms[1:]:
                ra, rb = answer(a, m), answer(b, m)
                k = label + "_" + m["type"]
                out["n"][k] = out["n"].get(k, 0) + 1
                if m["type"] == "upgrade" and ra.get("action") == "reroll":
                    out["ml_rerolls"] += 1
                    ra2, rb2 = answer(a, m), answer(b, m)  # the same upgrade after the reroll: reroll is no longer legal
                    if ra2 != rb2 or ra2.get("action") == "reroll":
                        out["diff"][k] = out["diff"].get(k, 0) + 1
                if m["type"] == "item_box":
                    out["ml_box_take" if ra.get("take") else "ml_box_recycle"] += 1
                if ra != rb:
                    out["diff"][k] = out["diff"].get(k, 0) + 1
                    if len(out["examples"]) < 10:
                        out["examples"].append({"cmp": k, "wave": m.get("inv", {}).get("wave"), "a": ra, "b": rb})
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "shop_rl.npz")
        with open(bad, "wb") as fh:
            fh.write(b"PK\x03\x04" + b"\0" * 64)
        for path in (os.path.join(td, "missing.npz"), bad):
            os.environ["MLSHOP_RL_WEIGHTS"] = path
            for g in games[:3]:
                ms = msgs(g)
                rl, h2 = fresh(policies.RLShop, ms), fresh(policies.HelperShop, ms)
                if rl.use != "helper_shop":
                    out["diff"]["fb_use"] = out["diff"].get("fb_use", 0) + 1
                for m in ms[1:]:
                    k = "fb_" + m["type"]
                    out["n"][k] = out["n"].get(k, 0) + 1
                    if answer(rl, m) != answer(h2, m):
                        out["diff"][k] = out["diff"].get(k, 0) + 1
    print(json.dumps(out, ensure_ascii=False))
    ok = (not out["diff"] and out["enc"] == out["enc_c"] == 4 and out["ml_rerolls"] > 0 and out["states"]["item_box"] > 0
          and max(out["max_dlogit"].values()) < 1e-3)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
