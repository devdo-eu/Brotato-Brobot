# S3 data preparation: docker run brotato-botplayer/train, /w = harness, /x = ml (shop_dag.py), /h = series directory, /o = output; env DAG_SERIES, NPROC.
"""S3 (shop DAgger, round 1): shop_encode ver 3 encoder (weapon families and sets).
Sources: m1_teach (states of the older teacher 75864a7, label from the current HelperShop, v from the record when the action matches)
and model game states (DAG_SERIES, default s2_ml s101–200) with the label of HelperShop queried on those states
(wave counters rerolls/bought according to actual game actions; v masked).
Split: test m1 s1061–1070, val m1 s1071–1080, valp = model games s191–200 (agreement on model states), the rest train.
Output /o/shop_{train,val,test,valp}.npz + vocab.json. Column src: 0 m1, 1 DAgger."""
import glob, gzip, json, os, re, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "/w") # branch harness (shop_encode ver 3, policies)
import shop_encode as E
import policies
sys.path.insert(1, "/x")
import shop_dag as dag

VER = 3
DAG = os.environ.get("DAG_SERIES", "s2_ml").split()
M1 = sorted(glob.glob("/h/m1_teach/s*/p*/teacher.jsonl.gz"))
DF = sorted(f for s in DAG for f in glob.glob(f"/h/{s}/s*/p*/teacher.jsonl.gz")
            if 101 <= int(re.search(r"/s(\d+)/", f).group(1)) <= 200)


def recs(f):
    try:
        for l in gzip.open(f, "rt"):
            if l.startswith('{"t": "shop"'):
                r = json.loads(l)
                if r["msg"]["inv"].get("wave", 0) <= 20:
                    yield r
    except (EOFError, OSError):
        return


def ids_of(f):
    s = set()
    for r in recs(f):
        for w in r["msg"]["inv"].get("weapons") or []:
            s.add(w.get("weapon_id") or w["id"])
        for o in r["msg"]["items"]:
            s.add(o.get("weapon_id") or o["id"])
        s.update(r["msg"]["inv"].get("items") or [])
    return s


def pack(out):
    return dict(cat=np.array([r[0] for r in out], np.int8), ids=np.array([r[1] for r in out], np.int16),
                X=np.array([r[2] for r in out], np.float16), tm=np.array([r[3] for r in out], np.int8),
                legal=np.array([r[4] for r in out], np.int8), lab=np.array([r[5] for r in out], np.int8),
                v=np.array([r[6] for r in out], np.float32), wave=np.array([r[7] for r in out], np.int8),
                seed=np.array([r[8] for r in out], np.int16), src=np.array([r[9] for r in out], np.int8))


def rows(args):
    f, vocab, isdag = args
    seed = int(re.search(r"/s(\d+)/", f).group(1))
    team_n = json.load(open(os.path.join(os.path.dirname(f), "meta.json"))).get("players", 2)
    out = []
    # all labels from the current HelperShop (with RR_KEEP): m1_teach was played by an older teacher (75864a7, without RR_KEEP),
    # which rerolled when the stock was below the cheapest offer (33% of rerolls), hence the excess of S1 model rerolls
    rs = list(recs(f))
    vs = [r["teacher"] or {} for r in rs]
    cw, xr, nr = None, 0, 0
    for k, (w, rep, t, m, _rr) in enumerate(dag.relabel(rs, seed, team_n)):
        if w != cw:
            cw, xr, nr = w, 0, 0
        if t is not None:
            cat, ids, X, tm, legal = E.encode(m, nr, team_n, vocab, VER, xr)
            lab = E.label(t)
            legal[lab] = 1
            v = [-9.0] * 4
            if not isdag and t == rep:
                v = [(-9.0 if x is None else float(x)) for x in (vs[k].get("v") or [None] * 4)][:4]
                v += [-9.0] * (4 - len(v))
            out.append((cat, ids, X, tm, legal, lab, v, w, seed, 1 if isdag else 0))
        if rep["action"] == "reroll":
            nr += 1
            if E.margins(m)[0] < 0:
                xr = 1
    return seed, isdag, (pack(out) if out else None)


if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", "4"))) as pool:
        allids = set().union(*pool.map(ids_of, M1 + DF))
        vocab = {k: i + 1 for i, k in enumerate(sorted(allids))}
        os.makedirs("/o", exist_ok=True)
        json.dump(vocab, open("/o/vocab.json", "w"))
        parts = {"train": [], "val": [], "test": [], "valp": [], "valp4": []}
        jobs = [(f, vocab, False) for f in M1] + [(f, vocab, True) for f in DF]
        c4 = [("_c4" in f or "c4_" in f) for f in M1] + [("c4" in f.split("/")[2]) for f in DF]
        for (s_, isdag, d), is4 in zip(pool.imap(rows, jobs, chunksize=4), c4):
            if d is None:
                continue
            if isdag:
                parts[("valp4" if is4 else "valp") if 191 <= s_ <= 200 else "train"].append(d)
            else:
                parts["test" if 1061 <= s_ <= 1070 else "val" if 1071 <= s_ <= 1080 else "train"].append(d)
    for k, ds in parts.items():
        if not ds:
            continue
        np.savez(f"/o/shop_{k}.npz", **{c: np.concatenate([d[c] for d in ds]) for c in ds[0]})
        print(k, sum(len(d["lab"]) for d in ds), "z DAgger", sum(int(d["src"].sum()) for d in ds))
    print("vocab", len(vocab), "F", E.F, "ver", VER, "m1 files", len(M1), "DAgger", len(DF))
