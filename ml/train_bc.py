"""BC of the movement model on helper labels. CPU or --device cuda (4090).

Data: games from `run.py --dump-states 1 --dump-teacher` (states.jsonl.gz and teacher.jsonl.gz, one row per movement decision
in the same order). The state goes through the same view as the helper (honest_view + threat_view from the player summary)
and encode.encode with the teacher's previous direction. Labels: helper direction (CE) and the ok mask after vetoes (BCE,
auxiliary). The PyTorch model has the same layout as mlmodel.forward; after training it is exported to .npz (fp32, int8, int4)
and checked: top-1 numpy fp32 = torch, int8/int4 agreement with fp32, top-1 and loss against the helper on test games.

Encoding is expensive (about 4 ms per state), so every game goes to the --cache cache (npz per player, key:
n_tok, every and the encode.py hash) and is encoded in parallel in --workers processes. Tokens are stored flat (without
padding), padding to the longest state in a batch is done by gather on the device.

Usage (container brotato-botplayer/train, harness in /w/harness):
  python train_bc.py --games '/r/m1_teach/s*/p*' --test-seeds s1061,...,s1070 --every 12 --n-tok 128 \
      --cache /c --workers 8 --device cuda --out /o/m1_128
"""
import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.environ.get("HARNESS", "/w/harness"))
import encode  # noqa: E402
import kinematics as K  # noqa: E402
import mlmodel  # noqa: E402

ENC_TAG = hashlib.md5(open(encode.__file__, "rb").read()).hexdigest()[:8]
MODES = {"helper": 1, "kite": 2, "heur2": 3}


def encode_game(pd, n_tok, every):
    """One game of one player into arrays: flat tokens (feat, cat, type) with state lengths, labels y, ok mask
    (ok_has = the helper supplied ok), rec (9 × x, y, thr, cost, hit), target and teacher mode."""
    ps = json.load(open(os.path.join(pd, "summary.json")))
    T = [json.loads(l) for l in gzip.open(os.path.join(pd, "teacher.jsonl.gz"), "rt")]
    T = [t for t in T if t["t"] == "move"]
    feat, cat, typ, lens, Y, OKM, OKH, REC, GOAL, MODE = [], [], [], [], [], [], [], [], [], []
    prev = 0
    for i, l in enumerate(gzip.open(os.path.join(pd, "states.jsonl.gz"), "rt")):
        t = T[i]
        if i % every == 0:
            s = json.loads(l)["state"]  # states rows are only movement decisions (index = index in teacher)
            if t["f"] != s["f"]:
                raise RuntimeError(f"{pd}: states/teacher mismatch at row {i} (f {s['f']} vs {t['f']})")
            v = K.threat_view(K.honest_view(s, ps.get("view_honest", True), ps.get("fog_honest", True)),
                              ps.get("threat_r", 250.0), ps.get("threat_r_late") or 0.0, ps.get("threat_r_wave") or 0)
            f_, c_, y_ = encode.encode(v, prev, n_tok)
            feat.extend(f_)
            cat.extend(c_)
            typ.extend(y_)
            lens.append(len(f_))
            tt = t.get("teacher") or {}
            Y.append(tt.get("hdir", t["dir"]))  # DAgger: the helper label in the shadow, t["dir"] is the model move
            ok = tt.get("ok")
            OKM.append([d in ok for d in range(9)] if ok is not None else [False] * 9)
            OKH.append(ok is not None)
            rec = tt.get("rec")
            REC.append(rec if rec and len(rec) == 9 else [[0.0] * 5] * 9)
            GOAL.append(tt.get("goal") or [math.nan, math.nan])
            MODE.append(MODES.get(tt.get("mode"), 0))
        prev = t["dir"]
    return {"feat": np.asarray(feat, np.float32).reshape(-1, encode.F), "cat": np.asarray(cat, np.int8),
            "typ": np.asarray(typ, np.int16), "lens": np.asarray(lens, np.int16), "y": np.asarray(Y, np.int8),
            "okm": np.asarray(OKM, bool).reshape(-1, 9), "okh": np.asarray(OKH, bool),
            "rec": np.asarray(REC, np.float32).reshape(-1, 9, 5), "goal": np.asarray(GOAL, np.float32).reshape(-1, 2),
            "mode": np.asarray(MODE, np.int8)}


def cached(job):
    pd, n_tok, every, cdir = job
    name = f"{os.path.basename(os.path.dirname(os.path.dirname(pd)))}_{os.path.basename(os.path.dirname(pd))}_{os.path.basename(pd)}_t{n_tok}_e{every}_{ENC_TAG}.npz"
    path = os.path.join(cdir, name) if cdir else None
    if path and os.path.exists(path):
        return path
    G = encode_game(pd, n_tok, every)
    if not path:
        return G
    np.savez(path + ".tmp.npz", **G)
    os.replace(path + ".tmp.npz", path)
    return path


SMALL = ("y", "okm", "okh", "rec", "goal", "mode", "lens")  # per-decision arrays, stay on the host (regret measures)


def regret(pred, D, idx=None, gap=25.0):
    """Loss in the helper's terms on helper-mode decisions: the helper picks from the allowed (ok, after vetoes)
    the direction nearest the target, so the measures are leaving ok, a hit, the increase in threat thr and in heur2 cost
    relative to the helper choice, and the increase in the distance of the move end from the target (px). Clear choice: in ok a second direction farther
    from the target by at least gap px than the chosen one."""
    idx = np.arange(len(D["y"])) if idx is None else np.asarray(idx)
    p = np.asarray(pred, np.int64)
    h = D["y"][idx].astype(np.int64)
    okm, rec, goal = D["okm"][idx], D["rec"][idx], D["goal"][idx]
    sel = (D["mode"][idx] == 1) & okm.any(1) & ~np.isnan(goal[:, 0])
    p, h, okm, rec, goal = p[sel], h[sel], okm[sel], rec[sel], goal[sel]
    n = len(p)
    if not n:
        return {"n": 0}
    r = np.arange(n)
    gd = np.hypot(rec[:, :, 0] - goal[:, :1], rec[:, :, 1] - goal[:, 1:])
    g = gd[r, p] - gd[r, h]
    dc = rec[r, p, 3] - rec[r, h, 3]
    alt = np.where(okm, gd, np.inf)
    alt[r, h] = np.inf
    clear = okm[r, h] & (alt.min(1) - gd[r, h] >= gap)
    return {"n": int(n), "out_ok": round(float((~okm[r, p]).mean()), 4), "hit": round(float((rec[r, p, 4] > 0).mean()), 4),
            "dthr": round(float((rec[r, p, 2] - rec[r, h, 2]).mean()), 4), "dcost": round(float(dc.mean()), 4),
            "dgoal_px": round(float(g.mean()), 2), "goal_gt_gap": round(float((g >= gap).mean()), 4),
            "clear": round(float(clear.mean()), 4), "clear_miss": round(float((p != h)[clear].mean()) if clear.any() else 0.0, 4),
            "dcost_p50_p90": [round(float(np.percentile(dc, q)), 3) for q in (50, 90)],
            "dgoal_p50_p90": [round(float(np.percentile(g, q)), 1) for q in (50, 90)]}


class Net(torch.nn.Module):
    """The same computation as mlmodel.forward (pre-norm, ReLU, output from token 0), with a padding mask."""

    def __init__(self, d=64, L=2, H=4):
        super().__init__()
        self.d, self.L, self.H = d, L, H
        self.inp = torch.nn.Parameter(torch.randn(encode.F, d) * 0.1)
        self.cat = torch.nn.Parameter(torch.randn(len(encode.CATS), d) * 0.1)
        self.typ = torch.nn.Parameter(torch.randn(encode.N_TYPES, d) * 0.02)
        P = torch.nn.ParameterDict()
        for l in range(L):
            for k, shp in (("qkv", (d, 3 * d)), ("o", (d, d)), ("m1", (d, 4 * d)), ("m2", (4 * d, d))):
                P[f"{k}{l}"] = torch.nn.Parameter(torch.randn(*shp) / shp[0] ** 0.5)
            for k in ("g1", "g2"):
                P[f"{k}{l}"] = torch.nn.Parameter(torch.ones(d))
            for k in ("b1", "b2"):
                P[f"{k}{l}"] = torch.nn.Parameter(torch.zeros(d))
        P["gf"], P["bf"] = torch.nn.Parameter(torch.ones(d)), torch.nn.Parameter(torch.zeros(d))
        self.P = P
        self.pi = torch.nn.Parameter(torch.randn(d, 9) * 0.02)
        self.v = torch.nn.Parameter(torch.randn(d, 1) * 0.02)
        self.okh = torch.nn.Linear(d, 9)  # auxiliary ok-mask head, outside the export

    @staticmethod
    def ln(x, g, b):
        m = x.mean(-1, keepdim=True)
        v = ((x - m) ** 2).mean(-1, keepdim=True)
        return (x - m) / torch.sqrt(v + 1e-5) * g + b

    def forward(self, f, c, ty, m):
        P, d, H = self.P, self.d, self.H
        x = f @ self.inp + self.cat[c] + self.typ[ty]
        B, n, _ = x.shape
        dh = d // H
        bias = torch.where(m, 0.0, -1e9)[:, None, None, :]
        for l in range(self.L):
            h = self.ln(x, P[f"g1{l}"], P[f"b1{l}"]) @ P[f"qkv{l}"]
            q, k, v = h[..., :d], h[..., d:2 * d], h[..., 2 * d:]
            q = q.view(B, n, H, dh).transpose(1, 2)
            k = k.view(B, n, H, dh).transpose(1, 2)
            v = v.view(B, n, H, dh).transpose(1, 2)
            a = torch.softmax(q @ k.transpose(-1, -2) / dh ** 0.5 + bias, -1)
            x = x + (a @ v).transpose(1, 2).reshape(B, n, d) @ P[f"o{l}"]
            x = x + torch.relu(self.ln(x, P[f"g2{l}"], P[f"b2{l}"]) @ P[f"m1{l}"]) @ P[f"m2{l}"]
        z = self.ln(x[:, 0], P["gf"], P["bf"])
        return z @ self.pi, z @ self.v, self.okh(z)

    def export(self):
        W = {"cfg": np.array([self.d, self.L, self.H], dtype=np.int32), "inp": self.inp, "cat": self.cat,
             "typ": self.typ, "pi": self.pi, "v": self.v}
        W.update(dict(self.P.items()))
        return {k: (v if isinstance(v, np.ndarray) else v.detach().cpu().numpy().astype(np.float32)) for k, v in W.items()}


class Dev:
    """Set on the device: flat tokens, a batch padded by gather to the longest state in it. Games loaded
    file by file straight into device tensors (without concatenating tokens on the host: 10.11 with 2.4 M decisions 21 GB of RAM,
    ); on the host in self.D only the SMALL and off arrays, tokens also with keep_tokens (test: numpy export)."""

    def __init__(self, files, dev, keep_tokens=False, wfile=None, sub=1, tokens_host=False, tokens_mm=""):
        def ld(g):
            z = np.load(g) if isinstance(g, str) else g
            if sub <= 1:
                return z
            # every sub-th decision from the cache
            lens = z["lens"].astype(np.int64)
            m = np.arange(len(lens)) % sub == 0
            tm = np.repeat(m, lens)
            return {k: (z[k][tm] if k in ("feat", "cat", "typ") else z[k][m]) for k in z.files}
        def ntok(g):  # number of tokens from lens alone (without reading features, 11.11: --sub read the files twice)
            z = np.load(g) if isinstance(g, str) else g
            lens = z["lens"].astype(np.int64)
            return int(lens[::max(sub, 1)].sum())
        nt = [ntok(g) for g in files]
        N = sum(nt)
        # tokens on the device or in pinned host RAM (--tokens-host, full data next to the RL student on the 4090)
        tdev = torch.device("cpu") if tokens_host or tokens_mm else dev
        pin = tokens_host and dev.type == "cuda"
        if tokens_mm:  # tokens in memmap files
            os.makedirs(tokens_mm, exist_ok=True)
            mm = lambda k, sh, dt: torch.from_numpy(np.lib.format.open_memmap(os.path.join(tokens_mm, k + ".npy"), "w+", dt, sh))
            self.F, self.C, self.T = mm("F", (N, encode.F), np.float16), mm("C", (N,), np.int16), mm("T", (N,), np.int16)
        else:
            self.F = torch.empty((N, encode.F), dtype=torch.float16, device=tdev, pin_memory=pin)  # features within ±5, fp16 error ≤ 0.002 (10.11)
            self.C = torch.empty(N, dtype=torch.int16, device=tdev, pin_memory=pin)
            self.T = torch.empty(N, dtype=torch.int16, device=tdev, pin_memory=pin)
        host = {k: [] for k in SMALL + (("feat", "cat", "typ") if keep_tokens else ())}
        wd = []  # decision weight from the file weight (series)
        o = 0
        for g, n in zip(files, nt):
            z = ld(g)
            self.F[o:o + n] = torch.from_numpy(np.asarray(z["feat"], np.float16))
            self.C[o:o + n] = torch.from_numpy(z["cat"].astype(np.int16))
            self.T[o:o + n] = torch.from_numpy(z["typ"].astype(np.int16))
            for k in host:
                host[k].append(z[k])
            wd.append(np.full(len(z["lens"]), 1.0 if wfile is None else wfile[len(wd)], np.float32))
            o += n
        D = {k: np.concatenate(v) for k, v in host.items()}
        D["off"] = np.concatenate([[0], np.cumsum(D["lens"].astype(np.int64))[:-1]])
        self.D = D
        self.off = torch.from_numpy(D["off"]).to(dev)
        self.len = torch.from_numpy(D["lens"].astype(np.int64)).to(dev)
        self.y = torch.from_numpy(D["y"].astype(np.int64)).to(dev)
        ok = np.where(D["okh"][:, None], D["okm"], True)  # without ok (heur2, shop) the BCE target = all ones
        self.ok = torch.from_numpy(ok.astype(np.float32)).to(dev)
        # heur2 cost of the option relative to the helper choice (rec[:, :, 3]) and a dangerous state (some option hits), helper mode only
        rec = D["rec"]
        hm = (D["mode"] == 1) & D["okh"]
        c = rec[:, :, 3] - np.take_along_axis(rec[:, :, 3], D["y"].astype(np.int64)[:, None], 1)
        c = np.clip(c / 200.0, 0.0, 1.0) * hm[:, None]
        self.cost = torch.from_numpy(c.astype(np.float32)).to(dev)
        self.dang = torch.from_numpy(((rec[:, :, 4] > 0).any(1) & hm).astype(np.float32)).to(dev)
        self.n = len(D["y"])
        self.w = torch.from_numpy(np.concatenate(wd)).to(dev)

    def batch(self, idx):
        L = self.len[idx]
        ar = torch.arange(int(L.max()), device=L.device)
        m = ar[None, :] < L[:, None]
        gi = torch.where(m, self.off[idx][:, None] + ar[None, :], 0)
        if self.F.device != gi.device:  # tokens on the host: batch gathering in RAM, only the batch on the GPU
            g = gi.cpu()
            d = gi.device
            return (self.F[g].pin_memory().to(d, non_blocking=True).float(), self.C[g].to(d).long(),
                    self.T[g].to(d).long(), m)
        return self.F[gi].float(), self.C[gi].long(), self.T[gi].long(), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True, help="glob patterns of player directories, several separated by semicolons (e.g. m1_teach and DAgger rounds)")
    ap.add_argument("--test", type=int, default=10, help="last N games (by seed) for testing")
    ap.add_argument("--test-seeds", default="", help="fixed test seeds, comma-separated, e.g. s1061,...,s1070 (instead of --test)")
    ap.add_argument("--n-tok", type=int, default=128)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--test-every", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=1.0, help="fraction of training seeds (learning curve, the first in order)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1, help="processes encoding games missing from the cache")
    ap.add_argument("--cache", default="", help="directory of the cache of encoded games")
    ap.add_argument("--encode-only", action="store_true", help="only fill the cache")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (4090 with approval of 9.11, pinned through CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--teacher", default="", help="distillation: the teacher's net.pt, soft labels next to hard ones")
    ap.add_argument("--teacher-dl", default="256,4", help="d,L nauczyciela")
    ap.add_argument("--kd-alpha", type=float, default=0.5, help="waga KL do nauczyciela, 1 - waga CE do etykiety helpera")
    ap.add_argument("--kd-t", type=float, default=2.0, help="soft label temperature")
    ap.add_argument("--w-danger", type=float, default=1.0, help="CE weight in dangerous states (some option hits), ")
    ap.add_argument("--cost-lambda", type=float, default=0.0, help="weight of the expected heur2 cost of the policy vs the helper (cost/200, clipped to 1)")
    ap.add_argument("--w-series", default="", help="CE weight of series games, e.g. m1_dag3=3,m1_dag4=3 (series directory in the path)")
    ap.add_argument("--tokens-mm", default="", help="directory of memmap files of training tokens (instead of RAM and VRAM)")
    ap.add_argument("--tokens-host", action="store_true", help="training tokens in pinned host RAM, only batches on the GPU")
    ap.add_argument("--sub", type=int, default=1, help="training on every sub-th decision from the cache (full test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)
    # finished games only (the seed summary.json), because running ones have an unclosed gzip
    pds = sorted(pd for g in a.games.split(";") for pd in glob.glob(g) if os.path.exists(os.path.join(pd, "teacher.jsonl.gz"))
                 and os.path.exists(os.path.join(os.path.dirname(pd), "summary.json")))
    seeds = sorted({os.path.basename(os.path.dirname(pd)) for pd in pds})
    test_seeds = set(a.test_seeds.split(",")) if a.test_seeds else set(seeds[-a.test:])
    if a.train_frac < 1.0:
        trs = [s for s in seeds if s not in test_seeds]
        keep = set(trs[:max(1, round(len(trs) * a.train_frac))]) | test_seeds
        pds = [pd for pd in pds if os.path.basename(os.path.dirname(pd)) in keep]
        seeds = sorted(keep)
    is_te =[os.path.basename(os.path.dirname(pd)) in test_seeds for pd in pds]
    jobs = [(pd, a.n_tok, a.test_every if t else a.every, a.cache) for pd, t in zip(pds, is_te)]
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            got = pool.map(cached, jobs, chunksize=1)
    else:
        got = [cached(j) for j in jobs]
    t_enc = round(time.time() - t0)
    if a.encode_only:
        print(json.dumps({"games": len(pds), "encode_s": t_enc, "cache": a.cache}), flush=True)
        return
    dev = torch.device(a.device)
    wser = dict(kv.split("=") for kv in a.w_series.split(",")) if a.w_series else {}
    trf = [g for g, t in zip(got, is_te) if not t]
    trp = [pd for pd, t in zip(pds, is_te) if not t]
    wf = [float(next((v for k, v in wser.items() if f"/{k}/" in pd), 1.0)) for pd in trp]
    TR = Dev(trf, dev, wfile=wf, sub=a.sub, tokens_host=a.tokens_host, tokens_mm=a.tokens_mm)
    TE = Dev([g for g, t in zip(got, is_te) if t], dev, keep_tokens=True)
    tr, te = TR.D, TE.D
    log ={"games": len(pds), "seeds": len(seeds), "test_seeds": sorted(test_seeds), "train": len(tr["y"]),
           "test": len(te["y"]), "load_s": round(time.time() - t0), "encode_s": t_enc, "n_tok": a.n_tok,
           "every": a.every, "tokens_mean": round(float(tr["lens"].mean()), 1)}
    print(json.dumps(log), flush=True)
    yte = te["y"].astype(np.int64)
    net = Net(a.d, a.L).to(dev)
    tnet = None
    if a.teacher:
        td, tl_ = (int(x) for x in a.teacher_dl.split(","))
        tnet = Net(td, tl_).to(dev)
        if a.teacher.endswith(".npz"): # fp32 export (e.g. an RL dump): weights straight into parameters, okh outside the export
            Z = np.load(a.teacher)
            assert [int(x) for x in Z["cfg"][:2]] == [td, tl_], Z["cfg"]
            keys = [k for k in Z.files if k not in ("cfg", "fmt")]
            assert set(keys) == set(tnet.P.keys()) | {"inp", "cat", "typ", "pi", "v"}, keys
            with torch.no_grad():
                for k in keys:
                    (tnet.P[k] if k in tnet.P else getattr(tnet, k)).copy_(torch.from_numpy(Z[k]))
        else:
            tnet.load_state_dict(torch.load(a.teacher, map_location=dev))
        tnet.eval()
        for p_ in tnet.parameters():
            p_.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((TR.n + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)

    # a training sample of the same size as the test: top-1 and loss on training next to test (a plateau on training = no
    # capacity or information in the encoder)
    tr_s = np.sort(np.random.default_rng(0).choice(TR.n, min(TR.n, TE.n), replace=False))

    def evaluate(D=TE, rows=None):
        net.eval()
        rows = np.arange(D.n) if rows is None else rows
        P = []
        with torch.no_grad():
            for i in range(0, len(rows), 1024):
                idx = torch.from_numpy(rows[i:i + 1024]).to(dev)
                P.append(net(*D.batch(idx))[0].argmax(-1))
        net.train()
        return torch.cat(P).cpu().numpy()

    ytr_s = tr["y"][tr_s].astype(np.int64)

    # checkpoint after every epoch: resume with the same command and --out
    ck = os.path.join(a.out, "ckpt.pt")
    ep0 = 0
    if os.path.exists(ck):
        S = torch.load(ck, map_location=dev)
        net.load_state_dict(S["net"])
        opt.load_state_dict(S["opt"])
        sched.load_state_dict(S["sched"])
        torch.set_rng_state(S["rng"])
        ep0 = S["epoch"] + 1
        print(json.dumps({"resume_epoch": ep0}), flush=True)

    for ep in range(ep0, a.epochs):
        perm = torch.randperm(TR.n, device=dev)
        tl, t1 = 0.0, time.time()
        for i in range(0, TR.n, a.bs):
            idx = perm[i:i + a.bs]
            lg, _v, okl = net(*TR.batch(idx))
            ce = torch.nn.functional.cross_entropy(lg, TR.y[idx], reduction="none")
            if a.w_danger != 1.0 or wser:
                w = (1.0 + (a.w_danger - 1.0) * TR.dang[idx]) * TR.w[idx]
                ce = ce * w / w.mean()
            loss = ce.mean() + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(okl, TR.ok[idx])
            if a.cost_lambda > 0:
                loss = loss + a.cost_lambda * (torch.softmax(lg, -1) * TR.cost[idx]).sum(-1).mean()
            if tnet is not None:
                with torch.no_grad():
                    tlg = tnet(*TR.batch(idx))[0]
                T_ = a.kd_t
                kd = torch.nn.functional.kl_div(torch.log_softmax(lg / T_, -1), torch.log_softmax(tlg / T_, -1),
                                                reduction="batchmean", log_target=True) * T_ * T_
                loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(idx)
        pred = evaluate()
        ptr = evaluate(TR, tr_s)
        print(json.dumps({"epoch": ep, "loss": round(tl / TR.n, 4), "top1_test": round(float((pred == yte).mean()), 4),
                          "top1_train": round(float((ptr == ytr_s).mean()), 4), "s": round(time.time() - t1)}), flush=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": torch.get_rng_state(), "epoch": ep}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
    pred = evaluate()
    ptr = evaluate(TR, tr_s)
    W = net.export()
    res = {"top1_test_torch": float((pred == yte).mean()), "regret_torch": regret(pred, te),
           "regret_helper_self": regret(yte, te), "top1_train_torch": float((ptr == ytr_s).mean()),
           "regret_train": regret(ptr, tr, tr_s), "params": int(sum(p.numel() for n_, p in net.named_parameters() if not n_.startswith("okh"))),
           "d": a.d, "L": a.L, "encode_version": encode.VERSION}
    dg = TE.dang.cpu().numpy() > 0
    res.update(top1_test_danger=float((pred[dg] == yte[dg]).mean()), n_test_danger=int(dg.sum()),
               regret_danger=regret(pred[dg], te, np.flatnonzero(dg)), w_danger=a.w_danger, cost_lambda=a.cost_lambda)
    if tnet is not None:  # student agreement with the teacher on the test
        with torch.no_grad():
            tp = torch.cat([tnet(*TE.batch(torch.arange(i, min(i + 1024, TE.n), device=dev)))[0].argmax(-1)
                            for i in range(0, TE.n, 1024)]).cpu().numpy()
        res.update(teacher=a.teacher, kd_alpha=a.kd_alpha, kd_t=a.kd_t, top1_test_teacher=float((tp == yte).mean()),
                   eq_teacher=float((tp == pred).mean()))
    np.save(os.path.join(a.out, "pred_test.npy"), pred)
    torch.save(net.state_dict(), os.path.join(a.out, "net.pt"))
    # format agreement in numpy (test sample)
    sample = np.arange(0, TE.n, max(1, TE.n // 3000))
    for fmt in ("fp32", "int8", "int4"):
        p = os.path.join(a.out, f"move_{fmt}.npz")
        mlmodel.save(W, p, fmt)
        Wl = mlmodel.load(p)
        dirs = []
        for j in sample:
            o, k = int(te["off"][j]), int(te["lens"][j])
            dirs.append(int(np.argmax(mlmodel.forward(Wl, te["feat"][o:o + k], te["cat"][o:o + k].astype(np.int64),
                                                      te["typ"][o:o + k].astype(np.int64))[0])))
        dirs = np.array(dirs)
        res[f"{fmt}_kb"] = round(os.path.getsize(p) / 1024)
        res[f"{fmt}_top1_helper"] = float((dirs == yte[sample]).mean())
        res[f"{fmt}_eq_torch"] = float((dirs == pred[sample]).mean())
        res[f"{fmt}_regret"] = regret(dirs, te, sample)
    print(json.dumps(res), flush=True)
    json.dump(dict(log, **res), open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
