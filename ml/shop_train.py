# S3 training: docker run brotato-botplayer/train, /w = harness, /x = ml, /o = directory with shop_*.npz from shop_prep.py; env EPOCHS, W_RG, W_DAG, NTH.
"""S3 shop DAgger: like train.py (S1), prep3 data (shop_encode ver 3), CE weight W_RG for reroll/go labels, valp set (model states), model selection by mean of val and valp."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
sys.path.insert(0, "/w")
import shop_encode as E

torch.set_num_threads(int(os.environ.get("NTH", "4")))
torch.manual_seed(0)
D = os.environ.get("D", "/o")
EPOCHS = int(os.environ.get("EPOCHS", "12"))
LAM_V = float(os.environ.get("LAM_V", "0.5"))
d, L, H = int(os.environ.get("DM", "64")), int(os.environ.get("L", "2")), 4


def load(k):
    z = np.load(f"{D}/shop_{k}.npz")
    return {c: torch.from_numpy(z[c].astype(np.float32 if c in ("X", "v") else np.int64)) for c in z.files}


tr, va, te, vpd = load("train"), load("val"), load("test"), load("valp")
W_RG = float(os.environ.get("W_RG", "2"))
vp4 = load("valp4") if os.path.exists(f"{D}/shop_valp4.npz") else None
W_DAG = float(os.environ.get("W_DAG", "3"))  # weight of DAgger rows (model states)
NV = len(json.load(open(f"{D}/vocab.json"))) + 1
OFF = 1 + E.N_W  # first offer token


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.inp = nn.Linear(E.F, d)
        s.emb = nn.Embedding(NV, d)
        s.cat = nn.Embedding(len(E.CATS), d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, H, 4 * d, 0.0, batch_first=True, norm_first=True), L)
        s.nf = nn.LayerNorm(d)
        s.tok = nn.Linear(d, 3)   # offer: buy, lock, v; weapon: discard (column 0)
        s.glob = nn.Linear(d, 2)  # player: reroll, go

    def forward(s, cat, ids, X, tm):
        h = s.inp(X) + s.emb(ids) + s.cat(cat)
        h = s.nf(s.enc(h, src_key_padding_mask=(tm == 0)))
        to = s.tok(h)
        g = s.glob(h[:, 0])
        o = to[:, OFF:OFF + E.N_O]
        logits = torch.cat([o[..., 0], o[..., 1], g, to[:, 1:1 + E.N_W, 0]], 1)
        return logits, o[..., 2]


def batches(D_, bs, shuf):
    n = len(D_["lab"])
    idx = torch.randperm(n) if shuf else torch.arange(n)
    for i in range(0, n, bs):
        j = idx[i:i + bs]
        yield {k: v[j] for k, v in D_.items()}


def run(net, b):
    lg, vp = net(b["cat"], b["ids"], b["X"], b["tm"])
    lg = lg.masked_fill(b["legal"] == 0, -1e9)
    return lg, vp


def evaluate(net, D_, name):
    net.eval()
    P = []
    with torch.no_grad():
        for b in batches(D_, 2048, False):
            P.append(run(net, b)[0].argmax(1))
    p = torch.cat(P)
    lab, w = D_["lab"], D_["wave"]
    ok = (p == lab).float()
    kind = torch.where(lab < 4, 0, torch.where(lab < 8, 1, torch.where(lab == 8, 2, torch.where(lab == 9, 3, 4))))
    res = {"all": round(ok.mean().item(), 4)}
    for i, k in enumerate(("buy", "lock", "reroll", "go", "discard")):
        m = kind == i
        if m.any():
            res[k] = (round(ok[m].mean().item(), 4), int(m.sum()))
    for a, b_ in ((1, 8), (9, 15), (16, 20)):
        m = (w >= a) & (w <= b_)
        res[f"w{a}-{b_}"] = (round(ok[m].mean().item(), 4), int(m.sum()))
    print(name, json.dumps(res), flush=True)
    return res


def quant_int8(net):
    """Copy of the network with matrix weights in int8 (scale per output column, like mlmodel.save) and back to fp32."""
    import copy
    q = copy.deepcopy(net)
    with torch.no_grad():
        for n_, p in q.named_parameters():
            if p.ndim == 2:
                s = p.abs().amax(dim=1, keepdim=True) / 127
                s[s == 0] = 1
                p.copy_(torch.clamp(torch.round(p / s), -127, 127) * s)
    return q


net = Net()
print("parametry", sum(p.numel() for p in net.parameters()), "train", len(tr["lab"]), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
steps = EPOCHS * ((len(tr["lab"]) + 255) // 256)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
best, t0 = 0, time.time()
for ep in range(EPOCHS):
    net.train()
    tl = 0
    for b in batches(tr, 256, True):
        lg, vp = run(net, b)
        wt = torch.where((b["lab"] == 8) | (b["lab"] == 9), W_RG, 1.0) * torch.where(b["src"] == 1, W_DAG, 1.0)
        loss = (Fn.cross_entropy(lg, b["lab"], reduction="none") * wt).sum() / wt.sum()
        vm = b["v"] > -8
        if vm.any():
            loss = loss + LAM_V * Fn.smooth_l1_loss(vp[vm], b["v"][vm].clamp(-5, 5))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        tl += loss.item()
    r = evaluate(net, va, f"ep{ep} val (loss {tl / (steps / EPOCHS):.3f}, {time.time() - t0:.0f} s)")
    rp = evaluate(net, vpd, f"ep{ep} valp")
    if vp4 is not None:
        evaluate(net, vp4, f"ep{ep} valp4")
    r = {"all": (r["all"] + rp["all"]) / 2}
    if r["all"] > best:
        best = r["all"]
        torch.save(net.state_dict(), f"{D}/shop_bc.pt")
net.load_state_dict(torch.load(f"{D}/shop_bc.pt"))
evaluate(net, te, "TEST fp32")
evaluate(quant_int8(net), te, "TEST int8")
evaluate(net, vpd, "VALP fp32")
if vp4 is not None:
    evaluate(net, vp4, "VALP4 fp32")
