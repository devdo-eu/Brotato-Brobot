"""CPU shop model in numpy.

Set encoder from shop_encode.py: linear input F → d plus id embedding (vocabulary in the weights file) and token category, L layers
pre-norm like torch.nn.TransformerEncoderLayer(norm_first=True, ReLU, MLP 4d), final LayerNorm. Heads: offer token
→ (buy, lock, v), weapon token → discard, player token → (reroll, go). Output: 16 logits in shop_encode action order.
.npz weights in fp32 or int8 (per-output-row scale), dequantized to fp32 on load.
"""
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # OpenBLAS without a limit takes all host cores

import numpy as np

import shop_encode as E


def from_torch(sd, vocab, cfg, path, fmt="fp32", enc=1):
    """state_dict from training → .npz; vocab: id → index; cfg: (d, L, H); enc: shop_encode version."""
    out = {"cfg": np.array(cfg, dtype=np.int32), "fmt": np.array(fmt), "vocab": np.array(json.dumps(vocab)),
           "enc": np.array(enc, dtype=np.int32)}
    for k, v in sd.items():
        v = v.detach().cpu().numpy().astype(np.float32)
        if fmt == "int8" and v.ndim == 2:
            s = np.abs(v).max(axis=1, keepdims=True) / 127
            s[s == 0] = 1.0
            out[k + ".q"] = np.clip(np.round(v / s), -127, 127).astype(np.int8)
            out[k + ".s"] = s.astype(np.float32)
        else:
            out[k] = v
    np.savez_compressed(path, **out)


def load(path):
    z = np.load(path, allow_pickle=False)
    W = {"cfg": tuple(int(x) for x in z["cfg"]), "vocab": json.loads(str(z["vocab"])),
         "enc": int(z["enc"]) if "enc" in z.files else 1}
    for k in z.files:
        if k.endswith(".q"):
            b = k[:-2]
            W[b] = z[k].astype(np.float32) * z[b + ".s"]
        elif not k.endswith(".s") and k not in ("cfg", "fmt", "vocab", "enc"):
            W[k] = z[k].astype(np.float32)
    return W


def _ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def forward(W, cat, ids, X, tm):
    """One state (lists from shop_encode.encode without the action mask) → (logits [A], v of offers [N_O])."""
    d, L, H = W["cfg"]
    cat, ids, X, tm = np.asarray(cat), np.asarray(ids), np.asarray(X, dtype=np.float32), np.asarray(tm)
    keep = tm > 0
    h = X @ W["inp.weight"].T + W["inp.bias"] + W["emb.weight"][ids] + W["cat.weight"][cat]
    dh = d // H
    for l in range(L):
        p = f"enc.layers.{l}."
        x = _ln(h, W[p + "norm1.weight"], W[p + "norm1.bias"])
        qkv = x @ W[p + "self_attn.in_proj_weight"].T + W[p + "self_attn.in_proj_bias"]
        q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
        att = np.empty_like(q)
        for hh in range(H):
            sl = slice(hh * dh, (hh + 1) * dh)
            s = q[:, sl] @ k[:, sl].T / np.sqrt(dh)
            s[:, ~keep] = -1e9
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            att[:, sl] = s @ v[:, sl]
        h = h + att @ W[p + "self_attn.out_proj.weight"].T + W[p + "self_attn.out_proj.bias"]
        x = _ln(h, W[p + "norm2.weight"], W[p + "norm2.bias"])
        x = np.maximum(x @ W[p + "linear1.weight"].T + W[p + "linear1.bias"], 0.0)
        h = h + x @ W[p + "linear2.weight"].T + W[p + "linear2.bias"]
    h = _ln(h, W["nf.weight"], W["nf.bias"])
    to = h @ W["tok.weight"].T + W["tok.bias"]
    g = h[0] @ W["glob.weight"].T + W["glob.bias"]
    off = 1 + E.N_W
    o = to[off:off + E.N_O]
    logits = np.concatenate([o[:, 0], o[:, 1], g, to[1:1 + E.N_W, 0]])
    return logits, o[:, 2]
