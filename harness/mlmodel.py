"""CPU movement model in numpy.

Entity encoder from encode.py: linear input F → d plus category and type embedding, L pre-norm layers (attention with H heads,
MLP 4d, ReLU), output from the player token (0): 9 direction logits and a value. Weights in an .npz file in three formats:
fp32, int8 (per-column scale) and int4 (two values per byte, per-column scale); on load they are dequantized to
fp32, so all formats share the same compute path. Training (PyTorch) writes to the same key layout.
"""
import os

# one BLAS thread before importing numpy: in the game container unlimited OpenBLAS takes threads on all host cores
# (10.11: d256 L4 1.3 s per decision versus 5.6 ms with 1 thread); a value from the environment takes precedence
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

import encode  # noqa: E402

MATS = ("qkv", "o", "m1", "m2")


def init(d=64, L=2, H=4, seed=0):
    """Random weights (microtests and the format compatibility test)."""
    rng = np.random.default_rng(seed)
    W = {"cfg": np.array([d, L, H], dtype=np.int32),
         "inp": rng.standard_normal((encode.F, d)).astype(np.float32) * 0.2,
         "cat": rng.standard_normal((len(encode.CATS), d)).astype(np.float32) * 0.2,
         "typ": rng.standard_normal((encode.N_TYPES, d)).astype(np.float32) * 0.2,
         "pi": rng.standard_normal((d, 9)).astype(np.float32) * 0.1,
         "v": rng.standard_normal((d, 1)).astype(np.float32) * 0.1}
    for l in range(L):
        for k, shp in (("qkv", (d, 3 * d)), ("o", (d, d)), ("m1", (d, 4 * d)), ("m2", (4 * d, d))):
            W[f"{k}{l}"] = rng.standard_normal(shp).astype(np.float32) * (1.0 / np.sqrt(shp[0]))
        for k in ("g1", "g2"):
            W[f"{k}{l}"] = np.ones(d, dtype=np.float32)
        for k in ("b1", "b2"):
            W[f"{k}{l}"] = np.zeros(d, dtype=np.float32)
    W["gf"], W["bf"] = np.ones(d, dtype=np.float32), np.zeros(d, dtype=np.float32)
    return W


def _quant_keys(W):
    return [k for k, v in W.items() if k != "cfg" and v.ndim == 2]


def save(W, path, fmt="fp32"):
    """fmt: fp32, int8 or int4 (matrices); LayerNorm vectors always fp32."""
    out = {"cfg": W["cfg"], "fmt": np.array(fmt)}
    for k, v in W.items():
        if k == "cfg":
            continue
        if fmt == "fp32" or v.ndim != 2:
            out[k] = v.astype(np.float32)
            continue
        qmax = 127 if fmt == "int8" else 7
        s = np.abs(v).max(axis=0) / qmax
        s[s == 0] = 1.0
        q = np.clip(np.round(v / s), -qmax, qmax).astype(np.int8)
        if fmt == "int4":
            flat = (q.reshape(-1).astype(np.int16) + 8).astype(np.uint8)
            if flat.size % 2:
                flat = np.append(flat, np.uint8(8))
            q = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)
        out[k + ".q"], out[k + ".s"], out[k + ".shape"] = q, s.astype(np.float32), np.array(v.shape, dtype=np.int32)
    np.savez_compressed(path, **out)


def load(path):
    z = np.load(path)
    fmt = str(z["fmt"])
    W = {"cfg": z["cfg"]}
    for k in z.files:
        if k in ("cfg", "fmt") or k.endswith((".s", ".shape")):
            continue
        if k.endswith(".q"):
            n = k[:-2]
            shp = tuple(z[n + ".shape"])
            q = z[k]
            if fmt == "int4":
                lo, hi = (q & 0x0F).astype(np.int16) - 8, (q >> 4).astype(np.int16) - 8
                q = np.stack([lo, hi], axis=1).reshape(-1)[:shp[0] * shp[1]].reshape(shp)
            W[n] = q.astype(np.float32) * z[n + ".s"]
        else:
            W[k] = z[k]
    return W


def _ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * g + b


def forward(W, feat, cat, typ):
    """One state: lists from encode.encode (no padding). Returns (logits [9], value)."""
    d, L, H = (int(x) for x in W["cfg"])
    X = np.asarray(feat, dtype=np.float32)
    x = X @ W["inp"] + W["cat"][np.asarray(cat)] + W["typ"][np.asarray(typ)]
    n, dh = x.shape[0], d // H
    for l in range(L):
        h = _ln(x, W[f"g1{l}"], W[f"b1{l}"]) @ W[f"qkv{l}"]
        q, k, v = h[:, :d], h[:, d:2 * d], h[:, 2 * d:]
        q = q.reshape(n, H, dh).transpose(1, 0, 2)
        k = k.reshape(n, H, dh).transpose(1, 2, 0)
        v = v.reshape(n, H, dh).transpose(1, 0, 2)
        a = q @ k / np.float32(np.sqrt(dh))
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        x = x + (a @ v).transpose(1, 0, 2).reshape(n, d) @ W[f"o{l}"]
        x = x + np.maximum(_ln(x, W[f"g2{l}"], W[f"b2{l}"]) @ W[f"m1{l}"], 0.0) @ W[f"m2{l}"]
    z = _ln(x[0], W["gf"], W["bf"])
    return z @ W["pi"], float((z @ W["v"])[0])
