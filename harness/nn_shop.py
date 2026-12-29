"""S3 shop model through the C kernel (native/nn/nn_shop.c in brobot_nn.dll) without numpy: for Brobot.exe, the RL CPU type.
Same interface as shop_model.py: load(path) -> W, forward(W, cat, ids, X, tm) -> (16 logits, None).

The weights are the same .npz file as for shop_model.load (fp32, or int8 with a scale per output row), read with zipfile
without numpy; dequantizing q * s in double with a single rounding to float32 gives the same numbers as numpy (the
product of an int8 and a float32 is exact in double). The weight buffer in order(L) goes to mls_forward on every call.
"""
import ast
import ctypes as C
import io
import json
import os
import struct
import sys
import zipfile
import zlib
from array import array

import nn_move
import shop_encode as E

SHOP_FILE = "shop_rl.npz"
LAYER = ("self_attn.in_proj_weight", "self_attn.in_proj_bias", "self_attn.out_proj.weight", "self_attn.out_proj.bias",
         "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias", "norm1.weight", "norm1.bias",
         "norm2.weight", "norm2.bias")


def order(L):
    return (["inp.weight", "inp.bias", "emb.weight", "cat.weight"]
            + [f"enc.layers.{l}.{k}" for l in range(L) for k in LAYER]
            + ["nf.weight", "nf.bias", "tok.weight", "tok.bias", "glob.weight", "glob.bias"])


def shop_weights():
    """Shop weights of the RL CPU: shop_rl.npz next to Brobot.exe (outside the exe next to this module);
    MLSHOP_RL_WEIGHTS takes precedence. The file can be replaced without rebuilding the exe."""
    if os.environ.get("MLSHOP_RL_WEIGHTS"):
        return os.environ["MLSHOP_RL_WEIGHTS"]
    d = os.path.dirname(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(d, SHOP_FILE)


def _npy(raw):
    """Bytes of an .npy file -> (dtype, shape, list of values or str)."""
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("npz: bad npy header")
    major = raw[6]
    if major == 1:
        hl, off = struct.unpack("<H", raw[8:10])[0], 10
    else:
        hl, off = struct.unpack("<I", raw[8:12])[0], 12
    hdr = ast.literal_eval(raw[off:off + hl].decode("latin1"))
    if hdr.get("fortran_order"):
        raise ValueError("npz: fortran_order")
    dt, shape, body = hdr["descr"], tuple(hdr["shape"]), raw[off + hl:]
    n = 1
    for s in shape:
        n *= s
    if dt[1:] in ("f4", "i4", "i1"):
        code = {"f4": "f", "i4": "i", "i1": "b"}[dt[1:]]
        if dt[0] == ">":
            raise ValueError("npz: big-endian")
        a = array(code)
        a.frombytes(body[:n * a.itemsize])
        return dt, shape, a
    if dt[1] == "U":
        w = int(dt[2:])
        return dt, shape, body[:4 * w].decode("utf-32-le").rstrip("\0")
    raise ValueError(f"npz: type {dt}")


def load(path):
    """npz -> W: cfg (d, L, H), vocab, enc, F, n_emb, n_cat, blob (float32 array in order(L))."""
    # a broken file raises ValueError (RLShop then uses helper_shop); a missing file FileNotFoundError from open.
    # zipfile on damaged bytes: zlib.error (deflate stream), EOFError (wrong sizes), RuntimeError (encryption bit) and
    # its subclass NotImplementedError (zip version, compression method)
    try:
        with zipfile.ZipFile(io.BytesIO(nn_move.read_net(path))) as z:
            arr = {n[:-4]: _npy(z.read(n)) for n in z.namelist() if n.endswith(".npy")}
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, KeyError, struct.error, SyntaxError,
            UnicodeDecodeError) as e:
        raise ValueError(f"{path}: {e!r}") from e
    d, L, H = (int(x) for x in arr["cfg"][2])
    W = {"cfg": (d, L, H), "vocab": json.loads(arr["vocab"][2]), "enc": int(arr["enc"][2][0]) if "enc" in arr else 1}
    blob, shapes = array("f"), {}
    for k in order(L):
        if k + ".q" in arr:
            _, shape, q = arr[k + ".q"]
            s = arr[k + ".s"][2]
            cols = shape[1] if len(shape) == 2 else 1
            vals = array("f", [q[i] * s[i // cols] for i in range(len(q))])
        else:
            _, shape, vals = arr[k]
        shapes[k] = shape
        blob.extend(vals)
    W["F"], W["n_emb"], W["n_cat"] = shapes["inp.weight"][1], shapes["emb.weight"][0], shapes["cat.weight"][0]
    W["blob"] = blob
    return W


class Kernel:
    def __init__(self, lib=None):
        lib = lib or nn_move.default_lib()
        try:
            self.lib = C.CDLL(lib)
        except OSError as e:
            raise nn_move.net_error(e, lib, "unusable" if os.path.isfile(lib) else "missing")
        self.lib.mls_forward.restype = C.c_int
        self.lib.mls_blob_len.restype = C.c_int
        self._lg = (C.c_float * E.A)()


_K = None


def kernel():
    """The library, loaded once per process; OSError without it."""
    global _K
    if _K is None:
        _K = Kernel()
    return _K


def forward(W, cat, ids, X, tm):
    """One state (lists from shop_encode.encode) -> (16 logits, None); like shop_model.forward without the offer values."""
    lib = kernel().lib
    d, L, H = W["cfg"]
    if "_wp" not in W:
        n = lib.mls_blob_len(d, L, W["F"], W["n_emb"], W["n_cat"])
        if n != len(W["blob"]):
            raise ValueError(f"nn_shop: weight buffer {len(W['blob'])} instead of {n}")
        W["_wp"] = (C.c_float * n).from_buffer(W["blob"])
    T = len(cat)
    f = array("f")
    for row in X:
        f.extend(row)
    c, i, t = array("i", cat), array("i", ids), array("i", tm)
    rc = lib.mls_forward(W["_wp"], d, L, H, W["F"], W["n_emb"], W["n_cat"], T, (C.c_int32 * T).from_buffer(c),
                         (C.c_int32 * T).from_buffer(i), (C.c_float * len(f)).from_buffer(f),
                         (C.c_int32 * T).from_buffer(t), _K._lg)
    if rc != 0:
        raise ValueError(f"mls_forward: code {rc}")
    return list(_K._lg), None
