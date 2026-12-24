"""ml move model through the brobot_nn C kernel (native/nn) without numpy: for Brobot.exe in the native game and RL actors.

Mlkc(lib, weights): the brobot_nn.dll or brobot_nn.so library (ctypes) and weights: a .nn file (npz_to_nn / native/nn/nn_tool.py
export) or an .npz from mlmodel.save / train_rl --export (int8 quantization on load, needs numpy; this is how RL actors
play without a separate conversion step). Weights go to the kernel as a buffer (the kernel makes a copy), so a path with
non-ASCII characters never reaches fopen in C. forward(feat, cat, typ) takes the lists from encode.encode and returns
9 logits (list of float), forward_v also the value V (v head, version 2 file). The kernel has global state: one model
per process.

.nn format (layout described in nn_move.c, mlk_load_mem): version 2 = version 1 + v head f32 [d] after bf. Layer matrices
int8 with a per-column scale amax/127 (np.round) as in mlmodel.save(fmt="int8"); embeddings, pi and v in float32, taken
from an fp32 file without quantization (older .nn files have them quantized and still load).
"""
import ctypes as C
import os
import platform
import struct
import sys
from array import array
from itertools import chain

ARM = platform.machine().lower() in ("arm64", "aarch64")
PATHS = {2: "neon-dotprod", 1: "neon", 0: "scalar"} if ARM else {2: "avxvnni", 1: "avx2", 0: "scalar"}
LOAD_ERR = {-1: "bad header", -2: "bad version or dimensions", -3: "bad file size", -4: "out of memory"}
VERSION = 2


def bundle_dir():
    """Directory of bundled files in a PyInstaller package (sys._MEIPASS) or the directory of this module."""
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def default_lib():
    return os.environ.get("BROBOT_NN_LIB") or os.path.join(bundle_dir(), "brobot_nn.dll" if os.name == "nt" else "brobot_nn.so")


def default_weights():
    return os.environ.get("BROBOT_NN_WEIGHTS") or os.path.join(bundle_dir(), "move.nn")


RL_FILE = "move_rl.nn"


def rl_weights():
    """Weights of the rl policy: move_rl.nn next to Brobot.exe (directory of sys.executable in a PyInstaller package),
    outside the exe next to this module; BROBOT_NN_RL_WEIGHTS takes precedence. The file can be replaced without rebuilding
    the exe."""
    if os.environ.get("BROBOT_NN_RL_WEIGHTS"):
        return os.environ["BROBOT_NN_RL_WEIGHTS"]
    d = os.path.dirname(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(d, RL_FILE)


# embeddings, pi and v: float math in the kernel, so from an fp32 file they go in without quantization (KL vs fp32
# 0.0059 -> 0.0003 with 15-bit activations); from an int8 file (mlmodel.save fmt="int8") after dequantization
FLOAT_KEYS = ("inp", "cat", "typ", "pi", "v")


def fl(x):
    """float32 array from an int8_weights entry: (q, s) dequantized, or float unchanged."""
    import numpy as np
    return x[0].astype(np.float32) * x[1] if isinstance(x, tuple) else np.asarray(x, np.float32)


def int8_weights(path):
    """{name: (q int8 [K][N], s float32 [N])} for layer matrices and {name: float32} for the rest (embeddings, pi and v
    from an fp32 file without quantization); layer matrices as in mlmodel.save int8."""
    import numpy as np
    z = np.load(path)
    fmt = str(z["fmt"]) if "fmt" in z.files else "fp32"
    out = {"cfg": np.asarray(z["cfg"])}
    for k in z.files:
        if k in ("cfg", "fmt") or k.endswith((".s", ".shape")):
            continue
        if k.endswith(".q"):
            n = k[:-2]
            if fmt != "int8":
                raise ValueError(f"{path}: format {fmt}, brobot_nn takes fp32 or int8")
            out[n] = (z[k].reshape(tuple(z[n + ".shape"])).astype(np.int8), z[n + ".s"].astype(np.float32))
            continue
        v = z[k].astype(np.float32)
        if v.ndim == 2 and k not in FLOAT_KEYS:
            s = np.abs(v).max(axis=0) / 127
            s[s == 0] = 1.0
            out[k] = (np.clip(np.round(v / s), -127, 127).astype(np.int8), s.astype(np.float32))
        else:
            out[k] = v
    return out


def npz_to_nn(path):
    """.npz weights (fp32 or int8) as the bytes of a version 2 .nn file (with the v head)."""
    import numpy as np
    W = int8_weights(path)
    d, L, H = (int(x) for x in W["cfg"])
    deq = [fl(W[k]) for k in ("inp", "cat", "typ", "pi")]
    F, nc, nt = deq[0].shape[0], deq[1].shape[0], deq[2].shape[0]
    arrs = deq + [W["gf"], W["bf"], fl(W["v"]).reshape(d)]
    for l in range(L):
        for k in ("qkv", "o", "m1", "m2"):
            q, s = W[f"{k}{l}"]
            arrs += [np.ascontiguousarray(q.T, dtype=np.int8), s]
        arrs += [W[f"{k}{l}"] for k in ("g1", "b1", "g2", "b2")]
    buf = bytearray(b"MLK2" + struct.pack("<7i", VERSION, d, L, H, F, nc, nt))
    for a in arrs:
        buf += b"\0" * (-len(buf) % 64)
        a = np.ascontiguousarray(a)
        buf += a.astype(np.int8 if a.dtype == np.int8 else np.float32).tobytes()
    return bytes(buf)


def export_bin(model, out):
    """npz -> .nn file atomically (write to out.tmp and os.replace), returns a description."""
    raw = npz_to_nn(model)
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(raw)
    os.replace(tmp, out)
    d, L, H, F = struct.unpack("<4i", raw[8:24])
    return {"out": out, "bytes": len(raw), "version": VERSION, "d": d, "L": L, "H": H, "F": F}


class Mlkc:
    def __init__(self, lib=None, weights=None):
        self.lib_path, self.weights_path = lib or default_lib(), weights or default_weights()
        for f in (self.lib_path, self.weights_path):
            if not os.path.isfile(f):
                raise FileNotFoundError(f"nn_move: missing {f} (the CPU player needs the network kernel brobot_nn and, "
                                        f"for --policy rl, move_rl.nn in its program directory; outside the release "
                                        f"package BROBOT_NN_LIB and BROBOT_NN_WEIGHTS or --model)")
        self.lib = C.CDLL(self.lib_path)
        self.lib.mlk_load_mem.restype = C.c_int
        self.lib.mlk_load_mem.argtypes = [C.c_char_p, C.c_size_t]
        self.lib.mlk_forward_v.restype = C.c_int
        if self.weights_path.endswith(".npz"):
            raw = npz_to_nn(self.weights_path)
        else:
            with open(self.weights_path, "rb") as fh:
                raw = fh.read()
        rc = self.lib.mlk_load_mem(raw, len(raw))
        if rc != 0:
            raise ValueError(f"{self.weights_path}: {LOAD_ERR.get(rc, rc)}")
        dims = (C.c_int32 * 6)()
        self.lib.mlk_dims(dims)
        self.d, self.L, self.H, self.F, self.n_cat, self.n_typ = list(dims)
        self.has_value = bool(self.lib.mlk_has_value())
        # BROBOT_NN_FORCE_PATH (tests, timing): 1 = AVX2 without VNNI (as on the Steam Deck CPU), 0 = scalar; a path
        # the CPU lacks cannot be forced (mlk_force). The path is shared by the library in the process, so the RL shop
        # (nn_shop loads the same file) follows it. Without the variable the kernel picks the best path.
        if os.environ.get("BROBOT_NN_FORCE_PATH", "") != "":
            self.lib.mlk_force(int(os.environ["BROBOT_NN_FORCE_PATH"]))
        self.path = PATHS.get(self.lib.mlk_path(), "?")
        self._lg, self._v = (C.c_float * 9)(), C.c_float(0.0)

    def forward_v(self, feat, cat, typ):
        """(9 logits, value V); V = 0.0 for a file without the v head (version 1)."""
        n = len(feat)
        if n == 0 or len(feat[0]) != self.F:
            raise ValueError(f"nn_move: {n} tokens with {len(feat[0]) if n else 0} features, model has F={self.F}")
        f = array("f", chain.from_iterable(feat))  # the same float32 as extend row by row
        c, t = array("i", cat), array("i", typ)
        fp = (C.c_float * len(f)).from_buffer(f)
        cp = (C.c_int32 * n).from_buffer(c)
        tp = (C.c_int32 * n).from_buffer(t)
        if self.lib.mlk_forward_v(fp, cp, tp, n, self._lg, C.byref(self._v)) != 0:
            raise ValueError(f"mlk_forward: {n} tokens")
        return list(self._lg), float(self._v.value)

    def forward(self, feat, cat, typ):
        return self.forward_v(feat, cat, typ)[0]


if __name__ == "__main__":
    import json
    if len(sys.argv) != 4 or sys.argv[1] != "export":
        raise SystemExit("usage: python3 nn_move.py export WEIGHTS.npz OUTPUT.nn")
    print(json.dumps(export_bin(sys.argv[2], sys.argv[3])))
