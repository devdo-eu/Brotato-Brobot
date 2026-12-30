"""ml move model through the brobot_nn C kernel (native/nn) without numpy: for Brobot.exe in the native game and RL actors.

Mlkc(lib, weights): the brobot_nn.dll or brobot_nn.so library (ctypes) and weights: a .nn file (npz_to_nn / native/nn/nn_tool.py
export) or an .npz from mlmodel.save / train_rl --export (int8 quantization on load, needs numpy; this is how RL actors
play without a separate conversion step). Weights go to the kernel as a buffer (the kernel makes a copy), so a path with
non-ASCII characters never reaches fopen in C. forward(feat, cat, typ) takes the lists from encode.encode and returns
9 logits (list of float), forward_v also the value V (v head, version 2 file). The kernel has global state: one model
per process.

.nn format (layout described in nn_move.c, mlk_load_mem): version 2 = version 1 + v head f32 [d] after bf. Layer matrices
int8 with a per-column scale amax/127 (np.round) as in mlmodel.save(fmt="int8"); embeddings, pi and v in float32, taken
from an fp32 file without quantization (older .nn files have them quantized and still load). Version 3 = version 2 with
int32 flags at offset 32, bit 0 = the net was trained for 8-bit activations: the kernel sets them on load (Mlkc.abits),
so the caller does not set mlk_abits. Version 4 = version 3 with int32 full at offset 36: only the first full layers are
computed for all tokens, the later ones only for the player token (Mlkc.full; without it L - 1). The kernel also loads the packed "MLK3" files (weights in 2
bits or base 3, embeddings f16/i8, about 0.75 MB zipped for -1/0/1 weights) and expands them in memory. A file newer
than the kernel (unknown version, flags or codes) gives a load error with its reason.
"""
import ctypes as C
import hashlib
import os
import re
import struct
import sys
from array import array
from itertools import chain

# without the platform module: the Python of the Windows package (python313.zip) does not have it
ARM = (os.uname().machine if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITEW6432")
       or os.environ.get("PROCESSOR_ARCHITECTURE", "")).lower() in ("arm64", "aarch64")
PATHS = {2: "neon-dotprod", 1: "neon", 0: "scalar"} if ARM else {2: "avxvnni", 1: "avx2", 0: "scalar"}
LOAD_ERR = {-1: "bad header", -2: "bad version or dimensions", -3: "bad file size", -4: "out of memory",
            -5: "unknown flags or packed format codes (file newer than this kernel?)"}
VERSION = 2
# functions of the kernel Mlkc cannot do without; mlk_state_move and mlk_state_types are optional (has_text)
NEEDED = ("mlk_load_mem", "mlk_forward_v", "mlk_dims", "mlk_full", "mlk_has_value", "mlk_abits", "mlk_force", "mlk_path")


def bundle_dir():
    """Directory of bundled files in a PyInstaller package (sys._MEIPASS) or the directory of this module."""
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def default_lib():
    return os.environ.get("BROBOT_NN_LIB") or os.path.join(bundle_dir(), "brobot_nn.dll" if os.name == "nt" else "brobot_nn.so")


def default_weights():
    return os.environ.get("BROBOT_NN_WEIGHTS") or os.path.join(bundle_dir(), "move.nn")


RL_FILE = "move_rl.nn"
SUMS_FILE = "nets.sha256"  # sha256 of the net files in the same directory, written by package_release.sh


def rl_weights():
    """Weights of the rl policy: move_rl.nn next to Brobot.exe (directory of sys.executable in a PyInstaller package),
    outside the exe next to this module; BROBOT_NN_RL_WEIGHTS takes precedence. The file can be replaced without rebuilding
    the exe."""
    if os.environ.get("BROBOT_NN_RL_WEIGHTS"):
        return os.environ["BROBOT_NN_RL_WEIGHTS"]
    d = os.path.dirname(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(d, RL_FILE)


def net_error(e, path, why):
    """e with .net = (file name, why): what RLMove and RLShop tell the player; why: missing, damaged or unusable."""
    e.net = (os.path.basename(path), why)
    return e


def net_sums(d):
    """{file name: sha256} from nets.sha256 in directory d; {} without the file. Lines that are not "<sha256>  <file>" are
    skipped, so a damaged list turns the check off instead of refusing good nets."""
    try:
        with open(os.path.join(d, SUMS_FILE), encoding="utf-8", errors="replace") as fh:
            m = [re.fullmatch(r"([0-9a-f]{64}) [ *](\S+)", x.strip()) for x in fh]
    except OSError:
        return {}
    return {x[2]: x[1] for x in m if x}


def read_net(path):
    """Bytes of a net file. With a line for it in nets.sha256 next to the file the content must match, otherwise
    ValueError; a file without a line (a net swapped by hand: remove its line) is taken as it is."""
    with open(path, "rb") as fh:
        raw = fh.read()
    want = net_sums(os.path.dirname(os.path.abspath(path))).get(os.path.basename(path))
    if want and hashlib.sha256(raw).hexdigest() != want:
        raise net_error(ValueError(f"{path}: {len(raw)} bytes, sha256 differs from {SUMS_FILE}"), path, "damaged")
    return raw


def check_nets(d):
    """One log line about every net file listed in nets.sha256 in directory d (the player process at its start)."""
    sums, bad = net_sums(d), []
    for f in sorted(sums):
        try:
            read_net(os.path.join(d, f))
        except (OSError, ValueError) as e:
            bad.append(f"{f} {'missing' if isinstance(e, FileNotFoundError) else 'damaged'}")
    return f"net files: {', '.join(bad) or 'ok'} ({len(sums)} in {SUMS_FILE})" if sums else f"net files: no {SUMS_FILE}"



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


def npz_to_nn(path, abits=15):
    """.npz weights (fp32 or int8) as the bytes of a version 2 .nn file (with the v head); abits=8: version 3 with flag
    bit 0 (8-bit activations); a fourth number in cfg (full: layers computed for all tokens, 0..L-1, the later ones only
    for the player token): version 4. The arrays are the same in every version."""
    import numpy as np
    W = int8_weights(path)
    d, L, H, *full = (int(x) for x in W["cfg"])
    if full and (len(full) > 1 or not 0 <= full[0] < L):
        raise ValueError(f"{path}: cfg {[int(x) for x in W['cfg']]}: full layers must be 0..{L - 1}")
    deq = [fl(W[k]) for k in ("inp", "cat", "typ", "pi")]
    F, nc, nt = deq[0].shape[0], deq[1].shape[0], deq[2].shape[0]
    arrs = deq + [W["gf"], W["bf"], fl(W["v"]).reshape(d)]
    for l in range(L):
        for k in ("qkv", "o", "m1", "m2"):
            q, s = W[f"{k}{l}"]
            arrs += [np.ascontiguousarray(q.T, dtype=np.int8), s]
        arrs += [W[f"{k}{l}"] for k in ("g1", "b1", "g2", "b2")]
    if abits not in (8, 15):
        raise ValueError(f"abits {abits}: 8 or 15")
    ver = 4 if full else 3 if abits == 8 else VERSION
    buf = bytearray(b"MLK2" + struct.pack("<7i", ver, d, L, H, F, nc, nt))
    if ver >= 3:
        buf += struct.pack("<2i", int(abits == 8), full[0] if full else 0)
    for a in arrs:
        buf += b"\0" * (-len(buf) % 64)
        a = np.ascontiguousarray(a)
        buf += a.astype(np.int8 if a.dtype == np.int8 else np.float32).tobytes()
    return bytes(buf)


def export_bin(model, out, abits=15):
    """npz -> .nn file atomically (write to out.tmp and os.replace), returns a description; abits=8 writes version 3
    with the 8-bit activation flag."""
    raw = npz_to_nn(model, abits)
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(raw)
    os.replace(tmp, out)
    d, L, H, F = struct.unpack("<4i", raw[8:24])
    return {"out": out, "bytes": len(raw), "version": struct.unpack("<i", raw[4:8])[0], "abits": abits, "d": d, "L": L,
            "H": H, "F": F, "full": struct.unpack("<i", raw[36:40])[0] if raw[4] == 4 else L - 1}


class Mlkc:
    def __init__(self, lib=None, weights=None, check=None):
        """check(F, n_cat, n_typ) runs on the file header before the kernel loads the weights. The kernel holds one net per
        process, so when check raises, the net loaded before (e.g. the base map net while a zone net is tried) plays on."""
        self.lib_path, self.weights_path = lib or default_lib(), weights or default_weights()
        for f in (self.lib_path, self.weights_path):
            if not os.path.isfile(f):
                raise net_error(FileNotFoundError(
                    f"nn_move: missing {f} (the CPU player needs the network kernel brobot_nn and, for --policy rl, "
                    f"move_rl.nn in its program directory; outside the release package BROBOT_NN_LIB and "
                    f"BROBOT_NN_WEIGHTS or --model)"), f, "missing")
        try:
            self.lib = C.CDLL(self.lib_path)
        except OSError as e:
            raise net_error(e, self.lib_path, "unusable")
        lack = [f for f in NEEDED if not hasattr(self.lib, f)]
        if lack:  # a library left from an older release: OSError as for a broken one, so the caller plays without the net
            raise net_error(OSError(f"nn_move: {self.lib_path} has no {', '.join(lack)} (library older than this program?)"),
                            self.lib_path, "unusable")
        self.lib.mlk_load_mem.restype = C.c_int
        self.lib.mlk_load_mem.argtypes = [C.c_char_p, C.c_size_t]
        self.lib.mlk_forward_v.restype = C.c_int
        if self.weights_path.endswith(".npz"):
            raw = npz_to_nn(self.weights_path)
        else:
            raw = read_net(self.weights_path)
        if check and raw[:4] in (b"MLK2", b"MLK3") and len(raw) >= 32:  # any other file is rejected by the kernel
            check(*struct.unpack("<3i", raw[20:32]))
        rc = self.lib.mlk_load_mem(raw, len(raw))
        if rc != 0:
            raise ValueError(f"{self.weights_path}: {LOAD_ERR.get(rc, rc)}")
        dims = (C.c_int32 * 6)()
        self.lib.mlk_dims(dims)
        self.d, self.L, self.H, self.F, self.n_cat, self.n_typ = list(dims)
        self.full = int(self.lib.mlk_full())  # layers computed for all tokens (version 4 file), else L - 1
        self.has_value = bool(self.lib.mlk_has_value())
        # activation bits: 15, or 8 from flag bit 0 of a version 3 .nn file / version 2 MLK3 file (set by the kernel on
        # load); mlk_abits with another value only reads
        self.abits = int(self.lib.mlk_abits(0))
        # BROBOT_NN_FORCE_PATH (tests, timing): 1 = AVX2 without VNNI (as on the Steam Deck CPU), 0 = scalar; a path
        # the CPU lacks cannot be forced (mlk_force). The path is shared by the library in the process, so the RL shop
        # (nn_shop loads the same file) follows it. Without the variable the kernel picks the best path.
        if os.environ.get("BROBOT_NN_FORCE_PATH", "") != "":
            self.lib.mlk_force(int(os.environ["BROBOT_NN_FORCE_PATH"]))
        self.path = PATHS.get(self.lib.mlk_path(), "?")
        if ARM and self.abits == 8:  # the NEON products take 15-bit activations; an 8-bit net runs the portable C code
            self.path = PATHS[0]
        self._lg, self._v = (C.c_float * 9)(), C.c_float(0.0)
        # nn_state.c: state text -> direction without Python objects; None with a library built before it existed
        self._text = getattr(self.lib, "mlk_state_move", None)
        self.has_text = self._text is not None
        if self.has_text:
            self._text.restype = C.c_int
            self._text.argtypes = [C.c_char_p, C.c_size_t, C.c_int, C.c_int, C.c_double, C.c_void_p, C.c_void_p, C.c_void_p]
            self._info = (C.c_int32 * 2)()
            import encode
            if self.F == encode.F_BASE + encode.F_FULL:  # the full layout has its own type rows; the kernel gets them from here
                self._types = getattr(self.lib, "mlk_state_types", None)
                names = encode.type_rows.NAMES
                self.has_text = self._types is not None and self._types("\n".join(names).encode()) == len(names)

    def move_text(self, raw, prev_dir, threat_r, fruit=None):
        """Text of a move message (bytes) -> (direction, wave, number of allies or None), the same direction as argmax over
        forward(*encode.encode(view, prev_dir, far_from_view=True, far_max=48)) with the views of run.py. None when the state
        must go through Python: a meca fruit to eat (fruit = radius, lowest and highest evolution value, the rule of
        policies.RLMove._fruit_goal), a text the kernel does not take, an old library."""
        if not self.has_text:
            return None
        fr = (C.c_double * 3)(*fruit) if fruit else None
        d = self._text(raw, len(raw), prev_dir, self.F, threat_r, fr, self._lg, self._info)
        if d < 0:
            return None
        return d, self._info[0], self._info[1] if self._info[1] >= 0 else None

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
    if len(sys.argv) not in (4, 5) or sys.argv[1] != "export":
        raise SystemExit("usage: python3 nn_move.py export WEIGHTS.npz OUTPUT.nn [8]")
    print(json.dumps(export_bin(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 15)))
