"""Loads the brobot_nn kernel (.so or .dll) through ctypes and the move model weights from an .npz.

NNRef(lib, model): model in the mlmodel.save format (fp32 or int8); fp32 is quantized on load the same way as
mlmodel.save(fmt="int8") (per-column scale amax/127), so the results match those from the int8 file. The object keeps
the weight arrays (the kernel gets pointers). forward(feat, cat, typ) takes the encode.encode output and returns 9 logits.
path / force(p): the kernel's product path (2 AVX-VNNI, 1 AVX2, 0 scalar; on arm64 2 NEON sdot, 1 NEON; force(-1) selects
automatically).
The kernel has global state: one model per process.
export_bin / python3 nn_tool.py export WEIGHTS.npz OUTPUT.nn [8]: version 2 .nn weight file (with the v head), with 8 a version 3
file flagged for 8-bit activations; code in harness/nn_move.py.
"""
import ctypes as C
import os
import sys

import numpy as np

# quantization and .nn writing live in harness/nn_move.py (one source for RL actors, Brobot.exe and tests)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "harness"))
from nn_move import PATHS, export_bin, fl, int8_weights  # noqa: E402,F401

_fp, _i8, _i32 = C.POINTER(C.c_float), C.POINTER(C.c_int8), C.POINTER(C.c_int32)


def _p(a, t):
    return a.ctypes.data_as(t)


class NNRef:
    def __init__(self, lib, model):
        self.lib = C.CDLL(lib)
        self.lib.mlk_forward.restype = C.c_int
        W = int8_weights(model)
        d, L, H = (int(x) for x in W["cfg"])
        self.d, self.L, self.H = d, L, H
        keep = self._keep = []

        def f32(a):
            a = np.ascontiguousarray(a, dtype=np.float32)
            keep.append(a)
            return _p(a, _fp)

        def deq(k):  # embeddings and pi in float (from an fp32 file without quantization, as in nn_move.npz_to_nn)
            a = fl(W[k])
            return f32(a), a.shape[0]

        def qT(k):
            q, s = W[k]
            qt = np.ascontiguousarray(q.T, dtype=np.int8)
            keep.append(qt)
            return _p(qt, _i8), f32(s)

        (inp, F), (cat, ncat), (typ, ntyp), (pi, _) = deq("inp"), deq("cat"), deq("typ"), deq("pi")
        self.F = F
        self.lib.mlk_set(d, L, H, F, ncat, ntyp, inp, cat, typ, pi, f32(W["gf"]), f32(W["bf"]))
        for l in range(L):
            args = []
            for k in ("qkv", "o", "m1", "m2"):
                args.extend(qT(f"{k}{l}"))
            args += [f32(W[f"{k}{l}"]) for k in ("g1", "b1", "g2", "b2")]
            self.lib.mlk_set_layer(l, *args)
        self._lg = np.zeros(9, np.float32)
        self.lib.mlk_abits.restype = C.c_int

    def abits(self, b=0):
        """kernel activation bits: 15 (default) or 8; 0 only reads"""
        return int(self.lib.mlk_abits(int(b)))

    @property
    def path(self):
        return int(self.lib.mlk_path())

    def force(self, p):
        return int(self.lib.mlk_force(int(p)))

    def forward(self, feat, cat, typ):
        f = np.ascontiguousarray(np.asarray(feat, dtype=np.float32).reshape(-1, self.F))
        c = np.ascontiguousarray(np.asarray(cat, dtype=np.int32))
        t = np.ascontiguousarray(np.asarray(typ, dtype=np.int32))
        if self.lib.mlk_forward(_p(f, _fp), _p(c, _i32), _p(t, _i32), len(f), _p(self._lg, _fp)) != 0:
            raise ValueError(f"mlk_forward: {len(f)} tokens")
        return self._lg.copy()


if __name__ == "__main__":
    import json
    import sys
    if len(sys.argv) not in (4, 5) or sys.argv[1] != "export":
        raise SystemExit("usage: python3 nn_tool.py export WEIGHTS.npz OUTPUT.nn [8]")
    print(json.dumps(export_bin(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 15)))
