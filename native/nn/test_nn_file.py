"""Test of the .nn file versions and the packed MLK3 file in the brobot_nn kernel, without numpy (any Python 3 with ctypes,
also the Python of the Windows package under Wine with brobot_nn.dll):

  python3 test_nn_file.py --lib brobot_nn.so --nn move.nn [--mlk3 move.mlk3 --mlk3-nn move_expanded.nn]

--nn: a version 2 file. Checks: a version 3 copy with flag bit 0 sets 8-bit activations on load (Mlkc.abits 8) and gives
the logits and V of the version 2 file with mlk_abits(8) on every path, bit for bit (random inputs); a version 2 file
loaded after it goes back to 15 bits; a version 3 copy without the flag gives 15 bits; unknown flags (-5), version 4 (-2)
and a cut file (-3) are rejected and Mlkc names the reason. --mlk3: the kernel expands the packed file to the bytes of
--mlk3-nn (unpack() in runs/ternary_00/src/warianty.py) and loads it; a copy with version 2 and flag byte 37 = 1 gives
8-bit activations; an unknown packing code, a bit width other than 8 (int8), 2 or 4 (bits) and 2 (base 3), a 2-bit
code 3 (-5) and a cut file (-3) are rejected. Exit code 0 when everything holds.
"""
import argparse
import ctypes as C
import json
import os
import random
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "harness"))
import nn_move  # noqa: E402


def lib_open(path):
    lib = C.CDLL(path)
    lib.mlk_load_mem.argtypes = [C.c_char_p, C.c_size_t]
    lib.mlk_expand.argtypes = [C.c_char_p, C.c_size_t, C.c_void_p, C.c_size_t]
    lib.mlk_expand.restype = C.c_int64
    return lib


def inputs(k, n, rnd):
    feat = [[0.0 if rnd.random() < 0.5 else rnd.gauss(0, 1) for _ in range(k.F)] for _ in range(n)]
    return feat, [rnd.randrange(k.n_cat) for _ in range(n)], [rnd.randrange(k.n_typ) for _ in range(n)]


def outputs(k, cases):
    res = {}
    for p in (2, 1, 0):
        if k.lib.mlk_force(p) == p:
            res[p] = [k.forward_v(*e) for e in cases]
    k.lib.mlk_force(-1)
    return res


def load_file(lib_path, raw, tmp):
    with open(tmp, "wb") as fh:
        fh.write(raw)
    return nn_move.Mlkc(lib_path, tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--nn", required=True)
    ap.add_argument("--mlk3")
    ap.add_argument("--mlk3-nn")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    lib = lib_open(a.lib)
    raw = open(a.nn, "rb").read()
    assert raw[:4] == b"MLK2" and struct.unpack_from("<i", raw, 4)[0] == 2 and not any(raw[32:64]), "--nn: version 2"
    v3 = bytearray(raw)
    struct.pack_into("<i", v3, 4, 3)
    struct.pack_into("<i", v3, 32, 1)
    res, ok = {}, True
    tmp = os.path.join(tempfile.mkdtemp(), "t.nn")
    k2 = nn_move.Mlkc(a.lib, a.nn)
    rnd = random.Random(7)
    cases = [inputs(k2, n, rnd) for n in [1, 2, 3, 4, 5, 8, 9, 17, 33, 64] * (a.n // 10)]
    k2.lib.mlk_abits(8)
    ref8 = outputs(k2, cases)
    k2.lib.mlk_abits(15)
    ref15 = outputs(k2, cases)
    k3 = load_file(a.lib, bytes(v3), tmp)
    res["v3_abits"] = k3.abits
    got = outputs(k3, cases)
    res["v3_diff_vs_v2_abits8"] = {nn_move.PATHS[p]: sum(x != y for x, y in zip(got[p], ref8[p])) for p in got}
    ok = ok and k3.abits == 8 and all(v == 0 for v in res["v3_diff_vs_v2_abits8"].values())
    k2b = nn_move.Mlkc(a.lib, a.nn)
    res["v2_after_v3_abits"] = k2b.abits
    got = outputs(k2b, cases)
    ok = ok and k2b.abits == 15 and all(got[p] == ref15[p] for p in got)
    v3n = bytearray(v3)
    struct.pack_into("<i", v3n, 32, 0)
    res["v3_noflag_abits"] = load_file(a.lib, bytes(v3n), tmp).abits
    ok = ok and res["v3_noflag_abits"] == 15
    bad = {"flags": bytearray(v3), "version": bytearray(v3), "cut": bytes(v3[:-1])}
    struct.pack_into("<i", bad["flags"], 32, 2)
    struct.pack_into("<i", bad["version"], 4, 4)
    for name, want in (("flags", -5), ("version", -2), ("cut", -3)):
        b = bytes(bad[name])
        rc = lib.mlk_load_mem(b, len(b))
        try:
            load_file(a.lib, b, tmp)
            msg = None
        except ValueError as e:
            msg = str(e).split(": ", 1)[-1]
        res[f"bad_{name}"] = [rc, msg]
        ok = ok and rc == want and msg == nn_move.LOAD_ERR[want]
    if a.mlk3:
        p3 = open(a.mlk3, "rb").read()
        want = open(a.mlk3_nn, "rb").read()
        n = lib.mlk_expand(p3, len(p3), None, 0)
        buf = C.create_string_buffer(max(n, 1))
        lib.mlk_expand(p3, len(p3), buf, n)
        res["mlk3_expand"] = "identical" if n == len(want) and buf.raw[:n] == want else f"differs ({n})"
        k = load_file(a.lib, p3, tmp)
        res["mlk3_abits"] = k.abits
        q = bytearray(p3)
        struct.pack_into("<i", q, 4, 2)
        q[37] = 1
        k8 = load_file(a.lib, bytes(q), tmp)
        res["mlk3_v2_flag_abits"] = k8.abits
        ok = ok and res["mlk3_expand"] == "identical" and k.abits == 15 and k8.abits == 8
        hdr = lambda wp, wb: p3[:34] + bytes([wp, wb]) + p3[36:]  # noqa: E731
        bad = [("code", p3[:34] + b"\x07" + p3[35:], -5), ("cut", p3[:-5], -3)]
        # bit widths other than those warianty.py writes (8 int8, 2 or 4 bits, 2 base 3): -5, no shift by a bad width
        bad += [(f"wp{wp}_wb{wb}", hdr(wp, wb), -5) for wp, wb in ((0, 0), (0, 2), (1, 0), (1, 1), (1, 3), (1, 8), (1, 33),
                                                                  (1, 255), (2, 0), (2, 4))]
        if p3[34] == 1 and p3[35] == 2:
            # a 2-bit code 3 (outside -1..1) in the last m2 matrix: before its scales, the four LayerNorm vectors
            d = struct.unpack_from("<i", p3, 8)[0]
            i = len(p3) - 4 * d - 16 * d - 100
            bad.append(("code3", p3[:i] + b"\xff" + p3[i + 1:], -5))
        for name, b, want_rc in bad:
            rc = lib.mlk_load_mem(b, len(b))
            res[f"mlk3_bad_{name}"] = rc
            ok = ok and rc == want_rc
    res["ok"] = ok
    print(json.dumps(res))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
