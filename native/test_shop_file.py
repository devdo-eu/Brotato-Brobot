"""RL shop with a damaged weights file: python3 native/test_shop_file.py SHOP_RL.npz [COPIES] (no numpy, no game data).

policies.RLShop must never raise on a damaged shop_rl.npz: an exception ends the CPU player program, the bridge starts
it again and the CPU stands still for the whole run. Copies of SHOP_RL.npz (default 1500) with one random byte changed, a
zeroed 4 KB block or a cut end, and copies with fields of the zip headers changed on purpose, are loaded one by one; each
must give the shop model or helper_shop with a log line. The untouched file must give the shop model. Exit code 0 when
all of this holds, 1 otherwise.
"""
import contextlib
import io
import os
import random
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import policies  # noqa: E402


def random_damage(raw, r):
    b = bytearray(raw)
    k = r.randrange(6)
    if k == 0:
        return bytes(b[:r.randrange(len(b))])
    if k == 1:
        a = r.randrange(len(b))
        b[a:a + 4096] = bytes(len(b[a:a + 4096]))
    else:
        b[r.randrange(len(b))] = r.randrange(256)
    return bytes(b)


def header_damage(raw):
    """Every byte of the central directory (the zip file list at the end) and of the first local header, set to 3 values."""
    n, start = struct.unpack_from("<H", raw, raw.rfind(b"PK\x05\x06") + 10)[0], raw.find(b"PK\x01\x02")
    assert n and start > 0
    for i in list(range(30)) + list(range(start, len(raw))):
        for v in (raw[i] ^ 1, raw[i] ^ 255, 200):
            b = bytearray(raw)
            b[i] = v
            yield bytes(b)


def main():
    raw, copies = open(sys.argv[1], "rb").read(), int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    r, count, errors, silent = random.Random(1), {}, {}, 0
    with tempfile.TemporaryDirectory() as td:
        path = os.environ["MLSHOP_RL_WEIGHTS"] = os.path.join(td, "shop_rl.npz")

        def load(b):
            with open(path, "wb") as fh:
                fh.write(b)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                use = policies.RLShop(0).use
            return use, out.getvalue()

        good = load(raw)[0]
        for kind, files in (("random", (random_damage(raw, r) for _ in range(copies))), ("headers", header_damage(raw))):
            for b in files:
                try:
                    use, log = load(b)
                except Exception as e:  # noqa: BLE001
                    use, log = "exception", ""
                    errors.setdefault(f"{type(e).__module__}.{type(e).__name__}", repr(e)[:120])
                silent += use == "helper_shop" and "shop model unavailable" not in log
                count[f"{kind} {use}"] = count.get(f"{kind} {use}", 0) + 1
    print({"good": good, "damaged": count, "exceptions": errors, "without_log_line": silent})
    return 0 if good == "ml" and not errors and not silent else 1


if __name__ == "__main__":
    sys.exit(main())
