"""Check of the slim Windows Python (native/python_keep.txt) with the packaged pythonw.exe, e.g. under Wine:

wine python/pythonw.exe test_slim_embed.py OUT.json KEEP_FILE APP_DIR

pythonw has no console, so the result goes to OUT.json: every kept module and every encodings codec imports, the
paths the bot uses work (sha256 without _hashlib, decimal, zip and gzip, sockets and select, ctypes with
brobot_nn.dll, temporary folders, a traceback without source files), and the modules that were left out are absent.
"""
import json
import os
import sys
import traceback


def main():
    out, keep_file, app = sys.argv[1], sys.argv[2], sys.argv[3]
    res = {"python": sys.version, "fail": [], "ok": []}

    def check(name, fn):
        try:
            v = fn()
            res["ok"].append(name if v is None else f"{name}: {v}")
        except BaseException:
            res["fail"].append(f"{name}: {traceback.format_exc(limit=3)}")

    mods, pkgs, drops = [], [], set()
    with open(keep_file, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].split()
            if len(line) == 2 and line[0] == "mod":
                mods.append(line[1])
            elif len(line) == 2 and line[0] == "pkg":
                pkgs.append(line[1])
            elif len(line) == 2 and line[0] == "drop":
                drops.add(line[1])
    import importlib
    bad = []
    for m in mods:
        try:
            importlib.import_module(m)
        except BaseException as e:
            bad.append(f"{m}: {type(e).__name__}: {e}")
    import zipfile
    zname = [p for p in sys.path if p.endswith(".zip")][0]
    with zipfile.ZipFile(zname) as z:
        for p in pkgs:
            for n in z.namelist():
                if n.startswith(p + "/") and n.endswith(".pyc"):
                    m = n[:-4].replace("/", ".")
                    if m.endswith(".__init__"):
                        m = m[:-9]
                    if m in drops:
                        bad.append(f"{m}: dropped but present in the zip")
                        continue
                    try:
                        importlib.import_module(m)
                    except BaseException as e:
                        bad.append(f"{m}: {type(e).__name__}: {e}")
    res["imports"] = len(mods)
    res["import_fail"] = bad

    import hashlib
    sha_abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    check("sha256", lambda: hashlib.sha256(b"abc").hexdigest() == sha_abc or 1 / 0)
    check("md5", lambda: hashlib.md5(b"abc").hexdigest() == "900150983cd24fb0d6963f7d28e17f72" or 1 / 0)
    check("_hashlib absent", lambda: "_hashlib" not in sys.modules or 1 / 0)
    import decimal
    import fractions
    import statistics
    check("decimal", lambda: str(decimal.Decimal("1.1") + decimal.Decimal("2.2")) == "3.3" or 1 / 0)
    check("statistics", lambda: (statistics.mean([1, 2, 4]), statistics.median([3, 1, 2]),
                                 str(fractions.Fraction(1, 3) * 3)))
    import gzip
    check("gzip", lambda: gzip.decompress(gzip.compress(b"x" * 1000)) == b"x" * 1000 or 1 / 0)
    import tempfile
    import shutil

    def tmp():
        d = tempfile.mkdtemp()
        p = os.path.join(d, "a.zip")
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("x.txt", "y" * 100)
        with zipfile.ZipFile(p) as z:
            ok = z.read("x.txt") == b"y" * 100
        shutil.rmtree(d)
        return ok or 1 / 0
    check("tempfile+zip", tmp)
    import socket
    import select

    def sock():
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        # connect with an address tuple, as the game does; getaddrinfo (create_connection) would need the idna codec
        c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        c.settimeout(5)
        c.connect(s.getsockname())
        a, _ = s.accept()
        c.sendall(b"hi\n")
        r, _, _ = select.select([a], [], [], 5)
        data = a.recv(10)
        for x in (a, c, s):
            x.close()
        return (bool(r) and data == b"hi\n") or 1 / 0
    check("socket+select", sock)
    sys.path[:0] = [os.path.join(app, "harness"), os.path.join(app, "native")]
    import ctypes
    check("ctypes brobot_nn.dll", lambda: ctypes.CDLL(os.path.join(app, "harness", "brobot_nn.dll")) and None)
    import nn_shop
    w = os.path.join(app, "harness", "shop_rl.npz")
    if os.path.exists(w):
        check("shop_rl.npz load", lambda: type(nn_shop.load(w)).__name__)

    def tb():
        try:
            import policies
            policies.no_such_function_for_test()
        except AttributeError:
            return len(traceback.format_exc()) > 0 or 1 / 0
    check("traceback without source", tb)

    def tb_wide():
        # a source line with non-ASCII characters: traceback measures its width with unicodedata
        src = "def f():\n    x = \"\u0105\u017c\u2265\"; return 1 / 0\n"
        p = os.path.join(tempfile.mkdtemp(), "wide_mod.py")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(src)
        g = {}
        exec(compile(src, p, "exec"), g)
        try:
            g["f"]()
        except ZeroDivisionError:
            return ("\u0105" in traceback.format_exc()) or 1 / 0
    check("traceback with a non-ASCII line", tb_wide)
    check("getaddrinfo localhost", lambda: len(socket.getaddrinfo("localhost", 80)) > 0 or 1 / 0)
    import brobot_main  # noqa: F401
    check("brobot_main import", lambda: None)
    for m in ("bz2", "lzma", "ssl", "_hashlib", "sqlite3", "asyncio", "xml.dom", "email"):
        def absent(m=m):
            try:
                importlib.import_module(m)
            except ImportError:
                return None
            raise AssertionError(f"{m} is importable")
        check(f"{m} absent", absent)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
