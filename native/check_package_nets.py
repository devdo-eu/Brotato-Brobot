"""Loads every movement net of the finished release packages in the kernel of the same package and compares it with
native/move_rl.txt (package_release.sh runs this and stops when it fails):

  python3 native/check_package_nets.py PACKAGE...        (the Windows zip, the Linux tar.gz, the mod zip; on Linux x86-64)

For each package: the nets are the ones with a "dims" line in move_rl.txt, no more and no fewer; the sha256 is the pinned
one; the kernel loads the file and reports the expected d, L, H, F, activation bits and full (the number of first layers
computed for all tokens). A net packed in a format version that drops its bits or its full loads without an error and plays
as another net; only these values show it.
The kernel is brobot_nn.so taken out of the Linux program: from the package itself or, for the Windows zip, from the
packages given with it. brobot_nn.dll cannot run here: it only has to have the same exports. Exit code 0 when all agree.
"""
import ctypes as C
import hashlib
import os
import re
import struct
import sys
import tarfile
import tempfile
import zipfile
import zlib

LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "move_rl.txt")
FILES = {"brobot_nn": "move_rl.nn", "brobot_nn_z1": "move_rl_z1.nn", "brobot_nn_z2": "move_rl_z2.nn"}
NAMES = ("d", "L", "H", "F", "bits", "full")


def expected(path=LIST):
    """{net file: (sha256, (d, L, H, F, bits, full))} from the lines "<key> <sha256>" and "dims <key> <six numbers>"."""
    rows = [x.split() for x in open(path, encoding="utf-8") if x.strip() and not x.startswith("#")]
    sums = {r[0]: r[1] for r in rows if r[0] in FILES}
    dims = {r[1]: tuple(int(v) for v in r[2:]) for r in rows if r[0] == "dims"}
    if set(sums) != set(dims) or any(len(v) != len(NAMES) for v in dims.values()):
        raise SystemExit(f"{path}: every net needs a sha256 line and a dims line with {len(NAMES)} numbers")
    return {FILES[k]: (sums[k], dims[k]) for k in sums}


def members(path):
    """{file name: [contents]} of the nets, the Linux program and the Windows kernel in a package."""
    want, res = re.compile(r"(?:^|/)([^/]+\.nn|Brobot|brobot_nn\.dll)$"), {}
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if want.search(n):
                    res.setdefault(want.search(n)[1], []).append(z.read(n))
    else:
        with tarfile.open(path) as t:
            for m in t:
                if m.isfile() and want.search(m.name):
                    res.setdefault(want.search(m.name)[1], []).append(t.extractfile(m).read())
    return res


def bundled(prog, name):
    """A file bundled in a PyInstaller one-file program (CArchive: the cookie at its end gives the table of contents)."""
    at = prog.rfind(b"MEI\014\013\012\013\016")
    if at < 0:
        raise ValueError("no PyInstaller archive in the Linux program")
    size, toc, toc_len = struct.unpack("!3I", prog[at + 8:at + 20])
    start, i = at + 88 - size, 0  # 88: length of the cookie
    while i < toc_len:
        n, pos, packed, _, comp = struct.unpack("!4IB", prog[start + toc + i:start + toc + i + 17])
        if prog[start + toc + i + 18:start + toc + i + n].rstrip(b"\0").decode() == name:
            raw = prog[start + pos:start + pos + packed]
            return zlib.decompress(raw) if comp else raw
        i += n
    raise ValueError(f"no {name} in the Linux program")


def exports(raw):
    return set(re.findall(rb"\0(mlk_[a-z0-9_]+)(?=\0)", raw))


class Kernel:
    def __init__(self, raw):
        self.exports = exports(raw)
        with tempfile.NamedTemporaryFile(suffix=".so", delete=False) as fh:
            fh.write(raw)
        self.lib = C.CDLL(fh.name)
        os.remove(fh.name)
        self.lib.mlk_load_mem.argtypes = [C.c_char_p, C.c_size_t]

    def dims(self, net):
        """(d, L, H, F, bits, full) of a net after loading it, or the error code of the kernel."""
        self.lib.mlk_abits(15)
        rc = self.lib.mlk_load_mem(net, len(net))
        if rc:
            return rc
        v = (C.c_int32 * 6)()
        self.lib.mlk_dims(v)
        full = self.lib.mlk_full() if hasattr(self.lib, "mlk_full") else v[1] - 1  # kernels without it have no other nets
        return (*v[:4], self.lib.mlk_abits(0), full)


def check(paths, want):
    """The list of differences (empty when the packages are right); prints one line per net."""
    bad, packs = [], {os.path.basename(p): members(p) for p in paths}
    kernels = {hashlib.sha256(k).hexdigest(): k for m in packs.values() for p in m.get("Brobot", [])
               for k in [bundled(p, "brobot_nn.so")]}
    if len(kernels) != 1:
        return [f"{len(kernels)} different kernels in the Linux programs of the packages, expected 1"]
    k = Kernel(*kernels.values())
    for p, m in packs.items():
        if not m.get("Brobot") and not m.get("brobot_nn.dll"):
            bad.append(f"{p}: no player program")
        for dll in m.get("brobot_nn.dll", []):
            if not k.exports <= exports(dll):
                bad.append(f"{p}: brobot_nn.dll without {b' '.join(sorted(k.exports - exports(dll))).decode()}")
        nets = {n: v for n, v in m.items() if n.endswith(".nn")}
        for n in sorted(set(nets) | set(want)):
            if n not in nets or n not in want or len(nets[n]) != 1:
                bad.append(f"{p}: {n}: {len(nets.get(n, []))} in the package, {int(n in want)} in move_rl.txt")
                continue
            got, (sha, dims) = k.dims(nets[n][0]), want[n]
            if hashlib.sha256(nets[n][0]).hexdigest() != sha:
                bad.append(f"{p}: {n}: sha256 differs from move_rl.txt")
            if got != dims:
                bad.append(f"{p}: {n}: the kernel gives {got}, move_rl.txt has {dims} ({', '.join(NAMES)})")
            print(f"{p}: {n}: {got}", flush=True)
    return bad


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    errors = check(sys.argv[1:], expected())
    print("\n".join(errors) or "nets of the packages: ok")
    sys.exit(bool(errors))
