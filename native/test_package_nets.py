"""Test of check_package_nets.py: python3 native/test_package_nets.py RL_DIR   (BROBOT_NN_LIB: the kernel, Linux x86-64)

RL_DIR: a directory with move_rl.nn, move_rl_z1.nn and move_rl_z2.nn. Small packages (zip, tar.gz) are made in a temporary
directory, with the kernel in a one-file program laid out as PyInstaller does it. The right packages pass; a net that is
missing, not listed, cut, swapped with another one, or repacked in format version 1 (it loads, but forgets the 8-bit
activations and full) is reported, and so are a dll of an older kernel and two different kernels. Exit code 0 when all agree.
"""
import hashlib
import io
import os
import struct
import sys
import tarfile
import tempfile
import zipfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_package_nets as cp  # noqa: E402

SO = open(os.environ["BROBOT_NN_LIB"], "rb").read()
NETS = {n: open(os.path.join(sys.argv[1], n), "rb").read() for n in cp.FILES.values()}
Z1 = "move_rl_z1.nn"
bad = []


def program(so):
    """A one-file program: loader, compressed kernel, table of contents, cookie."""
    body, name = zlib.compress(so, 1), b"brobot_nn.so\0\0\0\0"
    toc = struct.pack("!4IBc", 18 + len(name), 0, len(body), len(so), 1, b"b") + name
    size = len(body) + len(toc) + 88
    return b"\x7fELF loader" + body + toc + struct.pack("!8s4I64s", b"MEI\014\013\012\013\016", size, len(body), len(toc), 312, b"") + b"tail"


def packages(td, nets, dll=SO, so2=SO):
    a, b = os.path.join(td, "w.zip"), os.path.join(td, "l.tar.gz")
    with zipfile.ZipFile(a, "w") as z:
        z.writestr("w/app/harness/brobot_nn.dll", dll)
        z.writestr("w/bin/linux/Brobot", program(so2))
        for n, raw in nets.items():
            z.writestr(f"w/app/harness/{n}", raw)
    with tarfile.open(b, "w:gz") as t:
        for n, raw in {"Brobot": program(SO), **nets}.items():
            m = tarfile.TarInfo(f"l/{n}")
            m.size = len(raw)
            t.addfile(m, io.BytesIO(raw))
    return [a, b]


def case(name, nets, text, want=None, **kw):
    """text: what every package has to be reported with; None: nothing may be reported."""
    want = want or WANT
    want = {n: (hashlib.sha256(nets.get(n, b"")).hexdigest() if kw.get("pin", True) else s, d) for n, (s, d) in want.items()}
    kw.pop("pin", None)
    with tempfile.TemporaryDirectory() as td:
        got = cp.check(packages(td, nets, **kw), want)
    if (text is None and got) or (text and not any(text in x for x in got)):
        bad.append(name)
        print(f"FAILED {name}: {got}", flush=True)


def version2(raw):
    """The packed file as version 2 (one packing for all matrices, no full), also from version 3 or 4."""
    if struct.unpack("<i", raw[4:8])[0] < 3:
        return raw
    table = 40 + 8 * struct.unpack("<i", raw[12:16])[0]
    assert raw[40:table] == raw[40:42] * ((table - 40) // 2), "a net with several packings"
    return raw[:4] + struct.pack("<i", 2) + raw[8:34] + raw[40:42] + raw[36:38] + b"\0\0" + raw[table:]


def version1(raw):
    """The packed file as version 1: no flag byte, no full."""
    raw = version2(raw)
    return raw[:4] + struct.pack("<i", 1) + raw[8:37] + b"\0\0\0" + raw[40:]


def version4(raw, full):
    raw, layers = version2(raw), struct.unpack("<i", raw[12:16])[0]
    return raw[:4] + struct.pack("<i", 4) + raw[8:34] + b"\0\0" + raw[36:38] + bytes([full, 0]) + raw[34:36] * 4 * layers + raw[40:]


WANT = cp.expected()
k = cp.Kernel(SO)
WANT = {n: (s, k.dims(NETS[n])) for n, (s, d) in WANT.items()}  # the nets of RL_DIR, also of another release
d, layers, h, f, bits, full = WANT[Z1][1]
case("right packages", NETS, None)
case("missing net", {n: v for n, v in NETS.items() if n != Z1}, f"{Z1}: 0 in the package, 1 in move_rl.txt")
case("net not listed", {**NETS, "move_rl_z3.nn": NETS[Z1]}, "move_rl_z3.nn: 1 in the package, 0 in move_rl.txt")
case("cut net", {**NETS, Z1: NETS[Z1][:-1000]}, f"{Z1}: the kernel gives -3")
case("swapped nets", {**NETS, Z1: NETS["move_rl.nn"]}, f"{Z1}: the kernel gives {WANT['move_rl.nn'][1]}")
case("other content", {**NETS, Z1: NETS[Z1][:-4] + b"\0\0\0\0"}, f"{Z1}: sha256 differs", pin=False)
case("bits lost", {**NETS, Z1: version1(NETS[Z1])}, f"{Z1}: the kernel gives {(d, layers, h, f, 15, layers - 1)}")
name = max(k.exports)
case("older dll", NETS, f"brobot_nn.dll without {name.decode()}", dll=SO.replace(b"\0" + name + b"\0", b"\0" + name[:-1] + b"Z\0"))
case("two kernels", NETS, "2 different kernels", so2=SO + b"\0")
if hasattr(k.lib, "mlk_full"):
    want4 = {**WANT, Z1: ("", (d, layers, h, f, bits, 1))}
    case("full 1", {**NETS, Z1: version4(NETS[Z1], 1)}, None, want=want4)
    case("full lost", {**NETS, Z1: version1(version4(NETS[Z1], 1))}, f"{Z1}: the kernel gives {(d, layers, h, f, 15, layers - 1)}", want=want4)
else:
    print("a kernel without mlk_full: the two cases with it are left out")
print("bad: " + ", ".join(bad) if bad else "package nets: ok")
sys.exit(bool(bad))
