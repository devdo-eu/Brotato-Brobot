"""Helper for the macOS launcher (start_brobot_mac.sh), stdlib only. Three modes, the first argument selects one:
    --free-port START [N]    print the first port b >= START (searched up to START+299) where b..b+N-1 are all free
                             (N defaults to 4: the bridge uses port + (device - 12) per CPU player, up to 4); exit 1
                             when there is none
    --game-version PCK       print the highest 1.x.y.z version string in the pck (nothing when there is none)
    --inside PATH ROOT...    exit 0 when PATH is ROOT or inside one of the ROOTs, decided by file identity
                             (st_dev, st_ino) of the existing folders, so links and a different letter case on a
                             case-insensitive volume count; else 1
"""
import os
import re
import socket
import sys


def port_free(p):
    """Free means: binds to 0.0.0.0 and 127.0.0.1 without SO_REUSEADDR work and nothing accepts on 127.0.0.1:p.

    macOS lets binds with SO_REUSEADDR overlap, so run.py's default port is not safe; a listener on 127.0.0.1 only and
    a wildcard listener both count as busy here. The connect comes last and only for ports that passed the binds: a
    connect to a busy port would leave sockets on neighbouring ports and make them look busy too."""
    for host in ("0.0.0.0", "127.0.0.1"):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, p))
        except OSError:
            return False
        finally:
            s.close()
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c.settimeout(0.5)
    try:
        c.connect(("127.0.0.1", p))
        # a connect from source port p to port p can connect the socket to itself: nobody listens then
        return c.getsockname() == c.getpeername()
    except socket.timeout:
        return False  # something owns the port but does not answer
    except OSError:
        return True  # refused (macOS sometimes reports EINVAL for the same case): nobody listens
    finally:
        c.close()


def free_port(start, n=4):
    for b in range(start, start + 300):
        if b + n - 1 > 65535:
            break
        if all(port_free(b + i) for i in range(n)):
            return b
    return None


VERSION_RE = re.compile(rb"\x04\x00\x00\x00[\x07-\x09]\x00\x00\x00(1\.\d{1,2}\.\d{1,2}\.\d{1,2})")


def game_version(path):
    """The highest "1.x.y.z" Godot string constant in the pck, or "" (read in 64 MB chunks with overlap)."""
    best = None
    tail = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(64 * 1024 * 1024)
            if not chunk:
                break
            data = tail + chunk
            for m in VERSION_RE.finditer(data):
                v = tuple(int(x) for x in m.group(1).split(b"."))
                if best is None or v > best:
                    best = v
            tail = data[-32:]
    return ".".join(str(x) for x in best) if best else ""


def anchor(path):
    """(ids, tail) of PATH: ids = (st_dev, st_ino) of its deepest existing ancestor (links resolved) and of each parent
    of that up to /, tail = the components below it that do not exist yet. realpath first: it resolves each link
    before the ".." after it, as the kernel does (abspath would drop "<link>/.." as text)."""
    p = os.path.realpath(path)
    tail = []
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        tail.insert(0, os.path.basename(p))
        p = parent
    p = os.path.realpath(p)
    ids = []
    while True:
        st = os.stat(p)
        ids.append((st.st_dev, st.st_ino))
        parent = os.path.dirname(p)
        if parent == p:
            return ids, tail
        p = parent


def inside(path, roots):
    """PATH is a ROOT or inside one, decided by file identity, not by the text of the path: an existing ROOT counts when
    its (st_dev, st_ino) is the one of PATH's deepest existing ancestor or of a parent of it (a part of PATH that does
    not exist yet is inside whatever its existing ancestor is in). A ROOT that does not exist yet counts when PATH
    starts at the same existing folder and continues with the same missing names (letter case ignored)."""
    ids, tail = anchor(path)
    for root in roots:
        rids, rtail = anchor(root)
        if not rtail:
            if rids[0] in ids:
                return True
        elif rids[0] == ids[0] and [c.casefold() for c in tail[:len(rtail)]] == [c.casefold() for c in rtail]:
            return True
    return False


def helper(argv):
    mode = argv[0]
    if mode == "--free-port":
        n = int(argv[2]) if len(argv) > 2 else 4
        b = free_port(int(argv[1]), n)
        if b is None:
            return 1
        print(b)
        return 0
    if mode == "--game-version":
        v = game_version(argv[1])
        if v:
            print(v)
        return 0
    return 0 if inside(argv[1], argv[2:]) else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("--free-port", "--game-version", "--inside"):
        sys.exit(helper(sys.argv[1:]))
    print("usage: brobot_mac.py --free-port START [N] | --game-version PCK | --inside PATH ROOT...", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
