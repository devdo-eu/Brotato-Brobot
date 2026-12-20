"""Helper for the macOS launcher (start_brobot_mac.sh), stdlib only.

Default mode, the shim between the native Brobot starter (brobot_mac_prebind.c) and Brobot's unchanged brobot_main.py:
    python3 -E brobot_mac.py <brobot_main.py> [Brobot args]
With BROBOT_MAC_LISTEN_FD set, the first AF_INET/SOCK_STREAM socket the program creates (run.py's server socket) is
that already listening socket; bind() and listen() on it are no-ops. Everything else runs as in brobot_main.py.

Helper modes for the launcher (the first argument cannot be a path):
    --free-port START [N]    print the first port b >= START (searched up to START+299) where b..b+N-1 are all free
                             (N defaults to 4: the bridge uses port + (device - 12) per CPU player, up to 4); exit 1
                             when there is none
    --game-version PCK       print the highest 1.x.y.z version string in the pck (nothing when there is none)
    --inside PATH ROOT...    exit 0 when PATH (after resolving links) is ROOT or inside one of the ROOTs, else 1
"""
import os
import re
import runpy
import socket
import sys


def install(fd):
    real = socket.socket

    class PreBound(real):
        def bind(self, address):
            pass  # bound by the starter

        def listen(self, backlog=0):
            pass

        def setsockopt(self, *args):
            try:
                super().setsockopt(*args)
            except OSError:
                pass

    def first(family=socket.AF_INET, type=socket.SOCK_STREAM, proto=0, fileno=None):
        if fileno is None and family == socket.AF_INET and type == socket.SOCK_STREAM:
            socket.socket = real
            return PreBound(fileno=fd)
        return real(family, type, proto, fileno)

    socket.socket = first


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


def inside(path, roots):
    p = os.path.realpath(path)
    for root in roots:
        r = os.path.realpath(root)
        try:
            if os.path.commonpath([p, r]) == r:
                return True
        except ValueError:
            pass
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
    fd = os.environ.pop("BROBOT_MAC_LISTEN_FD", "")
    if fd.isdigit():
        install(int(fd))
    entry = os.path.abspath(sys.argv[1])
    sys.argv = [entry] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(entry))
    runpy.run_path(entry, run_name="__main__")


if __name__ == "__main__":
    main()
