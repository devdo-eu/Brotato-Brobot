"""Tests of the macOS launcher (start_brobot_mac.sh, brobot_mac.py, brobot_mac_prebind.c).

Run: python3 native/test_start_brobot_mac.py (from the repo root or from native/). Everything happens in temporary
directories with HOME overridden: the real Steam and save folders are never touched and no game is started.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.realpath(os.path.join(HERE, ".."))
SCRIPT = os.path.join(HERE, "start_brobot_mac.sh")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import brobot_mac  # noqa: E402

VERSION_BYTES = b"\x04\x00\x00\x00\x07\x00\x00\x00"
HAVE_CLANG = shutil.which("clang") is not None


def listener(host):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind((host, 0))
    s.listen(4)
    return s, s.getsockname()[1]


class PortProbe(unittest.TestCase):
    def check_busy(self, host):
        s, p = listener(host)
        try:
            self.assertFalse(brobot_mac.port_free(p))
            self.assertGreater(brobot_mac.free_port(p, 1), p)
        finally:
            s.close()

    def test_loopback_listener_is_busy(self):
        self.check_busy("127.0.0.1")

    def test_wildcard_listener_is_busy(self):
        self.check_busy("0.0.0.0")

    def test_block_with_busy_port_is_skipped(self):
        s, p = listener("127.0.0.1")
        try:
            got = brobot_mac.free_port(p - 2, 4)
            self.assertIsNotNone(got)
            self.assertFalse(got <= p < got + 4)
            self.assertGreater(got, p)
        finally:
            s.close()


class Inside(unittest.TestCase):
    def test_symlink_into_root_counts(self):
        with tempfile.TemporaryDirectory() as t:
            root = os.path.join(t, "root")
            os.mkdir(root)
            link = os.path.join(t, "link")
            os.symlink(root, link)
            self.assertTrue(brobot_mac.inside(os.path.join(link, "new", "dir"), [root]))
            self.assertTrue(brobot_mac.inside(root, [root]))
            self.assertFalse(brobot_mac.inside(os.path.join(t, "other"), [root]))
            self.assertFalse(brobot_mac.inside(root + "x", [root]))


class Shim(unittest.TestCase):
    def test_prebound_socket_and_args(self):
        with tempfile.TemporaryDirectory() as t:
            entry = os.path.join(t, "entry.py")
            with open(entry, "w") as f:
                f.write(
                    "import socket, sys\n"
                    "s = socket.socket()\n"
                    's.bind(("127.0.0.1", 1))\n'
                    "s.listen()\n"
                    "c, _ = s.accept()\n"
                    'c.sendall(("ok " + " ".join(sys.argv[1:])).encode())\n'
                    "c.close()\n"
                )
            srv, port = listener("127.0.0.1")
            env = dict(os.environ, BROBOT_MAC_LISTEN_FD=str(srv.fileno()))
            p = subprocess.Popen([sys.executable, "-E", os.path.join(HERE, "brobot_mac.py"), entry, "--port", "7"],
                                 env=env, pass_fds=(srv.fileno(),))
            srv.close()
            try:
                c = socket.create_connection(("127.0.0.1", port), timeout=10)
                c.settimeout(10)
                data = b""
                while True:
                    d = c.recv(100)
                    if not d:
                        break
                    data += d
                c.close()
                self.assertEqual(data, b"ok --port 7")
            finally:
                p.wait(timeout=10)
            self.assertEqual(p.returncode, 0)


class Launcher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.home = os.path.join(self.tmp, "home")
        self.steam = os.path.join(self.home, "Library", "Application Support", "Steam")
        self.game = os.path.join(self.steam, "steamapps", "common", "Brotato")
        self.save = os.path.join(self.home, "Library", "Application Support", "Brotato")
        self.work = os.path.join(self.tmp, "work")
        self.make_game(b"1.2.0.7")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_game(self, version):
        macos = os.path.join(self.game, "Brotato.app", "Contents", "MacOS")
        res = os.path.join(self.game, "Brotato.app", "Contents", "Resources")
        os.makedirs(macos, exist_ok=True)
        os.makedirs(res, exist_ok=True)
        with open(os.path.join(macos, "Brotato"), "wb") as f:
            f.write(b"fake executable")
        self.pck = os.path.join(res, "Brotato.pck")
        with open(self.pck, "wb") as f:
            f.write(b"\x00" * 64 + VERSION_BYTES + version + b"\x00" * 64)
        with open(os.path.join(self.game, "steam_data.json"), "w") as f:
            f.write("{}")

    def run_launcher(self, *args, work=True):
        cmd = ["/bin/bash", SCRIPT, "--python", sys.executable]
        if work:
            cmd += ["--work-dir", self.work]
        env = dict(os.environ, HOME=self.home, LANG="C")
        return subprocess.run(cmd + list(args), env=env, capture_output=True, text=True, timeout=300)

    def snapshot(self):
        out = {}
        for base, _, files in os.walk(self.steam):
            for n in files:
                p = os.path.join(base, n)
                out[p] = (os.stat(p).st_mtime_ns, os.stat(p).st_size)
        return out

    def need_clang(self):
        if not HAVE_CLANG:
            self.skipTest("clang is not installed (xcode-select --install)")

    def test_prepare_only(self):
        self.need_clang()
        r = self.run_launcher("--prepare-only", "--cpu-policy", "rl", "--", "--bridge-cpu-test=1",
                              "--bridge-cpu-test-waves=2")
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(self.work, "override.cfg")) as f:
            self.assertEqual(f.read(), '[autoload]\n\nBridge="*%s"\n' % os.path.join(REPO, "godot", "bridge.gd"))
        with open(os.path.join(self.work, "steam_appid.txt")) as f:
            self.assertEqual(f.read(), "1942280")
        starter = os.path.join(self.work, "Brotato.app", "Contents", "MacOS", "Brobot")
        self.assertTrue(os.access(starter, os.X_OK))
        with open(starter, "rb") as f:
            data = f.read()
        self.assertIn(os.path.join(HERE, "brobot_mac.py").encode(), data)
        self.assertIn(os.path.join(HERE, "brobot_main.py").encode(), data)
        self.assertTrue(r.stdout.startswith("game: "))
        for part in ("--main-pack", "--bridge-port=", "--bridge-cpu-policy=rl"):
            self.assertIn(part, r.stdout)
        self.assertTrue(r.stdout.rstrip().endswith("--bridge-cpu-test=1 --bridge-cpu-test-waves=2"), r.stdout)
        self.assertTrue(os.path.isfile(os.path.join(self.work, "steam_data.json")))
        self.assertFalse(os.path.exists(os.path.join(self.work, "Brotato.app", "Contents", "MacOS", "steam_appid.txt")))

    def test_no_steam(self):
        self.need_clang()
        self.assertEqual(self.run_launcher("--prepare-only").returncode, 0)
        self.assertTrue(os.path.exists(os.path.join(self.work, "steam_appid.txt")))
        r = self.run_launcher("--prepare-only", "--no-steam")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.work, "steam_appid.txt")))

    def test_copy_refresh(self):
        self.need_clang()
        self.assertEqual(self.run_launcher("--prepare-only").returncode, 0)
        app = os.path.join(self.work, "Brotato.app")
        first = os.stat(app)
        self.assertEqual(self.run_launcher("--prepare-only").returncode, 0)
        again = os.stat(app)
        self.assertEqual((first.st_ino, first.st_mtime_ns), (again.st_ino, again.st_mtime_ns))
        st = os.stat(self.pck)
        os.utime(self.pck, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        self.assertEqual(self.run_launcher("--prepare-only").returncode, 0)
        third = os.stat(app)
        self.assertNotEqual((first.st_ino, first.st_mtime_ns), (third.st_ino, third.st_mtime_ns))

    def test_refused_work_dirs(self):
        before = self.snapshot()
        targets = [
            os.path.join(self.steam, "steamapps", "inside"),
            os.path.join(self.game, "inside"),
            os.path.join(self.save, "x"),
            os.path.join(REPO, "work_dir_must_not_exist"),
        ]
        for target in targets:
            r = self.run_launcher("--prepare-only", "--work-dir", target, work=False)
            self.assertNotEqual(r.returncode, 0, target)
            self.assertFalse(os.path.exists(target), target)
        self.assertFalse(os.path.exists(self.save))
        self.assertEqual(before, self.snapshot())

    def test_old_game_version_refused(self):
        self.make_game(b"1.1.0.1")
        r = self.run_launcher("--prepare-only")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("1.2", r.stderr)

    def test_game_version_picks_highest(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "x.pck")
            with open(p, "wb") as f:
                f.write(VERSION_BYTES + b"1.2.0.7\x00" + b"\x04\x00\x00\x00\x08\x00\x00\x001.10.0.2\x00" +
                        b"\x04\x00\x00\x00\x07\x00\x00\x001.1.9.9")
            self.assertEqual(brobot_mac.game_version(p), "1.10.0.2")

    def test_unknown_option(self):
        r = self.run_launcher("--bogus")
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(os.path.exists(self.work))


if __name__ == "__main__":
    unittest.main()
