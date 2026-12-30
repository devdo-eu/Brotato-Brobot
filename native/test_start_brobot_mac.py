"""Tests of the macOS launcher (start_brobot_mac.sh, brobot_mac.py).

Run: python3 native/test_start_brobot_mac.py (from the repo root or from native/). Everything happens in temporary
directories with HOME overridden: the real Steam and save folders are never touched and no game is started.
"""
import hashlib
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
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

    def test_identity_not_text(self):
        with tempfile.TemporaryDirectory() as t:
            root = os.path.join(t, "Root")
            os.mkdir(root)
            if os.path.exists(os.path.join(t, "root")):
                self.assertTrue(brobot_mac.inside(os.path.join(t, "root", "x"), [root]))
                self.assertTrue(brobot_mac.inside(os.path.join(t, "ROOT"), [root]))
            else:
                print("case-sensitive volume: letter case part of test_identity_not_text skipped")
            self.assertFalse(brobot_mac.inside(root + "x", [root]))
            self.assertFalse(brobot_mac.inside(os.path.join(t, "other"), [root]))
            missing = os.path.join(t, "New", "w")
            self.assertTrue(brobot_mac.inside(os.path.join(missing, "rl"), [missing]))
            self.assertFalse(brobot_mac.inside(os.path.join(t, "New", "w2"), [missing]))
            self.assertFalse(brobot_mac.inside(os.path.join(t, "New", "other"), [missing]))

    def test_link_then_dotdot(self):
        # ".." after a link goes to the parent of the link's target, as the kernel resolves it
        with tempfile.TemporaryDirectory() as t:
            root = os.path.join(t, "root")
            os.makedirs(os.path.join(root, "sub"))
            os.mkdir(os.path.join(t, "away"))
            link = os.path.join(t, "away", "lnk")
            os.symlink(os.path.join(root, "sub"), link)
            self.assertTrue(brobot_mac.inside(link + "/..", [root]))
            self.assertTrue(brobot_mac.inside(link + "/../new/dir", [root]))
            self.assertFalse(brobot_mac.inside(os.path.join(t, "away", "x", ".."), [root]))


class FakeGame(unittest.TestCase):
    """A fake Steam game and HOME in a temp dir, and a runner of the launcher."""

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

    def run_launcher(self, *args, work=True, python=None):
        cmd = ["/bin/bash", SCRIPT, "--python", python or sys.executable]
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


class Launcher(FakeGame):
    def test_prepare_only(self):
        r = self.run_launcher("--prepare-only", "--cpu-policy", "rl", "--", "--bridge-cpu-test=1",
                              "--bridge-cpu-test-waves=2")
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(self.work, "override.cfg")) as f:
            self.assertEqual(f.read(), '[autoload]\n\nBridge="*%s"\n' % os.path.join(REPO, "godot", "bridge.gd"))
        with open(os.path.join(self.work, "steam_appid.txt")) as f:
            self.assertEqual(f.read(), "1942280")
        starter = os.path.join(self.work, "Brotato.app", "Contents", "MacOS", "Brobot")
        self.assertTrue(os.access(starter, os.X_OK))
        self.assertFalse(os.path.exists(os.path.join(self.work, ".starter")))
        self.assertTrue(r.stdout.startswith("game: "))
        for part in ("--main-pack", "--bridge-port=", "--bridge-cpu-policy=rl"):
            self.assertIn(part, r.stdout)
        self.assertTrue(r.stdout.rstrip().endswith("--bridge-cpu-test=1 --bridge-cpu-test-waves=2"), r.stdout)
        self.assertTrue(os.path.isfile(os.path.join(self.work, "steam_data.json")))
        self.assertFalse(os.path.exists(os.path.join(self.work, "Brotato.app", "Contents", "MacOS", "steam_appid.txt")))

    def game_line(self, r):
        self.assertEqual(r.returncode, 0, r.stderr)
        line = [x for x in r.stdout.splitlines() if x.startswith("game: ")][0]
        return shlex.split(line[len("game: "):])

    def test_headless(self):
        self.assertEqual(self.run_launcher("--prepare-only").returncode, 0)
        r = self.run_launcher("--prepare-only", "--headless", "--", "--bridge-cpu-test=1",
                              "--bridge-cpu-test-waves=2")
        args = self.game_line(r)
        with open(os.path.join(self.work, "override.cfg")) as f:
            self.assertEqual(f.read(), '[autoload]\n\nPlatform="*%s"\nBridge="*%s"\n' % (
                os.path.join(REPO, "godot", "platform_local.gd"), os.path.join(REPO, "godot", "bridge.gd")))
        self.assertFalse(os.path.exists(os.path.join(self.work, "steam_appid.txt")))
        self.assertEqual(args.count("--no-window"), 1)
        self.assertEqual(args[-3:], ["--no-window", "--bridge-cpu-test=1", "--bridge-cpu-test-waves=2"])

    def test_default_args_exact(self):
        r = self.run_launcher("--prepare-only", "--", "--x=1")
        args = self.game_line(r)
        port = [a for a in args if a.startswith("--bridge-port=")][0]
        expected = [os.path.join(self.work, "Brotato.app", "Contents", "MacOS", "Brotato"), "--main-pack",
                    os.path.join(self.work, "Brotato.pck"), "--bridge-cpu=1", port, "--bridge-async-q=1",
                    "--bridge-enemy-cache=1", "--bridge-json-thread=1", "--bridge-cpu-matrix=1",
                    "--bridge-cpu-policy=helper", "--x=1"]
        self.assertEqual(args, expected)
        self.assertNotIn("--no-window", args)
        with open(os.path.join(self.work, "override.cfg")) as f:
            self.assertNotIn("Platform", f.read())
        with open(os.path.join(self.work, "steam_appid.txt")) as f:
            self.assertEqual(f.read(), "1942280")
        args = self.game_line(self.run_launcher("--prepare-only", "--headless", "--", "--x=1"))
        self.assertEqual(args, expected[:-1] + ["--no-window", "--x=1"])

    def test_no_steam(self):
        self.assertEqual(self.run_launcher("--prepare-only").returncode, 0)
        self.assertTrue(os.path.exists(os.path.join(self.work, "steam_appid.txt")))
        r = self.run_launcher("--prepare-only", "--no-steam")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.work, "steam_appid.txt")))

    def test_copy_refresh(self):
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

    def test_work_dir_through_link_and_dotdot_is_refused(self):
        # <link>/.. is the parent of the link's target for the kernel, the game directory here; a text-only
        # collapse of ".." would see the folder holding the link and let the launcher remove the game's Brotato.app
        sub = os.path.join(self.game, "sub")
        os.makedirs(sub)
        outside = os.path.join(self.tmp, "links")
        os.makedirs(outside)
        link = os.path.join(outside, "lnk")
        os.symlink(sub, link)
        before = self.snapshot()
        for target in (link + "/..", link + "/../w"):
            r = self.run_launcher("--prepare-only", "--work-dir", target, "--rl-dir",
                                  os.path.join(self.home, "rl"), work=False)
            self.assertNotEqual(r.returncode, 0, target)
            self.assertIn("must not be inside the game directory", r.stderr, target)
        self.assertTrue(os.path.isfile(os.path.join(self.game, "Brotato.app", "Contents", "MacOS", "Brotato")))
        self.assertFalse(os.path.exists(os.path.join(self.game, "w")))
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


class PlainScript(FakeGame):
    """Brobot next to the game executable is a three-line script that runs brobot_main.py."""

    ENTRY = os.path.join(HERE, "brobot_main.py")

    def brobot(self):
        return os.path.join(self.work, "Brotato.app", "Contents", "MacOS", "Brobot")

    @staticmethod
    def q(path):
        """The path quoted by bash printf %q, as the launcher writes it."""
        return subprocess.run(["/bin/bash", "-c", 'printf %q "$1"', "_", path], capture_output=True,
                              text=True, check=True).stdout

    def expected(self, python):
        return '#!/bin/bash\necho $$ >> %s\nexec %s -E %s "$@"\n' % (
            self.q(os.path.join(self.work, ".cpu_pids")), self.q(python), self.q(self.ENTRY))

    def read(self):
        with open(self.brobot()) as f:
            return f.read()

    def fake_python(self, name):
        path = os.path.join(self.tmp, name)
        with open(path, "w") as f:
            f.write('#!/bin/bash\n'
                    'if [ "${1:-}" = -E ] && [[ "${2:-}" == *brobot_main.py ]]; then\n'
                    '    exec "%s" -c \'import json, os, sys; '
                    'open(os.environ["FAKEPY_OUT"], "w").write(json.dumps(sys.argv[1:]))\' "$@"\n'
                    'fi\n'
                    'exec "%s" "$@"\n' % (sys.executable, sys.executable))
        os.chmod(path, 0o755)
        return path

    def test_content_and_mode(self):
        r = self.run_launcher("--prepare-only")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.access(self.brobot(), os.X_OK))
        self.assertEqual(self.read(), self.expected(sys.executable))
        self.assertFalse(os.path.exists(os.path.join(self.work, ".starter")))

    def test_argument_hand_over(self):
        fake = self.fake_python("fakepy")
        r = self.run_launcher("--prepare-only", python=fake)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.read(), self.expected(fake))
        out = os.path.join(self.tmp, "argv.json")
        args = ["--policy", "helper", "--port", "47770", "a b", "", "q'uote", "$HOME", "*", "--game-pid=1"]
        p = subprocess.run([self.brobot()] + args, env=dict(os.environ, FAKEPY_OUT=out), capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(out) as f:
            argv = json.load(f)
        self.assertEqual(argv[:2], ["-E", self.ENTRY])
        self.assertEqual(argv[2:], args)

    def test_rewritten_only_when_changed(self):
        fake = self.fake_python("fakepy")
        self.assertEqual(self.run_launcher("--prepare-only").returncode, 0)
        self.assertEqual(self.read(), self.expected(sys.executable))
        first = os.stat(self.brobot()).st_mtime_ns
        self.assertEqual(self.run_launcher("--prepare-only").returncode, 0)
        self.assertEqual(os.stat(self.brobot()).st_mtime_ns, first)
        self.assertEqual(self.run_launcher("--prepare-only", python=fake).returncode, 0)
        self.assertEqual(self.read(), self.expected(fake))
        second = os.stat(self.brobot()).st_mtime_ns
        self.assertNotEqual(second, first)
        self.assertEqual(self.run_launcher("--prepare-only", python=fake).returncode, 0)
        self.assertEqual(os.stat(self.brobot()).st_mtime_ns, second)

    def run_script(self, *args):
        """Run the generated Brobot script with the stand-in python; returns (process, argv the stand-in got)."""
        out = os.path.join(self.tmp, "argv.json")
        p = subprocess.run([self.brobot()] + list(args), env=dict(os.environ, FAKEPY_OUT=out),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(out) as f:
            return p, json.load(f)

    def check_refused_work_dir(self, name, marker):
        """A $ or a backtick in the work folder path is refused before anything is created: the bridge runs chmod
        on the Brobot script through Godot's OS.execute, which passes the path through a shell on macOS."""
        work = os.path.join(self.tmp, name)
        r = self.run_launcher("--prepare-only", "--work-dir", work, work=False)
        self.assertEqual(r.returncode, 1, r.stderr)
        lines = r.stderr.splitlines()
        self.assertEqual(len(lines), 1, r.stderr)
        self.assertIn("must not contain", lines[0])
        self.assertIn(work, lines[0])
        self.assertFalse(os.path.exists(marker))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, name.split(os.sep)[0])))

    def test_dollar_paren_in_work_dir_is_refused(self):
        marker = os.path.join(self.tmp, "marker")
        self.check_refused_work_dir("w$(touch %s)" % marker, marker)

    def test_backtick_in_work_dir_is_refused(self):
        marker = os.path.join(self.tmp, "marker")
        self.check_refused_work_dir("w`touch %s`" % marker, marker)

    def test_dollar_in_work_dir_is_refused(self):
        self.check_refused_work_dir("w$HOME", os.path.join(self.tmp, "marker"))

    def test_dollar_paren_in_python_path(self):
        marker = os.path.join(self.tmp, "marker")
        folder = os.path.join(self.tmp, "py$(touch %s)" % marker)
        os.makedirs(folder)
        fake = self.fake_python("fakepy")
        py = os.path.join(folder, "python3")
        shutil.copy(fake, py)
        r = self.run_launcher("--prepare-only", python=py)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(marker))
        _, argv = self.run_script("--x=1")
        self.assertFalse(os.path.exists(marker))
        self.assertEqual(argv, ["-E", self.ENTRY, "--x=1"])
        self.assertEqual(self.read(), self.expected(py))

    def test_home_variable_stays_literal(self):
        folder = os.path.join(self.tmp, "py$HOME")
        os.makedirs(folder)
        py = os.path.join(folder, "python3")
        shutil.copy(self.fake_python("fakepy"), py)
        r = self.run_launcher("--prepare-only", python=py)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.read(), self.expected(py))
        _, argv = self.run_script("--x=1")
        self.assertEqual(argv, ["-E", self.ENTRY, "--x=1"])

    def test_clone_path_is_quoted_like_the_others(self):
        """The clone path reaches the script only as $ENTRY on the same printf %q line as the python and the
        work folder paths, so the python path tests above, with the exact-text check in expected(), cover it."""
        r = self.run_launcher("--prepare-only")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(" -E %s " % self.q(self.ENTRY), self.read())


class RlKernel(unittest.TestCase):
    """RL weights check and kernel build of the launcher, in a small copy of the clone."""

    URL = "https://github.com/devdo-eu/Brotato-Brobot/releases"
    FILES = {"move_rl.nn": ("brobot_nn", b"move weights"), "shop_rl.npz": ("shop", b"shop weights"),
             "move_rl_z2.nn": ("brobot_nn_z2", b"zone 2 weights"),
             "move_rl_z1.nn": ("brobot_nn_z1", b"zone 1 weights")}
    VARS = ["BROBOT_NN_LIB", "BROBOT_NN_RL_WEIGHTS", "MLSHOP_RL_WEIGHTS"]

    def setUp(self):
        if not HAVE_CLANG:
            self.skipTest("clang is not installed (xcode-select --install)")
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = os.path.join(self.tmp, "home")
        self.work = os.path.join(self.tmp, "work")
        self.rl = os.path.join(self.tmp, "rl")
        self.repo = os.path.join(self.tmp, "repo")
        self.native = os.path.join(self.repo, "native")
        os.makedirs(os.path.join(self.native, "nn"))
        os.makedirs(os.path.join(self.repo, "godot"))
        for n in ("start_brobot_mac.sh", "brobot_mac.py"):
            shutil.copy(os.path.join(HERE, n), self.native)
        for n in ("nn_move.c", "nn_fast.h", "nn_fast_vnni.h", "nn_fast_exp.h", "nn_fast_threads.h", "nn_shop.c",
                  "nn_state.c", "build_nn_mac.sh"):
            shutil.copy(os.path.join(HERE, "nn", n), os.path.join(self.native, "nn"))
        for p in (os.path.join(self.native, "brobot_main.py"), os.path.join(self.repo, "godot", "bridge.gd")):
            with open(p, "w") as f:
                f.write("# stub\n")
        with open(os.path.join(self.native, "move_rl.txt"), "w") as f:
            f.write("# pins of the weights\n")
            for key, data in self.FILES.values():
                f.write("%s %s\n" % (key, hashlib.sha256(data).hexdigest()))
        game = os.path.join(self.home, "Library", "Application Support", "Steam", "steamapps", "common", "Brotato")
        self.game = game
        macos = os.path.join(game, "Brotato.app", "Contents", "MacOS")
        res = os.path.join(game, "Brotato.app", "Contents", "Resources")
        os.makedirs(macos)
        os.makedirs(res)
        with open(os.path.join(macos, "Brotato"), "wb") as f:
            f.write(b"fake executable")
        with open(os.path.join(res, "Brotato.pck"), "wb") as f:
            f.write(b"\x00" * 64 + VERSION_BYTES + b"1.2.0.7" + b"\x00" * 64)

    def put(self, name, data=None):
        os.makedirs(self.rl, exist_ok=True)
        with open(os.path.join(self.rl, name), "wb") as f:
            f.write(self.FILES[name][1] if data is None else data)

    def put_all(self):
        for n in self.FILES:
            self.put(n)

    def run_launcher(self, *args, env=None, rl=True):
        cmd = ["/bin/bash", os.path.join(self.native, "start_brobot_mac.sh"), "--python", sys.executable,
               "--game-dir", self.game, "--work-dir", self.work, "--prepare-only"]
        if rl:
            cmd += ["--rl-dir", self.rl]
        e = dict(os.environ, HOME=self.home, LANG="C")
        for v in self.VARS:
            e.pop(v, None)
        e.update(env or {})
        return subprocess.run(cmd + list(args), env=e, capture_output=True, text=True, timeout=300)

    def env_lines(self, r):
        out = {}
        for line in r.stdout.splitlines():
            if line.startswith("env: "):
                k, v = line[5:].split("=", 1)
                out[k] = v
        return out

    def lib(self):
        return os.path.join(self.work, "rl", "brobot_nn.so")

    def test_all_pass(self):
        self.put_all()
        r = self.run_launcher("--cpu-policy", "rl")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("RL", r.stderr)
        wd = os.path.join(self.work, "rl")
        self.assertEqual(self.env_lines(r), {"BROBOT_NN_LIB": os.path.join(wd, "brobot_nn.so"),
                                             "BROBOT_NN_RL_WEIGHTS": os.path.join(wd, "move_rl.nn"),
                                             "MLSHOP_RL_WEIGHTS": os.path.join(wd, "shop_rl.npz")})
        self.assertTrue(r.stdout.splitlines()[0].startswith("env: BROBOT_NN_LIB="))
        for n in self.FILES:
            with open(os.path.join(wd, n), "rb") as f:
                self.assertEqual(f.read(), self.FILES[n][1])
        self.assertTrue(os.path.isfile(self.lib()))

    def test_missing_move_weights(self):
        for create in (True, False):
            with self.subTest(dir_exists=create):
                self.rl = os.path.join(self.tmp, "rl_exists" if create else "rl_absent")
                if create:
                    os.makedirs(self.rl)
                r = self.run_launcher()
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.env_lines(r), {})
                self.assertTrue(r.stdout.startswith("game: "))
                self.assertIn("move_rl.nn", r.stderr)
                self.assertIn(self.URL, r.stderr)
                self.assertNotIn("Helper", r.stderr)
                self.assertFalse(os.path.exists(self.lib()))
                if not create:
                    self.assertEqual(len(r.stderr.strip().splitlines()), 1, r.stderr)
                r = self.run_launcher("--cpu-policy", "rl")
                self.assertIn("Helper", r.stderr)

    def test_sha_mismatch(self):
        self.put_all()
        self.put("move_rl.nn", b"tampered")
        r = self.run_launcher()
        self.assertEqual(r.returncode, 0, r.stderr)
        env = self.env_lines(r)
        self.assertNotIn("BROBOT_NN_RL_WEIGHTS", env)
        self.assertIn("MLSHOP_RL_WEIGHTS", env)
        self.assertIn("move_rl.nn", r.stderr)
        self.assertIn("sha256", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.work, "rl", "move_rl.nn")))

    def test_z2_mismatch_and_stale_copy(self):
        self.put_all()
        r = self.run_launcher()
        z2 = os.path.join(self.work, "rl", "move_rl_z2.nn")
        self.assertTrue(os.path.isfile(z2))
        self.put("move_rl_z2.nn", b"tampered")
        r = self.run_launcher()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(sorted(self.env_lines(r)), self.VARS)
        self.assertFalse(os.path.exists(z2))
        self.assertIn("move_rl_z2.nn", r.stderr)

    def test_z1_without_pin(self):
        # the zone 1 net is optional: without its line in move_rl.txt the file is ignored without a message
        pins = os.path.join(self.native, "move_rl.txt")
        with open(pins) as f:
            lines = [x for x in f if not x.startswith("brobot_nn_z1 ")]
        with open(pins, "w") as f:
            f.writelines(lines)
        for present in (False, True):
            with self.subTest(file_present=present):
                self.put_all()
                if not present:
                    os.remove(os.path.join(self.rl, "move_rl_z1.nn"))
                r = self.run_launcher("--cpu-policy", "rl")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertNotIn("RL", r.stderr)
                self.assertNotIn("move_rl_z1", r.stderr)
                self.assertEqual(sorted(self.env_lines(r)), self.VARS)
                self.assertFalse(os.path.exists(os.path.join(self.work, "rl", "move_rl_z1.nn")))
                self.assertTrue(os.path.isfile(os.path.join(self.work, "rl", "move_rl_z2.nn")))

    def test_inherited_variables_dropped(self):
        os.makedirs(self.rl)
        r = self.run_launcher(env={v: "/tmp/x" for v in self.VARS})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.env_lines(r), {})
        self.assertTrue(r.stdout.startswith("game: "))

    def test_rebuild_only_on_source_change(self):
        self.put_all()
        self.assertEqual(self.run_launcher().returncode, 0)
        st1 = os.stat(self.lib())
        r = self.run_launcher()
        self.assertEqual(r.returncode, 0, r.stderr)
        st2 = os.stat(self.lib())
        self.assertEqual((st1.st_ino, st1.st_mtime_ns), (st2.st_ino, st2.st_mtime_ns))
        with open(os.path.join(self.native, "nn", "nn_move.c"), "a") as f:
            f.write("/* changed */\n")
        r = self.run_launcher()
        self.assertEqual(r.returncode, 0, r.stderr)
        st3 = os.stat(self.lib())
        self.assertNotEqual((st2.st_ino, st2.st_mtime_ns), (st3.st_ino, st3.st_mtime_ns))
        self.assertIn("BROBOT_NN_LIB", self.env_lines(r))

    def test_refused_rl_dirs(self):
        steam = os.path.join(self.home, "Library", "Application Support", "Steam")
        for d in (os.path.join(self.repo, "weights"), os.path.join(steam, "rl")):
            with self.subTest(d=d):
                r = self.run_launcher("--rl-dir", d, rl=False)
                self.assertNotEqual(r.returncode, 0)
                self.assertEqual(r.stdout, "")


class RlDirInsideWork(FakeGame):
    """The launcher replaces files in <work>/rl, so an RL folder inside the work folder is refused."""

    DATA = b"weights" * 100

    def plant(self, folder):
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "move_rl.nn")
        with open(path, "wb") as f:
            f.write(self.DATA)
        return path

    def sha(self, path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def refused(self, work, rl_arg, weights, rl_shown):
        before = self.sha(weights)
        r = self.run_launcher("--prepare-only", "--rl-dir", rl_arg)
        self.assertEqual(r.returncode, 1, r.stderr)
        lines = r.stderr.splitlines()
        self.assertEqual(len(lines), 1, r.stderr)
        self.assertTrue(lines[0].startswith("Brotato-Brobot:"), lines[0])
        self.assertIn(rl_shown, lines[0])
        self.assertIn(work, lines[0])
        self.assertEqual(self.sha(weights), before)
        for n in ("Brotato.app", "Brotato.pck", "override.cfg", ".source"):
            self.assertFalse(os.path.exists(os.path.join(work, n)), n)

    def test_rl_dir_is_a_subfolder_of_work(self):
        rl = os.path.join(self.work, "rl")
        self.refused(self.work, rl, self.plant(rl), rl)

    def test_default_rl_dir_inside_home_work_dir(self):
        work = os.path.join(self.home, "BrotatoBrobot")
        w = self.plant(os.path.join(work, "rl"))
        before = self.sha(w)
        r = self.run_launcher("--prepare-only", "--work-dir", work, work=False)
        self.assertEqual(r.returncode, 1, r.stderr)
        lines = r.stderr.splitlines()
        self.assertEqual(len(lines), 1, r.stderr)
        self.assertTrue(lines[0].startswith("Brotato-Brobot:"), lines[0])
        self.assertIn(os.path.join(work, "rl"), lines[0])
        self.assertIn(work, lines[0])
        self.assertEqual(self.sha(w), before)
        for n in ("Brotato.app", "Brotato.pck", "override.cfg", ".source"):
            self.assertFalse(os.path.exists(os.path.join(work, n)), n)

    def test_rl_dir_symlink_into_work(self):
        rl = os.path.join(self.work, "rl")
        w = self.plant(rl)
        link = os.path.join(self.tmp, "link")
        os.symlink(rl, link)
        self.refused(self.work, link, w, link)

    def test_rl_dir_is_the_work_folder(self):
        self.refused(self.work, self.work, self.plant(self.work), self.work)

    def refused_work_rl(self, work, rl_args, weights_folder):
        files = []
        for n in ("move_rl.nn", "shop_rl.npz"):
            with open(os.path.join(weights_folder, n), "wb") as f:
                f.write(self.DATA + n.encode())
            files.append(os.path.join(weights_folder, n))
        before = [self.sha(f) for f in files]
        r = self.run_launcher("--prepare-only", *rl_args)
        self.assertEqual(r.returncode, 1, r.stderr)
        lines = r.stderr.splitlines()
        self.assertEqual(len(lines), 1, r.stderr)
        self.assertTrue(lines[0].startswith("Brotato-Brobot:"), lines[0])
        self.assertIn(os.path.join(work, "rl"), lines[0])
        self.assertIn("symbolic link", lines[0])  # the symlink refusal, not a later check
        self.assertEqual([self.sha(f) for f in files], before)
        self.assertTrue(os.path.islink(os.path.join(work, "rl")))
        self.assertEqual(os.path.realpath(os.path.join(work, "rl")), os.path.realpath(weights_folder))
        for n in ("Brotato.app", "Brotato.pck", "override.cfg", ".source"):
            self.assertFalse(os.path.exists(os.path.join(work, n)), n)

    def test_work_rl_symlink_to_weights_default_rl_dir(self):
        weights = os.path.join(self.tmp, "weights")
        os.makedirs(weights)
        os.makedirs(self.work)
        os.symlink(weights, os.path.join(self.work, "rl"))
        self.refused_work_rl(self.work, [], weights)

    def test_work_rl_symlink_to_weights_with_rl_dir(self):
        weights = os.path.join(self.tmp, "weights")
        os.makedirs(weights)
        os.makedirs(self.work)
        os.symlink(weights, os.path.join(self.work, "rl"))
        self.refused_work_rl(self.work, ["--rl-dir", weights], weights)

    def case_variant(self, root):
        os.makedirs(os.path.join(root, "BrotatoBrobot"))
        if not os.path.exists(os.path.join(root, "brotatobrobot")):
            self.skipTest("case-sensitive volume: a letter-case variant is a different folder here")

    def test_case_variant_is_refused(self):
        self.case_variant(self.tmp)
        work = os.path.join(self.tmp, "BrotatoBrobot")
        weights = self.plant(os.path.join(work, "rl"))
        rl = os.path.join(self.tmp, "brotatobrobot", "rl")
        before = self.sha(weights)
        r = self.run_launcher("--prepare-only", "--work-dir", work, "--rl-dir", rl, work=False)
        self.assertEqual(r.returncode, 1, r.stderr)
        lines = r.stderr.splitlines()
        self.assertEqual(len(lines), 1, r.stderr)
        self.assertTrue(lines[0].startswith("Brotato-Brobot:"), lines[0])
        self.assertIn(rl, lines[0])
        self.assertIn("is inside", lines[0])  # refused by the identity check of inside(), not only by -ef
        self.assertEqual(self.sha(weights), before)
        for n in ("Brotato.app", "Brotato.pck", "override.cfg", ".source"):
            self.assertFalse(os.path.exists(os.path.join(work, n)), n)

    def test_case_variant_of_missing_folders_is_refused(self):
        base = os.path.join(self.tmp, "fresh")
        os.makedirs(base)
        work = os.path.join(base, "New", "w")
        rl = os.path.join(base, "new", "W", "rl")
        r = self.run_launcher("--prepare-only", "--work-dir", work, "--rl-dir", rl, work=False)
        self.assertEqual(r.returncode, 1, r.stderr)
        lines = r.stderr.splitlines()
        self.assertEqual(len(lines), 1, r.stderr)
        self.assertTrue(lines[0].startswith("Brotato-Brobot:"), lines[0])
        self.assertIn(rl, lines[0])
        self.assertFalse(os.path.exists(os.path.join(base, "New")))

    def test_defaults_are_accepted(self):
        w = self.plant(os.path.join(self.home, "BrotatoBrobot", "rl"))
        before = self.sha(w)
        r = self.run_launcher("--prepare-only", work=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.sha(w), before)

    def test_sibling_folders_are_accepted(self):
        w = self.plant(os.path.join(self.tmp, "b"))
        before = self.sha(w)
        r = self.run_launcher("--prepare-only", "--work-dir", os.path.join(self.tmp, "a"),
                              "--rl-dir", os.path.join(self.tmp, "b"), work=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.sha(w), before)


FAKE_GAME = """#!/bin/bash
[ -n "${FAKE_GAME_PID:-}" ] && echo $$ > "$FAKE_GAME_PID"
port=1
for a in "$@"; do case "$a" in --bridge-port=*) port=${a#--bridge-port=} ;; esac; done
"$(dirname "$0")/Brobot" --policy helper --port "$port" --game-pid $$ >/dev/null 2>&1 &
[ -n "${FAKE_EXTRA_PID:-}" ] && echo "$FAKE_EXTRA_PID" >> .cpu_pids
[ -n "${FAKE_IGNORE_TERM:-}" ] && trap '' TERM
exec sleep "${FAKE_GAME_SECONDS:-2}"
"""


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class RealRun(FakeGame):
    """Real runs of the launcher with a fake game that starts Brobot the way the bridge does."""

    def setUp(self):
        super().setUp()
        exe = os.path.join(self.game, "Brotato.app", "Contents", "MacOS", "Brotato")
        with open(exe, "w") as f:
            f.write(FAKE_GAME)
        os.chmod(exe, 0o755)
        self.pidfile = os.path.join(self.tmp, "game.pid")
        self.procs = []
        self.extra = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        for pid in self.extra + self.read_pids(os.path.join(self.work, ".cpu_pids")) + self.game_pids():
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        super().tearDown()

    def game_pids(self):
        return self.read_pids(self.pidfile)

    @staticmethod
    def read_pids(path):
        try:
            with open(path) as f:
                return [int(x) for x in f.read().split() if x.isdigit()]
        except OSError:
            return []

    def start(self, seconds, python=None, **env):
        e = dict(os.environ, HOME=self.home, LANG="C", FAKE_GAME_PID=self.pidfile, FAKE_GAME_SECONDS=str(seconds))
        e.update(env)
        cmd = ["/bin/bash", SCRIPT, "--python", python or sys.executable, "--work-dir", self.work]
        p = subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.procs.append(p)
        return p

    def decoy(self, *args):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"] + list(args),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    def wait_running(self, p, timeout=20):
        """The fake game wrote its pid and Brobot recorded its pid; returns (game pid, brobot pid)."""
        end = time.time() + timeout
        while time.time() < end:
            g = self.game_pids()
            c = self.read_pids(os.path.join(self.work, ".cpu_pids"))
            if g and c:
                return g[0], c[0]
            if p.poll() is not None:
                self.fail("the launcher ended early: " + p.stderr.read())
            time.sleep(0.1)
        self.fail("game or Brobot did not start")

    def wait_gone(self, pid, timeout):
        end = time.time() + timeout
        while alive(pid) and time.time() < end:
            time.sleep(0.1)
        return not alive(pid)


class SignalTrap(RealRun):
    def signalled(self, sig, code, ignore_term=False):
        env = {"FAKE_IGNORE_TERM": "1"} if ignore_term else {}
        p = self.start(60, **env)
        game, brobot = self.wait_running(p)
        self.assertTrue(alive(game))
        self.assertTrue(alive(brobot))
        t0 = time.time()
        p.send_signal(sig)
        out, err = p.communicate(timeout=20)
        self.assertEqual(p.returncode, code, err)
        self.assertLess(time.time() - t0, 15)
        self.assertIn("Game closed.", out)
        self.assertTrue(self.wait_gone(game, 1), "game still running")
        self.assertTrue(self.wait_gone(brobot, 1), "Brobot still running")
        self.assertFalse(os.path.exists(os.path.join(self.work, ".launch")))

    def test_sigint(self):
        self.signalled(signal.SIGINT, 130)

    def test_sigterm(self):
        self.signalled(signal.SIGTERM, 143)

    def test_sighup(self):
        self.signalled(signal.SIGHUP, 129)

    def test_game_ignoring_term_is_killed(self):
        self.signalled(signal.SIGINT, 130, ignore_term=True)


class CleanupScope(RealRun):
    def test_other_brobot_survives(self):
        decoy = self.decoy("-E", os.path.join(HERE, "brobot_main.py"), "--port", "1")
        p = self.start(1)
        game, brobot = self.wait_running(p)
        self.assertTrue(alive(brobot))
        out, err = p.communicate(timeout=25)
        self.assertEqual(p.returncode, 0, err)
        self.assertIn("Game closed.", out)
        self.assertIsNone(decoy.poll(), "the process of another launch was stopped")
        self.assertFalse(alive(brobot))

    def test_reused_pid_is_not_signalled(self):
        decoy = self.decoy()
        # the fake game writes the decoy pid into .cpu_pids; the decoy is not brobot_main.py
        p = self.start(1, FAKE_EXTRA_PID=str(decoy.pid))
        self.wait_running(p)
        end = time.time() + 20
        while len(self.read_pids(os.path.join(self.work, ".cpu_pids"))) < 2 and time.time() < end:
            time.sleep(0.05)
        # the order of the two lines depends on which writer was first
        brobot = [x for x in self.read_pids(os.path.join(self.work, ".cpu_pids")) if x != decoy.pid][0]
        self.assertTrue(alive(brobot))
        out, err = p.communicate(timeout=25)
        self.assertEqual(p.returncode, 0, err)
        self.assertIn(decoy.pid, self.read_pids(os.path.join(self.work, ".cpu_pids")))
        self.assertIsNone(decoy.poll(), "a pid that is not brobot_main.py was stopped")
        self.assertFalse(alive(brobot))

    def test_python_path_with_a_space(self):
        d = os.path.join(self.tmp, "py dir")
        os.makedirs(d)
        py = os.path.join(d, "python 3")
        os.symlink(sys.executable, py)
        p = self.start(1, python=py)
        game, brobot = self.wait_running(p)
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(brobot)], capture_output=True, text=True).stdout
        self.assertIn(" -E " + os.path.join(HERE, "brobot_main.py"), cmd)
        self.assertTrue(alive(brobot))
        out, err = p.communicate(timeout=25)
        self.assertEqual(p.returncode, 0, err)
        self.assertFalse(alive(brobot))


class WorkFolderLock(RealRun):
    """One launch per work folder: $WORK/.launch holds the pid of the launcher that uses it."""

    def lock(self):
        return os.path.join(self.work, ".launch")

    def state(self):
        files = [os.path.join(self.work, n) for n in (".cpu_pids", "override.cfg", ".source", "steam_appid.txt")]
        files.append(os.path.join(self.work, "Brotato.app", "Contents", "MacOS", "Brobot"))
        return {p: (os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in files}

    def test_second_launch_is_refused(self):
        # the stand-in game runs 20 s, so launch A is still running while B starts (checked before and after B)
        a = self.start(20)
        game, brobot = self.wait_running(a)
        self.extra += [game, brobot]
        self.assertEqual(self.read_pids(os.path.join(self.work, ".cpu_pids")), [brobot])
        self.assertTrue(alive(brobot))
        before = self.state()
        self.assertIsNone(a.poll(), "launch A ended before launch B started")
        r = self.run_launcher()
        self.assertIsNone(a.poll(), "launch A ended while launch B ran")
        self.assertEqual(r.returncode, 1, r.stderr)
        lines = r.stderr.splitlines()
        self.assertEqual(len(lines), 1, r.stderr)
        self.assertIn(self.work, lines[0])
        self.assertIn("launcher pid %d" % a.pid, lines[0])
        self.assertEqual(r.stdout, "")
        self.assertEqual(self.state(), before)
        self.assertTrue(alive(brobot))
        self.assertEqual(self.read_pids(self.lock()), [a.pid])
        out, err = a.communicate(timeout=30)
        self.assertEqual(a.returncode, 0, err)
        self.assertTrue(self.wait_gone(brobot, 10), "Brobot still running")
        self.assertFalse(os.path.exists(self.lock()))

    def test_stale_lock_of_killed_launcher(self):
        a = self.start(60)
        game, brobot = self.wait_running(a)
        self.extra += [game, brobot]
        a.kill()
        a.wait()
        for pid in (game, brobot):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.assertTrue(self.wait_gone(pid, 10))
        a.communicate(timeout=10)  # closes the pipes; the stand-in game no longer holds them
        self.assertEqual(self.read_pids(self.lock()), [a.pid])
        r = self.run_launcher("--prepare-only")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(self.lock()))

    def test_lock_with_reused_pid(self):
        other = subprocess.Popen(["sleep", "30"])
        self.procs.append(other)
        os.makedirs(self.work)
        with open(self.lock(), "w") as f:
            f.write("%d\n" % other.pid)
        r = self.run_launcher("--prepare-only")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIsNone(other.poll(), "a process that is not the launcher was signalled")
        self.assertFalse(os.path.exists(self.lock()))

    def test_prepare_only_releases_lock(self):
        r = self.run_launcher("--prepare-only")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(self.lock()))

    def test_failure_after_the_lock_releases_it(self):
        self.make_game(b"1.1.0.1")
        r = self.run_launcher("--prepare-only")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("1.2", r.stderr)
        self.assertFalse(os.path.exists(self.lock()))


class SignalBeforeGame(unittest.TestCase):
    """A signal between the traps and game=$! must not hit an unbound $game (set -u)."""

    @staticmethod
    def function(text, name):
        lines = text.split("\n")
        start = next(i for i, l in enumerate(lines) if l.startswith(name + "() {"))
        end = next(i for i in range(start, len(lines)) if lines[i] == "}" or lines[i].endswith("}") and i == start)
        return "\n".join(lines[start:end + 1])

    def test_game_set_before_first_trap(self):
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        self.assertLess(text.index('\ngame=""\n'), text.index("trap 'on_signal"))

    def test_signal_with_empty_game(self):
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        funcs = "\n".join(self.function(text, n) for n in ("T", "say", "cpu_pids", "cleanup", "on_signal"))
        with tempfile.TemporaryDirectory() as tmp:
            for sig, rc in (("INT", 130), ("TERM", 143), ("HUP", 129)):
                with self.subTest(sig=sig):
                    calls = os.path.join(tmp, "calls-" + sig)
                    # kill and wait are recorded (then run): with an empty $game on_signal must not call them
                    rec = ('kill() { echo "kill $*" >> %s; builtin kill "$@"; }\n'
                           'wait() { echo "wait $*" >> %s; builtin wait "$@"; }\n') % (shlex.quote(calls),
                                                                                     shlex.quote(calls))
                    prog = ("set -u\nPL=0\ngame=\"\"\nCPU_PIDS=%s\nENTRY=%s\n%s%s\non_signal %s\n"
                            % (shlex.quote(os.path.join(tmp, "none")), shlex.quote(os.path.join(tmp, "entry.py")),
                               rec, funcs, sig))
                    r = subprocess.run(["/bin/bash", "-c", prog], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True, timeout=30)
                    self.assertEqual(r.returncode, rc, r.stderr)
                    self.assertNotIn("unbound variable", r.stderr)
                    self.assertIn("Game closed.", r.stdout)
                    if os.path.exists(calls):
                        with open(calls) as f:
                            recorded = f.read()
                        self.assertEqual(recorded, "", "kill/wait called with an empty game: " + recorded)


if __name__ == "__main__":
    unittest.main()
