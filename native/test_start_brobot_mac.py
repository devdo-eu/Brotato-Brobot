"""Tests of the macOS launcher (start_brobot_mac.sh, brobot_mac.py).

Run: python3 native/test_start_brobot_mac.py (from the repo root or from native/). Everything happens in temporary
directories with HOME overridden: the real Steam and save folders are never touched and no game is started.
"""
import hashlib
import json
import os
import shlex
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
    """Brobot next to the game executable is a two-line script that runs brobot_main.py."""

    ENTRY = os.path.join(HERE, "brobot_main.py")

    def brobot(self):
        return os.path.join(self.work, "Brotato.app", "Contents", "MacOS", "Brobot")

    def expected(self, python):
        return '#!/bin/bash\nexec "%s" -E "%s" "$@"\n' % (python, self.ENTRY)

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


class RlKernel(unittest.TestCase):
    """RL weights check and kernel build of the launcher, in a small copy of the clone."""

    URL = "https://github.com/devdo-eu/Brotato-Brobot/releases"
    FILES = {"move_rl.nn": ("brobot_nn", b"move weights"), "shop_rl.npz": ("shop", b"shop weights"),
             "move_rl_z2.nn": ("brobot_nn_z2", b"zone 2 weights")}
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
        for n in ("nn_move.c", "nn_shop.c", "build_nn_mac.sh"):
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


if __name__ == "__main__":
    unittest.main()
