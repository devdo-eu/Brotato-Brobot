"""Test of brobot_main.watch_game on macOS (kqueue NOTE_EXIT): python3 native/test_watch_game_mac.py

Each case runs the watcher in its own process (it ends with os._exit(0) when the game is gone):
a. the game ends (killed, not reaped, a zombie): the watcher exits 0 within GAME_GONE_GRACE_S + 2 s;
b. the game is already gone (reaped) before the watcher starts: the same;
c. the game is a zombie before the watcher starts: the same;
d. brobot_main.py without --log (still waiting for a connection) ends within GAME_GONE_GRACE_S + 2 s of the game;
e. the main thread ends while the watcher writes a log line to a full stdout pipe (read after 3 s): a normal exit,
   no "Fatal Python error" (daemon thread holding the stdout buffer lock at interpreter shutdown).
"""
import os
import socket
import subprocess
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brobot_main  # noqa: E402

GRACE = brobot_main.GAME_GONE_GRACE_S
WATCHER = ("import sys, time; sys.path.insert(0, %r); import brobot_main; brobot_main.watch_game(int(sys.argv[1])); "
           "time.sleep(120)" % HERE)


@unittest.skipUnless(sys.platform == "darwin", "macOS only")
class WatchGameMac(unittest.TestCase):
    def setUp(self):
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()

    def game(self, code="import time; time.sleep(60)"):
        p = subprocess.Popen([sys.executable, "-c", code])
        self.procs.append(p)
        return p

    def watcher(self, pid):
        p = subprocess.Popen([sys.executable, "-c", WATCHER, str(pid)], cwd=HERE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        self.procs.append(p)
        return p

    def assert_exits(self, w, t0):
        out = w.communicate(timeout=GRACE + 2 + 5)[0]
        self.assertLessEqual(time.monotonic() - t0, GRACE + 2, out)
        self.assertEqual(w.returncode, 0, out)
        self.assertIn("ended", out)
        self.assertIn("exit after the game closed", out)

    def test_game_ends_unreaped(self):
        g = self.game()
        w = self.watcher(g.pid)
        time.sleep(3)
        self.assertIsNone(w.poll(), "the watcher ended while the game was alive")
        t0 = time.monotonic()
        g.kill()  # no wait(): the game stays a zombie
        self.assert_exits(w, t0)
        g.wait()

    def test_game_already_gone(self):
        g = self.game("pass")
        g.wait()
        t0 = time.monotonic()
        self.assert_exits(self.watcher(g.pid), t0)

    def test_game_zombie_before_start(self):
        g = self.game("pass")
        time.sleep(1.5)  # exited, not reaped
        t0 = time.monotonic()
        self.assert_exits(self.watcher(g.pid), t0)
        g.wait()


@unittest.skipUnless(sys.platform == "darwin", "macOS only")
class NoLogMac(unittest.TestCase):
    def setUp(self):
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()

    def test_no_log_ends_with_the_game(self):
        game = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.procs.append(game)
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "brobot_main.py"), "--port", str(port),
                              "--accept-s", "120", "--game-pid", str(game.pid)], cwd=HERE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        time.sleep(3)
        self.assertIsNone(p.poll(), "Brobot ended while the game was alive")
        game.kill()  # no wait(): the game stays a zombie
        t0 = time.monotonic()
        deadline = t0 + GRACE + 2 + 5
        while p.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        elapsed = time.monotonic() - t0
        self.assertIsNotNone(p.poll(), "Brobot did not end after the game was gone")
        self.assertLessEqual(elapsed, GRACE + 2)
        game.wait()


SHUTDOWN = """
import os, sys, threading, time
sys.path.insert(0, %r)
import brobot_main
# one blocking 1 MiB write fills the pipe (on macOS a pipe grows on blocking writes)
threading.Thread(target=os.write, args=(1, b"x" * (1 << 20)), daemon=True).start()
time.sleep(0.3)
brobot_main.watch_game(int(sys.argv[1]))
time.sleep(0.5)
""" % HERE


@unittest.skipUnless(sys.platform == "darwin", "macOS only")
class ShutdownMac(unittest.TestCase):
    def test_main_ends_while_a_line_is_written(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        child = subprocess.Popen([sys.executable, "-c", SHUTDOWN, str(dead.pid)], cwd=HERE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            time.sleep(3)  # nothing is read: the pipe stays full
            out, err = child.communicate(timeout=30)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        self.assertEqual(child.returncode, 0, err[-2000:])
        self.assertNotIn(b"Fatal Python error", err, err[-2000:])


@unittest.skipUnless(sys.platform == "darwin", "macOS only")
class OtherKqueueErrorMac(unittest.TestCase):
    """A kqueue error other than ESRCH never ends the process: one "not watching" line, the thread returns."""

    PROG = (
        "import errno, select, sys, time\n"
        "sys.path.insert(0, %r)\n"
        "import brobot_main\n"
        "mode, pid = sys.argv[1], int(sys.argv[2])\n"
        "if mode == 'kqueue':\n"
        "    def bad():\n"
        "        raise OSError(errno.EBADF, 'bad kqueue')\n"
        "    select.kqueue = bad\n"
        "else:\n"
        "    class KQ:\n"
        "        def control(self, *a):\n"
        "            raise OSError(errno.EPERM, 'no rights')\n"
        "    select.kqueue = KQ\n"
        "brobot_main.watch_game(pid)\n"
        "time.sleep(brobot_main.GAME_GONE_GRACE_S + 1)\n"
        "print('alive', flush=True)\n"
    ) % HERE

    def run_prog(self, mode, game_alive):
        g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            if not game_alive:
                g.kill()
                g.wait()
            r = subprocess.run([sys.executable, "-E", "-c", self.PROG, mode, str(g.pid)], cwd=HERE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=GRACE + 20)
        finally:
            if g.poll() is None:
                g.kill()
                g.wait()
        return r

    def check(self, mode, game_alive):
        r = self.run_prog(mode, game_alive)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("alive", r.stdout)
        self.assertEqual(r.stdout.count("not watching it"), 1, r.stdout)
        self.assertNotIn("exit after the game closed", r.stdout)

    def test_kqueue_creation_error_game_alive(self):
        self.check("kqueue", True)

    def test_kqueue_creation_error_game_gone(self):
        self.check("kqueue", False)

    def test_registration_eperm_game_alive(self):
        self.check("control", True)

    def test_registration_eperm_game_gone(self):
        self.check("control", False)


if __name__ == "__main__":
    unittest.main()
