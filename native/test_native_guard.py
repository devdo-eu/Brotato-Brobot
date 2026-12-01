"""Test of native game safeguards (bug hunt 8.11): python3 native/test_native_guard.py in brotato-botplayer/harness.

1. run.native_call: in the native game an exception gives a fallback reply and a counter, in a series it propagates up.
2. run.SafeWriter: a write error (OSError) disables the file without an exception.
3. run.py --external-game with a fake bridge (socket, frames like recv_msg/send_msg): meta, start without a weapon, shop
   and upgrade without inv, movement with a bad enemy, correct movement, end. Fallback replies, game to end, summary with
   policy_errors.
4. botplayer_main.py when LOCALAPPDATA is a file (the result directory cannot be created): log in TEMP, code 0 when
   there is no game, nothing on stderr (an exe without a console would open a PyInstaller window); open_log on such a path gives None.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.join(HERE, "..", "harness")
sys.path.insert(0, H)
import run  # noqa: E402


class A:
    external_game = True
    series_child = False


def boom():
    raise KeyError("x")


errs = {}
assert run.native_call(A, errs, "shop", boom, {"action": "go"}) == {"action": "go"} and errs == {"shop": 1}
A.external_game = False
try:
    run.native_call(A, errs, "shop", boom, None)
    raise AssertionError("series: the exception should pass through")
except KeyError:
    pass


class Full:
    def write(self, s):
        raise OSError(28, "No space left on device")

    def close(self):
        raise OSError(28, "No space left on device")


w = run.SafeWriter(Full(), "steps")
w.write("a")
w.write("b")
w.close()
assert w.dead

# 3. fake bridge
PORT = 7791
with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "run")
    p = subprocess.Popen([sys.executable, os.path.join(H, "run.py"), "--external-game", "--port", str(PORT), "--accept-s", "20",
                          "--out", out, "--move-policy", "helper", "--shop-policy", "helper_shop", "--start-policy", "shop",
                          "--danger", "6", "--fog-honest", "--view-honest"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    c = None
    for _ in range(100):
        try:
            c = socket.create_connection(("127.0.0.1", PORT))
            break
        except OSError:
            time.sleep(0.2)
    assert c is not None, "harness is not listening"

    def ask(m):
        run.send_msg(c, m)
        return run.recv_msg(c)

    assert ask({"type": "meta", "danger": 6, "dlcs": [], "zone": 0, "cpu_index": 1}) == {"ok": True}
    assert ask({"type": "start", "char": "character_x", "starting_weapons": []}) == {"weapon": ""}
    assert ask({"type": "shop", "items": [], "reroll_price": 1}) == {"action": "go"}
    assert ask({"type": "upgrade", "options": []}) == {"pick": 0}
    pl = {"hp": 10, "max_hp": 10, "pos": [500, 500], "r": 20}
    bad = {"type": "move", "f": 6, "wave": 1, "player": pl, "enemies": [{"id": 1}], "projectiles": [], "materials": []}
    assert ask(bad) == {"dir": 0}, "bad enemy: fallback answer"
    good = dict(bad, f=12, enemies=[], map=[0, 0, 2048, 1536])
    r = ask(good)
    assert "dir" in r, r
    run.send_msg(c, {"type": "end", "wave": 1, "won": False, "dead": True, "waves": []})
    c.close()
    log = p.communicate(timeout=60)[0].decode("utf-8", "replace")
    assert p.returncode == 0, log[-2000:]
    s = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
    pe = s["policy_errors"]
    assert pe.get("start") == 1 and pe.get("shop") == 1 and pe.get("upgrade") == 1, pe
    assert pe.get("view", 0) + pe.get("move", 0) >= 1, pe
    print("end_reason", s["end_reason"])
    print("fake bridge OK", pe)

# 4. result directory that cannot be created
with tempfile.TemporaryDirectory() as d:
    blocker = os.path.join(d, "file")
    open(blocker, "w").close()
    tmp = os.path.join(d, "tmp")
    os.makedirs(tmp)
    env = dict(os.environ, LOCALAPPDATA=blocker, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
    r = subprocess.run([sys.executable, os.path.join(HERE, "botplayer_main.py"), "--port", "7792", "--accept-s", "1", "--log"],
                       env=env, capture_output=True, timeout=120)
    assert r.returncode == 0 and not r.stderr and not r.stdout, (r.returncode, r.stderr[-500:])
    runs = os.listdir(os.path.join(tmp, "BrotatoBotPlayer", "runs"))
    assert len(runs) == 1, runs
    assert "the game did not connect" in open(os.path.join(tmp, "BrotatoBotPlayer", "runs", runs[0], "botplayer.log"), encoding="utf-8").read()
    sys.path.insert(0, HERE)
    import botplayer_main  # noqa: E402
    assert botplayer_main.open_log(os.path.join(blocker, "x")) is None
    print("result directory OK")

# 5. default BotPlayer.exe (no --log): a whole game through a fake bridge creates no file anywhere
with tempfile.TemporaryDirectory() as d:
    la, tmp, cwd = (os.path.join(d, n) for n in ("la", "tmp", "cwd"))
    for x in (la, tmp, cwd):
        os.makedirs(x)
    env = dict(os.environ, LOCALAPPDATA=la, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "botplayer_main.py"), "--port", "7793", "--accept-s", "20"],
                         env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    c = None
    for _ in range(150):
        try:
            c = socket.create_connection(("127.0.0.1", 7793))
            break
        except OSError:
            time.sleep(0.2)
    assert c is not None, "botplayer_main is not listening"

    def ask2(m):
        run.send_msg(c, m)
        return run.recv_msg(c)

    assert ask2({"type": "meta", "danger": 6, "dlcs": [], "zone": 0, "cpu_index": 1}) == {"ok": True}
    ask2({"type": "start", "char": "character_x", "starting_weapons": []})
    ask2({"type": "shop", "items": [], "reroll_price": 1})
    pl = {"hp": 10, "max_hp": 10, "pos": [500, 500], "r": 20}
    r = ask2({"type": "move", "f": 6, "wave": 1, "player": pl, "enemies": [], "projectiles": [], "materials": [],
              "map": [0, 0, 2048, 1536]})
    assert "dir" in r, r
    run.send_msg(c, {"type": "end", "wave": 1, "won": False, "dead": True, "waves": []})
    c.close()
    out, err = p.communicate(timeout=60)
    assert p.returncode == 0 and not out and not err, (p.returncode, err[-500:])
    made = [os.path.join(r_, f) for x in (la, tmp, cwd) for r_, ds, fs in os.walk(x) for f in fs + ds]
    assert not made, made
    print("no files by default OK")
# 6. old result directories: without --log BotPlayer.exe neither creates nor deletes anything in runs (no rotation);
# with --log it writes its own directory and removes the oldest ones so that 100 old ones stay next to its own
with tempfile.TemporaryDirectory() as d:
    la, tmp = os.path.join(d, "la"), os.path.join(d, "tmp")
    runs = os.path.join(la, "BrotatoBotPlayer", "runs")
    old = time.time() - 3 * 24 * 3600
    for k in range(105):
        x = os.path.join(runs, "20260101_%06d_p7777_1" % k)
        os.makedirs(x)
        os.utime(x, (old, old))
    os.makedirs(tmp)
    env = dict(os.environ, LOCALAPPDATA=la, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
    before = sorted(os.listdir(runs))

    def h2(*extra):
        return subprocess.run([sys.executable, os.path.join(HERE, "botplayer_main.py"), "--port", "7794", "--accept-s", "1",
                               *extra], env=env, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    r = h2()
    assert r.returncode == 0 and not r.stdout and not r.stderr, (r.returncode, r.stderr[-300:])
    assert sorted(os.listdir(runs)) == before, "runs changed without --log"
    assert os.listdir(tmp) == [] and sorted(os.listdir(la)) == ["BrotatoBotPlayer"], (os.listdir(tmp), os.listdir(la))
    r = h2("--log")
    after = sorted(os.listdir(runs))
    new = [n for n in after if n not in before]
    assert r.returncode == 0 and len(new) == 1 and len(after) == 101, (r.returncode, len(new), len(after))
    assert not set(before[:5]) & set(after) and set(before[5:]) <= set(after)
    print("rotation only with --log OK")

print("OK")
