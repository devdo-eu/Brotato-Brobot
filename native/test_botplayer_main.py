"""Test of the BotPlayer.exe result directory (run_dir_name): python3 native/test_botplayer_main.py in brotato-botplayer/harness.

1. run_dir_name: the same time, different ports or pid give different names; the name starts with the time (sorting).
2. Two botplayer_main.py processes (python3, the same path as the exe without PyInstaller) starting at once on ports 7777
   and 7778 without a game (--accept-s 1): each ends with code 0 and has its own directory in LOCALAPPDATA/BrotatoBotPlayer/runs
   with botplayer.log. Until 8.11 both went to one directory runs/<second>.
3. prune_runs: the newest keep result directories stay; never the current one, one younger than 24 h or with a foreign name.
4. One BLAS thread: importing botplayer_main sets OPENBLAS/OMP/MKL_NUM_THREADS=1, a value from the environment stays.
"""
import datetime
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import botplayer_main  # noqa: E402

t = datetime.datetime(2026, 11, 8, 13, 45, 27)
a = botplayer_main.run_dir_name(["--port", "7777"], t, 100)
b = botplayer_main.run_dir_name(["--port", "7778"], t, 100)
c = botplayer_main.run_dir_name(["--port", "7777"], t, 101)
assert a == "20261108_134527_p7777_100", a
assert len({a, b, c}) == 3, (a, b, c)
assert botplayer_main.run_dir_name([], t, 5) == "20261108_134527_p7777_5"
assert botplayer_main.run_dir_name(["--port"], t, 5) == "20261108_134527_p7777_5"

with tempfile.TemporaryDirectory() as la:
    env = dict(os.environ, LOCALAPPDATA=la)
    ps = [subprocess.Popen([sys.executable, os.path.join(HERE, "botplayer_main.py"), "--policy", pol, "--port", port,
                            "--accept-s", "1", "--log"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
          for pol, port in (("helper", "7777"), ("helper", "7778"))]
    codes = [p.wait(timeout=120) for p in ps]
    assert codes == [0, 0], codes
    runs = sorted(os.listdir(os.path.join(la, "BrotatoBotPlayer", "runs")))
    assert len(runs) == 2, runs
    assert [r.split("_")[2] for r in runs] == ["p7777", "p7778"], runs
    for r in runs:
        log = open(os.path.join(la, "BrotatoBotPlayer", "runs", r, "botplayer.log"), encoding="utf-8").read()
        assert "the game did not connect" in log, (r, log[-300:])
# 3. prune_runs: the newest keep stay; old ones are deleted, but never the current one, one younger than age_s or a foreign name
with tempfile.TemporaryDirectory() as base:
    now = 1_800_000_000
    names = [f"202611{d:02d}_120000_p7777_{d}" for d in range(1, 9)] + ["20261001_120000", "notes", "2026_x"]
    for i, n in enumerate(names):
        os.makedirs(os.path.join(base, n, "sub"))
        os.utime(os.path.join(base, n), (now - 3 * 86400, now - 3 * 86400))
    young, cur = names[1], names[2]
    os.utime(os.path.join(base, young), (now - 3600, now - 3600))
    gone = botplayer_main.prune_runs(base, os.path.join(base, cur), keep=3, now=now)
    # 9 directories with a run name, keep 3: candidates are the 6 oldest (20261001 and days 1–5), without young and cur
    assert gone == ["20261001_120000", names[0], names[3], names[4]], gone
    left = sorted(os.listdir(base))
    assert left == sorted([young, cur] + names[5:8] + ["notes", "2026_x"]), left
    assert botplayer_main.prune_runs(os.path.join(base, "none"), "x") == []
print("OK", runs)

# 4. One BLAS thread: importing botplayer_main sets OPENBLAS/OMP/MKL_NUM_THREADS=1 before the harness imports, and a value
#    from the environment stays.
code = ("import os,sys; sys.path.insert(0, %r); import botplayer_main; "
        "print(os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'], os.environ['MKL_NUM_THREADS'])") % HERE
env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
assert out == ["1", "1", "1"], out
out = subprocess.run([sys.executable, "-c", code], env=dict(env, OPENBLAS_NUM_THREADS="4"), capture_output=True, text=True,
                     check=True).stdout.split()
assert out == ["4", "1", "1"], out
print("blas OK")
