"""Brobot: the CPU player process for the game (bridge --bridge-cpu=1, CPU player in co-op); Brobot.exe on Windows,
Brobot on Linux.

Without arguments run.py --external-game with the Helper settings (helper + helper_shop, weapon from choose_start, fog,
camera frame, threat radius 250, puddles without cost); danger comes from meta (the human's menu choice). Command-line
arguments go after the defaults, so they override them (e.g. --port).

No files by default: without --log (and without --out) Brobot.exe writes nothing (run.py --no-files, output to devnull).
--log writes the game result and brobot.log to %LOCALAPPDATA%\\BrotatoBrobot\\runs\\<time>_p<port>_<pid>
(run_dir_name; on Linux ~/BrotatoBrobot/runs), for bug reports.

--policy helper|rl (first argument, default helper): the CPU player type. helper moves and buys by the Helper rules
(policies.HelperMove, helper_shop). rl moves with the RL model (policies.RLMove, move_rl.nn next to the exe; the exe
must be built with the network kernel, build_brobot.sh with ML=...) and buys with the RL shop model (policies.RLShop,
shop_rl.npz next to the exe; without it helper_shop).

--replay OUTPUT GAME...: movement decisions on saved states (states.jsonl.gz from --dump-states 1) on the same path
as run.py (honest_view, threat_view, decide), one JSON line per state; for comparing Brobot.exe with the harness in Docker.
With --policy before --replay it computes the chosen policy.

--shop-replay OUTPUT SHOP GAME...: answers of a shop policy (policies.SHOP key, e.g. rl or helper_shop) to the shop,
upgrade and item_box messages in msgs.jsonl.gz of each game (--dump-msgs), a fresh policy per game; one JSON line per
message. The model for nn comes from the SHOP_MODEL environment variable. For comparing the RL shop in the exe with numpy.
"""
import datetime
import gzip
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback

# One BLAS thread for the ml movement model: set before the first import of anything that could pull in numpy.
# mlmodel.py does the same, but only when numpy is not loaded yet; after an earlier import OpenBLAS takes threads on all
# cores and a d256 L4 decision takes about 1.5 s instead of about 7 ms (measured on 1 core). A value from the
# environment takes precedence.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import kinematics  # noqa: E402
import policies  # noqa: E402
import run  # noqa: E402

# Decision settings like in the helper reference series (coop*_det2_hlp): puddles without cost (--puddle-k 0),
# camera frame and fog (--view-honest, --fog-honest); agreement test: native/defaults_test.py. Danger from meta.
DEFAULTS = ["--external-game", "--move-policy", "helper", "--shop-policy", "helper_shop", "--start-policy", "shop",
            "--danger", "6", "--fog-honest", "--view-honest", "--puddle-k", "0", "--log-allies", "--dump-msgs"]
# --dump-msgs: full shop, upgrade and crate messages into msgs.jsonl.gz, for an offline shop replay on
# states from the user games (native CPU buys fewer weapons than in the hh1 series at the same offers)
# --policy: name in the co-op menu (= policies.MOVE key)
# rl: movement of the RL model (version 3 since v1.2.13) through the network kernel (policies.RLMove, weights move_rl.nn next to the exe) and the S3
# shop (policies.RLShop, shop_rl.npz next to the exe); in the bridge menu as "+ CPU RL"
# RELEASE_SETTINGS: movement policy attributes set by the exe (in test series through --move-set); in the game through
# --move-set, in --replay through setattr (the exe check compares the same settings). Helper goes for meca fruit
# (policies.HelperMove.MECA_FRUIT, since v1.2.9).
# the RL CPU goes for meca fruit through the shadow helper (policies.RLMove.RL_FRUIT, since v1.2.9)
# v1.2.11: the RL CPU shop masks celery_tea, peacock and scarf (policies.NNShop.RL_BAN_RISKY); --move-set sets an
# attribute of the shop policy, --shop-replay too
# v1.2.11: the Helper shop prices next-wave enemy buffs (policies.HelperShop)
# v1.2.13: the RL movement model RL movement model v3 was trained with enemy_far only from the player's view and a limit of 48 far
# tokens (policies.NNMove.FAR_FROM_VIEW/FAR_MAX); these weights need those settings. The old weights (v2, up to v1.2.12)
# play with FAR_FROM_VIEW=0 FAR_MAX=0. --move-set on the command line wins over RELEASE_SETTINGS.
# v1.2.13: ball_and_chain pricing in the Helper shop (policies.HelperShop.BALL_CHAIN_PRICE) and its ban in the RL shop
# (policies.NNShop.RL_BAN_BALL_CHAIN) are on by default in policies.py
# v1.2.15: a separate RL net for zone 2 (policies.RLMove.ZONE_W) from move_rl_z<zone>.nn next to move_rl.nn when the
# file is in the release (sha256 in move_rl.txt, line brobot_nn_z2); without the file the base weights as in v1.2.14.
# The Helper skips silesaurus as a target in zone 2 (policies.HelperMove.SIL_SKIP, by zone in policies.py).
RELEASE_SETTINGS = {"helper": {"MECA_FRUIT": 1, "CELERY_BAN": 2, "NEXT_WAVE_PEACOCK": 1, "NEXT_WAVE_PENALTY": 3, "EARLY_RISKY_BAN": 9},
              "rl": {"RL_FRUIT": 1, "RL_BAN_RISKY": 1, "FAR_FROM_VIEW": 1, "FAR_MAX": 48, "ZONE_W": 1}}
POLICIES = {"helper": "helper", "rl": "rl"}


def replay(out, games, view=True, fog=True, policy="helper"):
    """States of each game in order through a fresh policy with the game seed (policy state as in the game with --dump-states 1)."""
    with open(out, "w", encoding="utf-8") as f:
        for g in games:
            move = None
            with gzip.open(os.path.join(g, "states.jsonl.gz"), "rt", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    if move is None:
                        move = policies.MOVE[policy](row["seed"])
                        for k, v in RELEASE_SETTINGS.get(policy, {}).items():
                            setattr(move, k, v)
                        # zone and CPU index from the game's meta.json (as run.py with meta from the bridge): SHOT_PRED,
                        # SIL_SKIP and the zone net by zone; exe check data without meta.json plays as before
                        mp = os.path.join(g, "meta.json")
                        if os.path.exists(mp):
                            meta = json.load(open(mp, encoding="utf-8"))
                            if meta.get("zone") is not None and hasattr(move, "set_zone"):
                                move.set_zone(meta["zone"])
                            if meta.get("cpu_index") is not None and hasattr(move, "coop_index"):
                                move.coop_index(meta["cpu_index"])
                            print(f"replay: {os.path.basename(os.path.normpath(g))} zone {meta.get('zone')} cpu {meta.get('cpu_index')} "
                                  f"SHOT_PRED {getattr(move, 'SHOT_PRED', None)} SIL_SKIP {getattr(move, 'SIL_SKIP', None)}", file=sys.stderr, flush=True)
                    s = row["state"]
                    v = kinematics.threat_view(kinematics.honest_view(s, view, fog), kinematics.THREAT_R)
                    f.write(json.dumps({"g": os.path.basename(os.path.normpath(g)), "f": s["f"],
                                        "dir": move.decide(v).get("dir", 0)}) + "\n")


def shop_replay(out, shop_name, games, policy=None):
    model = os.environ.get("SHOP_MODEL")
    with open(out, "w", encoding="utf-8") as f:
        for g in games:
            with gzip.open(os.path.join(g, "msgs.jsonl.gz"), "rt", encoding="utf-8") as fh:
                ms = [json.loads(x) for x in fh]
            meta = next((m for m in ms if m.get("type") == "meta"), {})
            danger = int(meta.get("danger", 6))
            shop = policies.SHOP[shop_name](0, danger=danger, **({"model": model} if model else {}))
            if hasattr(shop, "d6"):
                shop.d6 = danger >= 5
                shop.K_DPS = 1.0 if shop.d6 else policies.weapon_value.K_DPS
            if meta.get("players"):
                shop.team_n = int(meta["players"])
            if hasattr(shop, "coop_index"):
                shop.coop_index(meta.get("cpu_index"))
            if hasattr(shop, "events"):
                shop.events = meta.get("events")  # NEXT_WAVE_PENALTY like run.py on the meta message
            # release settings as in the game (--move-set goes to the shop when it has the attribute)
            # policy: the variant from --policy (e.g. helper with helper_shop), without it the shop key (rl)
            for k, v in RELEASE_SETTINGS.get(policy or POLICIES.get(shop_name, shop_name), {}).items():
                if hasattr(shop, k):
                    setattr(shop, k, v)
            for i, m in enumerate(ms):
                t = m.get("type")
                if t not in ("shop", "upgrade", "item_box"):
                    continue
                r = shop.shop(m) if t == "shop" else shop.upgrade(m) if t == "upgrade" else shop.item_box(m)
                f.write(json.dumps({"g": os.path.basename(os.path.normpath(g)), "i": i, "t": t, "r": r}) + "\n")


def run_dir_name(argv, now=None, pid=None):
    """Result directory in runs: start second, port and pid. The bridge launches a separate Brobot.exe on the port of each CPU
    (7777 + k); after "New run" all start at once, and with only the second in the name (until 8.11) two CPUs wrote to
    one directory (one summary lost, steps.jsonl.gz interleaved). The beginning of the name as before, it sorts
    by time."""
    port = argv[argv.index("--port") + 1] if "--port" in argv[:-1] else "7777"
    now = now or datetime.datetime.now()
    return f"{now.strftime('%Y%m%d_%H%M%S')}_p{port}_{pid if pid is not None else os.getpid()}"


RUN_RE = re.compile(r"^\d{8}_\d{6}(?:_p\d+_\d+)?$")
KEEP_RUNS = 100  # result directories stay in runs
KEEP_AGE_S = 24 * 3600  # never deletes a directory younger than this


def prune_runs(base, current, keep=KEEP_RUNS, age_s=KEEP_AGE_S, now=None):
    """Deletes the oldest result directories in base beyond keep; only names from run_dir_name (or the old ones, a bare second),
    never current or a directory modified in the last age_s. Several Brobot.exe at once (CPUs after "New run") may delete
    the same one: deletion errors are skipped. Returns the list of deleted names."""
    now = now or time.time()
    try:
        names = sorted(n for n in os.listdir(base) if RUN_RE.match(n) and os.path.isdir(os.path.join(base, n)))
    except OSError:
        return []
    gone = []
    for n in names[:max(len(names) - keep, 0)]:
        p = os.path.join(base, n)
        try:
            if os.path.abspath(p) == os.path.abspath(current) or now - os.path.getmtime(p) < age_s:
                continue
        except OSError:
            continue
        shutil.rmtree(p, ignore_errors=True)
        gone.append(n)
    return gone


def main():
    argv = sys.argv[1:]
    policy = "helper"
    if argv[:1] == ["--policy"]:
        if len(argv) < 2 or argv[1] not in POLICIES:
            raise SystemExit(f"--policy: one of {', '.join(POLICIES)}")
        policy, argv = POLICIES[argv[1]], argv[2:]
    if argv[:1] == ["--shop-replay"]:
        shop_replay(argv[1], argv[2], argv[3:], policy=policy if sys.argv[1:2] == ["--policy"] else None)
        return
    if argv[:1] == ["--replay"]:
        replay(argv[1], argv[2:], policy=policy)
        return
    # policy selection after the defaults: argparse takes the last --move-policy
    argv = ["--move-policy", policy] + argv
    # the RL CPU buys with the S3 shop model (policies.RLShop, weights shop_rl.npz next to the exe, without them helper_shop)
    if policy == "rl":
        argv = ["--shop-policy", "rl"] + argv
    # policy settings of the exe only (RELEASE_SETTINGS); a --move-set on the command line comes later and wins
    for k, v in RELEASE_SETTINGS.get(policy, {}).items():
        argv = ["--move-set", f"{k}={v}"] + argv
    # code commit from build_brobot.sh (file in the PyInstaller bundle, or next to this script in the Workshop package
    # with the embeddable Python), into summary.json harness_commit
    cf = os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))), "brobot_commit.txt")
    if "--commit" not in argv and os.path.exists(cf):
        argv += ["--commit", "brobot_" + open(cf, encoding="utf-8").read().strip()]
    logging = "--log" in argv
    # --game-pid (from the bridge): Brobot ends by itself when the game process is gone (Quit, the window's X, a crash,
    # killed in Task Manager); an argument of the exe only, run.py does not know it
    game_pid = 0
    if "--game-pid" in argv[:-1]:
        k = argv.index("--game-pid")
        game_pid = int(argv[k + 1]) if argv[k + 1].isdigit() else 0
        argv = argv[:k] + argv[k + 2:]
    argv = [x for x in argv if x != "--log"]
    if not logging and "--out" not in argv:
        # default: no files at all; harness output goes nowhere
        sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
        sys.argv = [sys.argv[0]] + DEFAULTS + argv + ["--no-files"]
        # macOS: end with the game process without --log too (on Windows the exe keeps the --log-only watch)
        if game_pid > 0 and sys.platform == "darwin":
            watch_game(game_pid)
        try:
            run.main()
        except TimeoutError:
            sys.exit(0)
        except Exception:
            sys.exit(1)
        return
    pruned = []
    if "--out" not in argv:
        base = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "BrotatoBrobot", "runs")
        argv += ["--out", os.path.join(base, run_dir_name(argv))]
        pruned = prune_runs(base, argv[-1])
    # harness output always to brobot.log (utf-8) in the result directory: an exe without a console (--noconsole) has stdout None,
    # and a pipe or file under Windows/Wine has cp1252 or an invalid handle (UnicodeEncodeError on Polish characters)
    i = argv.index("--out") + 1
    log = open_log(argv[i])
    if log is None:
        # no space, no write permission or the path occupied by a file (bug hunt 8.11): a directory in TEMP, and without it
        # the game without saving the result; an unhandled exception would open a PyInstaller window
        alt = os.path.join(tempfile.gettempdir(), "BrotatoBrobot", "runs", os.path.basename(os.path.normpath(argv[i])))
        log = open_log(alt)
        if log is not None:
            argv[i] = alt
    sys.stdout = sys.stderr = log or open(os.devnull, "w", encoding="utf-8")
    if game_pid > 0:
        watch_game(game_pid)
    if policy == "rl":
        import nn_move
        say(f"Brobot: {nn_move.check_nets(os.path.dirname(nn_move.rl_weights()))}")
    if pruned:
        say(f"Brobot: removed old runs directories: {len(pruned)} ({pruned[0]} … {pruned[-1]})")
    sys.argv = [sys.argv[0]] + DEFAULTS + argv
    # an exe without a console: an unhandled exception opens a PyInstaller window and blocks coop.ps1, so everything goes to the log
    try:
        run.main()
        say("Brobot: end")
    except TimeoutError:
        # no game in --accept-s (warm-up in coop.ps1 or the game did not add the CPU): normal exit
        say('Brobot: the game did not connect, exiting')
        sys.exit(0)
    except Exception:
        # writing to the log can also fail (full disk), and an exception here would again open the window
        try:
            traceback.print_exc()
            sys.stdout.flush()
        except Exception:
            pass
        sys.exit(1)


GAME_GONE_GRACE_S = 5  # after the game is gone: time for a normal end (bridge_closed, summary written) before os._exit


def watch_game(pid):
    """Background thread: waits for the game process to end (WaitForSingleObject on a handle from OpenProcess;
    os.getppid kills the process under Wine, see --hello-token), then GAME_GONE_GRACE_S for a normal exit and
    os._exit(0). The onefile child process then ends by itself and the bootloader cleans up _MEI. Without a handle (the
    game is already gone or no rights) the end comes at once. On macOS the wait is a kqueue EVFILT_PROC NOTE_EXIT
    in a thread (log writes are locked against interpreter shutdown); a process that is already gone or exited but
    not reaped (zombie) counts as ended."""
    if sys.platform == "darwin":
        import atexit
        import errno
        import select
        import threading

        out_lock = threading.Lock()
        # waits for a log line the watcher is writing, then (never released) stops it starting a new one at shutdown
        atexit.register(lambda: out_lock.acquire(timeout=GAME_GONE_GRACE_S))

        def gone_mac(why):
            with out_lock:
                say(f"Brobot: game (pid {pid}) ended ({why}), exiting in {GAME_GONE_GRACE_S} s")
            time.sleep(GAME_GONE_GRACE_S)
            with out_lock:
                say("Brobot: exit after the game closed")
                try:
                    sys.stdout.flush()
                except Exception:
                    pass
            os._exit(0)

        def wait_mac():
            registered = False
            try:
                kq = select.kqueue()
                ev = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                                   flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT, fflags=select.KQ_NOTE_EXIT)
                with out_lock:
                    say(f"Brobot: watching the game process pid {pid}")
                kq.control([ev], 0, 0)
                registered = True
                kq.control(None, 1, None)
            except OSError as e:
                if e.errno != errno.ESRCH or registered:
                    with out_lock:
                        say(f"Brobot: cannot watch the game process pid {pid} (kqueue error {e.errno}), "
                            "not watching it")
                    return
                gone_mac(f"kqueue error {e.errno}")
            gone_mac("kqueue NOTE_EXIT")

        threading.Thread(target=wait_mac, daemon=True).start()
        return
    if os.name != "nt":
        return
    import ctypes
    import threading
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.WaitForSingleObject.restype = ctypes.c_uint32
    h = k32.OpenProcess(0x00100000, 0, pid)  # SYNCHRONIZE

    def gone(why):
        say(f"Brobot: game (pid {pid}) ended ({why}), exiting in {GAME_GONE_GRACE_S} s")
        time.sleep(GAME_GONE_GRACE_S)
        say("Brobot: exit after the game closed")
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os._exit(0)

    if not h:
        threading.Thread(target=gone, args=(f"no handle, error {ctypes.get_last_error()}",), daemon=True).start()
        return
    say(f"Brobot: watching the game process pid {pid}")

    def wait():
        r = k32.WaitForSingleObject(h, 0xFFFFFFFF)
        gone(f"WaitForSingleObject {r}")

    threading.Thread(target=wait, daemon=True).start()


def open_log(out):
    """brobot.log in the result directory (utf-8, line buffered) or None when the directory or file cannot be created."""
    try:
        os.makedirs(out, exist_ok=True)
        return open(os.path.join(out, "brobot.log"), "w", encoding="utf-8", buffering=1)
    except OSError:
        return None


def say(msg):
    try:
        print(msg, flush=True)
    except OSError:
        pass


if __name__ == "__main__":
    main()
