"""Test of the RL movement straight from the state text (policies.RLMove.decide_text, native/nn/nn_state.c) against the way
through Python (kinematics views + encode.encode), with the nets of a release.

Container with Python 3 only:
  BROBOT_NN_LIB=/k/brobot_nn.so BROBOT_NN_RL_WEIGHTS=/m/move_rl.nn python3 native/test_move_text.py ZONE:STATES...
STATES: states.jsonl.gz of a recorded game ({"seed": ..., "state": ...} per line) or a .jsonl file with raw messages of the bridge
({"msg": "<text>"}); ZONE picks the net (move_rl_z<ZONE>.nn).
1. Every state of a game in order through two policies with the settings of the release, each with its own previous
   direction: the same directions, and how often the fast way was used.
2. run.py as in the native game (a fake bridge on a socket) with the fast way and with --dump-teacher, which turns it off: the
   same answers, steps.jsonl.gz and states.jsonl.gz.
3. Broken messages between good states, with files and without (--no-files, the native game without --log): every one gets an
   answer with a direction and the program runs on.
Exit code 0 when nothing differs.
"""
import gzip
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.join(HERE, "..", "harness")
sys.path.insert(0, H)
sys.path.insert(0, HERE)
import brobot_main  # noqa: E402
import kinematics  # noqa: E402
import policies  # noqa: E402
import run  # noqa: E402

SET = brobot_main.RELEASE_SETTINGS["rl"]


def policy(zone):
    m = policies.RLMove(1)
    for k, v in SET.items():
        if hasattr(m, k):
            setattr(m, k, v)
    m.set_zone(zone)
    assert m.use == "rl", "RL model unavailable"
    return m


def ask(c, raw):
    c.sendall(struct.pack("<I", len(raw)) + raw)
    return run.recv_msg(c)


def play(zone, texts, port, extra):
    """Answers, step records and saved states of run.py fed with texts."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "run")
        cmd = [sys.executable, os.path.join(H, "run.py"), "--external-game", "--port", str(port), "--accept-s", "30", "--out", out,
               "--move-policy", "rl", "--shop-policy", "helper_shop", "--danger", "6", "--log-allies", "--dump-states", "1",
               *(x for k, v in SET.items() for x in ("--move-set", f"{k}={v}")), *extra]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        c = None
        for _ in range(150):
            try:
                c = socket.create_connection(("127.0.0.1", port))
                break
            except OSError:
                time.sleep(0.2)
        assert c is not None, "run.py is not listening"
        assert ask(c, json.dumps({"type": "meta", "danger": 6, "dlcs": [], "zone": zone, "cpu_index": 1}).encode())["ok"]
        got = [ask(c, t) for t in texts]
        run.send_msg(c, {"type": "end", "wave": 1, "won": False, "dead": True, "waves": []})
        log = p.communicate(timeout=120)[0].decode("utf-8", "replace")
        assert p.returncode == 0, log[-2000:]
        if "--no-files" in extra:
            return got, None, None
        files = [gzip.open(os.path.join(out, n + ".jsonl.gz"), "rt", encoding="utf-8").read() for n in ("steps", "states")]
        s = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
        return got, files, (s["decisions"], s["last_wave"], s["policy_errors"], s["move_latency"]["n"] if s["move_latency"] else 0)


def broken(s):
    """Texts of a move message no bridge should send: cut, nan and inf, missing and wrong fields."""
    t = json.dumps(s, separators=(",", ":")).encode()
    e, rest = s["enemies"][0], s["enemies"][1:]

    def put(**k):
        return json.dumps(dict(s, **k), separators=(",", ":")).encode()
    out = [t[:-1], t[:len(t) - len(t) // 4], t.replace(b'"pos":[', b'"pos":[nan,', 1), t.replace(b'"wave":', b'"wave":inf,"w":', 1)]
    out += [put(enemies=[dict(e, **k)] + rest) for k in ({"pos": None}, {"pos": [1]}, {"pos": [1e300, 0]}, {"hp": "5"}, {"r": "x"},
                                                         {"vel": None}, {"type": 5}, {"type": "a\\b"})]
    out += [put(enemies=[None] + rest), put(projectiles=None), put(map=[0, 0, 5]), put(wave=None), put(player={}), t + b"xyz"]
    out += [json.dumps({k: v for k, v in s.items() if k != x}, separators=(",", ":")).encode()
            for x in ("enemies", "projectiles", "materials", "consumables", "player", "wave", "f")]
    return [x for x in out if b'"type":"move"' in x]


def main():
    bad = 0
    for i, arg in enumerate(sys.argv[1:]):
        zone, path = arg.split(":", 1)
        zone = int(zone)
        with gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8") as f:
            S = [json.loads(line) for line in f]
        S = [json.loads(r["msg"]) if "msg" in r else r["state"] for r in S]
        texts = [json.dumps(dict(s, type="move"), separators=(",", ":")).encode() for s in S]
        slow, fast = policy(zone), policy(zone)
        n_fast = diff = 0
        for s, t in zip(S, texts):
            view = kinematics.threat_view(kinematics.honest_view(s, True, True), kinematics.THREAT_R)
            want = slow.decide(view)["dir"]
            out = fast.decide_text(t, kinematics.THREAT_R)
            n_fast += out is not None
            got = fast.decide(view)["dir"] if out is None else out[0]
            diff += got != want or fast.prev_dir != slow.prev_dir or (out is not None and out[1] != s["wave"])
        cut = texts[:: max(1, len(texts) // 1500)]
        a, b = play(zone, cut, 7801 + 4 * i, []), play(zone, cut, 7802 + 4 * i, ["--dump-teacher"])
        same = [x == y for x, y in zip(a, b)]
        bad += diff + (not all(same))
        print(f"zone {zone} F={fast.ml.k.F} states {len(S)}, straight from the text {n_fast}, different directions {diff}; "
              f"run.py {len(cut)} answers, answers/files/summary the same: {same} {a[2]}", flush=True)
        s = json.loads(max(cut, key=len))
        s = {"type": "move", **{k: v for k, v in s.items() if k != "type"}}  # the bridge writes the type first
        W = broken(s)
        mix = [t for x in W for t in (x, cut[-1])]
        for j, extra in enumerate(([], ["--no-files"])):
            got = play(zone, mix, 7803 + 4 * i + j, extra)[0]
            lost = [k for k, r in enumerate(got) if not r or "dir" not in r]
            bad += len(lost)
            print(f"zone {zone} {len(W)} broken messages {' '.join(extra)}: without an answer {len(lost)} {lost[:5]}", flush=True)
    print("OK" if not bad else f"DIFFERENT {bad}")
    return 1 if bad or len(sys.argv) < 2 else 0


if __name__ == "__main__":
    sys.exit(main())
