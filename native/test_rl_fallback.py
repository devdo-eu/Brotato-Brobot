"""Test of the RL fallback to helper: python3 native/test_rl_fallback.py GAME... in brotato-botplayer/harness.

Without the weights file move_rl.mlk2 (MLK2_RL_WEIGHTS pointing at a missing file) and with a broken weights file
policies.MOVE["rl"] raises no exception and on game states (states.jsonl.gz from run.py --dump-states 1) chooses exactly
the same directions as HelperMove with the same seed. Exit code 0 when they agree, 1 on a difference or an exception.
"""
import glob
import gzip
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import kinematics  # noqa: E402
import policies  # noqa: E402


def states(game, n=400):
    out = []
    with gzip.open(os.path.join(game, "states.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            s = row["state"]
            out.append((row["seed"], kinematics.threat_view(kinematics.honest_view(s, True, True), kinematics.THREAT_R)))
            if len(out) >= n:
                break
    return out


def check(game, label):
    rows = states(game)
    rl = policies.MOVE["rl"](rows[0][0])
    hp = policies.MOVE["helper"](rows[0][0])
    diff = sum(rl.decide(s).get("dir", 0) != hp.decide(s).get("dir", 0) for _, s in rows)
    print(f"{label} {os.path.basename(os.path.normpath(game))}: steps {len(rows)}, different {diff}, move {rl.use}, model {rl.ml}")
    return diff == 0 and rl.use == "helper" and rl.ml is None


def main():
    games = sys.argv[1:] or sorted(glob.glob(os.environ.get("ALLIES", "/d/allies") + "/*/"))
    if not games:
        raise SystemExit("no games (states.jsonl.gz)")
    ok = True
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "move_rl.mlk2")
        with open(bad, "wb") as fh:
            fh.write(b"MLK2" + b"\0" * 64)
        for label, path in (("no weights", os.path.join(td, "missing.mlk2")), ("broken weights", bad)):
            os.environ["MLK2_RL_WEIGHTS"] = path
            for g in games[:2]:
                ok = check(g, label) and ok
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
