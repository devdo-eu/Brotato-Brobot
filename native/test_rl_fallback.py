"""Test of the RL fallback to helper: python3 native/test_rl_fallback.py GAME... in brotato-brobot/harness.

Without the weights file move_rl.nn (BROBOT_NN_RL_WEIGHTS pointing at a missing file) and with a broken weights file
policies.MOVE["rl"] raises no exception and on game states (states.jsonl.gz from run.py --dump-states 1) chooses exactly
the same directions as HelperMove with the same seed. With the weights (BROBOT_NN_RL_TEST pointing at move_rl.nn, brobot_nn from
BROBOT_NN_LIB) it plays the model with any number of players: on the same states with the allies list filled up to a team of
4 it chooses exactly the same directions as NNMove with the same weights. Zone nets, made from the same weights (MLK2 file):
one with an unknown input width next to the base file is refused and the base net plays on (the kernel holds one net), one
padded with zero rows to the extended (F 48) or hole (F 51) layout loads and, on states without what only F 48 adds, chooses the
directions of the base net; after that net a broken or missing file of another zone brings the base net back. Exit code
0 when they agree, 1 on a difference or an exception.
"""
import glob
import gzip
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import encode  # noqa: E402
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


def team4(s):
    s = dict(s)
    allies = list(s.get("allies") or [])
    px, py = (s.get("player") or {}).get("pos", [0, 0])
    for k in range(len(allies), 3):
        allies.append({"pos": [px + 300 * (k + 1), py], "alive": True, "hp": 10, "max_hp": 10})
    s["allies"] = allies
    return s


def check_team4(game, weights):
    rows = [(seed, team4(s)) for seed, s in states(game)]
    os.environ["BROBOT_NN_RL_WEIGHTS"] = weights
    rl = policies.MOVE["rl"](rows[0][0])
    ml = policies.NNMove(rows[0][0], model=weights)
    diff = sum(rl.decide(s).get("dir", 0) != ml.decide(s).get("dir", 0) for _, s in rows)
    print(f"team of 4 {os.path.basename(os.path.normpath(game))}: steps {len(rows)}, different {diff}, move {rl.use}")
    return diff == 0 and rl.use == "rl"


def pad(raw, extra):
    """An MLK2 file with extra zero rows of the input matrix (the first array, at offset 64)."""
    d, F = struct.unpack_from("<i", raw, 8)[0], struct.unpack_from("<i", raw, 20)[0]
    end = 64 + F * d * 4
    return raw[:20] + struct.pack("<i", F + extra) + raw[24:end] + b"\0" * (extra * d * 4) + raw[end:]


def check_zone_nets(game, weights, td):
    rows = [(seed, dict(s, projectiles_seen=[])) for seed, s in states(game)
            if not any(e.get("type") in encode.EXT_ID for e in s["enemies"] + s["enemies_seen"])]
    with open(weights, "rb") as fh:
        raw = fh.read()
    if raw[:4] != b"MLK2":
        print("zone nets: skipped (needs an MLK2 file)")
        return True
    base = os.path.join(td, "zone.nn")
    os.environ["BROBOT_NN_RL_WEIGHTS"] = base
    with open(base, "wb") as fh:
        fh.write(raw)
    seed, res = rows[0][0], {}
    for label, extra in (("base", None), ("refused", 8), ("F 51", encode.F_HOLE), ("F 48", encode.F_EXT)):
        zone = os.path.join(td, "zone_z1.nn")
        if extra:
            with open(zone, "wb") as fh:
                fh.write(pad(raw, extra))
        rl = policies.MOVE["rl"](seed)
        rl.ZONE_W, rl.FAR_FROM_VIEW, rl.FAR_MAX = 1, 1, 48
        rl.set_zone(1)
        res[label] = [rl.decide(s).get("dir", 0) for _, s in rows], rl.use, os.path.basename(rl._ml_path), rl.ml.k.F
    for label, data in (("zone 2 broken", pad(raw, 8)), ("zone 2 missing", None)):
        zone = os.path.join(td, "zone_z2.nn")
        if data:
            with open(zone, "wb") as fh:
                fh.write(data)
        elif os.path.exists(zone):
            os.remove(zone)
        rl.set_zone(1)
        z1 = os.path.basename(rl._ml_path)
        rl.set_zone(2)
        rl.ml.prev_dir = rl.prev_dir = 0
        res[label] = [rl.decide(s).get("dir", 0) for _, s in rows], rl.use, os.path.basename(rl._ml_path), rl.ml.k.F, z1
    diff = {k: sum(a != b for a, b in zip(res[k][0], res["base"][0])) for k in res}
    print(f"zone nets {os.path.basename(os.path.normpath(game))}: steps {len(rows)}, different {diff}")
    return (not any(diff.values()) and res["refused"][1:] == ("rl", "zone.nn", 32)
            and res["F 51"][1:] == ("rl", "zone_z1.nn", 51) and res["F 48"][1:] == ("rl", "zone_z1.nn", 48)
            and all(res[k][1:] == ("rl", "zone.nn", 32, "zone_z1.nn") for k in ("zone 2 broken", "zone 2 missing")))


def main():
    games = sys.argv[1:] or sorted(glob.glob(os.environ.get("ALLIES", "/d/allies") + "/*/"))
    if not games:
        raise SystemExit("no games (states.jsonl.gz)")
    ok = True
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "move_rl.nn")
        with open(bad, "wb") as fh:
            fh.write(b"MLK2" + b"\0" * 64)
        for label, path in (("no weights", os.path.join(td, "missing.nn")), ("broken weights", bad)):
            os.environ["BROBOT_NN_RL_WEIGHTS"] = path
            for g in games[:2]:
                ok = check(g, label) and ok
    weights = os.environ.get("BROBOT_NN_RL_TEST")
    if weights:
        for g in games[:2]:
            ok = check_team4(g, weights) and ok
        with tempfile.TemporaryDirectory() as td:
            for g in games[:2]:
                ok = check_zone_nets(g, weights, td) and ok
    else:
        print("team of 4: skipped (no BROBOT_NN_RL_TEST)")
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
