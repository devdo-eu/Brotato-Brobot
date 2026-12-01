"""BotPlayer.exe agreement with the reference series: run.py arguments from botplayer_main.DEFAULTS (after --policy) against the series
arguments in the container (a 2-player test series and a 4-player test series on eb6a391). run.py fields that change the decisions of the
movement or shop policy must be equal; harness and bridge fields (the native game takes them from the menu and the game) are in the
HARNESS list. A series --move-set entry matches when the native policy already has that value by default.

Usage (container with the harness): python3 native/defaults_test.py [menu policy, default helper rl]
Code 0: match, 1: differences (list field, series, native).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import botplayer_main  # noqa: E402
import policies  # noqa: E402
import run  # noqa: E402

# arguments of the reference series player (coop_series.child_argv without the series own options); --move-policy from the menu
SERIES = ("--shop-policy helper_shop --start-policy shop --danger 6 --endless --zone 0 "
          "--move-set EVO_GEOM=1 --puddle-k 0 --fast-base bvh,fx,shake,snd,dmg,aud --wave-seed").split()
# harness and bridge fields: game run, result saving, connection; they do not enter policy decisions
HARNESS = {"external_game", "out", "port", "host", "accept_s", "seed", "commit", "fast_base", "wave_seed",
           "endless", "zone", "audio_lock", "coop_players", "coop_policies", "coop_chars", "coop_weapons",
           "move_set", "log_allies", "dump_msgs"}


def parse(argv):
    """Namespace of run.main for the given argv (parse_args captured before the game starts)."""
    class Got(Exception):
        pass
    orig = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        raise Got(orig(self, args, namespace))
    old = sys.argv
    argparse.ArgumentParser.parse_args = grab
    sys.argv = ["run.py", "--out", "/tmp/defaults_test"] + argv
    try:
        run.main()
    except Got as g:
        return g.args[0]
    finally:
        argparse.ArgumentParser.parse_args = orig
        sys.argv = old
    raise SystemExit("run.main did not call parse_args")


def move_set_diffs(ns, policy):
    """Series --move-set entries that the native policy does not have by default (a movement or shop attribute)."""
    move, shop = policies.MOVE[policy](1), policies.SHOP["helper_shop"](1, danger=6)
    out = []
    for kv in ns.move_set:
        k, v = kv.split("=", 1)
        tgt = move if hasattr(move, k) else shop if hasattr(shop, k) else None
        if tgt is not None and float(getattr(tgt, k)) != float(v):
            out.append((f"move-set {k}", v, getattr(tgt, k)))
    return out


def check(menu):
    policy = botplayer_main.POLICIES[menu]
    nat = parse(botplayer_main.DEFAULTS + ["--move-policy", policy])
    ser = parse(SERIES + ["--move-policy", policy])
    diffs = [(k, getattr(ser, k), getattr(nat, k)) for k in sorted(vars(ser))
             if k not in HARNESS and getattr(ser, k) != getattr(nat, k)]
    diffs += move_set_diffs(ser, policy)
    for k, s, n in diffs:
        print(f"  DIFFERENT {menu}: {k}: series {s!r}, native {n!r}")
    print(f"{'OK' if not diffs else 'ERROR'} {menu}: {len(diffs)} differences in decisions")
    return not diffs


if __name__ == "__main__":
    ok = [check(m) for m in (sys.argv[1:] or ["helper", "rl"])]
    sys.exit(0 if all(ok) else 1)
