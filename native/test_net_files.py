"""Damaged, missing and swapped net files of the RL CPU: python3 native/test_net_files.py RL_DIR [GAME...]

RL_DIR: a directory with move_rl.nn, move_rl_z1.nn, move_rl_z2.nn and shop_rl.npz; BROBOT_NN_LIB: the kernel. The nets are copied
to a temporary directory with a nets.sha256 as in the release (package_release.sh). For the intact set and for every file cut
in half, with one bit flipped and missing, in each zone:
- the player program (native/brobot_main.py --policy rl) runs with a fake bridge: its reply to meta names exactly the
  files the CPU plays without (policies.net_note), the answers to a movement state and to a shop come, exit code 0;
- on the states of GAME (states.jsonl.gz from run.py --dump-states) the directions are those of Helper without the base
  net, of the base net without the zone net, and of the intact set otherwise.
Also: without the kernel library both movement and shop are Helper's; with a library from an older release (no mlk_full) the
movement is; a net swapped by hand plays when its line is removed from nets.sha256; a flipped bit without nets.sha256 is
not noticed (what the list is for). Exit code 0 when all agree.
"""
import gzip
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "harness"))
import kinematics  # noqa: E402
import nn_move  # noqa: E402
import policies  # noqa: E402

NETS = ("move_rl.nn", "move_rl_z1.nn", "move_rl_z2.nn", "shop_rl.npz")
SETTINGS = {"FAR_FROM_VIEW": 1, "FAR_MAX": 48, "ZONE_W": 1}
WIDTH = {}  # zone: columns of the input of its net, from the file (32, 48, 51 or 69)
bad = []


def ok(name, cond, info=""):
    if not cond:
        bad.append(name)
        print(f"FAILED {name} {info}", flush=True)


def make(td, src, sums=True):
    shutil.rmtree(td, ignore_errors=True)
    os.makedirs(td)
    for f in NETS:
        shutil.copy(os.path.join(src, f), td)
    if sums:
        with open(os.path.join(td, nn_move.SUMS_FILE), "w", encoding="utf-8") as fh:
            for f in NETS:
                fh.write(f"{hashlib.sha256(open(os.path.join(td, f), 'rb').read()).hexdigest()}  {f}\n")


def damage(path, how):
    raw = bytearray(open(path, "rb").read())
    if how == "missing":
        os.remove(path)
        return
    if how == "cut":
        raw = raw[:len(raw) // 2]
    else:  # bit: near the end, in the weights, so the file still has a valid header and length
        raw[len(raw) * 3 // 4] ^= 1
    with open(path, "wb") as fh:
        fh.write(raw)


def expected(f, how, zone):
    why = "missing" if how == "missing" else "damaged"
    use = {"move_rl.nn": "move", "shop_rl.npz": "shop"}.get(f, "zone" if f"_z{zone}." in f else None)
    return [{"use": use, "file": f, "why": why}] if use else []


def reply(exp, zone, f=None):
    """Reply to meta: notes when there are any; net_f, the input width of the net that plays (0 = Helper moves), by which the
    bridge cuts the enemy descriptions."""
    use = exp[0]["use"] if exp else None
    f = 0 if use == "move" else f or WIDTH[0 if use == "zone" else zone]
    return dict({"ok": True, "net_f": f}, **({"notes": exp} if exp else {}))


def talk(td, zone, lib, state=None):
    """The player program against a fake bridge: (reply to meta, reply to a movement state, exit code)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, BROBOT_NN_LIB=lib, BROBOT_NN_RL_WEIGHTS=os.path.join(td, "move_rl.nn"),
               MLSHOP_RL_WEIGHTS=os.path.join(td, "shop_rl.npz"))
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "brobot_main.py"), "--policy", "rl", "--port", str(port)], env=env)
    try:
        for _ in range(300):
            try:
                c = socket.create_connection(("127.0.0.1", port), 1)
                break
            except OSError:
                time.sleep(0.1)
        else:
            return None, None, p.poll()
        c.settimeout(20)

        def ask(m):
            raw = json.dumps(m).encode()
            c.sendall(struct.pack("<I", len(raw)) + raw)
            buf = b""
            while len(buf) < 4 or len(buf) < 4 + struct.unpack("<I", buf[:4])[0]:
                x = c.recv(65536)
                if not x:
                    return None
                buf += x
            return json.loads(buf[4:])
        with c:
            ask({"type": "hello", "nonce": 1})
            meta = ask({"type": "meta", "seed": 0, "zone": zone, "danger": 6, "players": 2, "cpu_index": 1, "variant": "rl"})
            move = ask(state) if state else {"dir": 0}
        return meta, move, p.wait(20)
    finally:
        p.kill()


def states(game, n=150):
    rows = []
    with gzip.open(os.path.join(game, "states.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line)["state"])
    return rows[-n:]


def dirs(p, rows):
    return [p.decide(kinematics.threat_view(kinematics.honest_view(s, True, True), kinematics.THREAT_R)).get("dir", 0) for s in rows]


def rl(td, zone):
    os.environ["BROBOT_NN_RL_WEIGHTS"] = os.path.join(td, "move_rl.nn")
    p = policies.MOVE["rl"](1)
    for k, v in SETTINGS.items():
        setattr(p, k, v)
    p.set_zone(zone)
    return p


def main():
    src, games = sys.argv[1], sys.argv[2:]
    lib = nn_move.default_lib()
    rows = [s for g in games for s in states(g)]
    for zone, f in enumerate(NETS[:3]):
        with open(os.path.join(src, f), "rb") as fh:
            WIDTH[zone] = struct.unpack("<i", fh.read(24)[20:])[0]
    n = 0
    with tempfile.TemporaryDirectory() as tmp:
        td = os.path.join(tmp, "ż nets")  # a non-ASCII path, as in a user directory
        make(td, src)
        want = {}
        for zone in (0, 1, 2):
            meta, move, rc = talk(td, zone, lib, rows[-1] if rows else None)
            ok(f"intact zone {zone}", meta == reply([], zone) and move and rc == 0, (meta, move, rc))
            if rows:
                want[zone] = dirs(rl(td, zone), rows)
        if rows:
            hp = policies.MOVE["helper"](1)
            helper = {}
            for zone in (0, 1, 2):
                hp = policies.MOVE["helper"](1)
                hp.set_zone(zone)
                helper[zone] = dirs(hp, rows)
            alone = os.path.join(tmp, "base")
            make(alone, src)
            for z in (1, 2):
                os.remove(os.path.join(alone, f"move_rl_z{z}.nn"))
            base = {z: dirs(rl(alone, z), rows) for z in (1, 2)}
        for f in NETS:
            for how in ("cut", "bit", "missing"):
                for zone in (0, 1, 2):
                    make(td, src)
                    damage(os.path.join(td, f), how)
                    exp = expected(f, how, zone)
                    meta, move, rc = talk(td, zone, lib, rows[-1] if rows else None)
                    n += 1
                    ok(f"{f} {how} zone {zone}", meta == reply(exp, zone) and move and rc == 0,
                       (meta, move, rc))
                    if rows:
                        use = exp[0]["use"] if exp else None
                        ok(f"{f} {how} zone {zone}: directions", dirs(rl(td, zone), rows)
                           == (helper[zone] if use == "move" else base[zone] if use == "zone" else want[zone]))
                line = nn_move.check_nets(td)
                ok(f"{f} {how}: log line", f"{f} {'missing' if how == 'missing' else 'damaged'}" in line, line)
        make(td, src)
        ok("intact: log line", nn_move.check_nets(td) == "net files: ok (4 in nets.sha256)", nn_move.check_nets(td))
        for name, nolib, why in (("no library", os.path.join(tmp, "none.so"), "missing"), ("broken library", os.path.join(tmp, "bad.so"), "unusable")):
            if why == "unusable":
                with open(nolib, "wb") as fh:
                    fh.write(b"\x7fELF" + b"\0" * 100)
            meta, move, rc = talk(td, 1, nolib, rows[-1] if rows else None)
            exp = [{"use": u, "file": os.path.basename(nolib), "why": why} for u in ("move", "shop")]
            ok(name, (meta or {}).get("notes") == exp and rc == 0, (meta, rc))
        # a library from an older release: the same file without the name of one needed function; its shop functions still work
        old = os.path.join(tmp, "old.so")
        with open(lib, "rb") as fh:
            raw = fh.read()
        with open(old, "wb") as fh:
            fh.write(raw.replace(b"\0mlk_full\0", b"\0mlk_fulX\0"))
        for zone in (0, 1, 2):
            meta, move, rc = talk(td, zone, old, rows[-1] if rows else None)
            ok(f"old library zone {zone}", meta == reply([{"use": "move", "file": "old.so", "why": "unusable"}], zone) and move and rc == 0,
               (meta, move, rc))
        # swapped by hand: the line of the file removed from the list
        shutil.copy(os.path.join(src, "move_rl_z1.nn"), os.path.join(td, "move_rl_z2.nn"))
        sums = os.path.join(td, nn_move.SUMS_FILE)
        lines = open(sums, encoding="utf-8").read().splitlines(True)
        ok("swapped net refused", (talk(td, 2, lib)[0] or {}).get("notes") == expected("move_rl_z2.nn", "bit", 2))
        with open(sums, "w", encoding="utf-8") as fh:
            fh.writelines(x for x in lines if "_z2" not in x)
        ok("swapped net without its line", talk(td, 2, lib)[0] == reply([], 2, WIDTH[1]))
        make(td, src, sums=False)
        damage(os.path.join(td, "move_rl.nn"), "bit")
        ok("no list: a flipped bit passes", talk(td, 0, lib)[0] == reply([], 0))
    print(f"{n} damaged sets, {len(rows)} states from {len(games)} games: {'OK' if not bad else 'FAILED: ' + ', '.join(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
