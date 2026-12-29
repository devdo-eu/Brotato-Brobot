"""Test of nn_state.c (state text -> net input in C) against the Python encoder, byte for byte.

Container with Python 3 only, no numpy:
  python3 test_nn_state.py --lib /k/brobot_nn.so [--n 2000] STATES...
STATES: states.jsonl.gz of recorded games ({"state": ...} per line) or .jsonl files with raw messages of the bridge
({"msg": "<text>", "prev": k}). Every state is encoded in the four layouts (32, 48, 51 and 69 columns) by encode.encode on the
views of run.py and by mlk_state. The same with enemies cut to the fields the bridge sends to an RL CPU (NET_KEYS and NET_EXT in
godot/bridge.gd): the tokens must not change, in Python either (it decides when the kernel refuses a text). Then a set of
bad texts: each must give a negative code, never a crash.
Exit code 0 when tokens, categories, types and the wave and ally counts are identical and every bad text is refused.
"""
import argparse
import ctypes as C
import gzip
import json
import os
import random
import re
import sys
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("HARNESS", os.path.join(HERE, "..", "..", "harness")))
import encode  # noqa: E402
import kinematics  # noqa: E402
import policies  # noqa: E402
import type_rows  # noqa: E402

LAYOUTS = {32: {}, 48: {"ext": True}, 51: {"hole": True}, 69: {"full": True}}
E_FRUIT = -6


def rows(path):
    f = gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")
    with f:
        for line in f:
            r = json.loads(line)
            if "msg" in r:
                yield r["msg"], int(r.get("prev", 0))
            else:
                s = r.get("state", r)
                yield json.dumps(s, separators=(",", ":")), s.get("f", 0) // 6 % 9


def net_keys():
    """{columns of the net: enemy fields the bridge sends for it}"""
    with open(os.path.join(HERE, "..", "..", "godot", "bridge.gd"), encoding="utf-8") as fh:
        t = fh.read()
    base, ext = (set(re.findall(r'"(\w+)"', re.search(rf"^const {n} := \[(.*?)\]", t, re.S | re.M).group(1))) for n in ("NET_KEYS", "NET_EXT"))
    assert len(base) > 20 and len(ext) == 3, (base, ext)
    return {32: base, 48: base | ext, 51: base, 69: base | ext}


def crowd(R, rng):
    """A state with the objects of several states of the game (more than 128 tokens, objects at equal distances)."""
    S = [json.loads(m) for m, _ in rng.sample(R, min(len(R), 12))]
    s = dict(S[0])
    for k in ("enemies", "projectiles", "materials", "consumables", "neutrals", "births", "births_info", "puddles"):
        s[k] = [o for x in S + S[:2] for o in x.get(k) or []]
    s["enemies"] = [dict(e, id=i) for i, e in enumerate(s["enemies"])]
    return json.dumps(s, separators=(",", ":")), rng.randrange(9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--n", type=int, default=2000, help="states per file, evenly spaced (0 = all)")
    ap.add_argument("states", nargs="+")
    a = ap.parse_args()
    lib = C.CDLL(a.lib)
    lib.mlk_state.argtypes = [C.c_char_p, C.c_size_t, C.c_int, C.c_int, C.c_double, C.c_void_p, C.c_void_p, C.c_void_p,
                              C.c_void_p, C.c_void_p]
    f, c, t, info = (C.c_float * (128 * 69))(), (C.c_int32 * 128)(), (C.c_int32 * 128)(), (C.c_int32 * 2)()

    assert lib.mlk_state_types("\n".join(type_rows.NAMES).encode()) == len(type_rows.NAMES)
    rl = policies.RLMove.__new__(policies.RLMove)  # only its rule of the meca fruit, without a net
    rl.helper = policies.RLFruitHelper(1)
    eat = (C.c_double * 3)(rl.RF_R, -rl.helper.EVO_LOCK, rl.helper.MF_HI)

    def native(msg, prev, F, fruit=None):
        b = msg.encode()
        return lib.mlk_state(b, len(b), prev, F, 250.0, fruit, f, c, t, info)

    rng = random.Random(1)
    keys = net_keys()
    bad = total = 0
    texts = []
    for path in a.states:
        R = list(rows(path))
        R = R[::max(1, len(R) // a.n)] if a.n else R
        texts += [m for m, _ in R[:: max(1, len(R) // 40)]]
        R += [crowd(R, rng) for _ in range(len(R) // 5)]
        cnt = {"states": len(R), "different": 0, "fog": 0, "border runs": 0, "holes": 0, "lasers": 0, "slashes": 0, "far shots": 0, "fruit": 0, "over 128": 0}
        for msg, prev in R:
            s = json.loads(msg)
            v = kinematics.threat_view(kinematics.honest_view(s, True, True), 250.0)
            px, py = s["player"]["pos"]
            fruit = rl._fruit_goal(v) is not None
            cnt["fruit"] += fruit
            cnt["fog"] += bool(s.get("fog_wave"))
            cnt["border runs"] += any(e.get("border_run") for e in s["enemies"])
            cnt["holes"] += bool(s.get("holes"))
            cnt["lasers"] += any(q.get("laser") for q in v["projectiles"])
            cnt["slashes"] += any(isinstance(q.get("slash"), dict) and not q.get("laser") for q in v["projectiles"])
            if (native(msg, prev, 32, eat) == E_FRUIT) != fruit:
                cnt["different"] += 1
            for F, kw in LAYOUTS.items():
                X, K, Y = encode.encode(v, prev, far_from_view=True, far_max=48, **kw)
                k = native(msg, prev, F)
                want = array("f", [x for w in X for x in w])
                cut = dict(s, enemies=[{q: w for q, w in e.items() if q in keys[F]} for e in s["enemies"]])
                got_all = k, bytes(f), bytes(c), bytes(t)
                vc = kinematics.threat_view(kinematics.honest_view(cut, True, True), 250.0)
                if [list(x) for x in encode.encode(vc, prev, far_from_view=True, far_max=48, **kw)] != [list(X), list(K), list(Y)]:
                    cnt["different"] += 1
                    print(f"DIFFERENT in Python with the enemy fields of the bridge, F={F} frame {s.get('f')} wave {s.get('wave')}", flush=True)
                k = native(json.dumps(cut, separators=(",", ":")), prev, F)
                if (k, bytes(f), bytes(c), bytes(t)) != got_all:
                    cnt["different"] += 1
                    print(f"DIFFERENT with the enemy fields of the bridge, F={F} frame {s.get('f')} wave {s.get('wave')}", flush=True)
                same = (k == len(X) and want.tobytes() == bytes(f)[:4 * F * k] and array("i", K).tobytes() == bytes(c)[:4 * k]
                        and array("i", Y).tobytes() == bytes(t)[:4 * k]
                        and list(info) == [s["wave"], len(s["allies"]) if "allies" in s else -1])
                if F == 48:
                    cnt["far shots"] += len(encode._ext_far(v, px, py)) > 0
                    cnt["over 128"] += k == 128
                if not same:
                    cnt["different"] += 1
                    if bad + cnt["different"] <= 5:
                        got = array("f", bytes(f)[:4 * F * max(k, 0)])
                        d = [(i // F, i % F, want[i], got[i]) for i in range(min(len(want), len(got))) if want[i] != got[i]][:5]
                        print(f"DIFFERENT F={F} frame {s.get('f')} wave {s.get('wave')}: tokens {len(X)} / {k}, info {list(info)}, "
                              f"(token, column, python, c) {d}", flush=True)
        bad += cnt["different"]
        total += len(R)
        print(os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path), cnt, flush=True)

    # texts that are not a full state: cut, changed bytes, wrong types
    refused = taken = 0
    for m in texts:
        for _ in range(10):
            cut = m[:rng.randrange(len(m))]
            refused += native(cut, 0, 69) < 0
            taken += 1
            i = rng.randrange(len(m))
            native(m[:i] + rng.choice('{}[]",:0-e.xn') + m[i + 1:], 0, 69)  # may still be valid JSON; must not crash
    for m in ("", "{}", "[]", "nan", "null", '{"type":"shop"}', '{"type":"move"}', '{"type":"move","player":1}', "[" * 100000,
              '{"type":"move","player":{"pos":[1]},"enemies":[],"projectiles":[],"materials":[],"consumables":[]}',
              '{"type":"move","player":{"pos":[1,2]},"enemies":[{}],"projectiles":[],"materials":[],"consumables":[]}',
              '{"type":"move","player":{"pos":[1,2],"x":"a\\"b"},"enemies":[],"projectiles":[],"materials":[],"consumables":[]}',
              '{"type":"move","player":{"pos":[1,nan]},"enemies":[],"projectiles":[],"materials":[],"consumables":[]}'):
        refused += native(m, 0, 32) < 0
        taken += 1
    print(f"states {total}, enemy fields {[len(v) for v in keys.values()]}, different {bad}, bad texts refused {refused} of {taken}")
    return 0 if total and not bad and refused == taken else 1


if __name__ == "__main__":
    sys.exit(main())
