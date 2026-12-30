"""Test of the full input layout (encode full=True, F 69): the columns of the ext and hole layouts side by side, two player columns,
fixed type rows, move targets far outside the map dropped, up to 8 puddles.
Run: python3 test_encode_full.py (harness directory)."""
import json
import os
import encode as E
import kinematics
import type_rows

HERE = os.path.dirname(os.path.abspath(__file__))
B, X, H = E.F_BASE, E.F_BASE + E.F_EXT, E.F_BASE + E.F_EXT + E.F_HOLE
assert H + E.F_PL == E.F_BASE + E.F_FULL == 69


def rows(out, c):
    return [r for r, k in zip(out[0], out[1]) if k == c]


# 1. a recorded jungle state with holes: base, ext and hole columns are those of the other layouts
s = json.load(open(os.path.join(HERE, "test_holes_s118.json")))
s["player"].update(dodge=0.25, hit_prot=2)
for e in s["enemies"]:
    e.pop("move_target", None)  # case 3
s["projectiles"] = [{"pos": [s["player"]["pos"][0] + 100.0, s["player"]["pos"][1]], "r": 40, "dmg": 8, "arming": True, "t_active": 0.8}]
v = kinematics.threat_view(s, 250.0)
full, ext, hole = E.encode(v, 3, full=True), E.encode(v, 3, ext=True), E.encode(v, 3, hole=True)
assert all(len(r) == 69 for r in full[0]) and full[1] == ext[1]
assert [r[:X] for r in full[0]] == ext[0]
assert full[0][0][X:H] == hole[0][0][B:] and any(full[0][0][X:H])
assert full[0][0][H:] == [0.25, 0.4] and all(r[X:] == [0.0] * (E.F_HOLE + E.F_PL) for r in full[0][1:])
s["player"].update(hit_prot=9)
assert E.encode(kinematics.threat_view(s, 250.0), 3, full=True)[0][0][H:] == [0.25, 1.0]
del s["player"]["hit_prot"], s["player"]["dodge"]
assert E.encode(kinematics.threat_view(s, 250.0), 3, full=True)[0][0][H:] == [0.0, 0.0]

# 2. type rows: one per name, the rows of names already in the table never move (the trained nets depend on them)
assert len(set(type_rows.ROW.values())) == len(type_rows.NAMES) == 363 and max(type_rows.ROW.values()) < type_rows.N_TYPES
assert [type_rows.type_id(n) for n in (None, "", "no_such_name", "acid", "wandering_bot_stats")] == [0, 0, 1, 2, 364]
P = {"pos": [1000.0, 700.0], "speed": 450.0, "r": 21, "vel": [0.0, 0.0], "hp": 20, "max_hp": 20}
two = [{"id": i, "type": t, "pos": [1000.0 + 50 * i, 700.0], "r": 20, "hp": 10, "move_target": mt} for i, (t, mt) in enumerate(
    [("diplocaulus_stats", [1100.0, 800.0]), ("scaled_goblin_shark_stats", [-250.0, 700.0]), ("bat_stats", [1000.0, 1800.0])], 1)]
st = {"player": P, "enemies": two, "projectiles": [], "materials": [], "consumables": [], "map": [0, 0, 2000, 1400], "wave": 5,
      "puddles": [{"pos": [1000.0 + 10 * i, 700.0], "r": 30, "dmg": 1, "t_left": 2.0, "kind": "acid"} for i in range(10)]}
a, b = E.encode(st, 0, full=True), E.encode(st, 0)
assert [t for t, c in zip(a[2], a[1]) if c == 1] == [type_rows.ROW[e["type"]] for e in two]

# 3. the move target up to 300 px outside the map stays, farther away it is dropped; the other layouts keep both
assert [r[30:32] for r in rows(a, 1)] == [[0.2, 0.2], [-2.5, 0.0], [0.0, 0.0]]
assert [r[30:32] for r in rows(b, 1)] == [[0.2, 0.2], [-2.5, 0.0], [0.0, 2.2]]

# 4. puddles
assert len(rows(a, 4)) == 8 and len(rows(b, 4)) == 4
print("test_encode_full: OK")
