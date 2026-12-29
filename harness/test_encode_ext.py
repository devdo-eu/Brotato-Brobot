"""Test of the extended input layout (encode ext=True, F 48): the base columns stay as they are, the added columns carry the
slash, pillar, orbit, hitbox and shot data, and projectiles cut by threat_view come back only when they will pass close.
Run: python3 test_encode_ext.py (harness directory)."""
import math
import encode as E
import kinematics


def close(a, b):
    return all(abs(x - y) < 1e-9 for x, y in zip(a, b))


def rows(out, c):
    return [r for r, k in zip(out[0], out[1]) if k == c]


P = {"pos": [1000.0, 700.0], "speed": 450.0, "r": 21, "vel": [0.0, 0.0], "hp": 20, "max_hp": 20}
slash = {"pos": [1100.0, 600.0], "r": 10, "dmg": 5,
         "slash": {"seg": [[1100.0, 600.0], [1100.0, 800.0]], "dir": [0.0, 1.0], "half_w": 25.0, "t_on": 0.4, "t_off": 0.7,
                   "active": False}}
pillar = {"pos": [900.0, 700.0], "r": 40, "dmg": 8, "arming": True, "t_active": 0.8}
orbit = {"pos": [1000.0, 850.0], "r": 8, "dmg": 3, "center": [1000.0, 950.0], "omega": 1.5, "orbit_r": 100.0}
fast = {"pos": [1500.0, 700.0], "vel": [-900.0, 0.0], "r": 8, "dmg": 3}  # 500 px away, passes the player in 0.56 s
away = {"pos": [1500.0, 700.0], "vel": [900.0, 0.0], "r": 8, "dmg": 3}
far_orbit = {"pos": [1000.0, 1100.0], "r": 8, "dmg": 3, "center": [1200.0, 1100.0], "omega": 3.0, "orbit_r": 200.0}
enemies = [{"id": 1, "type": "scaled_goblin_shark_stats", "pos": [1050.0, 700.0], "hit_pos": [1050.0, 676.0], "r": 20, "hp": 10},
           {"id": 2, "type": "diplocaulus_stats", "pos": [1000.0, 620.0], "r": 20, "hp": 10, "attack": "shoot", "shoot_cd": 1.5,
            "shoot_range": [0, 400]}]
state = {"player": P, "enemies": enemies, "projectiles": [slash, pillar, orbit, fast, away, far_orbit], "materials": [],
         "consumables": [], "map": [0, 0, 2000, 1400], "wave": 5}
v = kinematics.threat_view(state, 250.0)
assert len(v["projectiles"]) == 3 and len(v["projectiles_seen"]) == 6

base, ext = E.encode(v, 3), E.encode(v, 3, ext=True)
assert all(len(r) == E.F_BASE == E.F for r in base[0]) and all(len(r) == E.F_BASE + E.F_EXT for r in ext[0])

# 1. without the added projectiles the first columns and the categories are those of the base layout; only the type row of
#    diplocaulus differs (it shares its hash with the goblin shark)
same = E.encode(dict(v, projectiles_seen=[]), 3, ext=True)
assert [r[:E.F_BASE] for r in same[0]] == base[0] and same[1] == base[1]
assert E.type_id("diplocaulus_stats") == E.type_id("scaled_goblin_shark_stats")
own = E.EXT_ID["diplocaulus_stats"]
assert [a for a, b in zip(same[2], base[2]) if a != b] == [own] and own not in base[2]
# a state without projectiles_seen (no threat radius) works too
assert E.encode(state, 3, ext=True)[1].count(2) == 6

# 2. added projectiles: the fast one heading for the player; not the one flying away nor the orbit that stays far
pr = rows(ext, 2)
assert len(pr) == 4 and close(pr[3][:4], (1.0, 0.0, -1.8, 0.0))
assert [q["pos"] for q in E._ext_far(v, 1000.0, 700.0)] == [[1500.0, 700.0]]
# an orbit whose arc comes close is added, although its tangent leads away
near_arc = dict(far_orbit, pos=[1200.0, 1000.0], center=[1100.0, 850.0], orbit_r=math.hypot(100, 150), omega=-4.0)
assert E._ext_far({"projectiles": [], "projectiles_seen": [near_arc]}, 1000.0, 700.0) == [near_arc]

# 3. the columns
r = {tuple(x[:2]): x[E.F_BASE:] for x in pr}
assert close(r[0.2, -0.2], [0.4, 0.7, 0.2, 0.0, 0.0, 1.0, 0.2, 0.5, 0.0] + [0.0] * 7), r[0.2, -0.2]
assert close(r[-0.2, 0.0], [0.8] + [0.0] * 15)
assert close(r[0.0, 0.3], [0.0] * 9 + [0.5, 0.0, 0.5, 0.2, 0.0, 0.0, 0.0])
en = {x[0]: x[E.F_BASE:] for x in rows(ext, 1)}
assert close(en[0.1], [0.0] * 13 + [-0.48, 0.0, 0.0]) and close(en[0.0], [0.0] * 14 + [0.3, 0.8])
assert all(x[E.F_BASE:] == [0.0] * E.F_EXT for x in rows(ext, 0))
print("ok")
