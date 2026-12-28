"""Test of Jungle holes. A hole is a capsule
blocking the character body; solo and the helper compute movement with pushing out of holes and do not walk into one when the target lies behind
the hole. Without holes in the state decisions are unchanged. Run: python3 test_holes.py (harness directory)."""
import math
import kinematics
import policies

HOLE = {"a": [965.0, 700.0], "b": [1035.0, 700.0], "r": 70.0}


def state(holes=True, mat=(1000.0, 950.0)):
    s = {"player": {"pos": [1000.0, 600.0], "speed": 450.0, "r": 21, "vel": [0.0, 0.0], "hp": 20, "max_hp": 20,
                    "hurt_pos": [1000.0, 613.0]},
         "enemies": [], "projectiles": [], "materials": [list(mat)], "consumables": [], "map": [0, 0, 2000, 1400],
         "wave": 4, "neutrals": []}
    if holes:
        s["holes"] = [dict(HOLE)]
        s["player"]["body"] = [[1000.0, 588.0], 24.0]
    return s


# 1. geometry: segment in the pos frame (body 12 px higher), radius hole + body; a point in the middle is pushed out to the edge
hl = kinematics.holes(state())
assert hl == [((965.0, 712.0), (1035.0, 712.0), 94.0)], hl
x, y = kinematics.push_out(1000.0, 650.0, hl)
assert abs(y - (712.0 - 94.0)) < 1e-6 and x == 1000.0, (x, y)
assert kinematics.push_out(1000.0, 500.0, hl) == (1000.0, 500.0)
assert kinematics.holes(state(holes=False)) == []

# 2. solo and helper: target behind the hole, without a hole in the straight-down state (5), with a hole a different direction that shifts
for cls in (policies.SoloMoveCharge, policies.HelperMove):
    d0 = cls(1).decide(state(holes=False))["dir"]
    assert d0 == 5, (cls.__name__, d0)
    m = cls(1)
    s = state()
    d1 = m.decide(s)["dir"]
    dx, dy = policies.DIRS[d1]
    # a 0.1 s step in the chosen direction after pushing out moves away from the position by at least 20 px
    nx, ny = kinematics.push_out(1000.0 + dx * 45.0, 600.0 + dy * 45.0, hl)
    moved = math.hypot(nx - 1000.0, ny - 600.0)
    print(cls.__name__, "no hole", d0, "with hole", d1, policies.DIRS[d1], "shift", round(moved, 1))
    assert d1 != 5 and moved > 20.0, (cls.__name__, d1, moved)

# 3. character right above the hole (standing state from release 10): the helper does not choose the downward direction
s = state()
s["player"]["pos"] = [1000.0, 618.0]
s["player"]["body"] = [[1000.0, 606.0], 24.0]
s["player"]["hurt_pos"] = [1000.0, 631.0]
d = policies.HelperMove(1).decide(s)["dir"]
assert d not in (0, 5), d

# 4. detour: target behind the hole crosses it, detour point beyond the end of the capsule; without a crossing the target is unchanged
w = kinematics.detour(1000.0, 618.0, 1000.0, 950.0, hl)
assert w in ((965.0 - 124.0, 712.0), (1035.0 + 124.0, 712.0)), w
assert kinematics.detour(1000.0, 500.0, 1300.0, 500.0, hl) == (1300.0, 500.0)

# 5. passage (standing state from release 10, wave 4 c4z2): character below the hole, target above it; movement like the game (0.1 s step,
# pushing out of the hole, a steep direction into the hole stands still as in the game: kinematics.hole_step); in 60 steps without a deadlock (3 steps in a row with direction != 0 and movement < 10 px), the helper
# reaches the target (the solo bot without threats stand with direction 0 because of place cost, that is not the hole)
def walk(cls, start, mat):
    m = cls(1)
    x, y = start
    stuck = 0
    for _ in range(60):
        s = state(mat=mat)
        s["player"]["pos"], s["player"]["body"], s["player"]["hurt_pos"] = [x, y], [[x, y - 12.0], 24.0], [x, y + 13.0]
        d = m.decide(s)["dir"]
        dx, dy = policies.DIRS[d]
        nx, ny = kinematics.hole_step(x, y, dx, dy, 45.0, hl)
        stuck = stuck + 1 if d and math.hypot(nx - x, ny - y) < 10.0 else 0
        x, y = nx, ny
        if stuck >= 3:
            return "stuck", (round(x), round(y))
        if math.hypot(x - mat[0], y - mat[1]) < 80.0:
            return "reached", (round(x), round(y))
    return "not stuck", (round(x), round(y))


for cls in (policies.SoloMoveCharge, policies.HelperMove):
    # last start: a CPU in Wine (release 10 with patch v1) stood 5.2 s at (1002, 937) below the end of the capsule, direction NE
    for start, mat in (((1000.0, 820.0), (1000.0, 450.0)), ((1000.0, 618.0), (1000.0, 950.0)), ((1030.0, 830.0), (980.0, 480.0)),
                       ((905.0, 798.0), (1150.0, 500.0))):
        res, end = walk(cls, start, mat)
        print(cls.__name__, "start", start, "goal", mat, res, end)
        assert res == "reached" or (res != "stuck" and cls is not policies.HelperMove), (cls.__name__, start, mat, res, end)
print("ok")

# 6. step like in the game: a direction almost perpendicular into the hole stands still, a diagonal one at the edge slides
assert kinematics.hole_step(905.0, 798.0, 0.7071, -0.7071, 45.0, hl) == (905.0, 798.0)
nx, ny = kinematics.hole_step(1000.0, 618.0, 0.7071, 0.7071, 45.0, hl)
assert nx > 1020.0 and abs(ny - 618.0) < 1e-6, (nx, ny)
print("ok")

# 7. state from the game (a 2-player test series s118 wave 4, frame 5263, --dump-states): the helper chases the carnivorus_plant behind the hole
# and stood for 7.1 s. Three local minima: the point APP_K x range in front of the plant in the hole (GOAL_HOLE), a detour from the side of the
# character when no candidate has a free second segment (DETOUR_ENDS), a direction into the hole stands still closer to the target than the
# ends of moves that pass it (STALL_PX). Walk as in 5 on the game state (world stands still, the target may be switched):
# without the fixes a deadlock, with the fixes 40 steps without a deadlock. drop: without the plant 134479 (target 134407, point in the hole).
import json
import os
S118 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_holes_s118.json")))


def walk118(fix, drop=None):
    m = policies.HelperMove(118)
    kinematics.DETOUR_ENDS = m.GOAL_HOLE = fix
    m.STALL_PX = 1.0 if fix else -1.0
    x, y = S118["player"]["pos"]
    hl118 = kinematics.holes(S118)
    stuck, path = 0, []
    for _ in range(40):
        s = json.loads(json.dumps(S118))
        if drop is not None:
            s["enemies"] = [e for e in s["enemies"] if e.get("id") != drop]
        p = s["player"]
        ox, oy = x - p["pos"][0], y - p["pos"][1]
        p["pos"] = [x, y]
        p["body"][0] = [p["body"][0][0] + ox, p["body"][0][1] + oy]
        if p.get("hurt_pos"):
            p["hurt_pos"] = [p["hurt_pos"][0] + ox, p["hurt_pos"][1] + oy]
        v = kinematics.threat_view(kinematics.honest_view(s, True, True), kinematics.THREAT_R, 0.0, 11)
        d = m.decide(v)["dir"]
        dx, dy = policies.DIRS[d]
        n = math.hypot(dx, dy) or 1.0
        nx, ny = kinematics.hole_step(x, y, dx / n, dy / n, p["speed"] * 0.1, hl118)
        stuck = stuck + 1 if d and math.hypot(nx - x, ny - y) < 10.0 else 0
        x, y = nx, ny
        path.append(d)
        if stuck >= 3:
            return "stuck", (round(x), round(y)), path
    return "not stuck", (round(x), round(y)), path


for drop in (None, 134479):
    res0, res1 = walk118(False, drop), walk118(True, drop)
    print("s118 without", drop, "before", res0[:2], "after", res1[:2], res1[2][:12])
    assert res0[0] == "stuck" and res1[0] == "not stuck", (res0, res1)
kinematics.DETOUR_ENDS = True
print("ok")

# 8. HOLE_MASK: a net without holes in its input takes, at the edge of a hole, its next direction in which the character moves.
# The kernel is replaced by fixed logits, state S118 with the character moved relative to the first hole.


class Kernel:
    has_value = False

    def __init__(self, order):
        self.lg = [0.0] * 9
        for i, d in enumerate(order):
            self.lg[d] = 9.0 - i

    def forward_v(self, *x):
        return self.lg, 0.0


def nn_dir(order, y_off, mask, h=0):
    m = policies.NNMove.__new__(policies.NNMove)
    m.k, m.ext, m.hole, m.seed, m.rng, m.prev_dir, m.last_note, m.last, m.HOLE_MASK = Kernel(order), False, False, 1, None, 0, None, None, mask
    s = json.loads(json.dumps(S118))
    (ax, ay), (bx, _), R = kinematics.holes(s)[h]
    p = s["player"]
    ox, oy = (ax + bx) / 2 - p["pos"][0], ay - R - y_off - p["pos"][1]  # above the middle of the capsule, y_off px from its edge
    p["pos"] = [p["pos"][0] + ox, p["pos"][1] + oy]
    p["body"][0] = [p["body"][0][0] + ox, p["body"][0][1] + oy]
    return m.decide(s)["dir"], m.prev_dir


assert nn_dir([5, 1], 0.5, 0) == (5, 5)  # off: into the hole, as before
assert nn_dir([5, 1], 0.5, 0.5) == (1, 1)  # straight down into the hole stands still, the next direction is up
assert nn_dir([5, 0, 6, 1], 0.5, 0.5) == (6, 6)  # standing in second place is skipped, the diagonal slides
assert nn_dir([5, 1], 15.0, 0.5) == (1, 1)  # the last 15 px to the edge are less than half a step
assert nn_dir([5, 1], 200.0, 0.5) == (5, 5)  # far from the hole nothing changes
assert nn_dir([4, 1], 0.5, 0.5) == (4, 4)  # a diagonal along the edge stays
assert nn_dir([0, 1], 0.5, 0.5) == (0, 0)  # standing chosen by the net stays
assert nn_dir([5, 1], -20.0, 0.5) == (5, 5)  # body already in the hole: the usual choice
assert nn_dir([5, 1], 0.5, 9.0) == (5, 5)  # no direction reaches the threshold: the usual choice
print("HOLE_MASK ok")

# 9. hole layout of the encoder (F 51): the holes in the player token, everything else bit for bit as without it
import encode


def cols(x, y):
    s = state()
    s["player"].update(pos=[x, y], body=[[x, y - 12.0], 24.0])
    a, b = encode.encode(s, 3), encode.encode(s, 3, hole=True)
    assert [r[:encode.F_BASE] for r in b[0]] == a[0] and b[1:] == a[1:]
    assert all(len(r) == encode.F_BASE + encode.F_HOLE == 51 for r in b[0]) and not any(any(r[32:]) for r in b[0][1:])
    return b[0][0][32:]


# the capsule in the pos frame: y 712, x 965-1035, radius 94; directions 1 up, 3 right, 5 down, 7 left
h = cols(1000.0, 617.5)  # above its middle, 0.5 px from the edge
assert h[4] > 0.98 and h[0] == h[1] == h[2] == h[6] == h[7] == 0.0 and h[3] < 0.5 and h[5] < 0.5, h
assert abs(h[12] - (1 - 0.5 / 300)) < 1e-9 and h[8] == h[10] == h[14] == 0.0, h
assert abs(h[17] + (1 - 0.5 / 300)) < 1e-9 and h[16] == 0.0 and h[18] == 0.0, h
h = cols(1000.0, 418.0)  # 200 px above the edge: nothing is blocked, 200 px down to the hole
assert not any(h[:8]) and abs(h[12] - 1 / 3) < 1e-9 and h[8] == h[10] == h[11] == 0.0 and abs(h[17] + 1 / 3) < 1e-9, h
assert not any(cols(1000.0, 317.0)) and not any(cols(1500.0, 712.0))  # 301 and 371 px from the edge: zeros
h = cols(1229.0, 712.0)  # 100 px to the right of the end of the capsule: 100 px to the left, the diagonals miss
assert abs(h[14] - 2 / 3) < 1e-9 and h[13] == h[15] == 0.0 and abs(h[16] - 2 / 3) < 1e-9, h
h = cols(1000.0, 640.0)  # the body 22 px inside the hole
assert h[18] == 1.0 and not any(h[:16]) and h[17] == -1.0, h
assert encode.encode(state(holes=False), 0, hole=True)[0][0][32:] == [0.0] * encode.F_HOLE
print("hole layout ok")
