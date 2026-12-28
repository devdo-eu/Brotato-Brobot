"""Kinematics shared by the heuristic and the model: threats and time to contact for straight-line movement.

Time to contact is computed for a character standing still, and first_contact
also for movement in a given direction. There is no
scoring of directions here; only the heuristic in policies.BasicMove does that.
"""
import math

DEFAULT_BOUNDS = (0.0, 0.0, 2048.0, 1536.0)
# 0 = stay, 1..8 = N, NE, E, SE, S, SW, W, NW (y grows downward, like in the game)
DIRS = [(0.0, 0.0)] + [(math.sin(a), -math.cos(a)) for a in (i * math.pi / 4 for i in range(8))]


def bounds(s):
    m = s.get("map") or []
    if len(m) == 4 and m[2] > m[0]:
        return tuple(m)
    return DEFAULT_BOUNDS


def hurt_offset(s):
    """Offset of the player hurtbox centre relative to pos (bridge: hurt_pos, (0,-12) in the game); (0, 0) in old states."""
    p = s["player"]
    h = p.get("hurt_pos")
    return (h[0] - p["pos"][0], h[1] - p["pos"][1]) if h else (0.0, 0.0)


def enemy_wall(s, e):
    """Rectangle in which the enemy hitbox centre can move: the map edge reduced by the body radius
    (bridge: body_r), shifted by hit_pos - pos. An enemy already beyond this boundary (pushed out by others) is not
    pulled back to it. None without body_r (old states: movement without a wall, as before)."""
    br = e.get("body_r")
    if not br:
        return None
    b = bounds(s)
    hx, hy = e.get("hit_pos") or e["pos"]
    ox, oy = hx - e["pos"][0], hy - e["pos"][1]
    return (min(b[0] + br + ox, hx), min(b[1] + br + oy, hy), max(b[2] - br + ox, hx), max(b[3] - br + oy, hy))


def in_wall(w, x, y):
    return (min(max(x, w[0]), w[2]), min(max(y, w[1]), w[3])) if w else (x, y)


def threats(s):
    out = []
    for e in s["enemies"]:
        # enemy hitbox center (bridge: hit_pos), because contact is counted between collision shapes
        out.append({"kind": "enemy", "id": e["id"], "type": e.get("type"), "pos": e.get("hit_pos") or e["pos"], "vel": e["vel"],
                    "wall": enemy_wall(s, e),
                    "r": e.get("r") or 16.0, "state": e.get("state"), "attack": e.get("attack"), "boss": e.get("boss", False),
                    "shot_in": e.get("shot_in"), "shoot_cd": e.get("shoot_cd"), "move_speed": e.get("move_speed"),
                    "harmless": e.get("harmless", False), "boosted": e.get("boosted", False), "dmg": e.get("dmg"),
                    "on_death_spawn": e.get("on_death_spawn"), "spawn_type": e.get("spawn_type"),
                    # charge (bridge): direction normalized from start_shoot, times in s, charge_v = speed + charge_speed
                    "charge_dir": e.get("charge_dir"), "wind_left": e.get("wind_left"), "charge_left": e.get("charge_left"),
                    "charge_cd": e.get("charge_cd"), "charge_v": e.get("charge_v"),
                    "charge_duration": e.get("charge_duration"),
                    # movement behavior (bridge: move_kind, move_target from get_target_position)
                    "move_kind": e.get("move_kind"), "move_target": e.get("move_target")})
        # 1.2.0.1 (bridge): jump, edge-to-edge run, target anticipation, rest after a charge; in old
        # states these fields are absent and the threat dict stays as before
        for k in ("jump", "no_contact", "border_run", "anticipate", "recover_left"):
            if k in e:
                out[-1][k] = e[k]
    for p in s["projectiles"]:
        th = {"kind": "projectile", "pos": p["pos"], "vel": p["vel"], "r": p.get("r") or 8.0,
              "sinus": p.get("sinus", False), "arming": p.get("arming", False), "t_active": p.get("t_active")}
        if p.get("t_from") is not None:
            # predicted projectile (SoloMove.SHOT_PRED): appears at t_from, pos moved back by vel × t_from
            th["t_from"] = p["t_from"]
        if p.get("laser"):
            th["laser"] = p["laser"]
        if p.get("omega") is not None and p.get("center"):
            # orbiting projectile (bridge: _pivot_projectiles): center with the enemy's movement, the angle grows by omega rad/s,
            # the radius grows by grow px/s up to orbit_max
            th["orbit"] = (p["center"][0], p["center"][1], *(p.get("center_vel") or [0.0, 0.0]), p.get("angle", 0.0),
                           p["omega"], p.get("orbit_r", 0.0), p.get("grow", 0.0), p.get("orbit_max", 0.0))
        if p.get("slash"):
            th["slash"] = p["slash"]
        if p.get("w_k") is not None:
            # contact weight multiplier (lag_predict: the zone of a slash fired within the lag window, SoloMove._contact_w)
            th["w_k"] = p["w_k"]
        if p.get("group") is not None and p.get("center") and p.get("omega") is None:
            # bullet hell group bullet (bridge: GroupOfBullet): orbits the group node; the angular velocity and the radius
            # increment come from vel relative to center_vel
            cx, cy = p["center"]
            cvx, cvy = p.get("center_vel") or [0.0, 0.0]
            rx, ry = p["pos"][0] - cx, p["pos"][1] - cy
            r2 = rx * rx + ry * ry
            if r2 > 1.0:
                wx, wy = p["vel"][0] - cvx, p["vel"][1] - cvy
                rr = math.sqrt(r2)
                th["orbit"] = (cx, cy, cvx, cvy, math.atan2(ry, rx), (rx * wy - ry * wx) / r2, rr,
                               max((rx * wx + ry * wy) / rr, 0.0), GROUP_R_MAX)
        out.append(th)
    for b in s.get("births", []):
        out.append({"kind": "birth", "pos": b, "vel": [0.0, 0.0], "r": 16.0})
    return out


GROUP_R_MAX = 240.0  # circle_of_bullets_0: radius 80 -> 240 -> 80 px


def slash_gap(sl, t, x, y, pr):
    """Gap to a slash (bridge: slash) after t s: a capsule around the segment seg swept by the collision rectangle,
    radius half_w; it hurts only in the hitbox activity window [t_on, t_off], None outside it."""
    if t < sl["t_on"] or t > sl["t_off"]:
        return None
    (ax, ay), (bx, by) = sl["seg"]
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    u = 0.0 if L2 <= 0 else min(max(((x - ax) * vx + (y - ay) * vy) / L2, 0.0), 1.0)
    return math.hypot(x - ax - u * vx, y - ay - u * vy) - sl["half_w"] - pr


def holes(s):
    """Jungle holes (bridge: s["holes"], capsules a–b, r) as segments in the character pos coordinates with radius
    r + body radius: the body (player["body"] = [centre, r], circle 24 shifted by -12 in y) collides with a hole,
    while solo computes pos positions. Empty list when the state has no holes."""
    hs = s.get("holes")
    if not hs:
        return []
    p = s["player"]
    b = p.get("body") or [None, 0.0]
    bx, by = (b[0][0] - p["pos"][0], b[0][1] - p["pos"][1]) if b[0] else (0.0, -12.0)
    br = b[1] or 24.0
    return [((h["a"][0] - bx, h["a"][1] - by), (h["b"][0] - bx, h["b"][1] - by), h["r"] + br) for h in hs]


def push_out(x, y, hl):
    """Position pushed out of the capsules hl (from holes) along the normal, like wall collision resolution: movement
    into the hole stays at the edge, the tangential component slides the character along it."""
    for (ax, ay), (bx, by), R in hl:
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        u = 0.0 if L2 <= 0 else min(max(((x - ax) * vx + (y - ay) * vy) / L2, 0.0), 1.0)
        cx, cy = ax + u * vx, ay + u * vy
        d = math.hypot(x - cx, y - cy)
        if d < R:
            if d < 1e-6:
                x, y = cx, cy - R
            else:
                x, y = cx + (x - cx) / d * R, cy + (y - cy) / d * R
    return x, y


HOLE_STALL = 0.9  # cosine of the angle of entry into a hole beyond which the game does not move the character (release 10, Wine: −0.99 stands)


def hole_step(x, y, dx, dy, s, hl):
    """Step of s px in direction (dx, dy) with holes as in unit.gd (test_motion and one slide with margin 0.08): on
    contact with a hole (distance from the capsule axis < R + s) and a direction into it steeper than HOLE_STALL the character stands
    (in the game the slide stays within the contact margin), otherwise movement with push-out from the hole (push_out)."""
    for (ax, ay), (bx, by), R in hl:
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        u = 0.0 if L2 <= 0 else min(max(((x - ax) * vx + (y - ay) * vy) / L2, 0.0), 1.0)
        cx, cy = ax + u * vx, ay + u * vy
        d = math.hypot(x - cx, y - cy)
        if 1e-6 < d < R + s and (dx * (x - cx) + dy * (y - cy)) / d < -HOLE_STALL * math.hypot(dx, dy):
            return x, y
    return push_out(x + dx * s, y + dy * s, hl)


def hole_free(x, y, dx, dy, s, hl, k, n=6):
    """True when a step of s px in direction (dx, dy) moves the character by at least k * s with holes hl (hole_step over n
    frames, a 0.1 s decision). A body already inside a capsule (deeper than 3 px) gives True: hole_step does not describe the
    game there. Agreement with the game at the edge of a hole (90 games): 100% for an angle to the normal of 0-15 degrees,
    61-75% for 15-30, at most 8% above 30."""
    x0, y0 = x, y
    for (ax, ay), (bx, by), R in hl:
        if seg_dist(x, y, [(ax, ay), (bx, by)]) < R - 3.0:
            return True
    for _ in range(n):
        x, y = hole_step(x, y, dx, dy, s / n, hl)
    return math.hypot(x - x0, y - y0) >= k * s


def seg_seg_dist(p, q, a, b):
    """Distance between segments p–q and a–b (0 if they intersect)."""
    def orient(o, s, t):
        return (s[0] - o[0]) * (t[1] - o[1]) - (s[1] - o[1]) * (t[0] - o[0])
    o1, o2, o3, o4 = orient(p, q, a), orient(p, q, b), orient(a, b, p), orient(a, b, q)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return 0.0
    return min(seg_dist(p[0], p[1], [a, b]), seg_dist(q[0], q[1], [a, b]),
               seg_dist(a[0], a[1], [p, q]), seg_dist(b[0], b[1], [p, q]))


DETOUR_M = 30.0  # margin of the detour point past the hole's edge (px)
DETOUR_ENDS = True  # without a candidate with a free second segment the detour goes through the capsule's end


def detour_key(px, py, gx, gy, hl, prefer=None):
    """Movement target with holes: when the segment pos–target crosses a hole (capsule from holes), a detour point behind one
    end of the capsule or at its side (shortest path pos–point–target; the first leg may cut the edge, the second avoids
    the hole); without a crossing the target is unchanged. Returns (point, key), key (hole, candidate) or None. prefer: the key
    from the previous decision, which wins as long as it is admissible (without it a place cost pulling towards the map centre
    flips the character between sides of the detour). Without a detour, a direction at a target behind a hole is a local minimum (the end of
    the move stands at the edge nearest the target), and the game then does not move the character (unit.gd: test_motion and one slide)."""
    hit = None
    for i, (A, B, R) in enumerate(hl):
        if seg_seg_dist((px, py), (gx, gy), A, B) >= R:
            continue
        mx, my = (A[0] + B[0]) / 2, (A[1] + B[1]) / 2
        t = (mx - px) * (gx - px) + (my - py) * (gy - py)
        if hit is None or t < hit[0]:
            hit = (t, i)
    if hit is None:
        return (gx, gy), None
    hi = hit[1]
    A, B, R = hl[hi]
    vx, vy = B[0] - A[0], B[1] - A[1]
    L = math.hypot(vx, vy)
    if L < 1e-6:
        vx, vy, L = gy - py, -(gx - px), math.hypot(gx - px, gy - py) or 1.0
    ux, uy = vx / L, vy / L
    mx, my = (A[0] + B[0]) / 2, (A[1] + B[1]) / 2
    k = R + DETOUR_M
    cands = [(A[0] - ux * k, A[1] - uy * k), (B[0] + ux * k, B[1] + uy * k),
             (mx - uy * k, my + ux * k), (mx + uy * k, my - ux * k)]
    def length(j):
        w = cands[j]
        return math.hypot(w[0] - px, w[1] - py) + math.hypot(gx - w[0], gy - w[1])
    first = [j for j, w in enumerate(cands) if seg_seg_dist((px, py), w, A, B) >= R / 2]
    both = [j for j in first if seg_seg_dist(cands[j], (gx, gy), A, B) >= R - 5.0]
    # without a candidate with a free second segment (the target right behind the edge) the point on the side of the character won by length
    # and was a local minimum (a 2-player test series s118 wave 4: the helper stood at the edge); then the detour through the capsule's end
    ends = [j for j in first if j < 2] if DETOUR_ENDS else []
    ok = both or ends or first or list(range(4))
    if prefer is not None and prefer[0] == hi and prefer[1] in ok:
        j = prefer[1]
    else:
        j = min(ok, key=length)
    return cands[j], (hi, j)


def detour(px, py, gx, gy, hl, prefer=None):
    """Detour point from detour_key."""
    return detour_key(px, py, gx, gy, hl, prefer)[0]


def side_dist(x, y, gx, gy, hl, ctx):
    """Path from the move end (x, y) to the target with an active detour ctx = (px, py, wx, wy, key) from the position: an end on
    the detour point side of the position–target line computes the path as path_dist, an end on the other side (or on
    the line) computes the path through the detour point. Without this both sides of the hole give a free path to the target and the place cost flips
    the character between them. ctx None: path_dist."""
    if ctx is None:
        return path_dist(x, y, gx, gy, hl)
    px, py, wx, wy, key = ctx
    vx, vy = gx - px, gy - py
    sw = vx * (wy - py) - vy * (wx - px)
    se = vx * (y - py) - vy * (x - px)
    if se * sw > 0:
        return path_dist(x, y, gx, gy, hl, key)
    return math.hypot(wx - x, wy - y) + math.hypot(gx - wx, gy - wy)


def path_dist(x, y, gx, gy, hl, prefer=None):
    """Path from (x, y) to the target with holes: through the detour point (detour) when the straight segment crosses a hole.
    The solo target cost uses this path instead of the distance to the detour point, because the move end within the horizon passes the point."""
    wx, wy = detour(x, y, gx, gy, hl, prefer)
    if (wx, wy) == (gx, gy):
        return math.hypot(gx - x, gy - y)
    return math.hypot(wx - x, wy - y) + math.hypot(gx - wx, gy - wy)


def seg_dist(x, y, seg):
    """Distance from a point to the segment seg = [[ax, ay], [bx, by]]."""
    (ax, ay), (bx, by) = seg
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    u = 0.0 if L2 <= 0 else min(max(((x - ax) * vx + (y - ay) * vy) / L2, 0.0), 1.0)
    return math.hypot(x - ax - u * vx, y - ay - u * vy)


# Edge-to-edge run (go_towards_border_opposite_movement_behavior.gd: iguanodon, oviraptor). During warning_time
# the enemy stands invisible with its hitbox disabled, then shifts by rand(−100, 100) px in y and moves to a point
# one map width further in x (ZoneService.get_map_opposite_direction: target y within ±max_y / 2 / 6 px), and vanishes 150 px
# past it. Before the start the y direction is unknown: horizontal path, contact radius enlarged by RUN_PAD (I guess half of
# the ±100 px spread; to be calibrated on jungle games).
RUN_PAD = 50.0


def special_at(th, t, b):
    """Enemy position after t s for 1.2.0.1 behaviours whose movement the current vel does not describe; None when the enemy at time t
    does not hurt by contact. Returns False for the remaining enemies (movement as before).
    Jump (jump prepare/air): no contact until t_land (_prevent_contact_damage, hitbox disabled), then it stands at land
    for landing_cooldown (1 s, longer than the heuristic horizons). Run-through before the start (border_run from t_warn): no
    contact until t_warn, then horizontally with move_speed towards the opposite edge."""
    jp = th.get("jump")
    if jp and jp.get("state") in ("prepare", "air") and jp.get("land") is not None:
        return tuple(jp["land"]) if t >= (jp.get("t_land") or 0.0) else None
    br = th.get("border_run")
    if br and not br.get("started") and br.get("t_warn") is not None:
        tw = br["t_warn"]
        if t < tw:
            return None
        sx = 1.0 if th["pos"][0] < (b[0] + b[2]) / 2.0 else -1.0
        v = th.get("move_speed") or 0.0
        return th["pos"][0] + sx * v * (t - tw), th["pos"][1]
    return False


def special_r(th):
    """Contact radius up to special_at: run-through before the start with RUN_PAD (uncertain y path)."""
    br = th.get("border_run")
    if br and not br.get("started") and br.get("t_warn") is not None:
        return th["r"] + RUN_PAD
    return th["r"]


def is_special(th):
    return th.get("kind") == "enemy" and ("jump" in th or "border_run" in th) and special_at(th, 0.0, DEFAULT_BOUNDS) is not False


def at(th, t, walls=False):
    """Threat position after t s: in a straight line with the current velocity, an orbiting projectile on a circle around the centre.
    walls: the enemy stops at the wall (enemy_wall) and moves along it with the parallel component."""
    o = th.get("orbit")
    if o is None:
        x, y = th["pos"][0] + th["vel"][0] * t, th["pos"][1] + th["vel"][1] * t
        return in_wall(th.get("wall"), x, y) if walls else (x, y)
    cx, cy, cvx, cvy, a0, om, r0, grow, rmax = o
    r = min(r0 + grow * t, rmax) if grow > 0 else r0
    a = a0 + om * t
    return cx + cvx * t + r * math.cos(a), cy + cvy * t + r * math.sin(a)


# Contact with an orbiting projectile is found by sampling (the path is not a straight line).
ORBIT_HORIZON = 3.0
ORBIT_DT = 0.02


def ttc_orbit(px, py, pr, th):
    for k in range(int(round(ORBIT_HORIZON / ORBIT_DT)) + 1):
        x, y = at(th, k * ORBIT_DT)
        if math.hypot(x - px, y - py) < pr + th["r"]:
            return k * ORBIT_DT
    return None


def ttc_linear(px, py, pr, th):
    """Earliest t >= 0 at which the circles of the (standing) character and the threat touch; None if never."""
    dx, dy = th["pos"][0] - px, th["pos"][1] - py
    vx, vy = th["vel"]
    rs = pr + th["r"]
    c = dx * dx + dy * dy - rs * rs
    if c <= 0:
        return 0.0
    a = vx * vx + vy * vy
    if a < 1e-9:
        return None
    b = 2 * (dx * vx + dy * vy)
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    t = (-b - math.sqrt(disc)) / (2 * a)
    return t if t >= 0 else None


def time_to_contact(s, ths=None, n=None):
    """Threats with time to contact, sorted: those with contact first (ascending), then by distance."""
    p = s["player"]
    ox, oy = hurt_offset(s)
    px, py = p["pos"][0] + ox, p["pos"][1] + oy
    pr = p.get("r") or 20.0
    rows = []
    for th in ths if ths is not None else threats(s):
        if th["kind"] == "birth":
            continue
        if th.get("laser") and th.get("slash"):
            # laser: segment dangerous from t_on; a standing character is hit when it lies within the strip
            t0 = max(th["slash"]["t_on"], 0.0)
            g = slash_gap(th["slash"], t0, px, py, pr)
            t = t0 if g is not None and g < 0 else None
            rows.append(dict(th, ttc=t, dist=seg_dist(px, py, th["slash"]["seg"]) - pr - th["r"]))
            continue
        if is_special(th):
            # jump: contact at the landing point; run-through before the start: skipped (y path unknown)
            jp = th.get("jump")
            t = None
            if jp and jp.get("state") in ("prepare", "air"):
                lx, ly = jp["land"]
                t = (jp.get("t_land") or 0.0) if math.hypot(lx - px, ly - py) < pr + th["r"] else None
            rows.append(dict(th, ttc=t, dist=math.hypot(th["pos"][0] - px, th["pos"][1] - py) - pr - th["r"]))
            continue
        t = ttc_orbit(px, py, pr, th) if th.get("orbit") else ttc_linear(px, py, pr, th)
        tf = th.get("t_from")
        if tf and t is not None and t < tf:
            # a predicted shot exists from t_from: contact only if it still overlaps the character at that moment
            t = tf if math.hypot(th["pos"][0] + th["vel"][0] * tf - px, th["pos"][1] + th["vel"][1] * tf - py) <= pr + th["r"] else None
        dist = math.hypot(th["pos"][0] - px, th["pos"][1] - py) - pr - th["r"]
        rows.append(dict(th, ttc=t, dist=dist))
    rows.sort(key=lambda r: (r["ttc"] is None, r["ttc"] if r["ttc"] is not None else 0.0, r["dist"]))
    rows = [r for r in rows if r["ttc"] is not None] + [r for r in rows if r["ttc"] is None]
    return rows[:n] if n else [r for r in rows if r["ttc"] is not None]


def first_contact(s, d, horizon=0.3, dt=0.05):
    """Time of first contact when moving in direction d in a straight line (threats also straight, the character
    stops at the map edge); None when absent within the horizon. No direction scoring: just the number."""
    p = s["player"]
    px, py = p["pos"]
    pr = p["r"] or 20.0
    b = bounds(s)
    dx, dy = DIRS[d]
    ths = [t for t in threats(s) if t["kind"] != "birth"]
    ox, oy = hurt_offset(s)
    for k in range(0, int(round(horizon / dt)) + 1):
        t = k * dt
        x = min(max(px + dx * p["speed"] * t, b[0] + pr), b[2] - pr) + ox
        y = min(max(py + dy * p["speed"] * t, b[1] + pr), b[3] - pr) + oy
        for th in ths:
            if th.get("orbit"):
                ex, ey = at(th, t)
                if math.hypot(x - ex, y - ey) < pr + th["r"]:
                    return t
            elif math.hypot(x - th["pos"][0] - th["vel"][0] * t, y - th["pos"][1] - th["vel"][1] * t) < pr + th["r"]:
                return t
    return None


# Range of the character centre relative to the map bounds (min/max positions in 30 h30 games: x 27–2021, y 39–1521
# on a 2048×1536 map); the game walls stand deeper than bounds() + radius.
PLAYER_INSET = (27.0, 39.0, 27.0, 15.0)


def player_box(s):
    b = bounds(s)
    return b[0] + PLAYER_INSET[0], b[1] + PLAYER_INSET[1], b[2] - PLAYER_INSET[2], b[3] - PLAYER_INSET[3]


def pursues(th):
    """An enemy following the character: FollowTargetMovementBehavior (enemy.tscn) computes movement every frame as
    (target position - enemy position) at the enemy movement speed. A charge and its preparation have movement
    blocked, shooters keep their distance (StayInRangeFromPlayer), so these stay on a straight path."""
    # 1.2.0.1: rest after a charge (recovering) is standing, an edge-to-edge run goes in a straight line (jump: special_at)
    return (th["kind"] == "enemy" and th.get("state") not in ("charging", "winding_up", "recovering")
            and th.get("attack") != "shoot" and "border_run" not in th and math.hypot(*th["vel"]) >= 5.0)


# Bridge facts (MODEL_PATHS, off by default): in pursuit_facts an enemy in a charge follows the
# charge_plan path, and the others walk to the target according to their movement behaviour (move_kind) instead of a guessed pursuit.
# Off by default: heuristics and existing options compute as before.
MODEL_PATHS = False

# Charge preparation lasts 0.4 s (enemy_charge_prep_animation.tres), flight lasts charge_duration; used when the bridge does not supply them.
WIND_DEFAULT = 0.4
CHARGE_DURATION_DEFAULT = 0.75


def charge_plan(th):
    """Enemy charge path in winding_up or charging: (flight start in s, flight end in s, direction, speed) or None.
    The enemy stands until the start, then goes in a straight line along charge_dir at speed charge_v (charging_attack_behavior.gd)."""
    d, v = th.get("charge_dir"), th.get("charge_v")
    if th.get("kind") != "enemy" or not d or not v:
        return None
    if th.get("state") == "winding_up":
        t0 = WIND_DEFAULT if th.get("wind_left") is None else th["wind_left"]
        return t0, t0 + (th.get("charge_duration") or CHARGE_DURATION_DEFAULT), d, v
    if th.get("state") == "charging":
        return 0.0, th.get("charge_left") or 0.0, d, v
    return None


def charge_at(th, plan, t, b):
    """Enemy position in a charge after t s according to charge_plan, clamped to the wall (enemy_wall, and without body_r to b =
    bounds; at a wall the enemy slides along it, unit.gd)."""
    t0, t1, d, v = plan
    k = min(max(t - t0, 0.0), max(t1 - t0, 0.0)) * v
    w = th.get("wall") or b
    return (min(max(th["pos"][0] + d[0] * k, w[0]), w[2]), min(max(th["pos"][1] + d[1] * k, w[1]), w[3]))


def charge_pass(s, th, plan, dt=0.02):
    """Nearest charge pass by a standing character: (edge-to-edge gap in px, time in s from now)."""
    p = s["player"]
    ox, oy = hurt_offset(s)
    hx, hy = p["pos"][0] + ox, p["pos"][1] + oy
    pr = p.get("r") or 20.0
    b = bounds(s)
    best = None
    t = plan[0]
    while t <= plan[1] + 1e-9:
        x, y = charge_at(th, plan, t, b)
        g = math.hypot(hx - x, hy - y) - pr - th["r"]
        if best is None or g < best[0]:
            best = (g, t)
        t += dt
    return best


def first_contact_pursuit(s, d, horizon=1.0, dt=0.05):
    """Like first_contact, but enemies from pursues() turn every step towards the current character position
    (at a speed equal to the length of the measured velocity), and the character stops at player_box()."""
    return pursuit_facts(s, d, horizon, dt)["contact"]


def _step_to(x, y, tx, ty, v, dt):
    gx, gy = tx - x, ty - y
    g = math.hypot(gx, gy)
    if g < 1e-6:
        return x, y
    step = min(v * dt, g)
    return x + gx / g * step, y + gy / g * step


def model_path(s, th, b):
    """Enemy movement for MODEL_PATHS: a function (x, y, t, dt, hx, hy) -> new position, or None (old way).
    Charge: charge_plan path. follow_target: pursuit (pursues). target_rand_pos and target_rand_pos_around_player:
    march to a fixed move_target. follow_rand_pos_around_player and stay_in_range_from_player: target shifted
    relative to the character by the current offset (the game computes it every frame from the player position)."""
    plan = charge_plan(th)
    if plan is not None:
        return lambda x, y, t, dt, hx, hy: charge_at(th, plan, t, b)
    if th.get("state") == "recovering" and th.get("recover_left"):
        # 1.2.0.1: after a charge it stands for recover_left s, then walks as usual (no target: pursuit)
        rl = th["recover_left"]
        base = model_path(s, dict(th, state=None, recover_left=None), b)
        if base is None:
            vv = th.get("move_speed") or 0.0
            base = lambda x, y, t, dt, hx, hy: _step_to(x, y, hx, hy, vv, dt)
        return lambda x, y, t, dt, hx, hy: (x, y) if t < rl else base(x, y, t, dt, hx, hy)
    kind, tgt = th.get("move_kind"), th.get("move_target")
    v = th.get("move_speed") if th.get("move_speed") is not None else math.hypot(*th["vel"])
    if kind == "anticipate_target" and th.get("anticipate"):
        # anticipate_target_movement_behavior.gd: target = player position + get_move_input() × anticipation_time, where
        # move_input is the player velocity in px/s; the character velocity in the simulation comes from the difference of consecutive steps
        T = th["anticipate"]
        o = hurt_offset(s)
        last = [(s["player"]["pos"][0] + o[0], s["player"]["pos"][1] + o[1])]

        def ant(x, y, t, dt, hx, hy):
            lx, ly = last[0]
            last[0] = (hx, hy)
            return _step_to(x, y, hx + (hx - lx) / dt * T, hy + (hy - ly) / dt * T, v, dt)
        return ant
    if not tgt or kind in (None, "follow_target") or th.get("state") in ("aiming",):
        return None
    if kind in ("target_rand_pos", "target_rand_pos_around_player"):
        tx, ty = tgt
        return lambda x, y, t, dt, hx, hy: _step_to(x, y, tx, ty, v, dt)
    if kind in ("follow_rand_pos_around_player", "stay_in_range_from_player"):
        p = s["player"]
        ofx, ofy = tgt[0] - p["pos"][0], tgt[1] - p["pos"][1]
        ox, oy = hurt_offset(s)
        return lambda x, y, t, dt, hx, hy: _step_to(x, y, hx - ox + ofx, hy - oy + ofy, v, dt)
    return None


def _special_step(th, b):
    """special_at as a simulation step (x, y, t, dt, hx, hy) -> position; at moments without contact the enemy stands."""
    def step(x, y, t, dt, hx, hy):
        q = special_at(th, t, b)
        return q if q else (x, y)
    return step


def pursuit_facts(s, d, horizon=1.0, dt=0.05):
    """The same simulation as first_contact_pursuit, to the end of the horizon. Returns:
    contact: time of first contact with an enemy or projectile (None when absent);
    gap: edge-to-edge distance to the nearest enemy at the end of the horizon, at least 0 (None without enemies);
    material: time after which material outside the collection range at the start enters that range (None when none;
    those already in range the game attracts anyway, so they would give 0 s for every direction)."""
    p = s["player"]
    px, py = p["pos"]
    pr = p["r"] or 20.0
    pick = p.get("pickup_r") or 0.0
    box = player_box(s)
    dx, dy = DIRS[d]
    ths = []
    b = bounds(s)
    lasers, spec = [], {}
    for th in threats(s):
        if th["kind"] == "birth":
            continue
        if th.get("laser") and th.get("slash"):
            lasers.append(th["slash"])
            continue
        # pursuit speed: from the game (move_speed, with bonuses and the slow after a hit), in old states |vel|
        ths.append([th["pos"][0], th["pos"][1], th["vel"][0], th["vel"][1], th["r"],
                    (th["move_speed"] if th.get("move_speed") is not None else math.hypot(*th["vel"])) if pursues(th) else None, th["kind"] == "enemy", th if th.get("orbit") else None, None])
        if is_special(th):
            ths[-1][4], ths[-1][5] = special_r(th), None
            ths[-1][8] = _special_step(th, b)
            spec[len(ths) - 1] = th
        elif MODEL_PATHS and th["kind"] == "enemy":
            ths[-1][8] = model_path(s, th, b)
            if ths[-1][8] is not None:
                ths[-1][5] = None
    out = {"contact": None, "gap": None, "material": None}
    mats = [m for m in s["materials"] if math.hypot(px - m[0], py - m[1]) > pick]
    x, y = px, py
    ox, oy = hurt_offset(s)
    hx, hy = x + ox, y + oy  # hurtbox centre: contact and pursuit; materials from pos
    for k in range(0, int(round(horizon / dt)) + 1):
        if k:
            x = min(max(px + dx * p["speed"] * k * dt, box[0]), box[2])
            y = min(max(py + dy * p["speed"] * k * dt, box[1]), box[3])
            hx, hy = x + ox, y + oy
            for e in ths:
                if e[8] is not None:
                    e[0], e[1] = e[8](e[0], e[1], k * dt, dt, hx, hy)
                elif e[7] is not None:
                    e[0], e[1] = at(e[7], k * dt)
                elif e[5] is None:
                    e[0] += e[2] * dt
                    e[1] += e[3] * dt
                else:
                    gx, gy = hx - e[0], hy - e[1]
                    g = math.hypot(gx, gy) or 1.0
                    step = min(e[5] * dt, g)
                    e[0] += gx / g * step
                    e[1] += gy / g * step
        if out["contact"] is None and any(math.hypot(hx - e[0], hy - e[1]) < pr + e[4] for i, e in enumerate(ths)
                                          if i not in spec or special_at(spec[i], k * dt, b) is not None):
            out["contact"] = k * dt
        if out["contact"] is None and lasers and any((g := slash_gap(sl, k * dt, hx, hy, pr)) is not None and g < 0 for sl in lasers):
            out["contact"] = k * dt
        if out["material"] is None and any(math.hypot(x - m[0], y - m[1]) <= pick for m in mats):
            out["material"] = k * dt
    gaps = [math.hypot(hx - e[0], hy - e[1]) - pr - e[4] for e in ths if e[6]]
    if gaps:
        out["gap"] = max(0.0, min(gaps))
    return out


# Move v2: geometry facts for each direction, without scoring. Contact horizon as in SoloMove
# (0.6 s), gap and edges at 0.5 s, material and fruit up to the horizon.
V2_HORIZON = 0.6
V2_GAP_T = 0.5
# Gap to the nearest threat after V2_DANGER_T (probe b6mv5): at 0.5 s the largest gap belonged to the move from the enemy
# towards the edge and into a corner (163 of 200 states from mv4d6 games); after 1.5 s the enemy reaches a character stopped at the edge.
V2_DANGER_T = 1.5
V2_EDGE_NEAR = 100.0
# Simulation step: a charge (1000 px/s) moves 25 px per step, less than the sum of radii (bruiser 27 + character 21).
# At 0.05 s, in 14,598 state-direction pairs from mv2 games, 16 contacts were lost between samples (versus 0.005 s), at 0.025 s 2.
V2_DT = 0.025
# Contact when the edge-to-edge gap is below a margin, as BasicMove.MARGIN (12 px): in mv2 and mv3d6 games two deaths
# from a charge occurred at a gap of 1 and 3 px in the last state, with no contact in the simulation. The gap field stays without the margin.
V2_MARGIN = 12.0


def slash_rect(sl, t):
    """Slash rectangle at time t (s from the state): (cx, cy, hx, hy) or None outside the t_on–t_off window.
    Keys from the bridge (field slash.keys, centres with projectile movement since aa50fdc), linear between keys like an animation track."""
    if t < sl["t_on"] or t > sl["t_off"]:
        return None
    ks = sl["keys"]
    if not ks:
        return None
    if t <= ks[0][0]:
        return tuple(ks[0][1:])
    for a, b in zip(ks, ks[1:]):
        if a[0] <= t <= b[0]:
            u = 0.0 if b[0] <= a[0] else (t - a[0]) / (b[0] - a[0])
            return tuple(a[i] + (b[i] - a[i]) * u for i in range(1, 5))
    return tuple(ks[-1][1:])


def rect_gap(x, y, r, rect, d):
    """Edge-to-edge gap of a circle (x, y, r) from a rectangle (cx, cy, hx, hy) with axis d; negative when overlapping."""
    cx, cy, hx, hy = rect
    lx = (x - cx) * d[0] + (y - cy) * d[1]
    ly = -(x - cx) * d[1] + (y - cy) * d[0]
    qx, qy = max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0)
    return math.hypot(qx, qy) - r


def enemy_name(th):
    return (th.get("type") or "enemy").removesuffix("_stats").replace("_", " ")


def move_facts(s, d, horizon=V2_HORIZON, gap_t=V2_GAP_T, dt=V2_DT, danger_t=V2_DANGER_T):
    """Simulation of movement in direction d (the character stops at player_box). Enemies as in pursuit_facts
    (from MODEL_PATHS the charge path and target from move_kind), projectiles straight or on a circle, a pillar (arming) hurts from t_active,
    a slash (field slash) with a rectangle from keys in the t_on–t_off window. Returns:
    contact: (time, kind) of the first approach closer than V2_MARGIN within the horizon or None; kind is the enemy type,
    "projectile", "slash";
    gap: smallest edge-to-edge gap from an enemy, active projectile or slash after danger_t (None when there is nothing);
    edge_t: (time, edge) of the first stop at the map edge or None;
    edges: {edge: distance in px} of edges closer than V2_EDGE_NEAR after gap_t;
    material: time material enters the collection range; fruit: (time, "fruit" or "crate") for a consumable
    (None when absent within the horizon; those already in range the game attracts anyway)."""
    p = s["player"]
    px, py = p["pos"]
    pr = p["r"] or 20.0
    pick = p.get("pickup_r") or 0.0
    box = player_box(s)
    b = bounds(s)
    dx, dy = DIRS[d]
    ox, oy = hurt_offset(s)
    en, pj, sl = [], [], []
    for th in threats(s):
        if th["kind"] == "enemy":
            if is_special(th):
                en.append([th["pos"][0], th["pos"][1], th["vel"], special_r(th), None, _special_step(th, b), enemy_name(th),
                           th.get("wall"), th])
                continue
            mv = model_path(s, th, b) if MODEL_PATHS else None
            sp = None if mv is not None or not pursues(th) else (
                th["move_speed"] if th.get("move_speed") is not None else math.hypot(*th["vel"]))
            en.append([th["pos"][0], th["pos"][1], th["vel"], th["r"], sp, mv, enemy_name(th), th.get("wall"), None])
    for q in s["projectiles"]:
        if "slash" in q:
            sl.append(q["slash"])
            continue
        th = {"pos": q["pos"], "vel": q["vel"], "r": q.get("r") or 8.0}
        if q.get("omega") is not None and q.get("center"):
            th["orbit"] = (q["center"][0], q["center"][1], *(q.get("center_vel") or [0.0, 0.0]), q.get("angle", 0.0),
                           q["omega"], q.get("orbit_r", 0.0), q.get("grow", 0.0), q.get("orbit_max", 0.0))
        t_on = (q.get("t_active") or 0.0) if q.get("arming") else 0.0
        pj.append((th, t_on))
    mats = [m for m in s["materials"] if math.hypot(px - m[0], py - m[1]) > pick]
    # consumable_fruit heals (when HP is missing), consumable_item_box is a crate with an item
    fruits = [(c["pos"], "fruit" if c.get("type") == "consumable_fruit" else "crate") for c in s.get("consumables", [])
              if math.hypot(px - c["pos"][0], py - c["pos"][1]) > pick]
    out = {"contact": None, "gap": None, "edge_t": None, "edges": {}, "material": None, "fruit": None}
    n_h, n_g, n_d = int(round(horizon / dt)), int(round(gap_t / dt)), int(round(danger_t / dt))
    x, y = px, py
    for k in range(0, max(n_h, n_g, n_d) + 1):
        t = k * dt
        if k:
            ux, uy = px + dx * p["speed"] * t, py + dy * p["speed"] * t
            x, y = min(max(ux, box[0]), box[2]), min(max(uy, box[1]), box[3])
            if out["edge_t"] is None and (x != ux or y != uy):
                side = "west" if ux < box[0] else "east" if ux > box[2] else "north" if uy < box[1] else "south"
                out["edge_t"] = (t, side)
        hx, hy = x + ox, y + oy
        if k:
            for e in en:
                if e[5] is not None:
                    e[0], e[1] = e[5](e[0], e[1], t, dt, hx, hy)
                elif e[4] is None:
                    e[0], e[1] = in_wall(e[7], e[0] + e[2][0] * dt, e[1] + e[2][1] * dt)
                else:
                    gx, gy = hx - e[0], hy - e[1]
                    g = math.hypot(gx, gy) or 1.0
                    step = min(e[4] * dt, g)
                    e[0] += gx / g * step
                    e[1] += gy / g * step
        gaps = []
        for e in en:
            if e[8] is not None and special_at(e[8], t, b) is None:
                continue
            gaps.append((math.hypot(hx - e[0], hy - e[1]) - pr - e[3], e[6]))
        for th, t_on in pj:
            if t >= t_on:
                qx, qy = at(th, t)
                gaps.append((math.hypot(hx - qx, hy - qy) - pr - th["r"], "projectile"))
        for c in sl:
            if not c.get("keys"):
                # laser (1.2.0.1): segment without animation keys, capsule in the t_on–t_off window
                g = slash_gap(c, t, hx, hy, pr)
                if g is not None:
                    gaps.append((g, "laser"))
                continue
            rect = slash_rect(c, t)
            if rect is not None:
                gaps.append((rect_gap(hx, hy, pr, rect, c["dir"]), "slash"))
        if k <= n_h and out["contact"] is None:
            hit = [g for g in gaps if g[0] < V2_MARGIN]
            if hit:
                out["contact"] = (t, min(hit)[1])
        if k <= n_h:
            if out["material"] is None and any(math.hypot(x - m[0], y - m[1]) <= pick for m in mats):
                out["material"] = t
            if out["fruit"] is None:
                got = [kind for c, kind in fruits if math.hypot(x - c[0], y - c[1]) <= pick]
                if got:
                    out["fruit"] = (t, got[0])
        if k == n_d and gaps:
            out["gap"] = max(0.0, min(g[0] for g in gaps))
        if k == n_g:
            for side, v in (("west", x - box[0]), ("east", box[2] - x), ("north", y - box[1]), ("south", box[3] - y)):
                if v < V2_EDGE_NEAR:
                    out["edges"][side] = v
    return out


# Camera frame (my_camera.gd, main.gd _ready): in a single-player game the camera is snapped to the character (_is_snapped,
# no smoothing), zoom stays 1 (MIN_ZOOM; for one character zoom_in < 1), and the centre is clamped so that
# the 1920×1080 frame does not leave the arena enlarged by EDGE_SIZE 96 px (192 at the top). When the arena with margin fits
# in the frame on a given axis, the centre stays at the arena centre. Screen shakes (Screenshaker) are ignored.
VIEW_W, VIEW_H, CAM_EDGE = 1920.0, 1080.0, 96.0
LASER_STEP = 20.0


def camera_rect(s):
    b = bounds(s)
    x0, y0, x1, y1 = b[0] - CAM_EDGE, b[1] - 2 * CAM_EDGE, b[2] + CAM_EDGE, b[3] + CAM_EDGE
    px, py = s["player"]["pos"]
    cx = (x0 + x1) / 2 if x1 - x0 <= VIEW_W else min(max(px, x0 + VIEW_W / 2), x1 - VIEW_W / 2)
    cy = (y0 + y1) / 2 if y1 - y0 <= VIEW_H else min(max(py, y0 + VIEW_H / 2), y1 - VIEW_H / 2)
    return (cx - VIEW_W / 2, cy - VIEW_H / 2, cx + VIEW_W / 2, cy + VIEW_H / 2)


# Fog (danger 6, fog_viewport.gd and main.tscn): a black viewport with additive light around the character, multiplied
# with the screen; beneath it are fruits, crates, spawn markers, enemies, trees and projectiles. The light is the texture
# player_light_in_shadow.png (white centre of r about 190 px) in three layers; from the character centre brightness is 100% up to
# 160·W, 37–45% up to 262·W, 25% up to 285·W, 15% up to 352·W, black beyond. W = 2.75 − 1.75·min(wave, 20)/20, times
# (1 + fog_visibility/100) from items (bridge: fog_vis). Anything with brightness of at least 25% is visible.
FOG_R0 = 285.0


def fog_radius(s):
    w = min(s.get("wave") or 1, 20)
    return FOG_R0 * (2.75 - 1.75 * w / 20.0) * (1.0 + (s.get("fog_vis") or 0) / 100.0)


def honest_view(s, view=True, fog=True):
    """State with what the player sees (run.py --view-honest, --fog-honest): objects outside the camera frame (view) and, in a fog
    wave, farther from the character pos than the light radius (fog) are dropped; an object stays if its own radius touches the area.
    Arena bounds stay (the player knows them). No memory of previously seen objects. When filtering
    it adds enemies_all (all enemies before the filter); without a filter it returns s in which enemies are already all."""
    fog = fog and bool(s.get("fog_wave"))
    if not view and not fog:
        return s
    R = fog_radius(s) if fog else None
    cr = camera_rect(s) if view else None
    px, py = s["player"]["pos"]

    def vis(pos, r):
        if cr is not None and not (cr[0] - r <= pos[0] <= cr[2] + r and cr[1] - r <= pos[1] <= cr[3] + r):
            return False
        return R is None or math.hypot(pos[0] - px, pos[1] - py) <= R + r

    out = dict(s)
    # all enemies on the map: all enemies on the map (solo does not read this field)
    out["enemies_all"] = s["enemies"]
    # targets from the whole map for the helper policy (user 4.11); the solo bot do not read these fields
    out["materials_all"] = s["materials"]
    out["neutrals_all"] = s.get("neutrals", [])
    out["consumables_all"] = s["consumables"]
    out["births_info_all"] = s.get("births_info", [])
    out["enemies"] = [e for e in s["enemies"] if vis(e["pos"], e.get("r") or 16.0)]
    def vis_p(p):
        if p.get("laser") and p.get("slash"):
            # laser (4000 px): visible when any point of the segment (every LASER_STEP px) is within the area
            (ax, ay), (bx, by) = p["slash"]["seg"]
            n = max(1, int(math.hypot(bx - ax, by - ay) / LASER_STEP))
            return any(vis((ax + (bx - ax) * i / n, ay + (by - ay) * i / n), p.get("r") or 8.0) for i in range(n + 1))
        return vis(p["pos"], p.get("r") or 8.0)
    out["projectiles"] = [p for p in s["projectiles"] if vis_p(p)]
    if "puddles" in s:
        out["puddles"] = [q for q in s["puddles"] if vis(q["pos"], q.get("r") or 0.0)]
    out["materials"] = [m for m in s["materials"] if vis(m, 0.0)]
    out["consumables"] = [c for c in s["consumables"] if vis(c["pos"], 0.0)]
    out["births"] = [b for b in s.get("births", []) if vis(b, 16.0)]
    out["births_info"] = [b for b in s.get("births_info", []) if vis(b["pos"], 16.0)]
    out["neutrals"] = [n for n in s.get("neutrals", []) if vis(n["pos"], 0.0)]
    if R is not None:
        out["fog_r"] = round(R, 1)
    if cr is not None:
        out["view_rect"] = [round(v, 1) for v in cr]
    return out


# Cutoff of distant threats (run.py --threat-r, default 250 since a test series): after the frame and fog the movement policy
# does not receive enemies and projectiles farther than r from the character. Optionally from wave wave a late radius (--threat-r-late,
# --threat-r-wave; off by default). Breakdown of a test series: under fog, edge < 250 px on waves 16–20 dropped
# from 19.1% to 3.4%, and deaths in fog waves from 5.4% to 3.9%; distant threats pushed movement towards the edge. Versus
# a test series at 600 pairs wins: a test series 239/103, a test series 304/103;
# a test series versus a test series at 400: 163/219 (on waves 1–10 a small radius loses).
THREAT_R = 250.0


# An enemy in pursuit at least as fast as the character (hit-log d2: from 200 px to contact 0.2–0.43 s) with radius
# THREAT_R 250 enters the view about 0.4 s before contact. FAST_TR > r (run.py --fast-tr) keeps it in view up to
# FAST_TR px; 0 disables (state as before). Fast: move_kind follow_target, outside a charge, preparation and rest,
# without harmless, move_speed >= FAST_R · character speed.
FAST_TR = 0.0
FAST_R = 0.98


def fast_pursuer(e, p):
    return (e.get("move_kind") == "follow_target" and e.get("state") not in ("charging", "winding_up", "recovering")
            and not e.get("harmless") and (e.get("move_speed") or 0.0) >= FAST_R * (p.get("speed") or 0.0))


# Charge from outside the view radius (dump order coop3/coop4 solo s101–104): preparation of hitting charges
# starts about 75% of the time farther than 250 px from the one hit, and in the threat_view the enemy was in 35–59% of window states on average.
# Charges at another player (target ≠ self_index): 4/28 charge hits with 3 players, 14/51 with 4, start 245–941 px.
# CHG_VIEW (run.py --chg-view): an enemy in preparation or a charge with a known charge_dir stays in view when its lane
# (charge_v · charge_left or charge_duration) passes closer than the enemy r + CHG_VIEW_PAD to the character.
# 1: only charges with target ≠ self_index (fields exist only in co-op; solo bit for bit), 2: all, 0: off.
CHG_VIEW = 0
CHG_VIEW_PAD = 100.0


def threat_view(s, r=THREAT_R, late=0.0, wave=0):
    """State without enemies and projectiles farther than r from the character pos (an object stays when it touches the circle with its own radius);
    from wave wave the late radius (when late > 0 and wave > 0). Radius <= 0 returns s unchanged. Returns a copy; adds
    threat_r (radius of the current wave), enemies_seen and projectiles_seen (enemies and projectiles before the cutoff)."""
    if late and late > 0 and wave and (s.get("wave") or 1) >= wave:
        r = late
    if not r or r <= 0:
        return s
    px, py = s["player"]["pos"]

    def near(pos, rr):
        return math.hypot(pos[0] - px, pos[1] - py) <= r + rr

    out = dict(s)
    # enemies in the player view before the cutoff (solo does not read this field)
    out["enemies_seen"] = s["enemies"]
    out["projectiles_seen"] = s["projectiles"]  # same for projectiles, read only by encode(ext=True)
    b = bounds(s)

    def near_e(e):
        br = e.get("border_run")
        if br is not None:
            # edge-to-edge run (1.2.0.1): starts at the edge, so the path to the opposite edge counts
            x, y = e["pos"]
            tx = br["target"][0] if br.get("target") else (x + (b[2] - b[0]) if x < (b[0] + b[2]) / 2.0 else x - (b[2] - b[0]))
            ty = br["target"][1] if br.get("target") else y
            return seg_dist(px, py, [[x, y], [tx, ty]]) <= r + (e.get("r") or 16.0) + RUN_PAD
        if FAST_TR > r and fast_pursuer(e, s["player"]):
            return math.hypot(e["pos"][0] - px, e["pos"][1] - py) <= FAST_TR + (e.get("r") or 16.0)
        if CHG_VIEW and e.get("charge_dir") and e.get("state") in ("winding_up", "charging") and not near(e["pos"], e.get("r") or 16.0):
            tg, me = e.get("target"), s.get("self_index")
            if CHG_VIEW >= 2 or (tg is not None and me is not None and tg != me):
                L = (e.get("charge_v") or 0.0) * ((e.get("charge_left") if e.get("state") == "charging" else e.get("charge_duration")) or CHARGE_DURATION_DEFAULT)
                x, y = e["pos"]
                lane = [[x, y], [x + e["charge_dir"][0] * L, y + e["charge_dir"][1] * L]]
                return seg_dist(px, py, lane) <= (e.get("r") or 16.0) + CHG_VIEW_PAD
        return near(e["pos"], e.get("r") or 16.0)
    out["enemies"] = [e for e in s["enemies"] if near_e(e)]
    out["projectiles"] = [p for p in s["projectiles"] if (seg_dist(px, py, p["slash"]["seg"]) <= r + (p.get("r") or 8.0)
                                                          if p.get("laser") and p.get("slash") else near(p["pos"], p.get("r") or 8.0))]
    if "puddles" in s:
        out["puddles"] = [q for q in s["puddles"] if near(q["pos"], q.get("r") or 0.0)]
    out["threat_r"] = r
    return out
