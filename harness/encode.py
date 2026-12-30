"""Movement state encoder for the model, version 2.

Input: the state from the bridge after the same view as the policy (kinematics.honest_view + threat_view, as in run.py) and the model's own
history (previous direction). Only what the game provides; the helper's internal variables (target, target memory,
exploration) are not in the input, so the model plays without the helper and in RL can outperform it.
Output: at most N_TOK tokens of F float32 features each, a token category and a type id (a name hash, stable across
Python versions). Token 0 is always the player. Objects of each category are sorted by distance and cut to the category limit.

v2 (after M1 on 120 games, top-1 plateau 0.6): enemies outside the threat radius (enemies_all, and without it enemies_seen)
as a separate category enemy_far, materials as clusters in 150 px cells from the whole map (materials_all, like the helper's target
choice), trees, fruits and spawn markers from the *_all fields, enemy charge and shot fields (time, range, cooldown,
shot_in, recover_left, move_target), previous direction one-hot. F 24 → 32.
Without numpy: a list of lists, so that Brobot.exe does not need it; training converts it to arrays.

Extended layout, encode(..., ext=True), used by the Abyss net: F_EXT more columns per token (F 32 -> 48), filled in the rows
of projectiles (ext_proj) and enemies (ext_enemy); each has its own columns, because all categories share the input matrix.
The first 32 columns are bit for bit those without ext. Two things change in the tokens: projectiles outside the view radius
that will pass the player closer than EXT_R within EXT_T s are added (threat_view cuts by the current position), and the
types in EXT_ID get their own type row (their hash collides with another enemy of the same map). NNMove picks the layout
from F in the weights file.

Hole layout, encode(..., hole=True), F_HOLE more columns per token (F 32 -> 51), filled in the player token only (player_hole):
blocked directions, distance to the edge of a hole in each direction, the nearest edge. Farther than HOLE_R from the holes the
columns are zeros. The other columns, categories and types are bit for bit those of the base layout.

Full layout, encode(..., full=True), F_FULL more columns per token (F 32 -> 69), used by the jungle net since v1.3.1: the ext columns,
then the hole columns, then F_PL columns filled in the player token only (player_full). Three more differences: object types
have fixed row numbers (type_rows.py, 768 rows, no two names share one), a move target farther than TGT_OUT outside the map is
dropped (carnivorous plants and the brachiosaurus report such points), and up to 8 puddles fit in.
"""
import math
import zlib

import type_rows

VERSION = 2
F = 32
F_BASE, F_EXT, F_HOLE = 32, 16, 19  # columns of the base layout and those added by ext and by hole
F_PL = 2
F_FULL = F_EXT + F_HOLE + F_PL
N_TOK = 128
CATS = ("player", "enemy", "projectile", "birth", "puddle", "neutral", "consumable", "ally", "material", "enemy_far")
# limits at N_TOK 128 (player 1 + 127)
CAP = {"enemy": 48, "enemy_far": 24, "projectile": 24, "birth": 8, "material": 8, "puddle": 4, "neutral": 4,
       "consumable": 4, "ally": 3}
CAP_FULL = dict(CAP, puddle=8)
TGT_OUT = 300.0  # px outside the map; full drops move targets beyond that
N_TYPES = 1024  # type id = crc32(name) % N_TYPES; 0 = none
SCALE = 500.0
MAT_CELL = 150.0


_TID = {}


def type_id(name):
    t = _TID.get(name)
    if t is None:
        t = _TID[name] = 1 + zlib.crc32(name.encode("utf-8")) % (N_TYPES - 1) if name else 0
    return t


def _rel(o, px, py):
    x, y = o["pos"]
    return (x - px) / SCALE, (y - py) / SCALE


def _sorted(objs, px, py, cap):
    return sorted(objs, key=lambda o: (o["pos"][0] - px) ** 2 + (o["pos"][1] - py) ** 2)[:cap]


_ZERO = [0.0] * F


def _row(dx, dy, vx=0.0, vy=0.0, r=0.0, extra=()):
    # the same values as the loop over extra (speed-up, bit for bit); more than F - 6 features is an error as before
    if len(extra) > F - 6:
        raise IndexError("list assignment index out of range")
    row = [dx, dy, vx, vy, r / 50.0, math.hypot(dx, dy)]
    row.extend(map(float, extra))
    row.extend(_ZERO[len(row):])
    return row


def _f(x, default=0.0):
    return default if x is None else float(x)


HOLE_R = 300.0  # px from the edge of a hole; farther away the hole columns are zeros
_ZHOLE = [0.0] * F_HOLE


def _ray(x, y, ux, uy, a, b, R):
    """Distance from (x, y) in direction (ux, uy) to the capsule a-b of radius R; None when the ray misses it. The point lies
    outside the capsule."""
    best = None
    vx, vy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(vx, vy)
    for cx, cy in (a, b):
        dx, dy = x - cx, y - cy
        h = dx * ux + dy * uy
        q = h * h - (dx * dx + dy * dy - R * R)
        if h < 0 and q >= 0:
            t = max(-h - math.sqrt(q), 0.0)
            best = t if best is None or t < best else best
    if L > 0:
        wx, wy = vx / L, vy / L
        for nx, ny in ((-wy, wx), (wy, -wx)):
            un = ux * nx + uy * ny
            h = (x - a[0]) * nx + (y - a[1]) * ny - R
            if un < 0 and h >= -1e-9:
                t = max(h, 0.0) / -un
                if 0 <= (x + t * ux - a[0]) * wx + (y + t * uy - a[1]) * wy <= L:
                    best = t if best is None or t < best else best
    return best


def player_hole(s):
    """Hole columns of the player token. 0-7: the part of the decision step (0.1 s) the character loses to a hole in direction
    1-8 (0 free, 1 stands; kinematics.hole_step). 8-15: how close the edge is on the way in direction 1-8 (1 touching, 0 from
    HOLE_R on). 16-17: direction away from the nearest hole times its closeness. 18: the body is in a hole (the foot of
    the brachiosaurus leaves one under the character); hole_step does not describe the game there, so columns 0-15 are
    zeros."""
    r = [0.0] * F_HOLE
    if not s.get("holes"):
        return r
    import kinematics as K
    p = s["player"]
    x, y = p["pos"]
    near = []
    for a, b, R in K.holes(s):
        vx, vy = b[0] - a[0], b[1] - a[1]
        L2 = vx * vx + vy * vy
        u = 0.0 if L2 <= 0 else min(max(((x - a[0]) * vx + (y - a[1]) * vy) / L2, 0.0), 1.0)
        dx, dy = x - a[0] - u * vx, y - a[1] - u * vy
        d = math.hypot(dx, dy)
        if d - R < HOLE_R:
            near.append((d - R, a, b, R, dx, dy, d))
    if not near:
        return r
    near.sort(key=lambda h: h[0])
    g, _, _, _, dx, dy, d = near[0]
    c = 1.0 - max(g, 0.0) / HOLE_R
    if d > 1e-6:
        r[16], r[17] = dx / d * c, dy / d * c
    if g < -3.0:
        r[18] = 1.0
        return r
    step = _f(p.get("speed")) * 0.1
    hl = [(a, b, R) for _, a, b, R, _, _, _ in near]
    for i in range(8):
        ux, uy = K.DIRS[i + 1]
        n = math.hypot(ux, uy)
        ux, uy = ux / n, uy / n
        if g < step and step > 0:
            qx, qy = x, y
            for _ in range(6):
                qx, qy = K.hole_step(qx, qy, ux, uy, step / 6, hl)
            v = 1.0 - math.hypot(qx - x, qy - y) / step
            r[i] = v if v > 1e-6 else 0.0  # a free direction is an exact zero, without rounding noise
        t = [_ray(x, y, ux, uy, a, b, min(R, d_)) for _, a, b, R, _, _, d_ in near]
        t = min((v for v in t if v is not None), default=HOLE_R)
        r[8 + i] = max(1.0 - t / HOLE_R, 0.0)
    return r


_ZEXT = [0.0] * F_EXT
EXT_T, EXT_R = 0.6, 150.0
# diplocaulus_stats and scaled_goblin_shark_stats (Abyss) have the same hash; no type of the three maps uses row 1019
EXT_ID = {"diplocaulus_stats": 1019}
SEG_CLIP = 4.0


def _clip(x, c):
    return c if x > c else -c if x < -c else x


def _seg_near(seg, px, py):
    """(point of the segment closest to (px, py), its squared length)."""
    (ax, ay), (bx, by) = seg
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    u = 0.0 if L2 <= 0 else min(max(((px - ax) * vx + (py - ay) * vy) / L2, 0.0), 1.0)
    return ax + u * vx, ay + u * vy, L2


def _ext_far(s, px, py):
    """On-screen projectiles (projectiles_seen) cut by threat_view whose path or slash segment comes close to the player."""
    near = {id(q) for q in s.get("projectiles") or []}
    out = []
    for q in s.get("projectiles_seen") or []:
        if id(q) in near:
            continue
        sl, om, ce = q.get("slash"), q.get("omega"), q.get("center")
        if om and ce:  # orbiting projectile: the arc of its path in chords, the centre stands still
            R, a0 = math.hypot(q["pos"][0] - ce[0], q["pos"][1] - ce[1]), math.atan2(q["pos"][1] - ce[1], q["pos"][0] - ce[0])
            if any(math.hypot(ce[0] + R * math.cos(a0 + om * EXT_T * k / 6) - px,
                              ce[1] + R * math.sin(a0 + om * EXT_T * k / 6) - py) <= EXT_R for k in range(7)):
                out.append(q)
            continue
        if isinstance(sl, dict) and sl.get("seg"):
            seg = sl["seg"]
        else:
            (ax, ay), v = q["pos"], q.get("vel") or (0.0, 0.0)
            seg = (ax, ay), (ax + v[0] * EXT_T, ay + v[1] * EXT_T)
        x, y, _ = _seg_near(seg, px, py)
        if math.hypot(x - px, y - py) <= EXT_R:
            out.append(q)
    return out


def ext_proj(q, px, py):
    """Columns 0-12 of a projectile: a slash has t_on, t_off, the point of seg closest to the player, direction, half length,
    half width and active; a pillar and other projectiles being announced t_on = t_active; an orbiting projectile omega,
    the centre and the radius of its path."""
    r = [0.0] * F_EXT
    sl = q.get("slash")
    if isinstance(sl, dict) and sl.get("seg"):
        x, y, L2 = _seg_near(sl["seg"], px, py)
        d = sl.get("dir") or (0.0, 0.0)
        r[0], r[1] = _clip(_f(sl.get("t_on")), 5.0), _clip(_f(sl.get("t_off")), 5.0)
        r[2], r[3] = _clip((x - px) / SCALE, SEG_CLIP), _clip((y - py) / SCALE, SEG_CLIP)
        r[4], r[5] = _f(d[0]), _f(d[1])
        r[6], r[7], r[8] = _clip(math.sqrt(L2) / 2.0 / SCALE, SEG_CLIP), _f(sl.get("half_w")) / 50.0, float(bool(sl.get("active")))
    elif q.get("arming"):
        r[0] = _clip(_f(q.get("t_active")), 5.0)
    c = q.get("center")
    if c:
        r[9] = _clip(_f(q.get("omega")) / 3.0, 5.0)
        r[10], r[11] = _clip((c[0] - px) / SCALE, SEG_CLIP), _clip((c[1] - py) / SCALE, SEG_CLIP)
        r[12] = _clip(_f(q.get("orbit_r")) / SCALE, SEG_CLIP)
    return r


def ext_enemy(e):
    """Columns 13-15 of an enemy: y offset of the hitbox from pos (contact counts from hit_pos), time to the next shot and
    shot range."""
    r = [0.0] * F_EXT
    h = e.get("hit_pos")
    if h:
        r[13] = _clip((h[1] - e["pos"][1]) / 50.0, 4.0)
    if e.get("attack") == "shoot":
        r[14] = min(_f(e.get("shoot_cd")), 10.0) / 5.0
        sr = e.get("shoot_range")
        r[15] = _clip(_f(sr[1]) / SCALE, SEG_CLIP) if isinstance(sr, (list, tuple)) and len(sr) > 1 else 0.0
    return r


def _is_laser(q):
    sl = q.get("slash")
    return bool(q.get("laser")) and isinstance(sl, dict) and bool(sl.get("seg"))


def _laser_pt(q, px, py):
    """Point of the laser beam slash.seg closest to (px, py), as in kinematics.seg_dist; None for other projectiles."""
    if not _is_laser(q):
        return None
    (ax, ay), (bx, by) = q["slash"]["seg"]
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    u = 0.0 if L2 <= 0 else min(max(((px - ax) * vx + (py - ay) * vy) / L2, 0.0), 1.0)
    return ax + u * vx, ay + u * vy


def player_full(p):
    """F_PL columns of the player token: dodge as the fraction the game gives (the base column divides it by 100 once more) and
    the number of next hits that cost no HP, up to 5."""
    return [_f(p.get("dodge")), min(_f(p.get("hit_prot")), 5.0) / 5.0]


def _enemy_row(e, px, py, me, box=None):
    dx, dy = _rel(e, px, py)
    vx, vy = e.get("vel") or (0.0, 0.0)
    st = e.get("state")
    cd = e.get("charge_dir") or (0.0, 0.0)
    att = e.get("attack")
    cr = e.get("charge_range")
    cr = cr if isinstance(cr, (list, tuple)) else (0, cr or 0)
    mt = e.get("move_target")
    if mt and box and not (box[0] - TGT_OUT <= mt[0] <= box[2] + TGT_OUT and box[1] - TGT_OUT <= mt[1] <= box[3] + TGT_OUT):
        mt = None
    return _row(dx, dy, vx / SCALE, vy / SCALE, e.get("r") or 0.0,
                (math.log1p(max(e.get("hp") or 0, 0)) / 10.0, _f(e.get("dmg")) / 50.0,
                 _f(e.get("speed")) / SCALE, st == "winding_up", st == "charging", cd[0], cd[1],
                 _f(e.get("charge_v")) / 1000.0, _f(e.get("charge_left")), _f(e.get("wind_left")),
                 bool(e.get("boosted")), bool(e.get("elite") or e.get("boss")), att == "charge", att == "shoot",
                 att == "spawn", bool(e.get("harmless")), me is not None and e.get("target") == me,
                 _f(e.get("charge_duration")), _f(e.get("charge_speed")) / 1000.0, min(_f(e.get("charge_cd")), 10.0) / 5.0,
                 _f(cr[1] if len(cr) > 1 else 0) / SCALE, _f(e.get("recover_left")), min(_f(e.get("shot_in")), 10.0) / 5.0,
                 _f(e.get("move_speed")) / 1000.0,
                 (mt[0] - px) / SCALE if mt else 0.0, (mt[1] - py) / SCALE if mt else 0.0))


def encode(s, prev_dir=0, n_tok=N_TOK, far_from_view=False, far_max=0, ext=False, hole=False, full=False):
    """Returns (feat [n][F], cat [n], type [n]) for n <= n_tok tokens; padding is done by the trainer or the runtime. With n_tok
    smaller than N_TOK the category limits are scaled proportionally (at least 1).
    far_from_view=True: enemy_far only from the player's view (enemies_seen from threat_view, i.e. the screen frame and fog
    of honest_view), without the enemies of the whole map. far_max > 0: limit of enemy_far instead of CAP (e.g. 48, up to
    N_TOK - 24 + far_max tokens in all). The weights need no change: the network has no position embeddings, so any number
    of tokens works. ext=True: rows of F_BASE + F_EXT columns, hole=True: F_BASE + F_HOLE columns,
    full=True: F_BASE + F_FULL columns (see the module description). With the defaults the encoder is bit for bit as before."""
    if full:
        ext = hole = True
        tid, own = type_rows.type_id, {}
    else:
        tid, own = type_id, EXT_ID if ext else {}
    xr = {}  # row number -> ext columns
    cap = {k: max(1, v * n_tok // N_TOK) for k, v in (CAP_FULL if full else CAP).items()}
    if far_max:
        cap["enemy_far"] = max(1, far_max * n_tok // N_TOK)
    p = s["player"]
    px, py = p["pos"]
    x0, y0, x1, y1 = s.get("map") or (0, 0, 2048, 1536)
    box = (x0, y0, x1, y1) if full else None
    feat, cat, typ = [], [], []
    mh = max(p.get("max_hp") or 1, 1)
    wr = max((w.get("max_range") or 0 for w in p.get("weapons") or []), default=0)
    pd = [0.0] * 9
    pd[prev_dir if 0 <= prev_dir < 9 else 0] = 1.0
    feat.append(_row(0.0, 0.0, (p.get("vel") or (0, 0))[0] / SCALE, (p.get("vel") or (0, 0))[1] / SCALE,
                     p.get("r") or 20.0,
                     ((p.get("hp") or 0) / mh, mh / 100.0, (p.get("speed") or 0) / SCALE, p.get("iframes") or 0.0,
                      (p.get("armor") or 0) / 20.0, (p.get("dodge") or 0) / 100.0,
                      (px - x0) / 1000.0, (x1 - px) / 1000.0, (py - y0) / 1000.0, (y1 - py) / 1000.0,
                      (s.get("wave") or 0) / 20.0, (s.get("t_left") or 0) / 60.0, wr / SCALE,
                      len(s.get("allies") or []), len(s.get("materials_all") or s.get("materials") or []) / 50.0,
                      _f(s.get("threat_r")) / SCALE, bool(s.get("fog_wave")))
                     + tuple(pd)))
    cat.append(0)
    typ.append(0)
    me = s.get("self_index")
    near = s.get("enemies") or []
    for e in _sorted(near, px, py, cap["enemy"]):
        if ext:
            xr[len(feat)] = ext_enemy(e)
        feat.append(_enemy_row(e, px, py, me, box))
        cat.append(1)
        typ.append(own.get(e.get("type")) or tid(e.get("type")))
    ids = {e.get("id") for e in near}
    src = (s.get("enemies_seen") if "enemies_seen" in s else near) if far_from_view else (s.get("enemies_all") or s.get("enemies_seen"))
    far = [e for e in (src or []) if e.get("id") not in ids]
    for e in _sorted(far, px, py, cap["enemy_far"]):
        if ext:
            xr[len(feat)] = ext_enemy(e)
        feat.append(_enemy_row(e, px, py, me, box))
        cat.append(9)
        typ.append(own.get(e.get("type")) or tid(e.get("type")))
    # Laser (the tyrannosaurus of wave 20 in zone 2): the token sits at the point of the beam slash.seg closest to the
    # player (pos of a laser is its origin, often off the map), projectiles sort by that point, and fields 11-17 carry the
    # laser features. Other projectiles encode bit for bit as before (fields 11-17 zero).
    prj = [(_laser_pt(q, px, py) or q["pos"], q) for q in s.get("projectiles") or []]
    prj = sorted(prj, key=lambda t: (t[0][0] - px) ** 2 + (t[0][1] - py) ** 2)[:cap["projectile"]]
    if ext:
        pf = sorted(_ext_far(s, px, py), key=lambda q: (q["pos"][0] - px) ** 2 + (q["pos"][1] - py) ** 2)
        prj += [(q["pos"], q) for q in pf[:cap["projectile"] - len(prj)]]
    for (qx, qy), q in prj:
        dx, dy = (qx - px) / SCALE, (qy - py) / SCALE
        vx, vy = q.get("vel") or (0.0, 0.0)
        sl = q["slash"] if _is_laser(q) else None
        dr = (sl.get("dir") or (0.0, 0.0)) if sl else (0.0, 0.0)
        if ext:
            xr[len(feat)] = ext_proj(q, px, py)
        feat.append(_row(dx, dy, vx / SCALE, vy / SCALE, q.get("r") or 0.0,
                         ((q.get("dmg") or 0) / 50.0, bool(q.get("sinus")), bool(q.get("slash")), bool(q.get("rotating")),
                          bool(q.get("arming")))
                         + ((True, dr[0], dr[1], _f(sl.get("half_w")) / 50.0, bool(sl.get("active")),
                             min(max(_f(sl.get("t_on")), 0.0), 5.0), min(max(_f(sl.get("t_off")), 0.0), 5.0)) if sl else ())))
        cat.append(2)
        typ.append(0)
    bi = s.get("births_info_all") or s.get("births_info")
    births = bi or [{"pos": b, "t_left": 0.0, "unit": ""} for b in s.get("births") or []]
    for b in _sorted(births, px, py, cap["birth"]):
        dx, dy = _rel(b, px, py)
        feat.append(_row(dx, dy, extra=(b.get("t_left") or 0.0, b.get("kind") in ("enemy", "boss"), bool(b.get("charmed")))))
        cat.append(3)
        typ.append(tid(b.get("unit")))
    cells = {}
    for m in s.get("materials_all") or s.get("materials") or []:
        c = cells.setdefault((int(m[0] // MAT_CELL), int(m[1] // MAT_CELL)), [0.0, 0.0, 0])
        c[0] += m[0]
        c[1] += m[1]
        c[2] += 1
    mats = [{"pos": (sx / n, sy / n), "n": n} for sx, sy, n in cells.values()]
    for m in _sorted(mats, px, py, cap["material"]):
        dx, dy = _rel(m, px, py)
        feat.append(_row(dx, dy, extra=(m["n"] / 10.0,)))
        cat.append(8)
        typ.append(0)
    for q in _sorted(s.get("puddles") or [], px, py, cap["puddle"]):
        dx, dy = _rel(q, px, py)
        feat.append(_row(dx, dy, r=q.get("r") or 0.0, extra=((q.get("dmg") or 0) / 50.0, q.get("t_left") or 0.0)))
        cat.append(4)
        typ.append(tid(q.get("kind")))
    for q in _sorted(s.get("neutrals_all") or s.get("neutrals") or [], px, py, cap["neutral"]):
        dx, dy = _rel(q, px, py)
        feat.append(_row(dx, dy, extra=((q.get("hits_left") or 0) / 10.0,)))
        cat.append(5)
        typ.append(0)
    for q in _sorted(s.get("consumables_all") or s.get("consumables") or [], px, py, cap["consumable"]):
        dx, dy = _rel(q, px, py)
        feat.append(_row(dx, dy))
        cat.append(6)
        typ.append(tid(q.get("type")))
    for a in _sorted([a for a in s.get("allies") or [] if a.get("pos")], px, py, cap["ally"]):
        dx, dy = _rel(a, px, py)
        vx, vy = a.get("vel") or (0.0, 0.0)
        feat.append(_row(dx, dy, vx / SCALE, vy / SCALE,
                         extra=((a.get("hp") or 0) / max(a.get("max_hp") or 1, 1), bool(a.get("alive", True)))))
        cat.append(7)
        typ.append(0)
    if ext:
        for i, row in enumerate(feat):
            row.extend(xr.get(i, _ZEXT))
    if hole:
        for i, row in enumerate(feat):
            row.extend(_ZHOLE if i else player_hole(s))
    if full:
        for i, row in enumerate(feat):
            row.extend((0.0, 0.0) if i else player_full(p))
    return feat[:n_tok], cat[:n_tok], typ[:n_tok]
