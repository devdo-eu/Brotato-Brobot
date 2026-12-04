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
"""
import math
import zlib

VERSION = 2
F = 32
N_TOK = 128
CATS = ("player", "enemy", "projectile", "birth", "puddle", "neutral", "consumable", "ally", "material", "enemy_far")
# limits at N_TOK 128 (player 1 + 127)
CAP = {"enemy": 48, "enemy_far": 24, "projectile": 24, "birth": 8, "material": 8, "puddle": 4, "neutral": 4,
       "consumable": 4, "ally": 3}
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


def _enemy_row(e, px, py, me):
    dx, dy = _rel(e, px, py)
    vx, vy = e.get("vel") or (0.0, 0.0)
    st = e.get("state")
    cd = e.get("charge_dir") or (0.0, 0.0)
    att = e.get("attack")
    cr = e.get("charge_range")
    cr = cr if isinstance(cr, (list, tuple)) else (0, cr or 0)
    mt = e.get("move_target")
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


def encode(s, prev_dir=0, n_tok=N_TOK, far_from_view=False, far_max=0):
    """Returns (feat [n][F], cat [n], type [n]) for n <= n_tok tokens; padding is done by the trainer or the runtime. With n_tok
    smaller than N_TOK the category limits are scaled proportionally (at least 1).
    far_from_view=True: enemy_far only from the player's view (enemies_seen from threat_view, i.e. the screen frame and fog
    of honest_view), without the enemies of the whole map. far_max > 0: limit of enemy_far instead of CAP (e.g. 48, up to
    N_TOK - 24 + far_max tokens in all). The weights need no change: the network has no position embeddings, so any number
    of tokens works. With the defaults the encoder is bit for bit as before."""
    cap = {k: max(1, v * n_tok // N_TOK) for k, v in CAP.items()}
    if far_max:
        cap["enemy_far"] = max(1, far_max * n_tok // N_TOK)
    p = s["player"]
    px, py = p["pos"]
    x0, y0, x1, y1 = s.get("map") or (0, 0, 2048, 1536)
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
        feat.append(_enemy_row(e, px, py, me))
        cat.append(1)
        typ.append(type_id(e.get("type")))
    ids = {e.get("id") for e in near}
    src = (s.get("enemies_seen") if "enemies_seen" in s else near) if far_from_view else (s.get("enemies_all") or s.get("enemies_seen"))
    far = [e for e in (src or []) if e.get("id") not in ids]
    for e in _sorted(far, px, py, cap["enemy_far"]):
        feat.append(_enemy_row(e, px, py, me))
        cat.append(9)
        typ.append(type_id(e.get("type")))
    # Laser (the tyrannosaurus of wave 20 in zone 2): the token sits at the point of the beam slash.seg closest to the
    # player (pos of a laser is its origin, often off the map), projectiles sort by that point, and fields 11-17 carry the
    # laser features. Other projectiles encode bit for bit as before (fields 11-17 zero).
    prj = [(_laser_pt(q, px, py) or q["pos"], q) for q in s.get("projectiles") or []]
    prj = sorted(prj, key=lambda t: (t[0][0] - px) ** 2 + (t[0][1] - py) ** 2)[:cap["projectile"]]
    for (qx, qy), q in prj:
        dx, dy = (qx - px) / SCALE, (qy - py) / SCALE
        vx, vy = q.get("vel") or (0.0, 0.0)
        sl = q["slash"] if _is_laser(q) else None
        dr = (sl.get("dir") or (0.0, 0.0)) if sl else (0.0, 0.0)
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
        typ.append(type_id(b.get("unit")))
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
        typ.append(type_id(q.get("kind")))
    for q in _sorted(s.get("neutrals_all") or s.get("neutrals") or [], px, py, cap["neutral"]):
        dx, dy = _rel(q, px, py)
        feat.append(_row(dx, dy, extra=((q.get("hits_left") or 0) / 10.0,)))
        cat.append(5)
        typ.append(0)
    for q in _sorted(s.get("consumables_all") or s.get("consumables") or [], px, py, cap["consumable"]):
        dx, dy = _rel(q, px, py)
        feat.append(_row(dx, dy))
        cat.append(6)
        typ.append(type_id(q.get("type")))
    for a in _sorted([a for a in s.get("allies") or [] if a.get("pos")], px, py, cap["ally"]):
        dx, dy = _rel(a, px, py)
        vx, vy = a.get("vel") or (0.0, 0.0)
        feat.append(_row(dx, dy, vx / SCALE, vy / SCALE,
                         extra=((a.get("hp") or 0) / max(a.get("max_hp") or 1, 1), bool(a.get("alive", True)))))
        cat.append(7)
        typ.append(0)
    return feat[:n_tok], cat[:n_tok], typ[:n_tok]
