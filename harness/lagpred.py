"""State prediction under reaction delay (run.py --react-lag with --react-lag-pred).

The policy gets the state from L s ago and the current character; predict advances the world by L s with the same movement model that
heur2 uses for the future (kinematics): an enemy following the character (kinematics.pursues) approaches in DT steps the current
hurtbox centre of the character at speed move_speed, an enemy in a charge or preparation goes along charge_plan, other enemies
and projectiles in a straight line with vel, orbiting projectiles on a circle (kinematics.at), bullet hell group balls on the group orbit, wavy
projectiles by the formula of projectile.gd (bridge: sin). A charge started in the window (charge_cd < L) and pursuit after a charge, shots fired
in the window (_shots) and enemies born in the window (_born) are brought into the state. Timers (charge, shot, pillar, slash)
decrease by L; hit_pos moves together with pos. Materials and fruits stay from the delayed state, births with t_left - L.
"""
import math

import kinematics

DT = 0.05
POST_CHARGE_K = 0.4


def _less(v, L):
    return None if v is None else max(v - L, 0.0)


def _pursue(x, y, t, L, v, hx, hy, tgt):
    """Pursuit in DT steps from time t to L after the character position tgt(t) at speed v; (x, y, vel towards the current character)."""
    while t < L - 1e-9:
        dt = min(DT, L - t)
        x, y = kinematics._step_to(x, y, *tgt(t), v, dt)
        t += dt
    g = math.hypot(hx - x, hy - y)
    return x, y, ([(hx - x) / g * v, (hy - y) / g * v] if g > 1e-6 else [0.0, 0.0])


def _enemy(e, th, L, hx, hy, b, old, tgt):
    pos, hp = e["pos"], e.get("hit_pos") or e["pos"]
    ofx, ofy = hp[0] - pos[0], hp[1] - pos[1]
    out = dict(e)
    plan = kinematics.charge_plan(th)
    cd, rng = e.get("charge_cd"), e.get("charge_range") or (0, 500)
    if plan is None and e.get("attack") == "charge" and cd is not None and cd < L and rng[0] <= math.hypot(hx - hp[0], hy - hp[1]) <= rng[1]:
        # charge preparation started within the delay window after cd s: until then the enemy walks as before (pursuit or
        # straight), then stands for WIND_DEFAULT s and goes at the character position from the moment preparation started
        if e.get("move_kind") in (None, "follow_target"):
            x0, y0, _ = _pursue(hp[0], hp[1], 0.0, cd, e.get("move_speed") or e.get("speed") or 0.0, hx, hy, tgt)
        else:
            x0, y0 = hp[0] + e["vel"][0] * cd, hp[1] + e["vel"][1] * cd
        ax, ay = tgt(cd)
        g = math.hypot(ax - x0, ay - y0)
        cv = (e.get("speed") or 0.0) + (e.get("charge_speed") or 700.0)
        e2 = dict(e, state="winding_up", wind_left=kinematics.WIND_DEFAULT, hit_pos=[x0, y0], pos=[x0 - ofx, y0 - ofy],
                  charge_dir=[(ax - x0) / g, (ay - y0) / g] if g > 1e-6 else [1.0, 0.0], charge_v=cv)
        th2 = dict(th, pos=[x0, y0], state="winding_up", wind_left=kinematics.WIND_DEFAULT, charge_dir=e2["charge_dir"], charge_v=cv)
        out = _enemy(e2, th2, L - cd, hx, hy, b, old, lambda t: tgt(t + cd))
        out["charge_cd"] = 0.0
        return out
    mp = kinematics.model_path(old, th, b) if plan is None and e.get("move_kind") not in (None, "follow_target") else None
    t_mv = 0.0
    if mp is None and plan is None and e.get("state") == "aiming" and e.get("move_kind") not in (None, "follow_target") \
            and e.get("shot_in") is not None and e["shot_in"] < L:
        # a shooter after a shot in the window continues with its own behaviour (slasher: fixed offset relative to the character;
        # in lagged games the one held in place was about 100 px from the real one)
        mp, t_mv = kinematics.model_path(old, dict(th, state=None), b), e["shot_in"]
    if plan is not None:
        x, y = kinematics.charge_at(th, plan, L, b)
        t0, t1 = plan[0], plan[1]
        if L >= t1:
            out["state"] = None
            out["vel"] = [0.0, 0.0]
            for k in ("charge_dir", "wind_left", "charge_left"):
                out.pop(k, None)
            if e.get("move_kind") in (None, "follow_target") and e.get("attack") != "shoot" and L > t1:
                # after a charge in the window the enemy returns to pursuit; in lagged games the real one was about 100–135 px closer to the character than
                # the one standing at the end of the path, and full pursuit overshot by about 70–110 px, and with x 0.6 by about 50, hence speed x POST_CHARGE_K
                x, y, out["vel"] = _pursue(x, y, t1, L, POST_CHARGE_K * (e.get("move_speed") or e.get("speed") or 0.0), hx, hy, tgt)
        elif L >= t0:
            out["state"] = "charging"
            out["charge_left"] = round(t1 - L, 3)
            out.pop("wind_left", None)
            out["vel"] = [plan[2][0] * plan[3], plan[2][1] * plan[3]]
        else:
            out["wind_left"] = round(t0 - L, 3)
    elif mp is not None:
        # target from the movement behaviour (kinematics.model_path): march to move_target or a target relative to the character
        x, y = hp
        t = t_mv
        # target_rand_pos_around_player (horned_fly): after reaching the target the game draws a new one in a square of about ±300 px around the
        # character, so on average it walks towards the character; in lagged games the one standing at the old target was about 40 px too far
        mt = e.get("move_target") if e.get("move_kind") == "target_rand_pos_around_player" else None
        v = e.get("move_speed") if e.get("move_speed") is not None else math.hypot(*e["vel"])
        while t < L - 1e-9:
            dt = min(DT, L - t)
            if mt is not None and math.hypot(x - mt[0], y - mt[1]) < 2.0:
                x, y = kinematics._step_to(x, y, *tgt(t), v, dt)
            else:
                x, y = mp(x, y, t, dt, *tgt(t))
            t += dt
        out["vel"] = [(x - hp[0]) / L, (y - hp[1]) / L]
    elif kinematics.pursues(th) or (e.get("move_kind") == "follow_target" and e.get("attack") == "shoot"
                                    and (e.get("state") != "aiming" or (e.get("shot_in") is not None and e["shot_in"] < L))):
        # a shooter with FollowTargetMovementBehavior (butcher) also follows the character (after a shot in the window from the moment of
        # the shot); kinematics.pursues skips it
        t_mv = e["shot_in"] if e.get("state") == "aiming" else 0.0
        v = e.get("move_speed") if e.get("move_speed") is not None else math.hypot(*e["vel"])
        x, y, out["vel"] = _pursue(hp[0], hp[1], t_mv, L, v, hx, hy, tgt)
    else:
        x, y = hp[0] + e["vel"][0] * L, hp[1] + e["vel"][1] * L
        w = th.get("wall")
        if w:
            x, y = min(max(x, w[0]), w[2]), min(max(y, w[1]), w[3])
    out["hit_pos"] = [x, y]
    out["pos"] = [x - ofx, y - ofy]
    for k in ("charge_cd", "shoot_cd", "shot_in"):
        if k in out:
            out[k] = _less(out[k], L)
    return out


def _sinus(p, L):
    """Wavy projectile (bridge: sin, projectile.gd): on axis a the velocity is v + sin(T + w·τ)·m/2, so the displacement after L s is
    v·L + m/(2w)·(cos T − cos(T + w·L)), and for w = 0 a constant offset sin(T)·m/2. Returns (position, velocity)."""
    sn = p["sin"]
    pos, vel = [], []
    for a in (0, 1):
        v, m, w, T = sn["v"][a], sn["m"][a], sn["w"][a], sn["t"][a]
        if w:
            d = v * L + m / (2 * w) * (math.cos(T) - math.cos(T + w * L))
        else:
            d = (v + math.sin(T) * m / 2) * L
        pos.append(p["pos"][a] + d)
        vel.append(v + math.sin(T + w * L) * m / 2)
    return pos, vel


def _projectile(p, L):
    out = dict(p)
    th = {"pos": p["pos"], "vel": p["vel"]}
    if p.get("omega") is not None and p.get("center"):
        cx, cy = p["center"]
        cvx, cvy = p.get("center_vel") or [0.0, 0.0]
        r = p.get("orbit_r", 0.0)
        if (p.get("grow") or 0.0) > 0:
            r = min(r + p["grow"] * L, p.get("orbit_max", r))
        a = p.get("angle", 0.0) + p["omega"] * L
        out["center"] = [cx + cvx * L, cy + cvy * L]
        out["angle"], out["orbit_r"] = a, r
        out["pos"] = [out["center"][0] + r * math.cos(a), out["center"][1] + r * math.sin(a)]
    else:
        if p.get("group") is not None and p.get("center"):
            # bullet hell group ball: orbit from kinematics.threats (angle + omega × L, radius with increment), velocity
            # rotated by the same angle, centre from center_vel
            o = kinematics.threats({"enemies": [], "projectiles": [p]})[0].get("orbit")
            cvx, cvy = p.get("center_vel") or [0.0, 0.0]
            out["center"] = [p["center"][0] + cvx * L, p["center"][1] + cvy * L]
            if o is not None:
                out["pos"] = list(kinematics.at({"orbit": o}, L))
                c, s_ = math.cos(o[5] * L), math.sin(o[5] * L)
                wx, wy = p["vel"][0] - cvx, p["vel"][1] - cvy
                out["vel"] = [cvx + wx * c - wy * s_, cvy + wx * s_ + wy * c]
            else:
                out["pos"] = list(kinematics.at(th, L))
        elif p.get("sin"):
            out["pos"], out["vel"] = _sinus(p, L)
        else:
            out["pos"] = list(kinematics.at(th, L))
    if p.get("t_active") is not None:
        out["t_active"] = _less(p["t_active"], L)
    if p.get("slash"):
        sl = dict(p["slash"])
        sl["t_on"], sl["t_off"] = sl["t_on"] - L, sl["t_off"] - L
        if "keys" in sl:
            sl["keys"] = [[k[0] - L] + list(k[1:]) for k in sl["keys"]]
        out["slash"] = sl
        if sl["t_off"] < 0:
            return None
    return out


# A shot fired in the delay window (shooter in aiming with shot_in <= L) has no projectile in the delayed state.
# shooting_attack_behavior.shoot: direction from the shooter global_position to the character global_position at the moment of the shot
# (pos, without hurtbox offset), n_proj projectiles at proj_speed (in base states r 17); with constant_spread angles
# evenly within ±proj_spread, with random spread (proj_spread, base_rand) a fan of SPREAD_FAN projectiles over the whole
# interval (the player knows the spread, not the roll). A shot at a target (on_target: slasher, butcher, colossus, tentacle)
# lands at the character position from the moment of the shot with a SHOT_ARM s warning (slash t_on 0.4, pillar 0.54), as an arming projectile.
SHOT_R = 17.0
SHOT_ON_TARGET_R = 40.0
SHOT_ARM = 0.4
SPREAD_FAN = 5
# SLASH_ZONE_R > 0: a shot at a target as a zone of radius SLASH_ZONE_R dangerous only in the hitbox window after the shot
# (slash 0.4–0.52 s from states, colossus pillar and tentacle 0.54–0.68 s); 0 = arming projectile SHOT_ON_TARGET_R as above
SLASH_ZONE_R = 0.0
SLASH_ZONE_W = 1.0  # zone contact weight multiplier (a projectile weighs 3 x PROJ_K, an enemy CONTACT_K 3)
SLASH_ON_OFF = (0.4, 0.52)
PIL_ON_OFF = (0.54, 0.68)
PIL_TYPES = ("colossus_stats", "tentacle_stats")


def _shots(old, L, tgt, ox, oy):
    out = []
    for e in old["enemies"]:
        t = e.get("shot_in")
        if e.get("attack") != "shoot" or e.get("state") != "aiming" or t is None or t > L:
            continue
        hx, hy = tgt(t)
        ax, ay = hx - ox, hy - oy
        if e.get("on_target") and SLASH_ZONE_R > 0:
            # zone in the activity window: a zero-length capsule (kinematics.slash_gap) around the character from the moment
            # of the shot; the slash lands in a square ±projectile_spawn_spread/2 (slasher 200) in a random direction
            on, off = PIL_ON_OFF if e.get("type") in PIL_TYPES else SLASH_ON_OFF
            t_on, t_off = on - (L - t), off - (L - t)
            if t_off >= 0:
                out.append({"pos": [ax, ay], "vel": [0.0, 0.0], "r": SLASH_ZONE_R, "pred": True,
                            "w_k": SLASH_ZONE_W,
                            "slash": {"seg": [[ax, ay], [ax, ay]], "half_w": SLASH_ZONE_R, "t_on": t_on, "t_off": t_off}})
            continue
        if e.get("on_target"):
            out.append({"pos": [ax, ay], "vel": [0.0, 0.0], "r": SHOT_ON_TARGET_R, "arming": True,
                        "t_active": max(SHOT_ARM - (L - t), 0.0), "pred": True})
            continue
        v = e.get("proj_speed") or 0.0
        x0, y0 = e["pos"]
        if v <= 0 or math.hypot(ax - x0, ay - y0) < 1e-6:
            continue
        th = math.atan2(ay - y0, ax - x0)
        n = max(1, e.get("n_proj") or 1)
        sp, br = e.get("proj_spread") or 0.0, e.get("base_rand") or 0.0
        if e.get("spread_const") and n > 1:
            angs = [th - sp + i * 2 * sp / (n - 1) for i in range(n)]
        elif sp > 0 or br > 0:
            m = max(n, int(SPREAD_FAN))
            angs = [th - sp - br + i * 2 * (sp + br) / (m - 1) for i in range(m)]
        else:
            angs = [th] * n
        # proj_speed_step (DLC, bridge ): the i-th projectile of a series flies at proj_speed + step × i; with a fan consecutive
        # angles get consecutive i (mod n_proj)
        dv = e.get("proj_speed_step") or 0.0
        for j, a in enumerate(angs):
            vj = max(v + dv * (j % n), 0.0)
            k = vj * (L - t)
            ux, uy = math.cos(a), math.sin(a)
            out.append({"pos": [x0 + ux * k, y0 + uy * k], "vel": [ux * vj, uy * vj], "r": SHOT_R, "pred": True})
    return out


# An enemy born in the delay window (births_info with t_left < L) is absent from the delayed state; in lagged games
# that is about 1/4 of nearby enemies before a hit (chaser, baby_alien). It appears at the birth place and until the end of the window
# chases the character at the speed of an enemy of the same type from the state (median move_speed); a type absent from the state or
# a shooting one stays at the birth place.
def _born(born, enemies, L, hx, hy, tgt):
    out = []
    for k, x in enumerate(born):
        typ = x.get("unit", "") + "_stats"
        same = [e for e in enemies if e.get("type") == typ]
        bx, by = x["pos"]
        e = {"id": -1 - k, "type": typ, "pos": [bx, by], "hit_pos": [bx, by], "vel": [0.0, 0.0], "r": 16.0, "born": True}
        if same:
            e0 = same[0]
            for f in ("r", "body_r", "dmg", "attack", "move_kind"):
                if f in e0:
                    e[f] = e0[f]
            sp = sorted(q.get("move_speed") or q.get("speed") or 0.0 for q in same)[len(same) // 2]
            e["move_speed"] = e["speed"] = sp
            if e.get("attack") != "shoot" and e.get("move_kind") in (None, "follow_target") and sp > 0:
                x1, y1, e["vel"] = _pursue(bx, by, max(x.get("t_left", 0.0), 0.0), L, sp, hx, hy, tgt)
                e["pos"], e["hit_pos"] = [x1, y1], [x1, y1]
        out.append(e)
    return out


def predict(old, player, L, path=None, infl=0.0):
    """State old advanced by L s, with the current character player. path: character positions in the window [(t s from old, pos), ...]
    ascending in t (the player knows their own movement); an enemy in pursuit goes at every moment to the character position of that moment,
    without path to the current one. infl: enemy radius + infl × L × speed (margin for prediction error)."""
    s = dict(old, player=player)
    if L <= 0:
        return s
    ox, oy = kinematics.hurt_offset(s)
    hx, hy = player["pos"][0] + ox, player["pos"][1] + oy
    pts = [(t, p[0] + ox, p[1] + oy) for t, p in (path or [])] + [(L, hx, hy)]

    def tgt(t):
        for (t0, x0, y0), (t1, x1, y1) in zip(pts, pts[1:]):
            if t <= t1:
                u = 0.0 if t1 <= t0 else min(max((t - t0) / (t1 - t0), 0.0), 1.0)
                return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        return pts[0][1:] if t <= pts[0][0] else (hx, hy)

    b = kinematics.bounds(s)
    ths = {th["id"]: th for th in kinematics.threats(dict(old, projectiles=[], births=[])) if th["kind"] == "enemy"}
    s["enemies"] = [_enemy(e, ths[e["id"]], L, hx, hy, b, old, tgt) for e in old["enemies"]]
    if infl:
        s["enemies"] = [dict(e, r=(e.get("r") or 16.0) + infl * L * math.hypot(*e["vel"])) for e in s["enemies"]]
    s["projectiles"] = [q for q in (_projectile(p, L) for p in old["projectiles"]) if q is not None]
    s["projectiles"] += _shots(old, L, tgt, ox, oy)
    if old.get("births_info"):
        born = [x for x in old["births_info"] if x.get("kind") == "enemy" and x.get("t_left", 0.0) < L]
        s["enemies"] += _born(born, old["enemies"], L, hx, hy, tgt)
        gone = {tuple(x["pos"]) for x in born}
        s["births"] = [p for p in old.get("births", []) if tuple(p) not in gone]
        s["births_info"] = [dict(x, t_left=round(x.get("t_left", 0.0) - L, 3)) for x in old["births_info"] if tuple(x["pos"]) not in gone]
    return s
