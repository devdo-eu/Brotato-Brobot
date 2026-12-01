"""Movement and shop policies for Brotato.

Movement and shop are separate objects so they can be combined in a 2×2 layout
(movement: model or heuristic × shop: model or heuristic).

Directions: 0 = stay, 1..8 = N, NE, E, SE, S, SW, W, NW (y grows downward, as in the game).
"""
import collections
import hashlib
import json
import math
import statistics
import time
import random

import describe
import kinematics
import surv
import textkey
import wvalue

DIRS = kinematics.DIRS
first_contact = kinematics.first_contact  # probes (probe.py) and model options with describe.OPTION_CONTACT


class StandMove:
    """Stands still for the whole game; the weapon fires on its own."""

    def __init__(self, seed, **_):
        self.last_note = None

    def decide(self, s):
        return {"dir": 0}


class RandomMove:
    """Random direction, held for a random number of steps (1–10), so that the movement is not jitter in place."""

    def __init__(self, seed, **_):
        self.rng = random.Random(seed * 7919 + 1)
        self.dir, self.left = 0, 0
        self.last_note = None

    def decide(self, s):
        if self.left <= 0:
            self.dir = self.rng.randrange(9)
            self.left = self.rng.randint(1, 10)
        self.left -= 1
        return {"dir": self.dir}


class HeurMove:
    """Flee from threats and collect materials when it is safe.

    For each of the 9 directions it simulates a straight-line move over HORIZON s: the character walks in the direction,
    enemies and projectiles fly at their current speed (the same data the model gets).
    Cost: contact (the earlier, the worse), proximity of enemies at the end of the horizon, map edge.
    When no contact threatens, it adds attraction to a material, a fruit (when HP is low) or the map center.
    """

    HORIZON = 0.6
    DT = 0.05
    MARGIN = 12.0
    SAFE_TTC = 1.0

    def __init__(self, seed, **_):
        self.last_note = None
        self.prev_dir = 0

    def decide(self, s):
        p = s["player"]
        px, py = p["pos"]
        speed = p["speed"]
        pr = p["r"] or 20.0
        bounds = kinematics.bounds(s)
        threats = kinematics.threats(s)
        ox, oy = kinematics.hurt_offset(s)  # contact from the hurtbox centre, movement and edge from pos
        best, best_cost, notes = 0, None, None
        ttc_now = min((t["ttc"] for t in kinematics.time_to_contact(s, threats)), default=None)
        self._ttc_now = ttc_now
        safe = ttc_now is None or ttc_now > self.SAFE_TTC
        goal = self._goal(s, safe) if threats or s["materials"] or s["consumables"] else None
        hl = kinematics.holes(s)  # Jungle holes: step-by-step movement with push-out (description in HeurMove2._decide_fast)
        dk = self._det_key(px, py, goal, hl)
        for d, (dx, dy) in enumerate(DIRS):
            cost = 0.0
            hit_t = None
            steps = int(self.HORIZON / self.DT)
            hx, hy = px, py
            for k in range(1, steps + 1):
                t = k * self.DT
                if hl:
                    hx, hy = kinematics.hole_step(hx, hy, dx, dy, speed * self.DT, hl)
                    hx, hy = min(max(hx, bounds[0] + pr), bounds[2] - pr), min(max(hy, bounds[1] + pr), bounds[3] - pr)
                    x, y = hx, hy
                else:
                    x = min(max(px + dx * speed * t, bounds[0] + pr), bounds[2] - pr)
                    y = min(max(py + dy * speed * t, bounds[1] + pr), bounds[3] - pr)
                for th in threats:
                    gap = self._gap(th, t, x + ox, y + oy, pr)
                    if gap is not None and gap < self.MARGIN:
                        cost += self._contact_w(th) * 100.0 / (t + 0.05) * (1.0 + max(0.0, -gap) / 30.0) * self.DT
                        if hit_t is None or t < hit_t:
                            hit_t = t
            cost += self._extra_cost(threats, dx, dy, px, py, speed, bounds, ox, oy, pr)
            # proximity at the end of the horizon
            for th in threats:
                if th["kind"] != "enemy":
                    continue
                ex = th["pos"][0] + th["vel"][0] * self.HORIZON
                ey = th["pos"][1] + th["vel"][1] * self.HORIZON
                gap = math.hypot(x + ox - ex, y + oy - ey) - pr - th["r"]
                cost += self._prox(th, gap)
            cost += self._place_cost(x, y, bounds)
            if hl and d:
                cost += self._hole_block(px, py, dx, dy, x, y, speed * steps * self.DT, bounds, pr)
            if goal is not None:
                gx, gy, gw = goal
                gd_ = kinematics.side_dist(x, y, gx, gy, hl, dk) if hl else math.hypot(x - gx, y - gy)
                cost += gw * gd_ / max(speed, 1.0)
            if d == self.prev_dir:
                cost -= 0.5
            if best_cost is None or cost < best_cost:
                best, best_cost = d, cost
        self.prev_dir = best
        self.last_note = None if safe else f"ttc {ttc_now:.2f}"
        return {"dir": best}

    # Jungle holes: penalty for a direction whose move end after push-out from the holes is closer to the start than HOLE_FREE
    # of the hole-free path (map clamping computed in both). The game moves the character on contact with a single slide (unit.gd),
    # so a direction almost perpendicular into a hole stands still; without the penalty the place or target cost can pick it.
    HOLE_W, HOLE_FREE = 3.0, 0.5

    def _det_key(self, px, py, goal, hl):
        # hole detour side (kinematics.detour_key) with memory between decisions; None without holes, target or crossing
        # and the context for kinematics.side_dist
        if not hl or goal is None:
            self._det = None
            return None
        (wx, wy), self._det = kinematics.detour_key(px, py, goal[0], goal[1], hl, getattr(self, "_det", None))
        return None if self._det is None else (px, py, wx, wy, self._det)

    def _hole_block(self, px, py, dx, dy, x, y, dist, bounds, pr):
        fx = min(max(px + dx * dist, bounds[0] + pr), bounds[2] - pr)
        fy = min(max(py + dy * dist, bounds[1] + pr), bounds[3] - pr)
        free = math.hypot(fx - px, fy - py)
        if free < 1.0:
            return 0.0
        ratio = math.hypot(x - px, y - py) / free
        return self.HOLE_W * (1.0 - ratio / self.HOLE_FREE) if ratio < self.HOLE_FREE else 0.0

    def _gap(self, th, t, x, y, pr):
        ex, ey = kinematics.at(th, t)
        return math.hypot(x - ex, y - ey) - pr - th["r"]

    def _extra_cost(self, threats, dx, dy, px, py, speed, bounds, ox, oy, pr):
        return 0.0

    def _contact_w(self, th):
        return 3.0 if th["kind"] == "projectile" else 1.0

    def _prox(self, th, gap):
        return 30.0 * math.exp(-max(gap, 0.0) / 80.0)

    def _place_cost(self, x, y, bounds):
        # map edge: a corner makes it easy to get surrounded
        edge = min(x - bounds[0], bounds[2] - x, y - bounds[1], bounds[3] - y)
        return 25.0 * math.exp(-edge / 100.0)

    def _goal(self, s, safe):
        p = s["player"]
        px, py = p["pos"]
        if p["hp"] < p["max_hp"] and s["consumables"]:
            c = min(s["consumables"], key=lambda c: math.hypot(c["pos"][0] - px, c["pos"][1] - py))
            return c["pos"][0], c["pos"][1], 6.0 if safe else 2.0
        if s["materials"]:
            m = min(s["materials"], key=lambda m: math.hypot(m[0] - px, m[1] - py))
            return m[0], m[1], 4.0 if safe else 1.0
        b = kinematics.bounds(s)
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.5


class HeurMove2(HeurMove):
    """Heuristic no. 2 (HeurMove stays frozen as the reference). Step 1: corners and edges.
    In 30 h30 games, 28 of 29 deaths happened within 150 px of the edge, and half of the decisions within 300 px
    of a corner (9% of the map). The edge cost is higher and reaches further, a corner-distance cost is added,
    and the map center attracts more strongly when there is no material or fruit."""

    EDGE_W, EDGE_D = 105.0, 150.0
    CORNER_W, CORNER_D = 80.0, 250.0
    CENTER_W = 1.5

    # The edge grows with the crowd (analysis d6_slash2, waves 9-12): in 30 of 37 deaths the player stood closer than 150 px to the edge,
    # 10 s before death at the edge in 67% (survivors 18%); the sum of crowd proximity costs outweighed the edge cost.
    # With n enemies within CROWD_R of the character the edge weight is x(1 + n/CROWD_K), and from CROWD_N enemies it reaches CROWD_EDGE_D.
    CROWD_R, CROWD_N, CROWD_EDGE_D, CROWD_K = 300.0, 3, 250.0, 5.0

    # Predicted shots: a shooter in the shot animation (state aiming,
    # shot_in ≤ HORIZON) fires n_proj projectiles from pos at the character position at decision time; the i-th projectile of a series flies
    # at proj_speed + proj_speed_step × i (DLC enemies, e.g. brachiosaurus 400…1750 px/s). The projectile exists from t_from =
    # shot_in (pos moved back by vel × t_from, _gap and _decide_fast skip it earlier). A shot at a target (on_target:
    # slash, pillar) is skipped because it has its own window model. Without the switch heur2 sees a projectile only after it is fired.
    SHOT_PRED = 0
    SHOT_R, SHOT_FAN = 17.0, 5

    def _pred_shots(self, s):
        p = s["player"]
        tx, ty = p["pos"]
        out = []
        for e in s["enemies"]:
            t0 = e.get("shot_in")
            v = e.get("proj_speed") or 0.0
            if e.get("attack") != "shoot" or e.get("state") != "aiming" or t0 is None or t0 > self.HORIZON \
                    or e.get("on_target") or v <= 0:
                continue
            x0, y0 = e["pos"]
            if math.hypot(tx - x0, ty - y0) < 1e-6:
                continue
            th = math.atan2(ty - y0, tx - x0)
            n = max(1, e.get("n_proj") or 1)
            sp, br = e.get("proj_spread") or 0.0, e.get("base_rand") or 0.0
            if e.get("spread_const") and n > 1:
                angs = [th - sp + i * 2 * sp / (n - 1) for i in range(n)]
            elif sp > 0 or br > 0:
                m = max(n, self.SHOT_FAN)
                angs = [th - sp - br + i * 2 * (sp + br) / (m - 1) for i in range(m)]
            else:
                angs = [th] * n
            dv = e.get("proj_speed_step") or 0.0
            for j, a in enumerate(angs):
                vj = max(v + dv * (j % n), 0.0)
                ux, uy = math.cos(a) * vj, math.sin(a) * vj
                out.append({"pos": [x0 - ux * t0, y0 - uy * t0], "vel": [ux, uy], "r": self.SHOT_R, "t_from": t0})
        return out

    def decide(self, s):
        if self.SHOT_PRED:
            pred = self._pred_shots(s)
            if pred:
                s = dict(s, projectiles=s["projectiles"] + pred)
        px, py = s["player"]["pos"]
        self._crowd = sum(1 for e in s["enemies"] if math.hypot(e["pos"][0] - px, e["pos"][1] - py) < self.CROWD_R)
        self._charge = {e["id"]: e for e in s["enemies"] if e.get("charge_dir") and e.get("state") in ("winding_up", "charging")}
        self._bounds = kinematics.bounds(s)
        self._puddles = [q for q in s.get("puddles") or [] if q.get("kind") in self.PUD_W]
        self._evo_fr = [c["pos"] for c in s["consumables"] if c.get("type") in self.EVO_TOUCH_TYPES
                        and self._evo_harm(c["type"], s["player"].get("evo"))] if self.EVO_TOUCH_K else []
        self._fast_v = s["player"]["speed"] * self.FAST_R if self.FAST_K else None
        cls = type(self)
        if cls._gap is HeurMove2._gap and cls._contact_w is HeurMove2._contact_w and cls._pil is HeurMove2._pil:
            return self._decide_fast(s)
        return super().decide(s)

    def _decide_fast(self, s):
        """HeurMove.decide with the same arithmetic in the same order (decisions bit for bit), faster: the threat
        position at time t does not depend on the direction, so it is computed once per decision instead of 9 times, and the contact weight
        once per threat. Only when the subclass does not change _gap, _contact_w or _pil (otherwise HeurMove.decide)."""
        p = s["player"]
        px, py = p["pos"]
        speed = p["speed"]
        pr = p["r"] or 20.0
        bounds = kinematics.bounds(s)
        threats = kinematics.threats(s)
        ox, oy = kinematics.hurt_offset(s)
        best, best_cost = 0, None
        ttc_now = min((t["ttc"] for t in kinematics.time_to_contact(s, threats)), default=None)
        self._ttc_now = ttc_now
        safe = ttc_now is None or ttc_now > self.SAFE_TTC
        goal = self._goal(s, safe) if threats or s["materials"] or s["consumables"] else None
        steps = int(self.HORIZON / self.DT)
        ts = [k * self.DT for k in range(1, steps + 1)]
        # per step k: a list (positions or slash, radius, weight) in threat order, as in HeurMove.decide.
        # Cutoff: the character point at step t lies at most speed * t (|d| <= 1) plus the distance of pos from the clamping box
        # from pos, so a threat farther than this reach + pr + r + MARGIN (+1 px for rounding) gives no gap < MARGIN in any direction
        # and HeurMove.decide would add nothing for it.
        per_t = [[] for _ in ts]
        hx0, hy0 = px + ox, py + oy
        out_box = math.hypot(max(bounds[0] + pr - px, 0.0, px - (bounds[2] - pr)), max(bounds[1] + pr - py, 0.0, py - (bounds[3] - pr)))
        reach = [speed * t + out_box + pr + self.MARGIN + 1.0 for t in ts]
        for th in threats:
            if th.get("slash"):
                w = self._contact_w(th)
                for i in range(steps):
                    per_t[i].append((None, th["slash"], th["r"], w))
                continue
            if self._pil(th):
                if self.PIL_DENSE:
                    continue
                w = self._contact_w(th)
                for i, t in enumerate(ts):
                    if self._gap(th, t, 0.0, 0.0, pr) is not None:  # pillar window
                        ex, ey = kinematics.at(th, t)
                        if math.hypot(hx0 - ex, hy0 - ey) - th["r"] <= reach[i]:
                            per_t[i].append((ex, ey, th["r"], w))
                continue
            w = self._contact_w(th)
            if kinematics.is_special(th):
                # 1.2.0.1: jump (contact only at the landing point from t_land), run-through before the start (from t_warn)
                rr = kinematics.special_r(th)
                for i, t in enumerate(ts):
                    q = kinematics.special_at(th, t, bounds)
                    if q is not None and math.hypot(hx0 - q[0], hy0 - q[1]) - rr <= reach[i]:
                        per_t[i].append((q[0], q[1], rr, w))
                continue
            e = self._charge.get(th.get("id")) if th["kind"] == "enemy" else None
            tf = th.get("t_from") or 0.0
            for i, t in enumerate(ts):
                if t < tf:
                    continue  # a predicted shot (SHOT_PRED) does not exist yet
                if e is not None:
                    if e["state"] == "winding_up":
                        run = min(max(t - (e.get("wind_left") or 0.0), 0.0), e.get("charge_duration") or 0.0)
                    else:
                        run = min(t, e.get("charge_left") or 0.0)
                    v = (e.get("charge_v") or 0.0) * run
                    ex, ey = th["pos"][0] + e["charge_dir"][0] * v, th["pos"][1] + e["charge_dir"][1] * v
                else:
                    ex, ey = kinematics.at(th, t)
                if math.hypot(hx0 - ex, hy0 - ey) - th["r"] <= reach[i]:
                    per_t[i].append((ex, ey, th["r"], w))
        hypot, slash_gap, margin, DT = math.hypot, kinematics.slash_gap, self.MARGIN, self.DT
        b0, b1, b2, b3 = bounds[0] + pr, bounds[1] + pr, bounds[2] - pr, bounds[3] - pr
        # helper (HelperMove): records direction costs to self._rec, without changing the heur2 decision arithmetic
        rec, hit_h = getattr(self, "_rec", None), getattr(self, "HIT_H", 0.5)
        # Jungle, waves with holes: step-by-step position with push-out from holes (movement into a hole stands, along the edge
        # it slides), and the target cost computes the path through the detour point (kinematics.path_dist); without holes the arithmetic is unchanged
        hl = kinematics.holes(s)
        dk = self._det_key(px, py, goal, hl)
        hole_step = kinematics.hole_step
        for d, (dx, dy) in enumerate(DIRS):
            cost = 0.0
            hit = False
            hx, hy = px, py
            for i, t in enumerate(ts):
                if hl:
                    hx, hy = hole_step(hx, hy, dx, dy, speed * DT, hl)
                    hx, hy = min(max(hx, b0), b2), min(max(hy, b1), b3)
                    x, y = hx, hy
                else:
                    x = min(max(px + dx * speed * t, b0), b2)
                    y = min(max(py + dy * speed * t, b1), b3)
                X, Y = x + ox, y + oy
                for ex, ey, r, w in per_t[i]:
                    if ex is None:
                        gap = slash_gap(ey, t, X, Y, pr)
                        if gap is None:
                            continue
                    else:
                        gap = hypot(X - ex, Y - ey) - pr - r
                    if gap < margin:
                        cost += w * 100.0 / (t + 0.05) * (1.0 + max(0.0, -gap) / 30.0) * DT
                    if rec is not None and gap < 0.0 and t <= hit_h:
                        hit = True
            cost += self._extra_cost(threats, dx, dy, px, py, speed, bounds, ox, oy, pr)
            for th in threats:
                if th["kind"] != "enemy":
                    continue
                if kinematics.is_special(th):
                    ex, ey = self._special_end(th, bounds)
                else:
                    ex = th["pos"][0] + th["vel"][0] * self.HORIZON
                    ey = th["pos"][1] + th["vel"][1] * self.HORIZON
                gap = math.hypot(x + ox - ex, y + oy - ey) - pr - th["r"]
                cost += self._prox(th, gap)
            thr = cost
            cost += self._place_cost(x, y, bounds)
            if hl and d:
                cost += self._hole_block(px, py, dx, dy, x, y, speed * steps * self.DT, bounds, pr)
            if rec is not None:
                rec.append((x, y, thr, cost, hit))
            if goal is not None:
                gx, gy, gw = goal
                gd_ = kinematics.side_dist(x, y, gx, gy, hl, dk) if hl else math.hypot(x - gx, y - gy)
                cost += gw * gd_ / max(speed, 1.0)
            if d == self.prev_dir:
                cost -= 0.5
            if best_cost is None or cost < best_cost:
                best, best_cost = d, cost
        self.prev_dir = best
        self.last_note = None if safe else f"ttc {ttc_now:.2f}"
        return {"dir": best}

    def _special_end(self, th, bounds):
        """Position of an enemy with special_at at the end of the horizon for the proximity cost: during a jump the landing point,
        before the start of the dash the enemy's place."""
        q = kinematics.special_at(th, self.HORIZON, bounds)
        if q:
            return q
        jp = th.get("jump")
        return tuple(jp["land"]) if jp and jp.get("land") is not None else tuple(th["pos"])

    # Puddles 1.2.0.1 (bridge: st["puddles"]): acid (acid_puddle.gd: on entry DoT dmg every tick s, lasts dot_after
    # s more after leaving), petrol (petrol_puddle.gd: speed_malus −50% speed inside). A character body (pos, r) entering
    # the puddle circle at step t (before it disappears, t_left) costs PUD_W · 100/(t + 0.05) · DT, like a contact sample
    # (an enemy weighs CONTACT_K = 3). I guess the weights (acid about 12 HP for a short entry at 2/tick); to be calibrated on the jungle.
    PUD_W = {"acid": 1.0, "petrol": 0.5}
    # PUD_K (run.py --puddle-k): puddle cost multiplier; 0 disables the cost (decisions as a636e15 also with puddles)
    PUD_K = 1.0

    def _puddle_cost(self, dx, dy, px, py, speed, bounds, pr):
        cost = 0.0
        for k in range(1, int(self.HORIZON / self.DT) + 1):
            t = k * self.DT
            x = min(max(px + dx * speed * t, bounds[0] + pr), bounds[2] - pr)
            y = min(max(py + dy * speed * t, bounds[1] + pr), bounds[3] - pr)
            for q in self._puddles:
                tl = q.get("t_left", -1.0)
                if (tl is None or tl < 0 or t <= tl) and math.hypot(x - q["pos"][0], y - q["pos"][1]) < (q.get("r") or 0.0) + pr:
                    cost += self.PUD_K * self.PUD_W[q["kind"]] * 100.0 / (t + 0.05) * self.DT
        return cost

    def _place_cost(self, x, y, bounds):
        n = getattr(self, "_crowd", 0)
        ew = self.EDGE_W * (1.0 + n / self.CROWD_K)
        ed = self.CROWD_EDGE_D if n >= self.CROWD_N else self.EDGE_D
        edge = min(x - bounds[0], bounds[2] - x, y - bounds[1], bounds[3] - y)
        corner = min(math.hypot(x - cx, y - cy) for cx in (bounds[0], bounds[2]) for cy in (bounds[1], bounds[3]))
        return ew * math.exp(-edge / ed) + self.CORNER_W * math.exp(-corner / self.CORNER_D)

    # An enemy buffed by a buffer (+50% speed, +25% damage; analysis s4sens): 72% of damage from bruisers
    # on waves 14–20 and the nearest enemy in 10 of 11 deaths, and heur2 fled too late (120 px in the 0.5 s before the hit).
    # Contact with it weighs like a projectile, and the proximity cost at the end of the horizon reaches twice as far.
    BOOST_W, BOOST_D = 3.0, 160.0

    # Slash (bridge: field slash): hurts only in the hitbox activity window, in the shape of a capsule
    # around the swept segment; without the window the bridge gave a point with the radius of the current rectangle.
    # Charge lane from the start of preparation (analysis d6_edge, wave 18: charge direction known 0.7 s before the hit
    # in 27 of 27, gap at the start of preparation 234 px). An enemy in preparation (vel 0) stood in place in the simulation
    # for the whole horizon, and in a charge flew along the measured vel, which at the charge start does not match charge_dir.
    # Here: stands until wind_left, then goes along charge_dir at charge_v for charge_duration (in a charge: for charge_left).
    # Colossus pillar (d6_pil, rule (c) col2.py): pillar_projectile.tscn enables the hitbox at 0.54 s of the animation and disables it
    # at 0.68 s, so it hurts only for PIL_WIN = 0.14 s. The bridge gives arming and t_active (time to enable_hitbox) for a pillar
    # in warning; a pillar in warning counted in the simulation as dangerous for the whole horizon. Here: in warning dangerous
    # only in [t_active, t_active + PIL_WIN], active (radius PIL_R, no arming) only in [0, PIL_WIN], because the rest of the window
    # the bridge does not give. On d6_bc in 79 of 156 pillar hits a direction free in the window model existed (1104 HP).
    # A 0.14 s window on the DT = 0.05 grid gave 2–3 cost samples instead of 12 from the whole path, so the pillar weighed less
    # and on waves 11–14 without a colossus contact with the pillar grew (cf: 98 -> 336). PIL_DENSE: the pillar drops out of the main
    # loop, and _extra_cost counts it in PIL_N samples within the window itself (every about 0.012 s), each with a cost like a sample of the
    # main loop (same weight, DT multiplier). PIL_K: pillar contact weight multiplier in the window (0.6/0.14 on the DT grid).
    PIL_WINDOW = True
    PIL_DENSE = True
    PIL_K = 1.0
    PIL_WIN, PIL_R, PIL_N = 0.14, 23.0, 12

    def _pil(self, th):
        return self.PIL_WINDOW and th["kind"] == "projectile" and th["r"] == self.PIL_R and not th.get("laser")

    # Touch of an evolution fruit (EVO_GEOM in the helper): meca/mutant fruits are not attracted
    # (can_attract_consumable_data), only touch collects them: ItemPickupArea circle r 32 centred at pos + (0, −24)
    # and the item square 32×32 around its pos. Measurement (solo helper): 330/331 disappearances in a wave are a touch on the way,
    # and 1.5% of fruits appear within touch range. At |evo| > 2 only fruits of the leading side drop
    # (dlc_2_data, threshold 2), so each eaten one raises |evo|. Without the player.evo field (bridge before ce8d576) both types are
    # harmful. With the field: a fruit counts only when the game lets it be eaten (run_data.can_pick_up_consumable: meca at
    # v >= −2 and without mutant_only, mutant at v <= 2 and without meca_only, dual any) and does not lower |v| (fruit sign · v >= 0;
    # evolution chance and strength depend on |v|, team_evolution.gd). The first touch of a fruit at step t costs once
    # EVO_TOUCH_K · EVO_TOUCH_W · DT / (t + 0.05), i.e. as much as one acid puddle sample. EVO_TOUCH_K
    # (run.py --evo-touch-k) 0 disables the cost (bit for bit).
    EVO_TOUCH_K = 0.0
    EVO_TOUCH_W = 100.0
    EVO_TOUCH_TYPES = ("meca_consumable_fruit", "mutant_consumable_fruit")
    EVO_LOCK = 2

    def _evo_harm(self, typ, evo):
        if evo is None:
            return True
        v, dual = evo.get("v") or 0, evo.get("side") == "dual"
        if typ == "meca_consumable_fruit":
            ok, sgn = dual or (not evo.get("mutant_only") and v >= -self.EVO_LOCK), 1
        else:
            ok, sgn = dual or (not evo.get("meca_only") and v <= self.EVO_LOCK), -1
        return ok and sgn * v >= 0
    # TOUCH_M: margin per sample step (DT · speed about 23 px), like EVO_GM 47
    TOUCH_R, TOUCH_DY, TOUCH_HALF, TOUCH_M = 32.0, 24.0, 16.0, 8.0

    def _touch_cost(self, dx, dy, px, py, speed, bounds, pr):
        cost = 0.0
        for fx, fy in self._evo_fr:
            for k in range(1, int(self.HORIZON / self.DT) + 1):
                t = k * self.DT
                x = min(max(px + dx * speed * t, bounds[0] + pr), bounds[2] - pr)
                y = min(max(py + dy * speed * t, bounds[1] + pr), bounds[3] - pr)
                ex = max(abs(x - fx) - self.TOUCH_HALF, 0.0)
                ey = max(abs(y - self.TOUCH_DY - fy) - self.TOUCH_HALF, 0.0)
                if ex * ex + ey * ey < (self.TOUCH_R + self.TOUCH_M) ** 2:
                    cost += self.EVO_TOUCH_K * self.EVO_TOUCH_W * self.DT / (t + 0.05)
                    break
        return cost

    def _extra_cost(self, threats, dx, dy, px, py, speed, bounds, ox, oy, pr):
        c = self._extra_pil(threats, dx, dy, px, py, speed, bounds, ox, oy, pr)
        if self.PUD_K and getattr(self, "_puddles", None):
            c = c + self._puddle_cost(dx, dy, px, py, speed, bounds, pr)
        if self.EVO_TOUCH_K and getattr(self, "_evo_fr", None):
            c = c + self._touch_cost(dx, dy, px, py, speed, bounds, pr)
        return c

    def _extra_pil(self, threats, dx, dy, px, py, speed, bounds, ox, oy, pr):
        if not self.PIL_DENSE:
            return 0.0
        cost = 0.0
        for th in threats:
            if not self._pil(th):
                continue
            ta = (th.get("t_active") or 0.0) if th.get("arming") else 0.0
            if ta > self.HORIZON:
                continue
            for k in range(self.PIL_N):
                t = ta + self.PIL_WIN * (k + 0.5) / self.PIL_N
                x = min(max(px + dx * speed * t, bounds[0] + pr), bounds[2] - pr)
                y = min(max(py + dy * speed * t, bounds[1] + pr), bounds[3] - pr)
                ex, ey = kinematics.at(th, t)
                gap = math.hypot(x + ox - ex, y + oy - ey) - pr - th["r"]
                if gap < self.MARGIN:
                    cost += self._contact_w(th) * 100.0 / (t + 0.05) * (1.0 + max(0.0, -gap) / 30.0) * self.DT
        return cost

    def _gap(self, th, t, x, y, pr):
        if th.get("t_from") and t < th["t_from"]:
            return None  # a predicted shot (SHOT_PRED) does not exist yet
        if th.get("slash"):
            return kinematics.slash_gap(th["slash"], t, x, y, pr)
        if kinematics.is_special(th):
            q = kinematics.special_at(th, t, getattr(self, "_bounds", kinematics.DEFAULT_BOUNDS))
            return None if q is None else math.hypot(x - q[0], y - q[1]) - pr - kinematics.special_r(th)
        # Other projectiles in warning (radius 20 and 16 in d6_bc) have their own windows, so the rule applies only to the pillar radius.
        if self._pil(th):
            if self.PIL_DENSE:
                return None
            ta = (th.get("t_active") or 0.0) if th.get("arming") else 0.0
            if t < ta or t > ta + self.PIL_WIN:
                return None
        e = getattr(self, "_charge", {}).get(th.get("id")) if th["kind"] == "enemy" else None
        if e is not None:
            if e["state"] == "winding_up":
                run = min(max(t - (e.get("wind_left") or 0.0), 0.0), e.get("charge_duration") or 0.0)
            else:
                run = min(t, e.get("charge_left") or 0.0)
            v = (e.get("charge_v") or 0.0) * run
            ex, ey = th["pos"][0] + e["charge_dir"][0] * v, th["pos"][1] + e["charge_dir"][1] * v
            return math.hypot(x - ex, y - ey) - pr - th["r"]
        return super()._gap(th, t, x, y, pr)

    # Movement weight review: CONTACT_K multiplies the cost of contact with an enemy and with births
    # (projectiles and pillar unchanged), CHG_W raises the contact weight with horned_charger and an enemy in a charge to at least
    # CHG_W. Base since d6p_spbrck3ew105: CONTACT_K 3.0 with EDGE_W 105 (earlier 1.0 and 60); with 1.0, 60 and CHG_W None
    # decisions as in d6p_lkspbr.
    CONTACT_K = 3.0
    CHG_W = None
    CHG_TYPES = ("horned_charger_stats",)
    # Projectiles and slashes: at CONTACT_K 3 the projectile:enemy ratio dropped from 3:1 to 1:1, and on wave 18 the share of
    # deaths from projectiles rose from 24% to 38%. PROJ_K multiplies the contact weight with a projectile and slash (pillar unchanged);
    # 3.0 restores the 3:1 ratio. Danger 6 base since 28.10 (d6p_c3petpk3 versus c3pets at 600: wins 106/77,
    # McNemar p 0.020). At 1.0 decisions as in d6p_c3pets.
    PROJ_K = 3.0

    def _contact_w(self, th):
        if self._pil(th):
            return super()._contact_w(th) * self.PIL_K
        if th["kind"] == "projectile":
            return super()._contact_w(th) * self.PROJ_K * th.get("w_k", 1.0)
        w = self.BOOST_W if th.get("boosted") and th["kind"] == "enemy" else 1.0
        if self.CHG_W is not None and th["kind"] == "enemy" and (th.get("type") in self.CHG_TYPES or th.get("id") in getattr(self, "_charge", {})):
            w = max(w, self.CHG_W)
        if self._fast(th):
            w = max(w, self.FAST_W)
        return w * self.CONTACT_K

    # An enemy at least as fast as the character (hit-log d2, 3 games, waves 6+: evolved ones are 7–12% of enemies, and in games with
    # a death 32–37% of lost HP; 5 of 8 of their hits came from an enemy with move_speed >= character speed, among 83 hits from
    # ordinary ones none). Such an enemy cannot be outrun: from 200 px to contact takes 0.2–0.43 s, in the middle of the map.
    # FAST_K (run.py --fast-k): for an enemy in pursuit (move_kind follow_target, kinematics.pursues: without charges, which
    # compute lanes) with move_speed >= FAST_R · character speed the contact weight is at least FAST_W,
    # and the proximity at the end of the horizon max(previous, FAST_K · 30 · exp(−gap/FAST_D)), i.e. it reaches about 3 times farther
    # than the ordinary one (80 px). 0 disables; without such enemies decisions are bit for bit identical also at FAST_K > 0.
    FAST_K = 0.0
    FAST_R, FAST_D, FAST_W = 0.98, 250.0, 3.0

    def _fast(self, th):
        v = getattr(self, "_fast_v", None)
        return (v is not None and th["kind"] == "enemy" and not th.get("harmless") and th.get("move_kind") == "follow_target"
                and kinematics.pursues(th) and (th.get("move_speed") or 0.0) >= v)

    def _prox(self, th, gap):
        if th.get("boosted"):
            base = 30.0 * math.exp(-max(gap, 0.0) / self.BOOST_D)
        else:
            base = super()._prox(th, gap)
        if self._fast(th):
            return max(base, self.FAST_K * 30.0 * math.exp(-max(gap, 0.0) / self.FAST_D))
        return base

    # Hunting buffers (analysis d6_edge, wave 18): buffed enemies account for 47% of lost HP, and buffers
    # keep on average 584 px from the player (45 of 668 ever came within 150 px), so a melee weapon does not reach them.
    # When at least BUF_MIN are alive, the movement target is the nearest buffer with weight BUF_W, provided the segment to it does not pass
    # closer than BUF_CLEAR to another enemy or to a charge lane (preparation or charge); a fruit when HP is missing takes precedence.
    BUFFER_TYPES = ("buffer_stats", "corrupted_buffer_stats")
    BUF_MIN, BUF_W, BUF_CLEAR = 2, 15.0, 100.0
    # Material target weight x MAT_K (trials with --react-lag: under uncertainty less pull towards materials); 1.0 bit for bit.
    MAT_K = 1.0
    # Evolution fruits 1.2.0.1 (primal_dread, every zone: main.gd spawn_evolution_fruit, 2% per kill): eating one gives
    # stat_evolution ±1, from which some enemies evolve (evolution_scene_effect_behavior: more HP, damage, puddles);
    # mutation_consumable_fruit mutates a random item. EVO_FRUIT_SKIP (run.py --evo-fruit-skip): the movement target
    # skips these fruits (the game collection range still attracts them). Off: decisions bit for bit.
    EVO_FRUIT_SKIP = False
    EVO_FRUIT_TYPES = ("meca_consumable_fruit", "mutant_consumable_fruit", "mutation_consumable_fruit")
    # HEAL_GOAL_ONLY (run.py --heal-goal-only): movement target only on healing consumables (consumable_healing_effect:
    # fruit 3, crate 3, legendary 100). Skips evolution fruits, meca_parts_consumable (meca_parts) and
    # consumable_poisoned_fruit from abyssal (consumable_damage_effect 3). An entry without the type field stays (old states).
    HEAL_GOAL_ONLY = False
    HEAL_TYPES = ("consumable_fruit", "consumable_item_box", "consumable_legendary_item_box")

    def _goal_cons(self, s):
        if self.HEAL_GOAL_ONLY and s["consumables"]:
            s = dict(s, consumables=[c for c in s["consumables"] if c.get("type", "consumable_fruit") in self.HEAL_TYPES])
        if self.EVO_FRUIT_SKIP and s["consumables"]:
            s = dict(s, consumables=[c for c in s["consumables"] if c.get("type") not in self.EVO_FRUIT_TYPES])
        return s

    def _goal(self, s, safe):
        s = self._goal_cons(s)
        p = s["player"]
        if not (p["hp"] < p["max_hp"] and s["consumables"]):
            hunt = self._buffer_goal(s)
            if hunt is not None:
                return hunt
        g = super()._goal(s, safe)
        b = kinematics.bounds(s)
        if g == ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.5):
            return g[0], g[1], self.CENTER_W
        if self.MAT_K != 1.0 and s["materials"] and not (p["hp"] < p["max_hp"] and s["consumables"]):
            return g[0], g[1], g[2] * self.MAT_K
        return g

    def _buffer_goal(self, s):
        px, py = s["player"]["pos"]
        bufs = [e for e in s["enemies"] if e.get("type") in self.BUFFER_TYPES]
        if len(bufs) < self.BUF_MIN:
            return None
        bf = min(bufs, key=lambda e: math.hypot(e["pos"][0] - px, e["pos"][1] - py))
        bx, by = bf["pos"]

        def seg_d(qx, qy):
            vx, vy = bx - px, by - py
            L2 = vx * vx + vy * vy or 1.0
            u = min(1.0, max(0.0, ((qx - px) * vx + (qy - py) * vy) / L2))
            return math.hypot(qx - px - u * vx, qy - py - u * vy)
        for e in s["enemies"]:
            if e is bf or e.get("type") in self.BUFFER_TYPES or e.get("harmless"):
                continue
            ex, ey = e.get("hit_pos") or e["pos"]
            if seg_d(ex, ey) < self.BUF_CLEAR + (e.get("r") or 16.0):
                return None
            if e.get("charge_dir") and e.get("state") in ("winding_up", "charging"):
                t = e.get("charge_left") if e.get("state") == "charging" else e.get("charge_duration")
                L = (e.get("charge_v") or 0.0) * (t or 0.0)
                dx, dy = e["charge_dir"]
                if any(seg_d(ex + dx * L * k / 8, ey + dy * L * k / 8) < self.BUF_CLEAR for k in range(1, 9)):
                    return None
        return bx, by, self.BUF_W


class HeurMove2Br(HeurMove2):
    """Bruiser charge before it starts. charging_attack_behavior.gd: at _current_cd 0
    and a target in [min_range, max_range] (bruiser 0–500 px) the game plays the preparation animation: start_shoot at t=0 fixes the direction
    (target RAND_POINT_AROUND_PLAYER: character position + 100 px further on the line from the bruiser + a random point within ±100 px),
    shoot at t=0.4 s starts moving at speed + charge_speed (700) for charge_duration 0.75 s. d6_bc, 700 games: 1206
    charge hits (14672 HP, waves 8–16); the preparation starts 0.7 s before the hit (median) at 471 px, and 1 s
    before the hit the bruiser has charge_cd <= 0.2 in 82% and stands further than 500 px: the charge is triggered by the character entering
    its range. The hit falls beyond the 0.6 s horizon, so the lane from charge_dir at −0.6 s is visible on the chosen direction in 223
    of 1011 preparation cases.
    Here for bruisers: (1) without a charge or preparation: the preparation starts at the first moment t >= charge_cd at which the
    character on the direction segment is in range, direction to its position at that moment + BR_AIM, lane from t + BR_PREP;
    (2) in preparation or charge: the known lane also beyond the 0.6 s horizon. Contact counted as in HeurMove (weight
    100/(t + 0.05)) up to BR_H, in the cost of the place at the end of the segment (segment from direction = end ÷ horizon)."""

    # horned_charger: the same charging_attack_behavior with target
    # RAND_POINT_AROUND_PLAYER and 0.4 s preparation, cooldown 40 ± 5 frames, range 0–300, charge_speed 500,
    # 0.75 s; range and speed of the _lane are taken from the state. Pursuit (move) unchanged.
    BR_TYPES = ("bruiser_stats", "horned_bruiser_stats", "horned_charger_stats")
    BR_H = 1.3
    BR_PREP = 0.4
    BR_AIM = 100.0
    BR_W = 1.0

    # Spacing from other players in co-op (user 1.11: CPU bots stood next to each other): place cost
    # ALLY_W · (1 − d/ALLY_D)² from every living player in s["allies"] (humans and CPUs). Enabled only by a non-empty
    # allies list, which the bridge supplies only in co-op (--bridge-cpu); series do not have it, so decisions are bit for bit identical.
    # coop_test 3 waves, human + heur3, heur3, heur2: < 200 px from another player 95–99% without spacing, with
    # ALLY_W 8 49–56%, 20: 12–18%, 40: 2–5%
    ALLY_W, ALLY_D = 20.0, 350.0

    def decide(self, s):
        p = s["player"]
        self._p0, self._pr = p["pos"], p["r"] or 20.0
        self._hoff = kinematics.hurt_offset(s)
        self._br = [e for e in s["enemies"] if e.get("type") in self.BR_TYPES and e.get("attack") == "charge"]
        self._allies = [a for a in s.get("allies") or [] if a.get("alive", True) and a.get("pos")]
        return super().decide(s)

    def _ally_cost(self, x, y):
        cost = 0.0
        for a in self._allies:
            d = math.hypot(x - a["pos"][0], y - a["pos"][1])
            if d < self.ALLY_D:
                cost += self.ALLY_W * (1.0 - d / self.ALLY_D) ** 2
        return cost

    def _lane(self, e, path):
        """Function t -> enemy position in the charge lane, or None (enemy outside the charge), t_min = from when to count."""
        dur = e.get("charge_duration") or 0.75
        if e.get("state") in ("winding_up", "charging") and e.get("charge_dir"):
            ux, uy = e["charge_dir"]
            v = e.get("charge_v") or 0.0
            x0, y0 = e["pos"]
            if e["state"] == "winding_up":
                w = e.get("wind_left") or 0.0
                return (lambda t: (x0 + ux * v * min(max(t - w, 0.0), dur), y0 + uy * v * min(max(t - w, 0.0), dur))), self.HORIZON
            left = e.get("charge_left") or 0.0
            return (lambda t: (x0 + ux * v * min(t, left), y0 + uy * v * min(t, left))), self.HORIZON
        lo, hi = e.get("charge_range") or (0, 500)
        # 1.2.0.1: in rest after a charge (recovering) the next preparation is at the earliest after recover_left
        cd = max(e.get("charge_cd") or 0.0, e.get("recover_left") or 0.0, 0.0)
        ex, ey = e["pos"]
        vx, vy = e.get("vel") or (0.0, 0.0)
        for t, (px, py) in path:
            if t < cd:
                continue
            sx, sy = ex + vx * t, ey + vy * t
            d = math.hypot(px - sx, py - sy)
            if lo <= d <= hi:
                # rand_size = min(600, max_range / 5): bruiser 100 px, horned_charger 60 px behind the character
                aim = min(600.0, hi / 5.0) if hi else self.BR_AIM
                ax, ay = px + (px - sx) / max(d, 1e-6) * aim, py + (py - sy) / max(d, 1e-6) * aim
                L = math.hypot(ax - sx, ay - sy)
                ux, uy = (ax - sx) / max(L, 1e-6), (ay - sy) / max(L, 1e-6)
                v = (e.get("speed") or 0.0) + (e.get("charge_speed") or 700.0)
                t0 = t + self.BR_PREP
                return (lambda q: (sx + ux * v * min(max(q - t0, 0.0), dur), sy + uy * v * min(max(q - t0, 0.0), dur))
                        if q >= t0 else None), t0
        return None, None

    def _place_cost(self, x, y, bounds):
        cost = super()._place_cost(x, y, bounds)
        if getattr(self, "_allies", None):
            cost += self._ally_cost(x, y)
        if not getattr(self, "_br", None):
            return cost
        px0, py0 = self._p0
        vx, vy = (x - px0) / self.HORIZON, (y - py0) / self.HORIZON
        pr, (ox, oy) = self._pr, self._hoff
        n = int(self.BR_H / self.DT)
        path = [(k * self.DT, (min(max(px0 + vx * k * self.DT, bounds[0] + pr), bounds[2] - pr),
                               min(max(py0 + vy * k * self.DT, bounds[1] + pr), bounds[3] - pr))) for k in range(1, n + 1)]
        for e in self._br:
            lane, tmin = self._lane(e, path)
            if lane is None:
                continue
            for t, (qx, qy) in path:
                if t <= tmin:
                    continue
                pos = lane(t)
                if pos is None:
                    continue
                gap = math.hypot(qx + ox - pos[0], qy + oy - pos[1]) - pr - e["r"]
                if gap < self.MARGIN:
                    cost += self.BR_W * 100.0 / (t + 0.05) * (1.0 + max(0.0, -gap) / 30.0) * self.DT
        return cost


class HeurMove3(HeurMove2Br):
    """heur3 (CPU player in co-op, user's request ): heur2br with movement targets from overlays (30.10)
    on looters, eggs, spawners, shooters and trees, then collecting materials and exploring the map (_explore), in co-op
    map lanes per player; spacing from other players in co-op is inherited from HeurMove2Br. Threat cost as in heur2 (after
    the THREAT_R cutoff); targets and the free segment from enemies_seen (player view after frame and fog, without cutoff,
    kinematics.threat_view). Fruit when HP is low and hunting buffers take priority, then the first available target:
    - looter (looter_stats, all waves): seen across the whole map (enemies_all, no frame or fog; user
      1.11), without a safety condition; looter, egg and shooter via _pick (weight ATK_W, target holding, segment
      free within FREE_CLEAR over the first LOOT_UPTO / ATK_UPTO px);
    - egg (slasher_egg, infected_slasher_egg; hatch about 5.6 s), without a safety condition (user 1.11);
    - spawner: after a spawner disappears at least SPN_IN px deep inside the view, a target on the hatched junkie/dire_junkie (new ids
      within SPN_R of the death place in SPN_F frames), only in safe states, segment free within BUF_CLEAR; plus a place
      cost SPN_W when the spawner is the nearest enemy there within weapon range (the knife hits the nearest target);
    - shooter (attack = shoot) from the view up to SHOOT_R from the character, without a safety condition;
    - tree (s["neutrals"]): in safe states, the point TREE_IN · weapon range from the tree on the line to the character,
      the character stands within this radius.
    A co-op variant, more aggressive than heur2 at the cost of survivability; wins were not measured (series of single
    overlays vs d6p_fogr250 came out at zero or down)."""

    TGT_W = 15.0
    FREE_CLEAR = 30.0
    # no wave limit (user 1.11: looters appear on waves 3-20)
    LOOT_WAVES = 99
    # the segment to a looter is checked only over the first LOOT_UPTO px (None: all; 300 since 1.11, and the user).
    # fogr250 s101-120, states with a looter and without fruit and buffer (6980): free over the whole 30 px 44%, first 300 px 61%;
    # median distance to the looter 524 px
    LOOT_UPTO = 300.0
    SPN_TYPES = ("spawner_stats", "bloated_spawner_stats")
    SPAWNED = ("junkie_stats", "dire_junkie_stats")
    SPN_W, SPN_MARGIN, SPN_R, SPN_F, SPN_IN = 30.0, 30.0, 350.0, 90, 60.0
    TREE_W, TREE_IN = 12.0, 0.6
    # Aggression towards looters, eggs and shooters (user 1.11: heur3 chases them too weakly; wins not measured):
    # weight ATK_W, segment checked over the first ATK_UPTO px, shooters up to SHOOT_R, target holding (_pick)
    ATK_W, ATK_UPTO, SHOOT_R = 30.0, 300.0, 450.0
    STICK_K, STICK_PX = 1.5, 100.0
    # target order; removing a name disables the target
    ORDER = ("looter", "egg", "spawner", "shooter", "tree")
    EGG_TYPES = ("slasher_egg_stats", "infected_slasher_egg_stats")

    def _seen(self, s):
        return s.get("enemies_seen", s["enemies"])

    def decide(self, s):
        # last_tgt: the target of this decision (None without a target or when _goal was not computed)
        self.last_tgt = None
        self._explore_mem(s)
        if "spawner" in self.ORDER:
            self._spn_track(s)
        return super().decide(s)

    def _in_view(self, s, pos):
        # position at least SPN_IN px inside the frame and the fog light (fields view_rect, fog_r from honest_view)
        vr, R = s.get("view_rect"), s.get("fog_r")
        if vr and not (vr[0] + self.SPN_IN <= pos[0] <= vr[2] - self.SPN_IN and vr[1] + self.SPN_IN <= pos[1] <= vr[3] - self.SPN_IN):
            return False
        px, py = s["player"]["pos"]
        return R is None or math.hypot(pos[0] - px, pos[1] - py) <= R - self.SPN_IN

    def _spn_track(self, s):
        if s.get("wave") != getattr(self, "_spn_wave", None):
            self._spn_wave, self._spn_prev, self._spn_dead, self._spn_known, self._hatched = s.get("wave"), {}, [], set(), set()
        f = s.get("f", 0)
        ids = {e["id"]: e for e in self._seen(s) if "id" in e}
        self._spn_dead = [(pos, f0) for pos, f0 in self._spn_dead if f - f0 <= self.SPN_F]
        # leaving the view is not a death: only a disappearance far from the view edge counts
        self._spn_dead += [(pos, f) for i, pos in self._spn_prev.items() if i not in ids and self._in_view(s, pos)]
        for i, e in ids.items():
            if i not in self._spn_known and e["type"] in self.SPAWNED and any(
                    math.hypot(e["pos"][0] - q[0], e["pos"][1] - q[1]) < self.SPN_R for q, _ in self._spn_dead):
                self._hatched.add(i)
        self._spn_known |= set(ids)
        self._hatched &= set(ids)
        self._spn_prev = {i: e["pos"] for i, e in ids.items() if e["type"] in self.SPN_TYPES}
        self._spn_now = [(e["pos"][0], e["pos"][1], e.get("r") or 16.0) for e in ids.values() if e["type"] in self.SPN_TYPES]
        self._spn_oth = [(e["pos"][0], e["pos"][1], e.get("r") or 16.0) for e in ids.values() if e["type"] not in self.SPN_TYPES]
        self._wrange = max((w.get("max_range") or 0 for w in s["player"].get("weapons") or []), default=150) or 150

    def _place_cost(self, x, y, bounds):
        cost = super()._place_cost(x, y, bounds)
        if not getattr(self, "_spn_now", None):
            return cost
        near = min((math.hypot(x - ox, y - oy) - r for ox, oy, r in self._spn_oth), default=1e9)
        for sx, sy, r in self._spn_now:
            d = math.hypot(x - sx, y - sy) - r
            if d < near and d < self._wrange + self.SPN_MARGIN:
                cost += self.SPN_W * min(1.0, (self._wrange + self.SPN_MARGIN - d) / self.SPN_MARGIN)
        return cost

    # LOWHP_SAFE from the helper, off by default: at HP < LOWHP_K × max
    # without a shooter target and without a target (also an exploration point and material) with another visible enemy within SAFE_R px
    LOWHP_SAFE, LOWHP_K, SAFE_R = False, 0.7, 150.0

    def _low_bad(self, s, name, g):
        if name == "shooter":
            return True
        # an enemy standing at the target point is itself the target (looter, egg, hatched junkie)
        return any(0.5 < math.hypot(e["pos"][0] - g[0], e["pos"][1] - g[1]) < self.SAFE_R
                   for e in self._seen(s) if not e.get("harmless"))

    def _goal(self, s, safe):
        s = self._goal_cons(s)
        p = s["player"]
        low = self.LOWHP_SAFE and p["hp"] < self.LOWHP_K * p["max_hp"]
        if not (p["hp"] < p["max_hp"] and s["consumables"]) and self._buffer_goal(s) is None:
            for name in self.ORDER:
                g = getattr(self, "_tgt_" + name)(s, safe)
                if g is not None and low and self._low_bad(s, name, g):
                    self.h_low = getattr(self, "h_low", 0) + 1
                    continue
                if g is not None:
                    self.tgt_on = getattr(self, "tgt_on", 0) + 1
                    self.last_tgt = name
                    return g
            if safe:
                g = self._explore(s)
                if g is not None and not (low and self._low_bad(s, "explore", g)):
                    return g
        self.last_tgt = None
        return super()._goal(s, safe)

    # Collection and exploration (user 1.11, solo and co-op), in a safe state without a target: the nearest material
    # in view with weight MAT_W, and without material the centre of the EXP_N × EXP_N grid sector with the highest score
    # age − distance/speed (age in s since the centre was last seen in the frame and fog light; memory from the start of the
    # wave) with weight EXP_W; the sector target is held until reaching EXP_REACH px or EXP_F frames. This way trees and eggs from view
    # become targets. In co-op (living allies and self_index) the map is split into vertical strips, one per living player
    # (order by index): materials and sectors only from the player's strip.
    MAT_W, EXP_W, EXP_N, EXP_REACH, EXP_F = 6.0, 4.0, 6, 120.0, 240

    def _strip(self, s, b):
        me = s.get("self_index") # bridge, only in co-op
        if not self._allies or me is None:
            return b[0], b[2]
        order = sorted({me} | {a["index"] for a in self._allies if a.get("index") is not None})
        k, n = order.index(me), len(order)
        return b[0] + (b[2] - b[0]) * k / n, b[0] + (b[2] - b[0]) * (k + 1) / n

    def _explore_mem(self, s):
        b = kinematics.bounds(s)
        f = s.get("f", 0)
        if s.get("wave") != getattr(self, "_exp_wave", None):
            self._exp_wave, self._exp_seen, self._exp_goal = s.get("wave"), {}, None
            self._exp_f0 = f
        vr = s.get("view_rect") or kinematics.camera_rect(s)
        R = s.get("fog_r")
        px, py = s["player"]["pos"]
        n = self.EXP_N
        for i in range(n):
            for j in range(n):
                cx = b[0] + (b[2] - b[0]) * (i + 0.5) / n
                cy = b[1] + (b[3] - b[1]) * (j + 0.5) / n
                if vr[0] <= cx <= vr[2] and vr[1] <= cy <= vr[3] and (R is None or math.hypot(cx - px, cy - py) <= R):
                    self._exp_seen[(i, j)] = f

    def _explore(self, s):
        b = kinematics.bounds(s)
        x0, x1 = self._strip(s, b)
        p = s["player"]
        px, py = p["pos"]
        mats = [m for m in s["materials"] if x0 <= m[0] <= x1]
        if mats:
            m = min(mats, key=lambda m: math.hypot(m[0] - px, m[1] - py))
            self.last_tgt = "material"
            return m[0], m[1], self.MAT_W
        f = s.get("f", 0)
        g = getattr(self, "_exp_goal", None)
        if g is not None and (math.hypot(px - g[0], py - g[1]) < self.EXP_REACH or f - g[2] > self.EXP_F
                              or not x0 <= g[0] <= x1):
            g = None
        if g is None:
            n, best = self.EXP_N, None
            sp = max(p.get("speed") or 300.0, 1.0)
            for i in range(n):
                for j in range(n):
                    cx = b[0] + (b[2] - b[0]) * (i + 0.5) / n
                    cy = b[1] + (b[3] - b[1]) * (j + 0.5) / n
                    if not x0 <= cx <= x1:
                        continue
                    d = math.hypot(cx - px, cy - py)
                    if d < self.EXP_REACH:
                        continue
                    sc = (f - self._exp_seen.get((i, j), self._exp_f0)) / 60.0 - d / sp
                    if best is None or sc > best[0]:
                        best = (sc, cx, cy)
            if best is None:
                return None
            g = (best[1], best[2], f)
        self._exp_goal = g
        self.last_tgt = "explore"
        return g[0], g[1], self.EXP_W


    def _nearest_clear(self, s, C, clear, E=None):
        if not C:
            return None
        px, py = s["player"]["pos"]
        tg = min(C, key=lambda e: math.hypot(e["pos"][0] - px, e["pos"][1] - py))
        if not self._clear(self._seen(s) if E is None else E, tg, px, py, clear):
            return None
        return tg["pos"][0], tg["pos"][1], self.TGT_W

    def _pick(self, s, name, C, upto):
        """Attack target (looter, egg, shooter): the same enemy as in the previous decision while it is among the candidates
        and stands no further than STICK_K × the distance of the nearest + STICK_PX, otherwise the nearest. Segment free within
        FREE_CLEAR of visible enemies (enemies_seen) over the first upto px. Weight ATK_W."""
        stk = self.__dict__.setdefault("_stick", {})
        if not C:
            stk.pop(name, None)
            return None
        px, py = s["player"]["pos"]
        dist = lambda e: math.hypot(e["pos"][0] - px, e["pos"][1] - py)
        tg = min(C, key=dist)
        old = next((e for e in C if e.get("id") is not None and e.get("id") == stk.get(name)), None)
        if old is not None and dist(old) <= self.STICK_K * dist(tg) + self.STICK_PX:
            tg = old
        if not self._clear(self._seen(s), tg, px, py, self.FREE_CLEAR, upto):
            return None
        stk[name] = tg.get("id")
        return tg["pos"][0], tg["pos"][1], self.ATK_W

    def _tgt_looter(self, s, safe):
        # candidates from the whole map (enemies_all from before the frame and fog; a deliberate departure from the honest view only for
        # looters, user 1.11), segment free with respect to visible enemies (enemies_seen)
        if s.get("wave", 1) > self.LOOT_WAVES:
            return None
        E = s.get("enemies_all", self._seen(s))
        return self._pick(s, "looter", [e for e in E if e["type"] == "looter_stats"], self.LOOT_UPTO)

    def _tgt_egg(self, s, safe):
        # an egg from the player view, without a safety condition; hatching after about 5.6 s (336 frames in fogr250 states)
        return self._pick(s, "egg", [e for e in self._seen(s) if e["type"] in self.EGG_TYPES], self.ATK_UPTO)

    def _tgt_spawner(self, s, safe):
        if not safe:
            return None
        hatched = getattr(self, "_hatched", ())
        return self._nearest_clear(s, [e for e in self._seen(s) if e.get("id") in hatched], self.BUF_CLEAR)

    def _tgt_shooter(self, s, safe):
        # shooters from the player view within SHOOT_R of the character (whole view: miniature 35fe218 died on wave 8)
        px, py = s["player"]["pos"]
        C = [e for e in self._seen(s) if e.get("attack") == "shoot" and not e.get("harmless")
             and math.hypot(e["pos"][0] - px, e["pos"][1] - py) <= self.SHOOT_R]
        return self._pick(s, "shooter", C, self.ATK_UPTO)

    def _tgt_tree(self, s, safe):
        if not safe or not s.get("neutrals"):
            return None
        px, py = s["player"]["pos"]
        t = min(s["neutrals"], key=lambda n: math.hypot(n["pos"][0] - px, n["pos"][1] - py))
        tx, ty = t["pos"]
        rs = [x.get("max_range") or 0 for x in s["player"].get("weapons") or []]
        R = self.TREE_IN * max(min([r for r in rs if r > 0], default=150.0), 50.0)
        d = math.hypot(px - tx, py - ty)
        if d <= R:
            return px, py, self.TREE_W
        return tx + (px - tx) / d * R, ty + (py - ty) / d * R, self.TREE_W

    def _clear(self, E, tg, px, py, clear, upto=None):
        # segment to the target as in _buffer_goal: without other enemies from E in clear and without a charge lane; upto: only the
        # first segment of that length from the character is checked
        bx, by = tg["pos"]
        D = math.hypot(bx - px, by - py)
        if upto and D > upto:
            bx, by = px + (bx - px) / D * upto, py + (by - py) / D * upto

        def seg_d(qx, qy):
            vx, vy = bx - px, by - py
            L2 = vx * vx + vy * vy or 1.0
            u = min(1.0, max(0.0, ((qx - px) * vx + (qy - py) * vy) / L2))
            return math.hypot(qx - px - u * vx, qy - py - u * vy)
        for e in E:
            if e is tg or e.get("harmless"):
                continue
            ex, ey = e.get("hit_pos") or e["pos"]
            if seg_d(ex, ey) < clear + (e.get("r") or 16.0):
                return False
            if e.get("charge_dir") and e.get("state") in ("winding_up", "charging"):
                t = e.get("charge_left") if e.get("state") == "charging" else e.get("charge_duration")
                L = (e.get("charge_v") or 0.0) * (t or 0.0)
                dx, dy = e["charge_dir"]
                if any(seg_d(ex + dx * L * k / 8, ey + dy * L * k / 8) < clear for k in range(1, 9)):
                    return False
        return True


class HelperMove(HeurMove2Br):
    """Helper in co-op (user 4.11: heur2 and heur3 walk around the map too little). Goal-directed movement: the target always from the whole
    map (the *_all fields from honest_view: enemies, trees, materials), rating value / (time to reach + 1 s), target held
    until another has a rating HOLD_K times higher. VAL values; an egg only when it can be reached before hatching
    (EGG_HATCH frames from the first sighting on the map); shooter up to SHOOT_R from the character; materials in clusters in MAT_CELL px
    cells, value min(MAT_MAX, count / MAT_PER); an ordinary enemy from the whole map and the enemy spawn marker (starts of
    waves without other targets). In co-op a target is dropped when another living CPU stands closer than RESV_K × my distance, unless
    there are no free targets. Movement point: APP_K × weapon range in front of the target (in range: standing), for materials the cluster
    center.
    Direction: heur2 costs computed as usual (the heur2 decision is the fallback), directions vetoed on contact
    within HIT_H s, when the threat cost exceeds the smallest by VETO_DC, in a crowd (CROWD_N enemies within CROWD_R)
    too close to the edge (EDGE_V px at the end of the segment and closer than now) and when approaching a player within ALLY_V px. From the rest,
    the direction angularly closest to the direction to the point. The heur2 decision is taken when: HP < LOW_HP × max with a fruit in view,
    all directions vetoed, no target. Shop of heur2."""

    VAL = {"looter": 10.0, "egg": 9.0, "spawner": 6.0, "shooter": 5.0, "tree": 4.0, "enemy": 1.5, "spawn": 1.0}
    # harpymimus_looter: jungle looter (zone 2); does not occur outside the jungle
    LOOTER, SPAWNERS = ("looter_stats", "harpymimus_looter_stats"), ("spawner_stats", "bloated_spawner_stats")
    EGGS = ("slasher_egg_stats", "infected_slasher_egg_stats")
    EGG_HATCH, SHOOT_R = 336, 400.0
    MAT_CELL, MAT_PER, MAT_MAX = 150.0, 5.0, 4.0
    HOLD_K, RESV_K, APP_K = 2.0, 0.8, 0.6
    GOAL_HOLE, GOAL_HOLE_M = True, 10.0  # movement point outside the Jungle holes
    STALL_PX = 1.0  # hole detour: a direction whose move end stands closer than this many px to the position is dropped
    RESV_FALLBACK = False  # True: target reserved when none is free (coop_test: no target 7.3% → 3.4%, same target 7.7% → 14.8%)
    HIT_H, VETO_DC, EDGE_V, ALLY_V, LOW_HP = 0.5, 15.0, 100.0, 200.0, 0.5
    # Build 1.2.0.1 with primal_dread. They work only when the state contains
    # acid puddles or evolution fruits (old build unchanged). PUDDLE_VETO: veto of a direction ending in an acid puddle
    # (r + character radius + ACID_M) or passing through it at the segment midpoint (outside the puddle), a target in a puddle
    # is dropped. EVO_AVOID: evolution fruits (an eaten one raises |evo|) outside the heur2 fruit target and HP/fruit, veto of a segment
    # passing closer than character radius + EVO_M to a fruit (if already closer to the fruit: veto of approach). Outside the heur2 fruit
    # target and HP/fruit there is also NOHEAL: 1.2.0.1 consumables without healing (mutation_fruit without effects, meca_parts
    # from meca_parts; only fruit_effect heals); at d2/dall 78–81% of heur2 _goal targets.
    PUDDLE_VETO, EVO_AVOID, ACID_M, EVO_M = True, True, 10.0, 15.0
    # YIELD_FRUIT: the helper collects a fruit or crate next to a weaker
    # human (is_cpu false, <= YF_R px, lower HP%) by touch (< 60 px) 4.6 times per 100 waves, almost always at full HP.
    # A healing fruit at full HP is not attracted (player.gd 1031), so the helper eats it by touch. With the switch
    # YF_TYPES fruits in this situation are not a target and get a step veto like evolution fruits (EVO_GEOM). On by default
    # since 9.11 (user consent): hh0_yf1 versus coop4hh0 100 pairs, wins 26/25, Δ20 −0.09, human deaths 15.8/15.4 per 100
    # player-waves (p 0.66); removes the visible eating of a fruit at full HP next to a weaker human.
    YIELD_FRUIT, YF_R, YF_TYPES = True, 300.0, ("consumable_fruit",)

    def _yield_fruits(self, s):
        p = s["player"]
        mp = p["hp"] / max(p["max_hp"], 1)
        px, py = p["pos"]
        weak = [a["pos"] for a in s.get("allies") or [] if a.get("is_cpu") is False and a.get("alive", True)
                and math.hypot(a["pos"][0] - px, a["pos"][1] - py) <= self.YF_R and a["hp"] / max(a.get("max_hp") or 1, 1) < mp]
        if not weak:
            return []
        return [c_["pos"] for c_ in s["consumables"] if c_.get("type", "consumable_fruit") in self.YF_TYPES]
    EVO_FRUITS = ("meca_consumable_fruit", "mutant_consumable_fruit")
    # MECA_GOAL: meca_parts_consumable is a movement target like material (after a healing fruit when HP is missing), when the game
    # lets it be collected (run_data.gd can_pick_up_consumable: dual at v != 0, meca_only or v > 0 without mutant_only);
    # otherwise it stays a non-target with NOHEAL. The parts are spent by the heur2 shop (HeurShop2.MECA_SPEND).
    MECA_GOAL = True

    @staticmethod
    def _meca_pickable(evo):
        if not evo:
            return False
        v = evo.get("v") or 0
        if evo.get("side") == "dual":
            return v != 0
        return bool(evo.get("meca_only")) or (not evo.get("mutant_only") and v > 0)
    # MECA_FRUIT: about 60% of RL players never collected meca parts, because evo <= 0 and the sign of evo comes from
    # accidental fruit touches under EVO_AVOID/EVO_GEOM. A meca fruit is a movement target like a material when the game
    # lets the player eat it (no mutant_only, v >= -EVO_LOCK; the dual side unchanged) and v <= MF_HI; the target is
    # the fruit point + (0, 24), because the touch uses ItemPickupArea centred at pos + (0, -24). The mutant fruit veto
    # stays. 0 = unchanged (BotPlayer.exe sets 1 for Helper since v1.2.9).
    MECA_FRUIT, MF_HI = 0, 2

    def _meca_fruit_ok(self, evo):
        if not self.MECA_FRUIT or not evo or evo.get("side") == "dual" or evo.get("mutant_only"):
            return False
        v = evo.get("v") or 0
        return -self.EVO_LOCK <= v <= self.MF_HI
    NOHEAL = EVO_FRUITS + ("mutation_consumable_fruit", "meca_parts_consumable")
    # EVO_GEOM:
    # the game collects evo fruits only by touch of ItemPickupArea (player.tscn: circle r 32 centred at pos + (0, −24))
    # against the item square 32×32 (item.tscn); 330/331 disappearances in 12 solo games are this touch. The veto then computes the distance of a fruit shifted by +24 in y from the character path with radius
    # 32 + 16·√2 + EVO_GM (margin per step) in place of character radius + EVO_M.
    EVO_GEOM, EVO_GM = True, 8.0
    # Early deaths on 1.2.0.1 (s104 wave 7, s112 wave 9: contact while chasing a target, max HP 29 and 36), switches
    # off by default. LOWHP_SAFE: at HP < LOWHP_K × max without enemy and shooter targets
    # and without targets with another visible enemy within SAFE_R px. VETO_HP: veto cost threshold VETO_DC × HP/max.
    LOWHP_SAFE, LOWHP_K, SAFE_R, VETO_HP = False, 0.7, 150.0, False
    # Co-op N ≥ 3: with < 3 enemies within 200 px an ally < 100 px
    # raises HP loss 2–3 times (N4 0.82 HP/s versus 0.23 at > 250 px); after an ally dies in a wave HP loss
    # rises 4–13 times. Switches off by default. ALLY_PUSH: with at least PUSH_N players, fewer than
    # PUSH_CROWD enemies within 200 px and the nearest living ally closer than PUSH_R only the directions that move away from
    # it remain (if any passed the vetoes). DEF_AFTER_DEATH: when a player alive at the start of the wave died in this
    # wave, heur2 takes the decision until its end (without targets and pursuit).
    ALLY_PUSH, PUSH_N, PUSH_CROWD, PUSH_R = False, 3, 3, 150.0
    DEF_AFTER_DEATH = False
    # Edge from wave 16 (loss map: in the last 3 s before death 18% of states at the edge
    # < 100 px versus 1.9% in the whole game, hz0geo), off by default. EDGE_LATE: from wave EDGE_FROM the movement point is
    # moved to EDGE_L px from the edge, and directions ending the segment closer to the edge than EDGE_L and closer than now are
    # vetoed also without a crowd (without the switch the edge veto only applies with a crowd, EDGE_V).
    EDGE_LATE, EDGE_FROM, EDGE_L = False, 16, 150.0
    # horned_charger: on hc hits the helper
    # holds the target of another enemy in 90–100%, losers have 3.2 hc within 300 px versus 1.5; a charge hits 1.5% versus 0.3%.
    # Switches off by default. HC_DROP: with at least HC_N hc within HC_R px (player view) the target is dropped
    # and heur2 takes the decision (dodge). HC_LANE: veto of directions in which the character within the horizon enters the charge lane of
    # an hc (winding_up: stands until wind_left, then goes along charge_dir at charge_v for charge_duration; charging:
    # for charge_left) closer than LANE_M px; the heur2 cost counts this lane, while the helper veto caught only a hit
    # within HIT_H s and a cost higher than the smallest by VETO_DC.
    HC_DROP, HC_N, HC_R = False, 2, 300.0
    # TEACH: records the teacher label to self.teach after every decision (direction costs
    # from heur2 rec, helper veto ok, target point, decision path); run.py --dump-teacher. Recording only, arithmetic
    # and choice unchanged.
    TEACH = False
    HC_LANE, LANE_M = False, 10.0
    # HC_SAFE (loss map on 400 hz0geo+fb games: 51% of losers on wave 18, in 67% of deaths hc kills,
    # for losers 48 of 77 HP from marching hc). With at least HC_N hc within HC_R px (player view) movement stays
    # with the helper: targets with an hc closer than HC_R to the target are dropped, and the veto cost threshold falls from VETO_DC to HC_DC, so the direction is
    # chosen by the heur2br cost (predicted charge from charge_cd and contact while marching). Off by default.
    HC_SAFE, HC_DC = False, 3.0
    # Jungle, off by default. JUNGLE_EGG: dino_egg_stats as an egg
    # with hatching after DINO_HATCH frames (spawning_attack_behavior, cooldown 160, then die()); without the switch an ordinary
    # enemy. ACID_TGT_PT: a target in acid stays when the approach point (_point) lies outside the acid (carnivorus_plant_mother
    # always stands in its own puddle; veto of a path through acid unchanged).
    JUNGLE_EGG, DINO_EGGS, DINO_HATCH = False, ("dino_egg_stats",), 160
    ACID_TGT_PT = False
    # EL_SKIP (loss map: end at 18 in 0.28 of games with an elite versus 0.09 without; breakdown:
    # on 18 with an elite the target = the elite in 13.5% of steps (ep, 362 player-waves), in those steps hc hits 12.8 per 1000 versus 7.5
    # with other targets (dump, 18 games); the elite has 4–13 thousand HP, so the knife holds it for long). From wave EL_FROM the elite (field
    # elite in the state) is not a target, and with EL_R > 0 targets closer than EL_R px to the elite are dropped too. Off by default.
    # cf on coop2_hz0geo_dump: the elite is the target in 29% of states of waves >= 18 with an elite, EL_SKIP changes 14.6% of directions there
    # (1.1% of the total), step end < 100 px from an hc 2.33% → 2.42%, edge unchanged.
    EL_SKIP, EL_FROM, EL_R = False, 18, 0.0
    # Waves 16-20 (after det2; breakdown on coop2_hz0geo_dump, helper replay b0e0076, 94 thousand steps,
    # 15.6 thousand HP): full veto is 4.8% of steps and 39.7% of HP (in the last 3 s before death 48.5%), HP/fruit 1.3% of steps
    # and 10.1% of HP (45.9%). With full veto heur2 chooses a direction with a predicted contact (hit within HIT_H) in 1128
    # of 4522 steps and loses 71% of the mode HP in them, while a hit in all 9 directions occurs in only 567 steps. In helper
    # mode a shooter target loses 117 HP per 1000 steps, an egg 141, an ordinary enemy 54; 3-10 enemies within 150 px are 4.9% of steps
    # and 29% of HP. Switches from wave LATE16 (16), off by default.
    # SAFE_FB: when heur2 takes the decision (full veto, HP/fruit, no target) and its direction has a hit while some other does not,
    # it takes the direction without a hit with the smallest heur2 cost (with the place cost).
    # TGT_CROWD: target score divided by 1 + TC_K × number of other enemies (player view) closer than TC_R to the target.
    # SHOOT_LATE: a shooter worth SHOOT_LV instead of VAL["shooter"] 5.
    LATE16 = 16
    SAFE_FB = False
    TGT_CROWD, TC_K, TC_R = False, 0.5, 150.0
    SHOOT_LATE, SHOOT_LV = False, 2.0
    # KITE (user idea 7.11): a movement ring RING_D px from the edge, players on opposite sides,
    # pursuit stretched along the ring. On wave 18 of coop2_det2_ref the losers have a player distance < 689 px
    # in 31% versus 10% and a movement area 5–7% smaller; walking and standing the same (free steps 10/13%), so no penalty
    # for standing. From wave KITE_FROM in helper mode (a target exists, direction after vetoes), when an enemy without harmless is closer
    # than KITE_R: among moving directions after vetoes the max of
    # −RING_W·|edge(end) − RING_D|/RING_D + TAN_W·(direction · ring tangent with sign)
    # − CONE_W·Σ(1 − d/CONE_R) over enemies in a cone ±CONE° − KITE_CW·max(0, 1 − corner(end)/KITE_CD)
    # + GOAL_W·cos(direction, target point).
    # Tangent: along the nearest side of the ring; the sign moves angularly away (around the map centre) from the nearest living
    # ally until the angle difference reaches π − OPP_TOL, then the previous one stays. End = the end of the heur2 segment.
    # Edge: cf in the 2 s loop sees about 1/8 of the drift (loop-edge), a series decides. With a crowd (CROWD_N within CROWD_R) veto
    # of a segment end closer to the edge than KITE_EV and closer than now (on dump, waves 16–20: edge < 150 px with 4–5
    # sectors 11.0 HP/s versus 1.6 farther); when the veto takes all of them, the helper decision without KITE.
    KITE, KITE_FROM, KITE_R, KITE_EV = False, 16, 400.0, 150.0
    RING_D, RING_W, TAN_W, GOAL_W = 200.0, 1.0, 1.0, 0.3
    CONE_W, CONE_R, CONE = 0.5, 400.0, 45.0
    KITE_CW, KITE_CD, OPP_TOL = 1.0, 350.0, 0.5

    def __init__(self, seed, **kw):
        super().__init__(seed, **kw)
        self._hold, self._egg_f0, self._wave = None, {}, None
        self._hcs = []
        self.h_count = collections.Counter()
        self.last_tgt = None

    def _candidates(self, s):
        p = s["player"]
        px, py = p["pos"]
        f = s.get("f", 0)
        sp = max(p.get("speed") or 300.0, 1.0)
        # co-op (coop_test, without --view-honest): outside a fog wave honest_view does not filter, so enemies from before threat_r
        E = s.get("enemies_all") or s.get("enemies_seen") or s["enemies"]
        if s.get("wave") != self._wave:
            self._wave, self._egg_f0 = s.get("wave"), {}
        now = {}
        C = []
        els = []
        if self.EL_SKIP and (s.get("wave") or 0) >= self.EL_FROM:
            els = [e["pos"] for e in E if e.get("elite")]
        for e in E:
            t = e.get("type")
            key = ("e", e.get("id"), t)
            d = math.hypot(e["pos"][0] - px, e["pos"][1] - py)
            if els and (e.get("elite") or any(math.hypot(e["pos"][0] - qx, e["pos"][1] - qy) < self.EL_R for qx, qy in els)):
                continue
            dino = self.JUNGLE_EGG and t in self.DINO_EGGS
            if t in self.EGGS or dino:
                now[key] = self._egg_f0.get(key, f)
                if f - now[key] + 60.0 * d / sp >= (self.DINO_HATCH if dino else self.EGG_HATCH):
                    continue
                kind = "egg"
            elif t in self.LOOTER:
                kind = "looter"
            elif t in self.SPAWNERS:
                kind = "spawner"
            elif e.get("attack") == "shoot" and not e.get("harmless") and d <= self.SHOOT_R:
                kind = "shooter"
            elif not e.get("harmless"):
                kind = "enemy"
            else:
                continue
            v = self.SHOOT_LV if kind == "shooter" and self.SHOOT_LATE and (s.get("wave") or 0) >= self.LATE16 else self.VAL[kind]
            C.append((key, kind, e["pos"][0], e["pos"][1], v, e.get("r") or 16.0))
        self._egg_f0 = now
        for n in s.get("neutrals_all", s.get("neutrals", [])):
            C.append((("t", round(n["pos"][0]), round(n["pos"][1])), "tree", n["pos"][0], n["pos"][1], self.VAL["tree"], 16.0))
        cells = {}
        for m in s.get("materials_all", s["materials"]):
            k = (int(m[0] // self.MAT_CELL), int(m[1] // self.MAT_CELL))
            c = cells.setdefault(k, [0.0, 0.0, 0])
            c[0] += m[0]; c[1] += m[1]; c[2] += 1
        for k, (sx, sy, n) in cells.items():
            C.append((("m",) + k, "material", sx / n, sy / n, min(self.MAT_MAX, n / self.MAT_PER), 0.0))
        # enemy spawn markers (starts of waves with an empty map: coop_test 3 helpers, 62% of states without a target)
        for b in s.get("births_info_all") or s.get("births_info") or []:
            if b.get("kind") in ("enemy", "boss") and not b.get("charmed"):
                C.append((("b", round(b["pos"][0]), round(b["pos"][1])), "spawn", b["pos"][0], b["pos"][1], self.VAL["spawn"], 16.0))
        return C

    def _target(self, s):
        p = s["player"]
        px, py = p["pos"]
        sp = max(p.get("speed") or 300.0, 1.0)
        allies = [a for a in getattr(self, "_allies", None) or [] if a.get("is_cpu")]
        best, held, resv = None, None, None
        low = self.LOWHP_SAFE and p["hp"] < self.LOWHP_K * p["max_hp"]
        tc = None
        if self.TGT_CROWD and (s.get("wave") or 0) >= self.LATE16:
            tc = [e for e in s["enemies"] if not e.get("harmless")]
        for c in self._candidates(s):
            key, kind, x, y, v, r = c
            if low and (kind in ("enemy", "shooter") or any(
                    ("e", e.get("id"), e.get("type")) != key and math.hypot(e["pos"][0] - x, e["pos"][1] - y) < self.SAFE_R
                    for e in s["enemies"] if not e.get("harmless"))):
                continue
            if self._hcs and any(math.hypot(x - hx, y - hy) < self.HC_R for hx, hy in self._hcs):
                continue
            d = math.hypot(x - px, y - py)
            sc = v / (d / sp + 1.0)
            if tc is not None:
                sc /= 1.0 + self.TC_K * sum(("e", e.get("id"), e.get("type")) != key
                                            and math.hypot(e["pos"][0] - x, e["pos"][1] - y) < self.TC_R for e in tc)
            if self._acid and self._in_acid(x, y, 0.0):
                if not self.ACID_TGT_PT or self._in_acid(*self._point(s, c), 0.0):
                    continue
            if any(math.hypot(x - a["pos"][0], y - a["pos"][1]) < self.RESV_K * d for a in allies):
                # reserved by another CPU: only when there is no free target
                if resv is None or sc > resv[0]:
                    resv = (sc, c)
                continue
            if best is None or sc > best[0]:
                best = (sc, c)
            if key == self._hold:
                held = (sc, c)
        if best is None and self.RESV_FALLBACK:
            best = resv
        if best is None:
            self._hold = None
            return None
        if held is not None and held[0] * self.HOLD_K >= best[0]:
            best = held
        self._hold = best[1][0]
        return best[1]

    def _point(self, s, c):
        key, kind, x, y, v, r = c
        px, py = s["player"]["pos"]
        if kind == "material":
            return x, y
        wr = max((w.get("max_range") or 0 for w in s["player"].get("weapons") or []), default=150) or 150
        R = max(self.APP_K * wr, 40.0) + r
        d = math.hypot(x - px, y - py)
        if d <= R:
            return px, py
        return x + (px - x) / d * R, y + (py - y) / d * R

    def _in_lane(self, lanes, dxy, px, py, p, bounds):
        # character after direction dxy as in the heur2 simulation (map clamping, hurtbox) against an hc going along the charge lane
        pr, sp = p["r"] or 20.0, p["speed"]
        ox, oy = self._hurt
        for k in range(1, int(self.HORIZON / self.DT) + 1):
            t = k * self.DT
            X = min(max(px + dxy[0] * sp * t, bounds[0] + pr), bounds[2] - pr) + ox
            Y = min(max(py + dxy[1] * sp * t, bounds[1] + pr), bounds[3] - pr) + oy
            for e in lanes:
                if e["state"] == "winding_up":
                    run = min(max(t - (e.get("wind_left") or 0.0), 0.0), e.get("charge_duration") or 0.0)
                else:
                    run = min(t, e.get("charge_left") or 0.0)
                v = (e.get("charge_v") or 0.0) * run
                ex, ey = e["pos"][0] + e["charge_dir"][0] * v, e["pos"][1] + e["charge_dir"][1] * v
                if math.hypot(X - ex, Y - ey) - pr - (e.get("r") or 16.0) < self.LANE_M:
                    return True
        return False

    def _safe_fb(self, out, rec, s):
        # SAFE_FB: the heur2 direction has a hit and a direction without a hit exists: the cheapest (heur2 cost) among those without a hit
        if not self.SAFE_FB or (s.get("wave") or 0) < self.LATE16 or not rec:
            return out
        d = out.get("dir", 0)
        if d >= len(rec) or not rec[d][4]:
            return out
        safe = [k for k, r in enumerate(rec) if not r[4]]
        if not safe:
            return out
        best = min(safe, key=lambda k: rec[k][3])
        self.h_count["heur2: safe fb"] += 1
        self.prev_dir = best
        return dict(out, dir=best)

    def _kite_dir(self, s, ok, ends, gx, gy, gd, b, allies):
        # KITE: direction along the ring RING_D from the edge (description at KITE); None when there is no enemy within KITE_R
        px, py = s["player"]["pos"]
        E = [e["pos"] for e in s["enemies"] if not e.get("harmless")]
        if not any(math.hypot(x - px, y - py) < self.KITE_R for x, y in E):
            return None
        edge = lambda x, y: min(x - b[0], b[2] - x, y - b[1], b[3] - y)
        mv = [d for d in ok if d != 0]
        if self._crowd >= self.CROWD_N:
            mv = [d for d in mv if not (edge(*ends[d]) < self.KITE_EV and edge(*ends[d]) < edge(px, py))]
        if not mv:
            return None
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        th = math.atan2(py - cy, px - cx)
        sg = getattr(self, "_ring_sg", 1.0)
        if allies:
            na = min(allies, key=lambda a: math.hypot(px - a["pos"][0], py - a["pos"][1]))
            dth = (th - math.atan2(na["pos"][1] - cy, na["pos"][0] - cx) + math.pi) % (2 * math.pi) - math.pi
            if abs(dth) < math.pi - self.OPP_TOL:
                sg = 1.0 if dth >= 0 else -1.0
        self._ring_sg = sg
        # tangent along the nearest side of the ring, orientation as increasing angle th · sg
        ex = [px - b[0], b[2] - px, py - b[1], b[3] - py]
        k = ex.index(min(ex))
        tx, ty = (0.0, 1.0) if k < 2 else (1.0, 0.0)
        rx, ry = -(py - cy), px - cx           # direction of increasing th (y down as in the game)
        if tx * rx + ty * ry < 0:
            tx, ty = -tx, -ty
        tx, ty = tx * sg, ty * sg
        ux, uy = ((gx - px) / gd, (gy - py) / gd) if gd > 1e-6 else (0.0, 0.0)
        cc = math.cos(math.radians(self.CONE))
        corners = ((b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3]))
        best, bv = None, None
        for d in mv:
            dx, dy = DIRS[d]
            x, y = ends[d]
            eg = min(x - b[0], b[2] - x, y - b[1], b[3] - y)
            v = -self.RING_W * abs(eg - self.RING_D) / self.RING_D + self.TAN_W * (dx * tx + dy * ty)
            v += self.GOAL_W * (dx * ux + dy * uy)
            for qx, qy in E:
                ax, ay = qx - px, qy - py
                r = math.hypot(ax, ay)
                if 0 < r < self.CONE_R and (ax * dx + ay * dy) / r >= cc:
                    v -= self.CONE_W * (1.0 - r / self.CONE_R)
            dc = min(math.hypot(x - qx, y - qy) for qx, qy in corners)
            v -= self.KITE_CW * max(0.0, 1.0 - dc / self.KITE_CD)
            if bv is None or v > bv + 1e-9 or (abs(v - bv) <= 1e-9 and d == self.prev_dir):
                best, bv = d, v
        return best

    def _in_acid(self, x, y, pr):
        return any(math.hypot(x - q["pos"][0], y - q["pos"][1]) < (q.get("r") or 40.0) + pr + self.ACID_M for q in self._acid)

    # UNSTICK: player bodies collide, and the costs and vetoes
    # do not know allies' bodies, so the helper pushed for 6.4 s into a standing player (vel 0 at dir 5, distance 56.4 px).
    # When for UNSTICK_N steps with direction != 0 the position changes by less than 1 px and a living ally is closer
    # than UNSTICK_R, the direction leading towards the ally (product > 0) is replaced by the angularly nearest one without it.
    # Outside a jam decisions are unchanged. UNSTICK_N 10 (1 s): at 3 (0.3 s) det pairs changed 38–67% of games,
    # because in ref the helpers stand in contact with an ally 0.3–2.1 s and start moving on their own (34 games per series, longest 2.1 s);
    # for longer than 1 s the helper does not push into a human who will not move out of the way.
    UNSTICK, UNSTICK_N, UNSTICK_R = True, 10, 70.0
    # SHOT_PRED of heur2 in the helper only in zones SP_ZONES (run.py calls set_zone with the zone from --zone or from game meta when
    # --move-set does not set SHOT_PRED). Zone 2: z2bsp versus z2b c4 90/79 wins at 100 pairs, p 0.043, Δ20 +0.87;
    # c2 93/86, c3 90/90, no difference. Zone 0: z0sp vs cdgref c4 62/67 on 100 pairs (p 0.57, Δ20 −0.16), c2 no difference, so unchanged there. Solo unchanged.
    SP_ZONES = (2,)

    def set_zone(self, zone):
        self.SHOT_PRED = 1 if zone in self.SP_ZONES else 0

    def _decide_fast(self, s):
        out = self._decide_core(s)
        if not self.UNSTICK:
            return out
        p = s["player"]
        pos, last, ldir = p["pos"], getattr(self, "_us_pos", None), getattr(self, "_us_dir", 0)
        n = getattr(self, "_us_n", 0)
        n = n + 1 if last is not None and ldir and math.hypot(pos[0] - last[0], pos[1] - last[1]) < 1.0 else 0
        d = out.get("dir", 0)
        if n >= self.UNSTICK_N and d:
            near = [a["pos"] for a in s.get("allies") or [] if a.get("alive", True) and a.get("pos")
                    and math.hypot(a["pos"][0] - pos[0], a["pos"][1] - pos[1]) < self.UNSTICK_R]
            def toward(k):
                return any(DIRS[k][0] * (ax - pos[0]) + DIRS[k][1] * (ay - pos[1]) > 0.0 for ax, ay in near)
            if near and toward(d):
                free = [k for k in range(1, len(DIRS)) if not toward(k)]
                if free:
                    d = max(free, key=lambda k: DIRS[k][0] * DIRS[d][0] + DIRS[k][1] * DIRS[d][1])
                    out = dict(out, dir=d)
                    self.prev_dir = d
                    self.h_count["helper: unstick"] += 1
        self._us_pos, self._us_dir, self._us_n = list(pos), d, n
        return out

    def _decide_core(self, s):
        self._acid = [q for q in s.get("puddles") or [] if q.get("kind") == "acid"] if self.PUDDLE_VETO else []
        evo = [c_["pos"] for c_ in s["consumables"] if c_.get("type") in self.EVO_FRUITS] if self.EVO_AVOID else []
        if self.MECA_GOAL and self._meca_pickable(s["player"].get("evo")):
            mp = [c_["pos"] for c_ in s["consumables"] if c_.get("type") == "meca_parts_consumable"]
            if mp:
                s = dict(s, materials=list(s["materials"]) + [list(q) for q in mp])
        if self._meca_fruit_ok(s["player"].get("evo")):
            mf = [c_["pos"] for c_ in s["consumables"] if c_.get("type") == "meca_consumable_fruit"]
            if mf:
                # veto on mutant fruit only; the meca fruit is a target
                evo = [c_["pos"] for c_ in s["consumables"]
                       if c_.get("type") == "mutant_consumable_fruit"] if self.EVO_AVOID else []
                s = dict(s, materials=list(s["materials"]) + [[q[0], q[1] + 24.0] for q in mf])
        if self.EVO_AVOID and any(c_.get("type") in self.NOHEAL for c_ in s["consumables"]):
            s = dict(s)
            s["consumables"] = [c_ for c_ in s["consumables"] if c_.get("type") not in self.NOHEAL]
        yl = self._yield_fruits(s) if self.YIELD_FRUIT else []
        if yl:
            # fruit left to the human: no target and with the step veto, like evolution fruit
            s = dict(s)
            s["consumables"] = [c_ for c_ in s["consumables"] if c_["pos"] not in yl]
            evo = list(evo) + yl
            self.h_count["helper: fruit for a human"] += 1
        self._rec = []
        out = super()._decide_fast(s)
        rec, self._rec = self._rec, None
        if self.TEACH:
            self.teach = {"rec": [[round(x, 1), round(y, 1), round(thr, 4), round(c_, 4), int(h_)] for x, y, thr, c_, h_ in rec],
                          "mode": "heur2", "ok": None, "goal": None}
        p = s["player"]
        px, py = p["pos"]
        pr = p["r"] or 20.0
        self.last_tgt = None
        if self.DEF_AFTER_DEATH:
            alive = {a.get("index") for a in s.get("allies") or [] if a.get("alive", True)}
            if s.get("wave") != getattr(self, "_def_wave", None):
                self._def_wave, self._def_alive0 = s.get("wave"), alive
            if self._def_alive0 - alive:
                self.h_count["heur2: obrona"] += 1
                return out
        if p["hp"] < self.LOW_HP * p["max_hp"] and s["consumables"]:
            self.h_count["heur2: HP/owoc"] += 1
            return self._safe_fb(out, rec, s)
        if self.HC_DROP and sum(e.get("type") in self.CHG_TYPES and math.hypot(e["pos"][0] - px, e["pos"][1] - py) < self.HC_R
                                for e in s.get("enemies_seen", s["enemies"])) >= self.HC_N:
            self._hold = None
            self.h_count["heur2: hc"] += 1
            return out
        self._hcs = []
        if self.HC_SAFE:
            hcs = [e["pos"] for e in s.get("enemies_seen", s["enemies"]) if e.get("type") in self.CHG_TYPES]
            if sum(math.hypot(hx - px, hy - py) < self.HC_R for hx, hy in hcs) >= self.HC_N:
                self._hcs = hcs
                self.h_count["helper: hc safe"] += 1
        c = self._target(s)
        if c is None:
            self.h_count["heur2: no target"] += 1
            return self._safe_fb(out, rec, s)
        gx, gy = self._point(s, c)
        bounds = kinematics.bounds(s)
        late = self.EDGE_LATE and (s.get("wave") or 0) >= self.EDGE_FROM
        if late:
            L = min(self.EDGE_L, (bounds[2] - bounds[0]) / 2, (bounds[3] - bounds[1]) / 2)
            gx, gy = min(max(gx, bounds[0] + L), bounds[2] - L), min(max(gy, bounds[1] + L), bounds[3] - L)
        if self.GOAL_HOLE and s.get("holes"):
            # Jungle: a movement point inside a hole (e.g. APP_K × range in front of a plant standing right behind the hole) is unreachable,
            # the route around from either end of the move is longer than standing at the edge, and the CPU stood still for up to 7 s
            # (coop2_z2 s118 wave 4, loop reproduced offline); the point is pushed out past the edge with a GOAL_HOLE_M margin
            gx, gy = kinematics.push_out(gx, gy, [(A, B, R + self.GOAL_HOLE_M) for A, B, R in kinematics.holes(s)])
        tmin = min(r[2] for r in rec)
        crowd = self._crowd >= self.CROWD_N
        allies = getattr(self, "_allies", None) or []

        def edge(x, y):
            return min(x - bounds[0], bounds[2] - x, y - bounds[1], bounds[3] - y)

        def seg_d(qx, qy, x, y):
            vx, vy = x - px, y - py
            L2 = vx * vx + vy * vy or 1.0
            u = min(1.0, max(0.0, ((qx - px) * vx + (qy - py) * vy) / L2))
            return math.hypot(qx - px - u * vx, qy - py - u * vy)
        in_now = bool(self._acid) and self._in_acid(px, py, pr)
        evo_r = pr + self.EVO_M
        if evo and self.EVO_GEOM:
            evo = [(fx, fy + 24.0) for fx, fy in evo]; evo_r = 32.0 + 16.0 * math.sqrt(2.0) + self.EVO_GM
        vdc = self.VETO_DC * p["hp"] / max(p["max_hp"], 1) if self.VETO_HP else self.VETO_DC
        if self._hcs:
            vdc = min(vdc, self.HC_DC)
        lanes = [e for e in self._charge.values() if e.get("type") in self.CHG_TYPES] if self.HC_LANE else []
        self._hurt = kinematics.hurt_offset(s)
        ok = []
        for d, (x, y, thr, _cost, hit) in enumerate(rec):
            if hit or thr > tmin + vdc:
                continue
            if self._acid and (self._in_acid(x, y, pr) or (not in_now and self._in_acid((px + x) / 2, (py + y) / 2, pr))):
                continue
            if evo and any((math.hypot(fx - x, fy - y) < math.hypot(fx - px, fy - py)) if math.hypot(fx - px, fy - py) < evo_r
                           else seg_d(fx, fy, x, y) < evo_r for fx, fy in evo):
                continue
            if crowd and edge(x, y) < self.EDGE_V and edge(x, y) < edge(px, py):
                continue
            if late and edge(x, y) < self.EDGE_L and edge(x, y) < edge(px, py):
                self.h_count["helper: brzeg"] += 1
                continue
            if lanes and self._in_lane(lanes, DIRS[d], px, py, p, bounds):
                self.h_count["helper: pas hc"] += 1
                continue
            if any(math.hypot(x - a["pos"][0], y - a["pos"][1]) < self.ALLY_V
                   and math.hypot(x - a["pos"][0], y - a["pos"][1]) < math.hypot(px - a["pos"][0], py - a["pos"][1])
                   for a in allies):
                continue
            ok.append(d)
        if self.TEACH:
            self.teach.update(mode="helper", ok=list(ok), goal=[round(gx, 1), round(gy, 1)], tgt=c[1])
        if not ok:
            self.h_count["heur2: full veto"] += 1
            return self._safe_fb(out, rec, s)
        if self.ALLY_PUSH and allies and 1 + len(s.get("allies") or []) >= self.PUSH_N:
            na = min(allies, key=lambda a: math.hypot(px - a["pos"][0], py - a["pos"][1]))
            ad = math.hypot(px - na["pos"][0], py - na["pos"][1])
            if ad < self.PUSH_R and sum(math.hypot(e["pos"][0] - px, e["pos"][1] - py) < 200.0
                                        for e in s["enemies"] if not e.get("harmless")) < self.PUSH_CROWD:
                away = [d for d in ok if math.hypot(rec[d][0] - na["pos"][0], rec[d][1] - na["pos"][1]) > ad + 1.0]
                if away:
                    ok = away
                    self.h_count["helper: spacing"] += 1
        self.last_tgt = c[1]
        self.h_count["helper"] += 1
        gd = math.hypot(gx - px, gy - py)
        step = max(p["speed"], 1.0) * self.DT * 2
        kite = None
        if self.KITE and (s.get("wave") or 0) >= self.KITE_FROM:
            kite = self._kite_dir(s, ok, [(r[0], r[1]) for r in rec], gx, gy, gd, bounds, allies)
        if kite is not None:
            best = kite
            self.h_count["helper: kite"] += 1
            if self.TEACH:
                self.teach["mode"] = "kite"
        elif gd < step and 0 in ok:
            best = 0
        elif s.get("holes") and self._det_key(px, py, (gx, gy), kinematics.holes(s)) is not None:
            # Jungle, hole on the way to the target: the direction with the shortest path to the target from the end of the move (rec after pushing out
            # of holes, path through the detour point), because the direction straight at the target behind the hole stands at its edge (release 10: the CPU
            # stood 3.4–3.7 s); when the path is free, the direction by angle as without holes (the end of the move would pass the target)
            hl = kinematics.holes(s)
            dk = self._det_key(px, py, (gx, gy), hl)
            # a direction steeply into the hole stands still (rec = position), and standing can be closer to the target than the move ends that overshoot it
            # (s118 wave 4: dir 4 and 5 into the hole for 7 s); such directions are dropped when a direction with movement exists
            mv = [d for d in ok if d != 0 and math.hypot(rec[d][0] - px, rec[d][1] - py) > self.STALL_PX]
            best = min(mv or (d for d in ok if d != 0), key=lambda d: (kinematics.side_dist(rec[d][0], rec[d][1], gx, gy, hl, dk), d != self.prev_dir),
                       default=0)
        else:
            ux, uy = (gx - px) / max(gd, 1e-6), (gy - py) / max(gd, 1e-6)
            best = max((d for d in ok if d != 0), key=lambda d: (DIRS[d][0] * ux + DIRS[d][1] * uy, d == self.prev_dir),
                       default=0)
        self.prev_dir = best
        return {"dir": best}


class ModelMove:
    """System one model via POST /v1/systemone, a choice question with 9 directions (describe.MOVE_OPTIONS).

    Option order shuffled by a permutation depending on the state (seed, wave, frame), as in DRL: on a tie
    the option earlier in the list wins. An answer outside the options or an answer error is "stay".
    """

    def __init__(self, seed, model=None, endpoint=None, question="choice", **_):
        import systemone  # client from the DRL harness, copied into the image
        if not model:
            raise ValueError("--move-policy model wymaga --model")
        if question not in ("choice", "score_each"):
            raise ValueError(f"unsupported question {question}")
        self.systemone = systemone
        self.question = question
        self.seed, self.model, self.endpoint = seed, model, endpoint
        self.last_note = None
        self.last = None
        self.latencies = []
        self.invalid = 0

    def order(self, s):
        key = json.dumps([self.seed, s["wave"], s["f"]])
        rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
        opts = describe.MOVE_OPTIONS[:]
        rng.shuffle(opts)
        return opts

    def decide(self, s):
        opts = describe.option_texts(s, self.order(s))
        text = describe.describe(s)
        if self.question == "choice":
            res = self.systemone.choose(self.model, text, describe.INSTRUCTIONS + describe.CHOOSE, opts,
                                        endpoint=self.endpoint)
        else:
            res = self.score_each(text, opts)
        self.latencies.append(res["latency_s"])
        choice = res.get("choice")
        if choice not in describe.DIR_OF:
            self.invalid += 1
            res["invalid_choice"] = choice
            choice = "stay"
        self.last = {"choice": choice, "latency_s": res["latency_s"], "order": [o for o, _ in opts],
                     "probabilities": res.get("probabilities")}
        if "values" in res:
            self.last["values"] = res["values"]
        self.last_note = choice
        return {"dir": describe.DIR_OF[choice]}


    def score_each(self, text, opts):
        """Separate rating of each direction in one query; choice = the highest rating, on a tie the option
        earlier in the list (like systemone.score_each in DRL, with the describe.SCORE_LEVELS levels)."""
        questions = {f"o{k}": {"type": "score", "criteria": describe.SCORE_LEVELS,
                               "instructions": describe.INSTRUCTIONS + f"How good is this move now? Move: {t}"}
                     for k, (_, t) in enumerate(opts)}
        data, times, failed = self.systemone.ask(self.model, text, questions, endpoint=self.endpoint)
        vals = {oid: float(data["answers"][f"o{k}"]["score"]) for k, (oid, _) in enumerate(opts)}
        best = max(vals, key=lambda o: (vals[o], -[x for x, _ in opts].index(o)))
        return {"choice": best, "values": vals, "latency_s": round(times["total"], 3), "attempts": len(failed) + 1}


class MLMove:
    """Movement model from a weights file (--model path .npz, mlmodel.py) computed in-process on the CPU.

    Input from encode.encode on the same view as the helper, choice by argmax of the logits (deterministic, seed pairs).
    numpy is imported only here, so the other policies and BotPlayer.exe do not need it.
    """

    # DAgger (M3): with --dump-teacher the helper computes in shadow on the same view, and its choice (hdir) and
    # label (rec, ok, target) go to teacher.jsonl.gz; the model's direction is executed. A --move-set that MLMove does not
    # have goes to the shadow helper (run.py), so the teacher has the same switches as in the m1_teach games.
    TEACH = False
    # RL (stage 2): SAMPLE=1 (--move-set) draws the direction from softmax(logits / TEMP) and records in the step
    # (steps.jsonl, model field) the logp of the chosen direction and the value V; the PPO student (ml/train_rl.py) computes the ratio
    # and advantage from them. Sampling from a generator seeded with seed and the process pid (two co-op players draw independently).
    SAMPLE, TEMP = 0, 1.0

    def __init__(self, seed, model=None, **_):
        import os
        import mlmodel
        import numpy as np
        if not model:
            raise ValueError("--move-policy ml wymaga --model <wagi .npz>")
        self.mlmodel, self.W = mlmodel, mlmodel.load(model)
        self.prev_dir, self.last_note, self.last = 0, None, None
        self.shadow = HelperMove(seed)
        self.teach = None
        self.rng = np.random.default_rng([int(seed), os.getpid()])

    def decide(self, s):
        import encode
        import numpy as np
        logits, v = self.mlmodel.forward(self.W, *encode.encode(s, self.prev_dir))
        if self.SAMPLE:
            z = np.asarray(logits, np.float64) / float(self.TEMP)
            z -= z.max()
            lp = z - np.log(np.exp(z).sum())
            p = np.exp(lp)
            d = int(self.rng.choice(9, p=p / p.sum()))
            self.last = {"lp": round(float(lp[d]), 5), "v": round(float(v), 5)}
        else:
            d = int(max(range(9), key=lambda k: (float(logits[k]), -k)))
        self.prev_dir = d
        if self.TEACH:
            self.shadow.TEACH = True
            hd = int(self.shadow.decide(s).get("dir", 0))
            self.teach = dict(self.shadow.teach or {}, hdir=hd)
            self.shadow.teach = None
        return {"dir": d}

    def set_zone(self, zone):
        # shadow helper with the zone's SHOT_PRED (SP_ZONES), like a helper playing in that zone; DAgger labels consistent with main
        self.shadow.set_zone(zone)

    @property
    def SHOT_PRED(self):  # run.py prints SHOT_PRED after set_zone (smoke test); the shadow helper's value
        return self.shadow.SHOT_PRED

    @SHOT_PRED.setter
    def SHOT_PRED(self, v):  # --move-set SHOT_PRED=… arrives here via hasattr(move), so it is passed on to the shadow
        self.shadow.SHOT_PRED = v


class MLCMove:
    """ml movement model through the C kernel mlk2 (mlkc.py): BotPlayer.exe --policy ml (no numpy) and RL actors.

    Without SAMPLE the same choice as MLMove (argmax of the logits, previous direction in encode), int8 weights. --model:
    a .mlk2 file or .npz (train_rl --export; quantized on load, needs numpy); without it the file and library bundled in
    BotPlayer.exe (mlkc.default_weights, default_lib). argmax agrees with MLMove fp32 about 98% of the time (int8 activations).
    SAMPLE=1 (--move-set, RL actors like MLMove): direction from softmax(logits / TEMP) with a numpy generator seeded with
    seed and pid, and a model field {lp, v} in the step (logp of the sampled direction and the value V, both from the int8
    weights), read by ml/train_rl.py; prev_dir in encode is the sampled direction.
    """

    SAMPLE, TEMP = 0, 1.0
    # FAR_HONEST=1: enemy_far only from the player's view (screen frame and fog, enemies_seen); FAR_K > 0: limit of
    # enemy_far tokens (encode). Weights trained with these settings need the same ones in the game (the farh u40
    # weights since v1.2.13: --move-set FAR_HONEST=1 FAR_K=48, set by BotPlayer.exe for rl)
    FAR_HONEST, FAR_K = 0, 0

    def __init__(self, seed, model=None, **_):
        import encode
        import mlkc
        self.k = mlkc.Mlkc(weights=model or None)
        if (self.k.F, self.k.n_cat, self.k.n_typ) != (encode.F, len(encode.CATS), encode.N_TYPES):
            raise ValueError(f"model {self.k.weights_path}: F={self.k.F}, categories {self.k.n_cat}, types {self.k.n_typ}; "
                             f"encode v{getattr(encode, 'VERSION', 1)}: F={encode.F}, {len(encode.CATS)}, {encode.N_TYPES}")
        # ASCII only: in --replay mode BotPlayer.exe on Windows writes to a cp1252 console
        print(f"MLCMove: {self.k.weights_path} d={self.k.d} L={self.k.L} path={self.k.path} value={self.k.has_value}",
              flush=True)
        self.seed, self.rng = seed, None
        self.prev_dir, self.last_note, self.last = 0, None, None

    def decide(self, s):
        import encode
        if self.FAR_HONEST or self.FAR_K:
            if not getattr(self, "_far_logged", False):
                self._far_logged = True
                print(f"MLCMove: far_honest={int(self.FAR_HONEST)} far_k={int(self.FAR_K)}", flush=True)
            x = encode.encode(s, self.prev_dir, far_honest=bool(self.FAR_HONEST), far_k=int(self.FAR_K))
        else:
            x = encode.encode(s, self.prev_dir)
        lg, v = self.k.forward_v(*x)
        if self.SAMPLE:
            import os
            import numpy as np
            if not self.k.has_value:
                raise ValueError(f"SAMPLE=1: model {self.k.weights_path} has no v head (.mlk2 file version 1)")
            if self.rng is None:  # as in MLMove: seed and pid (two co-op players sample independently)
                self.rng = np.random.default_rng([int(self.seed), os.getpid()])
            z = np.asarray(lg, np.float64) / float(self.TEMP)
            z -= z.max()
            lp = z - np.log(np.exp(z).sum())
            p = np.exp(lp)
            d = int(self.rng.choice(9, p=p / p.sum()))
            self.last = {"lp": round(float(lp[d]), 5), "v": round(float(v), 5)}
        else:
            d = int(max(range(9), key=lambda i: (lg[i], -i)))
        self.prev_dir = d
        return {"dir": d}


class RLFruitHelper(HelperMove):
    """Helper in the shadow of RLMove. force_goal (x, y) is set by RLMove.RL_FRUIT for one decision: the movement target is
    that point (a meca fruit), the helper vetoes and direction choice stay unchanged. Without force_goal it is HelperMove."""

    force_goal = None

    def _target(self, s):
        if self.force_goal is not None:
            self._hold = None
            return ("mf",), "meca_fruit", self.force_goal[0], self.force_goal[1], 1.0, 0.0
        return super()._target(s)

    def _point(self, s, c):
        if c[1] == "meca_fruit":
            return c[2], c[3]
        return super()._point(s, c)


class RLMove:
    """BotPlayer.exe policy rl: MLCMove movement with the RL model u440 (mlkc.rl_weights, move_rl.mlk2 next to the exe), heur2
    shop as in the series. It plays the model with any number of players. Without the weights or mlk2 (OSError,
    ValueError) it moves like helper for the whole run and logs it (NOTE). --move-set and the zone (set_zone) go to
    helper, as with the MLMove shadow.
    """

    NOTE = "RL"
    # RL_FRUIT: a meca fruit closer than RF_R px, at an evo value at which Helper with MECA_FRUIT would eat it
    # (-EVO_LOCK <= v <= MF_HI, no mutant_only, not the dual side), is the movement target of the shadow helper with its
    # vetoes (threats, acid, mutant fruit, edge); when the helper does not go to the fruit (veto, low HP, defence), the
    # model decides. The executed direction goes to the model's prev_dir. 0 = decisions unchanged bit for bit
    # (BotPlayer.exe sets 1 since v1.2.9).
    RL_FRUIT, RF_R = 0, 300.0

    def __init__(self, seed, model=None, **_):
        import mlkc
        self.helper = RLFruitHelper(seed)
        self.shadow = self.helper
        # missing or broken weights or mlk2.dll (antivirus, BotPlayer.exe copied alone): helper movement for the whole run
        # instead of an exception, after which the exe exits with code 1 and the bridge restarts it without end
        try:
            self.ml = MLCMove(seed, model=model or mlkc.rl_weights())
            self.use = "rl"
        except (OSError, ValueError) as e:
            self.ml = None
            self.use = "helper"
            print(f"{self.NOTE}: RL model unavailable ({ascii(e)}), move helper", flush=True)
        self.prev_dir, self.last_note, self.last, self.teach = 0, None, None, None
        self.latencies = []  # decision time in s (summary move_latency: p95 and share within the 100 ms bridge step)

    @property
    def SHOT_PRED(self):
        return self.helper.SHOT_PRED

    # the model's enemy_far view: --move-set FAR_HONEST / FAR_K goes to MLCMove, not to the shadow helper
    @property
    def FAR_HONEST(self):
        return self.ml.FAR_HONEST if self.ml is not None else MLCMove.FAR_HONEST

    @FAR_HONEST.setter
    def FAR_HONEST(self, v):
        if self.ml is not None:
            self.ml.FAR_HONEST = v

    @property
    def FAR_K(self):
        return self.ml.FAR_K if self.ml is not None else MLCMove.FAR_K

    @FAR_K.setter
    def FAR_K(self, v):
        if self.ml is not None:
            self.ml.FAR_K = v

    def set_zone(self, z):
        self.helper.set_zone(z)

    def coop_index(self, k):
        if hasattr(self.helper, "coop_index"):
            self.helper.coop_index(k)

    def _fruit_goal(self, s):
        p = s["player"]
        evo = p.get("evo")
        if not evo or evo.get("side") == "dual" or evo.get("mutant_only"):
            return None
        v = evo.get("v") or 0
        h = self.helper
        if not -h.EVO_LOCK <= v <= h.MF_HI:
            return None
        px, py = p["pos"]
        # touch point as in Helper MECA_FRUIT: fruit + (0, 24), because ItemPickupArea is centred at pos + (0, -24)
        mf = [(c_["pos"][0], c_["pos"][1] + 24.0) for c_ in s["consumables"] if c_.get("type") == "meca_consumable_fruit"]
        mf = [q for q in mf if math.hypot(q[0] - px, q[1] - py) <= self.RF_R]
        return min(mf, key=lambda q: math.hypot(q[0] - px, q[1] - py)) if mf else None

    def decide(self, s):
        t0 = time.perf_counter()
        if self.RL_FRUIT and self.ml is not None:
            g = self._fruit_goal(s)
            if g is not None:
                h = self.helper
                h.MECA_FRUIT, h.force_goal = 1, g  # MECA_FRUIT: veto on mutant fruit only, the meca fruit without a veto
                try:
                    out = h.decide(s)
                finally:
                    h.force_goal = None
                if h.last_tgt == "meca_fruit":
                    self.latencies.append(time.perf_counter() - t0)
                    self.prev_dir = self.ml.prev_dir = int(out.get("dir", 0))
                    self.last_note = "rl: meca fruit"
                    return out
        pol = self.helper if self.use == "helper" else self.ml
        out = pol.decide(s)
        self.latencies.append(time.perf_counter() - t0)
        self.prev_dir, self.last_note = getattr(pol, "prev_dir", 0), getattr(pol, "last_note", None)
        return out


class HumanMove(HeurMove2Br):
    """Human stand-in in a co-op series: heur2 movement weaker than heur2.

    Reaction delay: the decision comes from the queue of states from LAG_STEPS steps earlier (step of 6 frames = 0.1 s; at 2 steps the state
    is 12 frames old, and the direction is held for another 6, i.e. 200–300 ms like a human visual reaction time). The queue
    is cleared at the start of the wave. Noise: with probability NOISE_P the movement direction turns by 45° to a random side
    (standing stays). Without target reservation (heur2 has none) and without helper targets. Drawing from the seed and player index
    (coop_index from meta), so two stand-ins in one game do not get the same noise."""

    LAG_STEPS, NOISE_P = 2, 0.10
    # PROJ_LAG: projectiles are 24% of human deaths vs 8%
    # for hh0 (LAG_STEPS 0), deaths on waves 1–15 about 2.5× more frequent than for hh0. With PROJ_LAG > LAG_STEPS the projectiles in the decision
    # state come from the state PROJ_LAG steps earlier (new projectiles show up later, old ones at their old position), the rest of the state
    # with LAG_STEPS delay. hh1 = LAG_STEPS 0, NOISE_P 0, PROJ_LAG 2–3. Default 0 (no change).
    # Calibration 10.11 (hh1p2/hh1p3, 20 c4h games ranger+demon): PROJ_LAG 2/3 on old positions alone gives 59/62 human deaths
    # per 100 player-waves and 84% from projectiles (real 29 and 24%). PL_EXTRAP: projectiles from the state PROJ_LAG steps earlier
    # shifted by vel·delay, so only the noticing of new projectiles is late.
    PROJ_LAG, PL_EXTRAP = 0, 0
    # IDLE_MOVE: real players on 9.11 are moving in 79–94% of steps, the hh1dmx1/x2 stand-in in 35–43% (heur2 stops
    # in 68% of steps on waves 3–9); the stand-in has half as many contact deaths (11 vs 22 per 100 player-waves). With
    # IDLE_MOVE the heur2 stop is replaced by the last movement direction from this wave; when that direction leads to less than
    # IDLE_EDGE px from the map border, by the opposite direction. Default 0 (no change).
    IDLE_MOVE, IDLE_EDGE = 0, 80
    # IDLE_P: with IDLE_MOVE=1 and IDLE_P 1 the movement lasts 100% of steps, and deaths from wave 10 are 2x higher than real
    # (hh1dmix1 53/74 vs 25/42). With IDLE_P < 1 the heur2 stop steps turn into movement for only a fraction IDLE_P of the time:
    # a two-state chain (walking/standing) with mean segment IDLE_RUN steps, its own random draw (NOISE_P noise unchanged).
    # Default 0.25 (user's consent 15.11): hh1dmip25 29.1 deaths/100 vs real 29.2, movement 59–63% of steps.
    # Works only with IDLE_MOVE=1 (default 0), so without IDLE_MOVE the run is as before.
    IDLE_P, IDLE_RUN = 0.25, 10

    def __init__(self, seed, **kw):
        super().__init__(seed, **kw)
        self._seed = seed
        self._idle_d = 0
        self._idle_on = True
        self._irng = random.Random(seed * 3049 + 13)
        self._hq = collections.deque()
        self._pq = collections.deque()
        self._hwave = None
        self._hrng = random.Random(seed * 1009 + 7)

    def coop_index(self, k):
        self._hrng = random.Random(self._seed * 1009 + 7 + 101 * (k or 0))
        self._irng = random.Random(self._seed * 3049 + 13 + 101 * (k or 0))

    def decide(self, s):
        if s.get("wave") != self._hwave:
            self._hwave = s.get("wave")
            self._hq.clear()
            self._pq.clear()
            self._idle_d = 0
        self._hq.append(s)
        while len(self._hq) > int(self.LAG_STEPS) + 1:
            self._hq.popleft()
        st = self._hq[0]
        if int(self.PROJ_LAG) > int(self.LAG_STEPS):
            self._pq.append(s.get("projectiles") or [])
            while len(self._pq) > int(self.PROJ_LAG) + 1:
                self._pq.popleft()
            pr = self._pq[0]
            if self.PL_EXTRAP:
                # known projectiles shifted by velocity × delay (about the current position), only new ones are invisible
                dt = 0.1 * (len(self._pq) - 1)
                pr = [dict(q, pos=[q["pos"][0] + q.get("vel", [0, 0])[0] * dt, q["pos"][1] + q.get("vel", [0, 0])[1] * dt])
                      for q in pr]
            st = dict(st, projectiles=pr)
        out = super().decide(st)
        d = out.get("dir", 0)
        if self.IDLE_MOVE:
            if d:
                self._idle_d = d
            elif self._idle_d and self._idle_go():
                d = self._idle_d
                x0, y0, x1, y1 = kinematics.bounds(s)
                px, py = s["player"]["pos"]
                dx, dy = DIRS[d]
                e = float(self.IDLE_EDGE)
                if (dx < 0 and px - x0 < e) or (dx > 0 and x1 - px < e) or (dy < 0 and py - y0 < e) or (dy > 0 and y1 - py < e):
                    d = (d - 1 + 4) % 8 + 1
                    self._idle_d = d
                out = dict(out, dir=d)
        if d and self._hrng.random() < self.NOISE_P:
            d = (d - 1 + self._hrng.choice((-1, 1))) % 8 + 1
            out = dict(out, dir=d)
        return out

    def _idle_go(self):
        p = float(self.IDLE_P)
        if p >= 1.0:
            return True
        if p <= 0.0:
            return False
        # transitions (1-p)/RUN and p/RUN: share of the "walking" state = p, mean time to a state change about RUN steps
        r = max(float(self.IDLE_RUN), 1.0)
        if self._irng.random() < ((1.0 - p) if self._idle_on else p) / r:
            self._idle_on = not self._idle_on
        return self._idle_on


# heur2 = danger 6 base since d6p_lkspbr (27.10): movement with the charge lane of the bruiser and horned_charger; heur2br remains as
# the series name d6p_*br, heur2nobr is the movement of the previous base (d6p_trlkval) without the charge lane.
MOVE = {"stand": StandMove, "random": RandomMove, "heur": HeurMove, "heur2": HeurMove2Br, "heur2br": HeurMove2Br,
        "heur2nobr": HeurMove2, "heur3": HeurMove3, "helper": HelperMove, "model": ModelMove, "human": HumanMove,
        "ml": MLMove, "mlc": MLCMove, "rl": RLMove}


# ---------------------------------------------------------------- shop

# Stat weights per point of effect value. Keys from the game's .tres (items/all, items/upgrades).
# Weapon stat chosen by the type of weapon owned (melee/ranged).
STAT_W = {
    "stat_max_hp": 1.0, "stat_armor": 2.5, "stat_hp_regeneration": 1.5, "stat_lifesteal": 1.5,
    "stat_percent_damage": 0.8, "stat_attack_speed": 0.8, "stat_dodge": 1.0, "stat_speed": 0.4,
    "stat_crit_chance": 0.4, "stat_harvesting": 0.6, "stat_luck": 0.2, "stat_range": 0.05,
    "stat_engineering": 0.0, "stat_elemental_damage": 0.0, "stat_melee_damage": 0.0, "stat_ranged_damage": 0.0,
    "consumable_heal": 1.0, "pickup_range": 0.02, "xp_gain": 0.2,
}


def weapon_kind(inv):
    kinds = [w.get("type") for w in inv.get("weapons", [])]
    return "melee" if kinds.count("melee") >= kinds.count("ranged") else "ranged"


def item_score(it, inv):
    w = dict(STAT_W)
    w["stat_melee_damage" if weapon_kind(inv) == "melee" else "stat_ranged_damage"] = 1.5
    score = 0.0
    for key, val, _ in it.get("effects", []):
        score += w.get(key, 0.0) * val
    return score


class RandomShop:
    """Random upgrade, randomly takes or recycles a crate, in the shop buys random items it can afford."""

    def __init__(self, seed, **_):
        self.rng = random.Random(seed * 104729 + 3)
        self.seed = seed

    def upgrade(self, m):
        return {"pick": self.rng.randrange(len(m["options"]))}

    def item_box(self, m):
        return {"take": self.rng.random() < 0.5}

    def choose_start(self, weapons):
        # separate generator so that the start choice does not shift the shop draws
        return random.Random(self.seed * 7907 + 5).choice(weapons)["id"]

    def shop(self, m):
        gold = m["inv"]["gold"]
        can = [i for i, it in enumerate(m["items"]) if it["active"] and it["price"] <= gold and it.get("can_buy", True)]
        if can and self.rng.random() < 0.7:
            return {"action": "buy", "slot": self.rng.choice(can)}
        return {"action": "go"}


class HeurShop:
    """Fixed stat priorities (STAT_W). Upgrade: the highest score. Crate: takes at score >= 0.
    Shop: a weapon with the same weapon_id (merge) or into a free slot, then items with the best
    score per price (any positive one); reroll while gold lasts, at most MAX_REROLLS per shop."""

    MAX_REROLLS = 10

    def __init__(self, seed, **_):
        self.rerolls_wave = None
        self.rerolls = 0
        self.bought = 0

    def upgrade(self, m):
        scores = [self._score(o, m["inv"]) * (1 + o.get("tier", 0)) for o in m["options"]]
        return {"pick": max(range(len(scores)), key=lambda i: scores[i])}

    def item_box(self, m):
        return {"take": self._score(m["item"], m["inv"]) >= 0}

    def _score(self, it, inv):
        return item_score(it, inv)

    def choose_start(self, weapons):
        # the character's first weapon, like the bridge without a choice (Well Rounded: knife)
        return weapons[0]["id"]

    def shop(self, m):
        inv = m["inv"]
        if self.rerolls_wave != inv["wave"]:
            self.rerolls_wave, self.rerolls, self.bought = inv["wave"], 0, 0
        gold = inv["gold"]
        own = {w["weapon_id"] for w in inv["weapons"]}
        kind = weapon_kind(inv)
        best, best_v = None, 0.0
        for i, it in enumerate(m["items"]):
            if not it["active"] or it["price"] > gold:
                continue
            if it["category"] == "weapon":
                if not it.get("can_buy", False):
                    continue
                v = 3.0 if it.get("weapon_id") in own else (1.5 if it.get("type") == kind else 0.0)
                v += 0.2 * it.get("tier", 0)
            else:
                v = self._score(it, inv) / max(it["price"], 1) * 10.0
            if v > best_v:
                best, best_v = i, v
        if best is not None and best_v > 0.0:
            self.bought += 1
            return {"action": "buy", "slot": best}
        # Gold outside the shop has no use, so it rerolls as long as a reserve for a purchase remains.
        if self.rerolls < self.MAX_REROLLS and gold >= m["reroll_price"] + 30:
            self.rerolls += 1
            return {"action": "reroll"}
        return {"action": "go"}


# d6_val: tables from d6_bc (itemstats.py, vbought.py, 201-300 games), index = wave 1..20.
# VAL_G: marginal value of gold in _score points (lower quartile of v of bought items / 10).
VAL_G = (0, .094, .080, .077, .071, .063, .043, .040, .047, .045, .046, .044, .041, .025, .026, .024, .027, .026, .022, .009, 0)
VAL_GOLD_START = (0, 0, 14, 14, 18, 19, 23, 21, 23, 25, 29, 32, 31, 34, 32, 31, 34, 38, 34, 36, 0)
VAL_SPEND = (0, 45, 47, 70, 91, 156, 184, 207, 189, 429, 419, 328, 433, 372, 307, 289, 400, 377, 328, 542, 0)
VAL_MATS = (0, 29, 46, 74, 91, 160, 182, 206, 189, 428, 413, 312, 413, 366, 291, 268, 365, 331, 192, 341, 355)
VAL_CRATES = (0, .02, .04, .08, .12, .13, .28, .27, .35, .49, .45, .54, .47, .54, .40, .40, .33, .42, .01, .14, 0)
VAL_KILLS = (0, 10, 14, 25, 39, 39, 62, 55, 57, 72, 90, 85, 104, 82, 133, 131, 138, 77, 119, 121, 113)
VAL_ELITE = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .14, .20, 0, .18, .15, 0, .20, .20, 0, .68)
VAL_DMG = (0, 2, 3, 4, 4.5, 5.4, 7.9, 8.1, 10, 11.3, 11.7, 13.9, 15, 19.2, 19.6, 20.6, 23.5, 29.2, 29.9, 25.3, 30.7)
VAL_PRIMARY = ("stat_max_hp", "stat_armor", "stat_crit_chance", "stat_luck", "stat_attack_speed", "stat_elemental_damage",
               "stat_hp_regeneration", "stat_lifesteal", "stat_melee_damage", "stat_percent_damage", "stat_dodge",
               "stat_engineering", "stat_range", "stat_ranged_damage", "stat_speed", "stat_harvesting")


def wave_duration(w):
    # zones/zone_1/0NN/wave_N.tres: 20 s on wave 1, +5 s per wave up to 60 s, wave 20 lasts 90 s
    return 90.0 if w >= 20 else min(60.0, 20.0 + 5.0 * (w - 1))


class HeurShop2(HeurShop):
    """Shop of heuristic no. 2 (HeurShop stays frozen). item_score counts only keys from STAT_W, so
    it does not see effects that kill: Weird Ghost (hp_start_next_wave -100, the next wave starts from 1 HP,
    main.gd about 1406) and Blood Donation (lose_hp_per_second 1). In m1b Weird Ghost was bought 89 times, 11 games
    died in a wave started from 1 HP, 6 in the first second of the wave (analysis ). It does not buy such items
    and recycles them from crates.

    Pricing v3, the same _score in the shop, upgrades and crates:
    - items with piercing/bounce/piercing_damage/bounce_damage: team ΔDPS (wvalue) with the projectile hit
      multiplier (bounces first, then piercing, player_projectile.gd:103-129), together with the % damage penalty;
    - max HP, armor, dodge, regeneration and lifesteal: surv.surv_value (EHP in the risk wave state), K_SURV;
    - text_key effects: textkey.TEXT_KEY_SCORE, for survival keys with the marginal weight from surv_value;
    - Riposte: surv.riposte_value;
    - remaining ordinary effects: STAT_W."""

    K_SURV = 0.6
    PROJ_KEYS = ("piercing", "bounce", "piercing_damage", "bounce_damage")
    SAME_MEANING = ("effect_consumable_heal", "effect_pickup_range")
    # q: probability that another enemy stands in line behind the enemy hit (measured on melee games, waves 1-5, 6-12, 13-20);
    # any2: share of states with at least 2 enemies (bounce target). Weapon missing from the table: 0.3.
    Q = {"weapon_crossbow": (0.217, 0.29, 0.305), "weapon_ghost_scepter": (0.175, 0.236, 0.247),
         "weapon_icicle": (0.244, 0.329, 0.356), "weapon_laser_gun": (0.275, 0.377, 0.428),
         "weapon_medical_gun": (0.244, 0.329, 0.356), "weapon_pistol": (0.244, 0.329, 0.356),
         "weapon_revolver": (0.261, 0.356, 0.397), "weapon_shredder": (0.261, 0.356, 0.397),
         "weapon_shuriken": (0.217, 0.29, 0.305), "weapon_slingshot": (0.175, 0.236, 0.247),
         "weapon_smg": (0.244, 0.329, 0.356), "weapon_taser": (0.084, 0.109, 0.132),
         "weapon_wand": (0.217, 0.29, 0.305)}
    ANY2 = (0.985, 0.998, 0.998)

    def __init__(self, seed, **kw):
        super().__init__(seed, **kw)
        self.fx = {}  # my_id -> effects of items seen in offers (inv.items has only ids)
        # Shop at danger >= 5 (d6_base analysis): enemy HP on the map 2.7-8.4 x d0 at equal EHP of those who die
        # and those who survive, and DPS of those who die lower by 4-14%; median 10 waves, so collecting from wave 5 does not pay off.
        # DPS gain and damage stats weigh 1.0/0.8 times more.
        self.d6 = kw.get("danger", 0) >= 5
        self.K_DPS = 1.0 if self.d6 else wvalue.K_DPS

    def _seen(self, items):
        for it in items:
            if it.get("category") != "weapon" and it.get("id"):
                self.fx[it["id"]] = it.get("effects", [])

    # Items that strengthen enemies (review in the loss map on 400 co-op games: death within 3 waves after the
    # purchase vs survivors without the purchase in the same shop, on 200 games celery 7.7, alien_baby 4.2, flare 2.2, scarf 1.8;
    # bait and peacock 0). The enemy_* effects act on the team (entity_service.gd 52/79: sum over players), so the penalty is
    # EP_N players × HP lost per player in the wave (DMG_CO: coop2_hz0geo + fb, 798 player-games, index 0 = wave 1)
    # × effect strength. ENEMY_PRICE by default, the rest disabled.
    # EP_CELERY (a): enemy_health in the next wave (celery_tea, HP ×2)
    # instead of pricing by DPS from textkey; EP_CELERY_BAN > 0: celery is dropped from the shop of this wave on. ENEMY_PRICE: (b) constant
    # enemy_health and enemy_damage (alien_baby, flare, black_flag, starfish) × sum of DMG_CO of the remaining waves × EP_PERM_K;
    # (c) enemy_speed in the next wave (scarf); ENEMY_PRICE also enables (a). ENEMY_SLOW (enemy_speed
    # multiplies over players, unit.gd 135–139; snail 694 offers, 0 purchases): constant negative enemy_speed as a benefit
    # like in (b) with weight ENEMY_SLOW_K (0.5: cf of purchases, snail on waves 8–12 chosen in 63% of states with the offer), the penalty
    # stat_speed −3 unchanged. EP_NUM (no series; gentle_alien 1.6 σ, corrupted_shard 1.1 σ): constant number_of_enemies
    # as in (b) and stat_curse at EP_CURSE_W per point.
    EP_CELERY, EP_CELERY_BAN, ENEMY_PRICE, ENEMY_SLOW, EP_NUM = False, 0.0, True, False, False
    EP_N, EP_PERM_K, ENEMY_SLOW_K, EP_CURSE_W = 2.0, 0.25, 0.5, 1.0
    # COOP_TEAM: the game sums over players
    # number_of_enemies (entity_spawner), enemy_health and enemy_damage (entity_service.gd 15/42), multiplies enemy_speed (unit.gd 116)
    # and averages stat_curse (entity_service.gd 22/49). EP_N 2 was constant for c2, and number_of_enemies and curse were priced at 0
    # (gentle_alien 7.8 offers per 100 shops, 2557 purchases; corrupted_shard 7.5 and 2778; fish_hook 3.6; snail 3.6, 0 purchases).
    # With the switch, the number of players from the movement message (1 + len(allies), run.py sets team_n) replaces EP_N, and
    # number_of_enemies, curse (as in EP_NUM; curse: 1/N of the average over N players, so without the factor N) and the constant enemy slowdown
    # (as in ENEMY_SLOW) get a price. Enabled by default since 9.11 (ct_c2/c3/c4 vs fin s101–200: wins
    # 85/79, 86/79, 73/54, together +32 at p 0.001, Δ20 +0.27); works only with at least 2 players, solo unchanged.
    COOP_TEAM = True
    team_n = 0

    def _ct(self):
        return self.COOP_TEAM and self.team_n >= 2

    def _ep_n(self):
        return float(self.team_n) if self._ct() else self.EP_N
    # LATE_PRICE: purchases after wave 20 by winners, end wave
    # vs control from the same purchase wave, mean per game: bait −0.26 ± 0.11 (114 games), penguin −0.31 ± 0.15 (101),
    # ball_and_chain −0.61 ± 0.27, krakens_eye −0.75 ± 0.38 (14); part of it is probably selection. The pricing
    # omits extra_enemies_next_wave (bait), minimum_weapon_cooldowns 45 (ball_and_chain) and stat_curse (krakens_eye).
    # From the shop after wave LATE_FROM a penalty of LATE_W _score points per wave LATE_D; price only, no ban. Disabled by default.
    # LATE_W 30: _score of bait about 8, ball_and_chain 22.8, penguin 1.9 (wave 21 equipment); cf on shop states
    # coop2_hcs_ep: unchanged before 20, from 20 it changes 0.64% of choices (penguin 141 → 0, krakens_eye 6 → 0, ball 45 → 27).
    LATE_PRICE, LATE_FROM, LATE_W = False, 20, 30.0
    LATE_D = {"item_bait": 0.26, "item_penguin": 0.31, "item_ball_and_chain": 0.61, "item_krakens_eye": 0.75}
    # MIN_CD: ball_and_chain has minimum_weapon_cooldowns 45 (EFFECT_MINIMUM_WEAPON_COOLDOWN,
    # not priced in _score). Games with it bought by wave 15 (301 of 1186) lose on 16-19 more often by +0.19 in the strata of
    # spending and weapon tiers. Penalty = K_DPS · 100 · drop in team DPS (_team) with a floor of 45 frames after
    # attack speed over the whole attack cycle, from every wave.
    # A floor already owned (item in the inventory) counts in the base. On by default since v1.2.13 (HumanShop keeps it
    # off). cf shop() on ref states
    # (no propagation): changes 0.16–0.38% of decisions from wave 6, choice of ball_and_chain in cf _score 717 → 81.
    # MCD_AS: the item stays until the end of the game and attack speed grows (ref: end of game p25 81, median 117), so the DPS
    # drop is computed at attack speed of at least MCD_AS; other stats unchanged.
    MIN_CD, MCD_AS = True, 60.0
    # LOCK_PRICE: item_knot has lock_current_weapons (shop_items_container.gd:103,
    # base_shop.gd:71/712), after the purchase weapons neither merge nor get sold; a new weapon only goes into a free slot.
    # _score saw only +15% damage and +15 HP. In the user's game p2 bought the knot on wave 8 and stayed with knife_1 until 29.
    # Dumps (kbuy.py): before wave 15 the knot is taken by 10.8% of c4 helpers (91/840) and 11.2% of c2 (45/400), almost always with
    # 6 weapons of the lowest tier I–II. Penalty = K_DPS·100·lost team DPS gain (_team) from merging the current weapons
    # to tier LK_TIER (index 0 = I; multipliers wvalue.TIER_UP) × (LK_END − wave)/(LK_END − 1), so with weapons
    # of at least tier III and late in the game about 0, times LK_K. When the effect is already active, no penalty. Enabled by default since 9.11
    # cf shop() without propagation (kbuy.py, cf_knot.py) on coop4_det2_hlp: knot purchases before wave 15 87 → 53 / 30 / 17 at
    # LK_K 1 / 2 / 3, from 15 79 → 76 / 72 / 67; changes 0.05 / 0.08 / 0.10% of decisions. Median penalty before 15 at LK_K 1
    # and weapons tier I–II 12.4 pts, at tier III+ and from 15 about 0.
    # (kn_c2/c3/c4 vs fin s101–300: wins 160/158, 152/154, 121/120, Δ20 +0.015 / −0.045 / −0.005; user's consent).
    LOCK_PRICE, LK_TIER, LK_END, LK_K = True, 2, 20, 2.0
    DMG_CO = (0.0, 0.7, 0.3, 0.3, 0.7, 0.8, 1.9, 2.8, 8.4, 10.5, 9.5, 14.6, 6.4, 6.7, 5.7, 35.3, 21.1, 63.7, 50.8, 38.4)

    # "nw" variant (helper celery: 20 of 66 buyers died in the next wave against 1.2% in the control). NW_PEACOCK:
    # enemy_damage in the next wave (peacock) is priced like celery, penalty x number of players (_ep_n), instead of
    # textkey.tk_next_wave for one player. NW_EL > 0: next-wave penalties (celery, scarf, peacock with NW_PEACOCK) x NW_EL
    # when the next wave has an elite or a horde (events from meta, run.py sets self.events). Used together with
    # EP_CELERY_BAN=2. Default 0 (bit for bit).
    NW_PEACOCK, NW_EL = 0, 0.0
    # NW_EARLY (bait or scarf bought before waves 3-9: 15 helper deaths on 87 purchases, 17% against 2-4% at base; bait
    # has no penalty): ban bait, scarf and celery in the shops before wave NW_EARLY inclusive (inv wave + 1 <= NW_EARLY).
    # 0 = unchanged.
    NW_EARLY, NW_EARLY_IDS = 0, ("item_bait", "item_scarf", "item_celery_tea")
    events = None

    def _nw_el(self, inv):
        if not self.NW_EL:
            return 1.0
        nw = max(1, inv.get("wave", 1)) + 1
        return self.NW_EL if any(e[0] == nw for e in (self.events or {}).get("elites") or []) else 1.0

    def _enemy_pen(self, key, val, tk, inv):
        """Penalty (positive; negative = benefit) for an effect on enemies, or None when the effect goes through ordinary pricing."""
        nxt = min(max(inv.get("wave", 1), 0), 19)
        perm = self._ep_n() * sum(self.DMG_CO[nxt:]) * val / 100.0
        if tk == "effect_stat_next_wave":
            if key == "enemy_health" and (self.EP_CELERY or self.ENEMY_PRICE):
                return self._ep_n() * self.DMG_CO[nxt] * val / 100.0 * self._nw_el(inv)
            if key == "enemy_speed" and val > 0 and self.ENEMY_PRICE:
                return self._ep_n() * self.DMG_CO[nxt] * val / 100.0 * self._nw_el(inv)
            if key == "enemy_damage" and self.NW_PEACOCK:
                return self._ep_n() * textkey.DMG[nxt] * val / 100.0 * self._nw_el(inv)
        elif not tk:
            if key in ("enemy_health", "enemy_damage") and self.ENEMY_PRICE:
                return perm * self.EP_PERM_K
            if key == "enemy_speed" and val < 0 and (self.ENEMY_SLOW or self._ct()):
                return perm * self.ENEMY_SLOW_K
            if key == "number_of_enemies" and (self.EP_NUM or self._ct()):
                return perm * self.EP_PERM_K
            if key == "stat_curse" and (self.EP_NUM or self._ct()):
                return val * self.EP_CURSE_W
        return None

    DMG_KEYS = ("stat_percent_damage", "stat_attack_speed", "stat_melee_damage", "stat_ranged_damage")
    SPEED_W = 1.4
    SPEED_FROM = 11   # inv wave = the wave finished before the shop/upgrade, so speed weighs SPEED_W from wave 12
    # SPEED_CO: compass (+5 speed, +3 engineering, −3 crit) bought on 1-15 gives +0.31
    # to the loss on 16-19 (from +3.8, n 260, offer bought/not bought pairs in the strata of wave and spending). Distribution of _score
    # of compass from wave 12: speed 7.0 (SPEED_W 1.4), engineering 0, crit −1.2; chosen in 68-72% of offers. Purchases of other
    # items with speed > 0 from 12: +0.031 (from +1.6). With SPEED_CO from SPEED_FROM speed weighs SPEED_CO_W instead of SPEED_W.
    # cf shop() on ref states (no propagation): SPEED_CO_W 0.7 / 0.4 changes 2.4 / 4.2% of decisions from wave 12, compass
    # purchases 1009 → 506 / 164; disabled is 100% consistent with 1fb1819. 0.4 = STAT_W (without the d6_sp2 addition, in solo −0.07 on 400).
    SPEED_CO, SPEED_CO_W = False, 0.4
    # DMG_MARG: in 1154 games up to wave 18, death on 18 (205) depends on the team
    # DPS after shop 17 (AUC 0.29; lowest quartile 0.24–0.49 deaths, the rest 0.04–0.21), EHP of the weakest
    # player almost unrelated (AUC 0.47). DPS splits into a weapon part (AUC 0.39) and a stats part (0.40). Damage
    # stats weigh the constant STAT_W (·K_DPS/wvalue.K_DPS), defense the marginal EHP (surv). With the switch, from DM_FROM
    # the DM_KEYS keys weigh the team's marginal DPS: K_DPS·100·ΔDPS% (_team), like items with projectiles. cf shop() on
    # ref states (el/cf_wd.py, no propagation): disabled 100% consistent with 85976ab; dm changes 8.4–9.4% of decisions, purchases of
    # damage items on waves 1–5 6121 → 8836, weapons 23030 → 20631; fewer %dmg (peaceful_bee, gummy_berserker,
    # injection, head_injury), more flat damage and AS (insanity, defective_steroids, claw_tree). dm10: 1.7% on 6–10.
    # Enabled by default since 7.11 (user's consent ); DMG_MARG=0 returns to STAT_W pricing. cf: default = 833ff10
    # with DMG_MARG 100%, DMG_MARG=0 = 85976ab 100% (481 292 states).
    DMG_MARG, DM_FROM = True, 1
    # Extension: DM_K multiplies the marginal DPS
    # in DMG_MARG; DM_TK: for items with text_key effects (conditional, end of wave, per level etc.) the DM_KEYS weights
    # in the dictionary w, from which textkey.TEXT_KEY_SCORE is computed, also come from the team's marginal DPS per 1 point (instead of STAT_W).
    # Upgrades are computed via _score, so DMG_MARG works in them from the start.
    DM_K, DM_TK = 1.0, False
    # CHAR_GAINS: the game computes stat = sum of effects × gain
    # multiplier (run_data.gd get_stat_gain, the character's gain_<stat> effects, Ranger max HP 0.75, ranged 1.5), and _score
    # took raw item values. With the switch, ordinary stat_ effects are multiplied by inv["gains"] (the bridge has no such
    # field yet, the version from 4d50b64 was reverted after check 73; without the field nothing changes).
    CHAR_GAINS = False
    # SURV_LATE: in ref the death on 18 follows from team DPS after shop 17 (AUC 0.29), EHP of the weakest
    # player 0.47; the DPS gap of the losers grows from wave 6 by about 1% per wave, and 42% of gold goes to items without DPS in L and S
    #. From wave SL_FROM the pricing of defense (surv: max HP, armor, dodge, regeneration, lifesteal; also set defense when
    # swapping weapons) weighs K_SURV · SL_K; unchanged before SL_FROM (deaths on 10–15 are defense, solo d6_kn/survp).
    # SL_CUT_ONLY: on 18 at the same team DPS max HP (AUC 0.41) and lifesteal
    # (0.44), armor, dodge, speed 0.49–0.51 work; with the switch SL_K applies only to SL_KEYS (armor, dodge, regeneration),
    # max HP and lifesteal weigh the full K_SURV (surv separately for both parts, apart from disabling, the sum approximates the joint value).
    SURV_LATE, SL_FROM, SL_K = False, 10, 0.5
    SL_CUT_ONLY, SL_KEYS = False, ("stat_armor", "stat_dodge", "stat_hp_regeneration")

    def _ks(self, inv):
        if self.SURV_LATE and inv.get("wave", 1) >= self.SL_FROM:
            return self.K_SURV * self.SL_K
        return self.K_SURV

    def _sv(self, E, inv):
        ks = self._ks(inv)
        if not self.SL_CUT_ONLY or ks == self.K_SURV:
            return surv.surv_value(E, inv, ks)
        cut = [e for e in E if e[0] in self.SL_KEYS]
        keep = [e for e in E if e[0] not in self.SL_KEYS]
        return (surv.surv_value(cut, inv, ks) if cut else 0.0) + (surv.surv_value(keep, inv, self.K_SURV) if keep else 0.0)
    DM_KEYS =("stat_percent_damage", "stat_attack_speed", "stat_melee_damage", "stat_ranged_damage",
               "stat_elemental_damage", "stat_crit_chance")

    def item_box(self, m):
        self._seen([m["item"]])
        return super().item_box(m)

    # Item purchase threshold: median of the best v in a fresh offer
    # nf_shop by shop wave; below the threshold reroll or leave as in HeurShop. A weapon has no threshold (v >= 1.5).
    def _item_floor(self, wave):
        return 0.5 if wave <= 5 else 0.3 if wave <= 12 else 0.15 if wave <= 18 else 0.0

    @staticmethod
    def _weapon_v(it, own, kind):
        v = 3.0 if it.get("weapon_id") in own else (1.5 if it.get("type") == kind else 0.0)
        return v + 0.2 * it.get("tier", 0)

    # WEAP_DPS: _weapon_v gives every weapon of a new family of the same type 1.5 regardless
    # of damage, so on waves 1-8 the slots are taken by weak fillers (spiky_shield 0.43 DPS·hits of the knife,
    # sharp_tooth 0.33, hand 0.14) and stay until the end (sale 0). Melee families on wave 15: relative DPS vs the difference
    # in the loss on 16-19 in the strata of spending and tiers, Spearman −0.50 on 34 families (< 0.6: +0.032, ≥ 0.6: −0.018).
    # With WEAP_DPS the v of a weapon outside those owned is multiplied by min(1, r / WD_R), r = DPS·hits of the weapon being bought / mean
    # DPS·hits of those owned (wvalue at current stats). The same weapon (merge) unchanged. Disabled by default.
    # cf shop() on ref states (no propagation): WD_R 0.8 / 1.2 / 2.0 changes 1.6 / 2.8 / 4.0% of decisions on waves 1-5,
    # purchases of weak families (spiky_shield, sharp_tooth, hand, lute, stick, screwdriver) 3522 → 3049 / 2907 / 2837.
    WEAP_DPS, WD_R = False, 1.2
    # TEACH: in shop() self.teach = v of offers (None for unrated), threshold floor, item_v,
    # rerolls; run.py --dump-teacher. Recording only, decisions unchanged.
    TEACH = False
    # FAM_COH: those who died on 16 spend like the living (dps 28/27%, defense 18/18%), but have a knife
    # in 41% of slots vs 46% and a T1 weapon in 11% vs 5%: every weapon of a new family of the same type gets 1.5 in _weapon_v
    # and takes a free slot. From FC_FROM a weapon of a new family (weapon_id outside the hands) with at least FC_MAXF families
    # in hand gets v · FC_K (0 = does not buy). cf with propagation on c3 (cfp.py ), DPS after shop 15: MAXF 2 +5.0%
    # (those who died on 16 +9.3%), MAXF 1 +4.3%, MAXF 3 +2.0%. WEAP_COH (716c613) cuts out a weapon of another type (melee/ranged),
    # FAM_COH every new family, also of the same type.
    # Enabled by default since 9.11 (EVAL fc vs fin c4 98 pairs 71/54, p 0.024, Δ20 +0.44; c3 179 pairs 153/138,
    # p 0.053, Δ20 +0.20; c2 100 pairs 81/79, Δ20 −0.05); FAM_COH=0 returns to the state before the change.
    # Works only in co-op (team_n >= 2, set by run.py as with RR_KEEP); solo unchanged.
    FAM_COH, FC_FROM, FC_MAXF, FC_K = True, 1, 2, 0.0
    # FAMILY_FOCUS: the number of weapon families the helper holds at wave 10 correlates with an earlier death (r -0.23
    # with 2 players, -0.12 with 4), and human players usually collect one family from the start. FAM_COH does not act
    # in the swap (_swap), so a third family came in by selling and buying a higher tier. From FF_FROM: a swap is
    # dropped when the hands then hold more families than max(FF_MAXF, before the swap); a weapon of the dominant family
    # (most pieces, tie: sum of tiers) gets v + FF_B; a weapon of a new family with fewer than FC_MAXF families v * FF_NEW.
    # Only in co-op (team_n >= 2). On by default for the helper only (FF_HUMAN 0): 2 and 4 players, 400 pairs against the
    # helper without it, wins 188/166, last wave without the cap +0.81 +- 0.32, waves capped at 20 +0.35 +- 0.17.
    FAMILY_FOCUS, FF_FROM, FF_MAXF, FF_B, FF_NEW = True, 5, 2, 1.0, 0.5
    # FF_HUMAN 0: FAMILY_FOCUS only in the helper shop; the stand-in for the human player (HumanShop, used in the test
    # series) buys as before (with it the series lost through a stand-in with a ranged weapon; in the game humans buy).
    FF_HUMAN, _STANDIN = 0.0, False

    def _ff_on(self):
        return self.FAMILY_FOCUS and getattr(self, "team_n", 0) >= 2 and (self.FF_HUMAN or not self._STANDIN)

    @staticmethod
    def _dom_family(ws):
        c = {}
        for w in ws:
            k = w.get("weapon_id")
            n, t = c.get(k, (0, 0))
            c[k] = (n + 1, t + (w.get("tier") or 0))
        return max(c, key=c.get) if c else None

    def _wrel(self, it, inv):
        ws, st, lvl, wave = inv["weapons"], inv["stats"], inv.get("level", 0), inv.get("wave", 1)
        nw = len(ws) + 1
        own = [wvalue.weapon_dps(w, st, lvl, nw) * wvalue._hits(w, wave) for w in ws]
        ref = sum(own) / len(own) if own else 0.0
        if ref <= 0:
            return 1.0
        return wvalue.weapon_dps(it, st, lvl, nw) * wvalue._hits(it, wave) / ref

    # Shop without a weapon (release 4 smoke test: well_rounded in CPU mode has no starting weapon, the helper bought
    # items in the first shop and entered wave 2 without a weapon). With 0 weapons, first the best-priced weapon the
    # player can afford; without one in the offer, reroll when NOWEAP_MIN gold for a weapon remains after it (the cheapest weapons
    # of wave 1 cost 10–14), at most NOWEAP_REROLLS times per wave shop; then the ordinary rule. In the series a weapon is
    # always present (coop2_hcs_ep: 0 of 122 026 shops without a weapon), so decisions there are the same as without this path.
    NOWEAP_MIN, NOWEAP_REROLLS = 15, 8

    def _no_weapon(self, m, inv, gold, kind):
        best, best_v = None, -1.0
        for i, it in enumerate(m["items"]):
            if (it["active"] and it["category"] == "weapon" and it["price"] <= gold and it.get("can_buy", False)):
                v = self._weapon_v(it, set(), kind)
                if v > best_v:
                    best, best_v = i, v
        if best is not None:
            self.bought += 1
            return {"action": "buy", "slot": best}
        if not hasattr(self, "noweap"):
            self.noweap = collections.Counter()
        if self.noweap[inv["wave"]] < self.NOWEAP_REROLLS and (inv["gold"] if m.get("hp_shop") else gold) >= m["reroll_price"] + self.NOWEAP_MIN:
            self.noweap[inv["wave"]] += 1
            return {"action": "reroll"}
        return None

    # MECA_PICK: a meca weapon offer has two stats to choose from in effects (bridge: "options"), and the game gives
    # only one. The offer pricing counts the effects without both options plus the better one from _score; purchase of such an offer goes with the "effect"
    # of that option (previously always 0, and the pricing summed both).
    MECA_PICK = True

    # Shop allies (bridge --bridge-shop-allies): a shop message with "allies" (the other co-op players). RISKY items
    # strengthen the next wave for everybody (celery: enemy HP, scarf, peacock, bait: more enemies); with an ally starting
    # the wave at 1 HP (Weird Ghost, hp_start_next_wave <= 0) or losing HP every second (Blood Donation, Bloody Hand) they
    # are banned. Before the humans press Go their purchases are unknown: the policy buys the rest, and when its remaining
    # purchase is RISKY it answers "wait" (the bridge asks again every 0.5 s), at most WAIT_MAX s from the first wait in
    # the shop of the wave. After the limit (60 s) the CPU gives up the RISKY items in this shop and buys the rest or
    # nothing; up to v1.2.11 it bought them after 20 s without knowing what the humans bought. Own ghost
    # (hp_start_next_wave <= 0 for the CPU): no Bloody Hand or Blood Donation (heur2 does
    # not buy them anyway, RLShop gets a mask). Without the "allies" field (series) the decisions are unchanged.
    RISKY = frozenset({"item_celery_tea", "item_scarf", "item_peacock", "item_bait"})
    OWN_GHOST_BAN = frozenset({"item_bloody_hand", "item_blood_donation"})
    WAIT_MAX = 60.0
    _hide = frozenset()

    def shop(self, m):
        if m.get("allies") is None:
            return self._shop_one(m)
        return self._allies_shop(m)

    def _sa_state(self):
        # policy state before a "wait" answer (wait questions use no step, reroll or lock limits); model weights (W)
        # and modules are not copied
        import copy
        return {k: (v if k == "W" or not isinstance(v, (dict, list, set, collections.Counter)) else copy.deepcopy(v))
                for k, v in self.__dict__.items()}

    def _sa_try(self, m, hide):
        self._hide = frozenset(hide)
        try:
            return self._shop_one(m)
        finally:
            self._hide = frozenset()

    def _allies_shop(self, m):
        al, inv = m["allies"], m["inv"]
        if getattr(self, "_sa_wave", None) != inv["wave"]:
            self._sa_wave, self._sa_t0, self._sa_done = inv["wave"], None, False
        ban = any(a.get("hp_start_next_wave", 100) <= 0 or a.get("lose_hp_per_second", 0) > 0 for a in al)
        ready = all(a.get("ready") for a in al if not a.get("cpu"))
        waited = 0.0 if self._sa_t0 is None else time.monotonic() - self._sa_t0
        timeout = not ban and not ready and waited >= self.WAIT_MAX
        settled = ban or ready or timeout
        own = self.OWN_GHOST_BAN if inv.get("effects", {}).get("hp_start_next_wave", 100) <= 0 else frozenset()
        if settled:
            r = self._sa_try(m, own | self.RISKY if ban or timeout else own)
        else:
            st = self._sa_state()
            r = self._sa_try(m, own | self.RISKY)
            if r.get("action") in ("go", "reroll"):
                st2 = self._sa_state()
                r2 = self._sa_try(m, own)
                sl = r2.get("slot")
                if (r2.get("action") == "buy" and isinstance(sl, int) and 0 <= sl < len(m["items"])
                        and m["items"][sl].get("id") in self.RISKY):
                    self.__dict__.clear()
                    self.__dict__.update(st)
                    if self._sa_t0 is None:
                        self._sa_t0 = time.monotonic()
                    return {"action": "wait"}
                self.__dict__.clear()
                self.__dict__.update(st2)
        if self._sa_t0 is not None and not self._sa_done:
            self._sa_done = True
            if not hasattr(self, "wait_log"):
                self.wait_log = []
            self.wait_log.append({"wave": inv["wave"], "s": round(waited, 1),
                                  "end": "ban" if ban else "ready" if ready else "timeout"})
        return r

    def _shop_one(self, m):
        picks = None
        if self.MECA_PICK and any(it.get("options") for it in m["items"]):
            m, picks = self._meca_opts(m)
        r = self._shop_core(m)
        if picks and r.get("action") == "buy" and picks.get(r.get("slot")) is not None:
            r = dict(r, effect=picks[r["slot"]])
            if not hasattr(self, "meca_buys"):
                self.meca_buys = []
            it = m["items"][r["slot"]]
            self.meca_buys.append((m["inv"]["wave"], it.get("id"), [k for k, _ in it["options"]], r["effect"]))
        return r

    def _meca_opts(self, m):
        inv, items, picks = m["inv"], [], {}
        for i, it in enumerate(m["items"]):
            opts = it.get("options")
            if not opts or len(opts) != 2:
                items.append(it)
                continue
            sc = [self._score({"effects": [[k, v, ""]], "category": "item"}, inv) for k, v in opts]
            e = 0 if sc[0] >= sc[1] else 1
            rest = list(it.get("effects") or [])
            for k, v in opts:
                for j, ef in enumerate(rest):
                    if ef[0] == k and abs((ef[1] or 0) - v) < 1e-6:
                        del rest[j]
                        break
            items.append(dict(it, effects=rest + [[opts[e][0], opts[e][1], ""]]))
            picks[i] = e
        return dict(m, items=items), picks

    def _shop_core(self, m):
        self._seen(m["items"])
        self.teach = {"mode": "pending" if getattr(self, "pending", None) is not None else "noweap"} if self.TEACH else None
        inv = m["inv"]
        if self.rerolls_wave != inv["wave"]:
            self.rerolls_wave, self.rerolls, self.bought = inv["wave"], 0, 0
        if not hasattr(self, "cut"):
            self.cut = [0] * 20
        mc = self._meca(m, inv) if self.MECA_SPEND else None
        if mc is not None:
            return mc
        gold = inv["gold"]
        # Demon (hp_shop, run_data.gd get_player_currency/remove_currency): items and weapons cost max HP
        # (price ceil(gold/20), shop_item.gd _to_shop_currency), reroll with gold, and half of the gold after the wave converts to max HP 13:1
        # (demon_effect_1). Prices and currency in gold equivalent (× HP_SHOP_K), reroll paid with gold, no weapon swap (gold from
        # selling does not pay in this shop); an item must be worth more than the max HP it costs.
        hk = self.HP_SHOP_K if m.get("hp_shop") else 0
        if hk:
            m = dict(m, items=[dict(it, price=it["price"] * hk) for it in m["items"]])
            gold = max(0, int(m.get("currency", 0)) - self.HP_SHOP_MIN) * hk
        own = {w["weapon_id"] for w in inv["weapons"]}
        kind = weapon_kind(inv)
        floor = self._item_floor(inv["wave"])
        # h2tier: after discard the shop asks again; buys the weapon planned at the swap before anything else
        pend, self.pending = getattr(self, "pending", None), None
        if pend is not None:
            for i, it in enumerate(m["items"]):
                if it["active"] and it.get("id") == pend and it["price"] <= gold and it.get("can_buy", False):
                    self.bought += 1
                    return {"action": "buy", "slot": i}
        if not inv["weapons"]:
            nw = self._no_weapon(m, inv, gold, kind)
            if nw is not None:
                return nw
        vals = [None] * len(m["items"]) if self.TEACH else None
        best, best_v, raw, raw_v = None, 0.0, None, 0.0
        item_v = 0.0
        for i, it in enumerate(m["items"]):
            if not it["active"] or it["price"] > gold:
                continue
            if it["category"] == "weapon":
                if not it.get("can_buy", False):
                    continue
                v = self._weapon_v(it, own, kind)
                if self.WEAP_DPS and inv["weapons"] and it.get("weapon_id") not in own:
                    v *= min(1.0, self._wrel(it, inv) / self.WD_R)
                if (self.FAM_COH and getattr(self, "team_n", 0) >= 2 and inv["wave"] >= self.FC_FROM and it.get("weapon_id") not in own
                        and len(own) >= self.FC_MAXF):
                    v *= self.FC_K
                if self._ff_on() and inv["wave"] >= self.FF_FROM and inv["weapons"]:
                    if it.get("weapon_id") == self._dom_family(inv["weapons"]):
                        v += self.FF_B
                    elif it.get("weapon_id") not in own:
                        v *= self.FF_NEW
            elif hk:
                v = (self._score(it, inv) - self._sv([["stat_max_hp", it["price"] / hk, ""]], inv)) / max(it["price"], 1) * 10.0
            else:
                v = self._score(it, inv) / max(it["price"], 1) * 10.0
            if vals is not None:
                vals[i] = round(v, 4)
            if v > raw_v:
                raw, raw_v = i, v
            if it["category"] != "weapon" and v < floor:
                continue
            if it["category"] != "weapon":
                item_v = max(item_v, v)
            if v > best_v:
                best, best_v = i, v
        if self.TEACH:
            self.teach = {"mode": "rule", "v": vals, "floor": floor, "item_v": round(item_v, 4), "rerolls": self.rerolls,
                          "reroll_price": m.get("reroll_price")}
        if raw is not None and raw != best and m["items"][raw]["category"] != "weapon":
            self.cut[min(max(inv["wave"], 1), 20) - 1] += 1
        if not hk and (best is None or m["items"][best]["category"] != "weapon"):
            sw = self._swap(m, inv, item_v)
            if sw is not None:
                self.pending = sw[1]
                self.swaps.append((inv["wave"], inv["weapons"][sw[0]].get("id"), sw[1], inv["weapons"][sw[0]].get("sell", 0)))
                return {"action": "discard", "weapon": sw[0]}
        if best is not None and best_v > 0.0:
            self.bought += 1
            return {"action": "buy", "slot": best}
        if self.rerolls < self.MAX_REROLLS and (inv["gold"] if hk else gold) >= m["reroll_price"] + max(30, 0 if hk else self._rr_keep(m)):
            self.rerolls += 1
            return {"action": "reroll"}
        if self.LOCK2 and not hk:
            lk = self._lock2(m, inv, own, kind)
            if lk is not None:
                return lk
        return {"action": "go"}

    # Meca parts 1.2.0.1: the bridge provides inv.meca_parts and for a weapon meca_ok/meca_cost
    # (item_popup.gd can_meca_upgrade, cost meca_rank + 1). Explicit rule: in every shop, while parts ≥ cost,
    # upgrade the weapon with the lowest cost, tie: higher tier, then larger dmg_last_wave. The bridge answers meca_offer
    # with two random stats; the choice via _score (the same pricing as items). The first weapon upgrade
    # also gives +1 stat_evolution (dlc_2_data.gd meca_item). Without the bridge fields (old build) nothing changes.
    MECA_SPEND, MECA_MAX = True, 8

    def _meca(self, m, inv):
        off = m.get("meca_offer")
        if off is not None:
            opts = off.get("options") or []
            sc = [self._score({"effects": [[k, v, ""]], "category": "item"}, inv) for k, v in opts]
            e = max(range(len(sc)), key=lambda i: sc[i]) if sc else 0
            if not hasattr(self, "meca_log"):
                self.meca_log = []
            self.meca_log.append((inv["wave"], off.get("weapon"), [k for k, _ in opts], e))
            return {"action": "meca_pick", "effect": e}
        parts = inv.get("meca_parts") or 0
        # safeguard: the game rejects the upgrade (a condition outside the state), and the parts in inv do not change
        if getattr(self, "meca_wave", None) != inv["wave"]:
            self.meca_wave, self.meca_n = inv["wave"], 0
        if self.meca_n >= self.MECA_MAX:
            return None
        ok = [(w["meca_cost"], -w.get("tier", 0), -(w.get("dmg_last_wave") or 0), k)
              for k, w in enumerate(inv["weapons"]) if w.get("meca_ok") and w.get("meca_cost", 99) <= parts]
        if not ok:
            return None
        self.meca_n += 1
        return {"action": "meca", "weapon": min(ok)[3]}

    # LOCK2 (user's idea): before leaving one extra reroll (also from the reserve of 30), purchases by the ordinary
    # rule, then lock up to LOCK_MAX items that lacked gold. The game carries locked items to the next
    # shop at the price of the lock wave and reroll does not touch them (shop_item.gd:244, base_shop.gd:117, fill_shop_items).
    # Order: weapon for the build (weapon_id as in hands, i.e. future merge; then a shared set with the most frequent
    # set in hands or the same type), then items with v >= threshold of wave w+1. Locked ones are bought by the ordinary path;
    # the lock drops after LOCK_WAVES shops or when the item stops fitting (weapon without can_buy, v below threshold).
    # RR_KEEP: after a reroll, in 95 of 100 shops nothing in the offer is affordable,
    # and rerolls without a later purchase in the wave burn 8.1–8.3% of income (waves 15–24: 40–47 gold per shop). Gold carries over
    # to the next wave (+20 at exit is about +18…+32 at the start of the next). With the switch, reroll (the reserve-30 rule
    # and the extra LOCK2) only when after it at least the price of the cheapest item of the current offer remains.
    # Enabled by default since 9.11, only in co-op (team_n >= 2, set by run.py from COOP_TEAM): rk vs fin, wins c2 80/79,
    # c3 81/79 (s101–200), c4 138/119 on 198 pairs s101–300 (p 0.038, Δ20 +0.27). Disabled or solo: decisions as without the patch.
    RR_KEEP = True
    # Demon currency (hp_shop): 1 max HP = 13 gold (gold-to-max-HP conversion after the wave, demon_effect_1), in the shop
    # at least HP_SHOP_MIN max HP remains.
    HP_SHOP_K, HP_SHOP_MIN = 13, 1

    def _rr_keep(self, m):
        if not (self.RR_KEEP and getattr(self, "team_n", 0) >= 2):
            return 0
        return min((it["price"] for it in m.get("items") or []), default=0)

    # UP_RR: reroll of a level-up offer. Bridge: "reroll_price" in the upgrade message, reply {"action": "reroll",
    # "pick": i} (pick, when the bridge refuses). Game (item_service.gd get_upgrades/get_upgrade_data/get_tier_from_wave):
    # 4 new options without the stats of the current offer, tier from level and luck (level 5 uncommon, 10/15/20 rare,
    # other multiples of 5 legendary), stat drawn from the tier pool. Gain: E[_score of the pick after the reroll] -
    # _score of the current pick (pick as in upgrade, with the tier multiplier; gain without it), values of 16 stats x 4
    # tiers computed once per decision, expectation from UP_RR_N draws with a fixed seed. Reroll when the gain >= UP_RR_K x
    # gold rate of the wave x price and UP_RR_RES gold stays after it; at most UP_RR_MAX per level-up, from wave UP_RR_FROM.
    # Gold rate: median _score/price of the last shop purchase of the wave of the helper in test series.
    # On by default only in co-op (team_n >= 2), K 8: series on 800 pairs (2, 3 and 4 players) against the helper
    # without it, wins +177/-129 (p 0.008), waves capped at 20 +0.32 (p 0.041), uncapped +0.57; HumanShop never rerolls.
    UP_RR, UP_RR_FROM, UP_RR_MAX, UP_RR_RES, UP_RR_K, UP_RR_N = True, 5, 1, 30, 8.0, 400
    UP_RR_VPG = ((4, 0.164), (9, 0.0745), (14, 0.0456), (19, 0.0387), (24, 0.0165), (29, 0.0126), (999, 0.0054))
    UP_TIERS = ((0, 1.0, 0.0, 1.0), (0, 0.0, 0.06, 0.6), (2, 0.0, 0.02, 0.25), (6, 0.0, 0.0023, 0.08))
    UP_TAB = {"armor": (1, 2, 3, 4), "attack_speed": (5, 10, 15, 20), "crit_chance": (3, 5, 7, 9), "dodge": (3, 6, 9, 12),
              "elemental_damage": (1, 2, 3, 4), "engineering": (2, 3, 4, 5), "harvesting": (5, 8, 10, 12),
              "hp_regeneration": (2, 3, 4, 5), "lifesteal": (1, 2, 3, 4), "luck": (5, 10, 15, 20), "max_hp": (3, 6, 9, 12),
              "melee_damage": (2, 4, 6, 8), "percent_damage": (5, 8, 12, 16), "range": (15, 30, 45, 60),
              "ranged_damage": (1, 2, 3, 4), "speed": (3, 6, 9, 12)}

    def _up_tier_p(self, level, luck):
        if level == 5:
            return (0.0, 1.0, 0.0, 0.0)
        if level in (10, 15, 20):
            return (0.0, 0.0, 1.0, 0.0)
        if level % 5 == 0:
            return (0.0, 0.0, 0.0, 1.0)
        c = []
        for mw, base, bonus, mx in self.UP_TIERS:
            wb = max(0.0, (level - 1 - mw) * bonus)
            c.append(min(base + (wb * (1 + luck) if luck >= 0 else wb / (1 + abs(luck))), mx))
        p = [0.0] * 4
        for i in range(3, -1, -1):
            p[i] = max(0.0, c[i] - max(c[i + 1:], default=0.0)) if i else 0.0
        p[0] = max(0.0, 1.0 - sum(p[1:]))
        return tuple(p)

    def _up_opt(self, stat, t):
        v = self.UP_TAB[stat][t]
        return {"category": "item", "effects": [["stat_" + stat, v, ""]], "id": f"upgrade_{stat}_{t + 1}", "max_nb": -1,
                "tags": [], "tier": t, "value": 1,
                "effects_detail": [{"class": "effect", "key": "stat_" + stat, "text": "", "value": v}]}

    def _up_rr_gain(self, m):
        """(gain, _score of the current pick) of a level-up reroll in _score units."""
        inv = m["inv"]
        sc = [self._score(o, inv) for o in m["options"]]
        cur = max(range(len(sc)), key=lambda i: sc[i] * (1 + m["options"][i].get("tier", 0)))
        old = {o["id"].replace("upgrade_", "").rsplit("_", 1)[0] for o in m["options"]}
        pool = [s for s in self.UP_TAB if s not in old]
        if len(pool) < 4:
            return 0.0, sc[cur]
        val = {(s, t): self._score(self._up_opt(s, t), inv) for s in pool for t in range(4)}
        level = m.get("level", inv.get("level", 1))
        p = self._up_tier_p(level, inv["stats"].get("stat_luck", 0) / 100.0)
        rng = random.Random(level * 7919 + inv["wave"])
        tot = 0.0
        for _ in range(self.UP_RR_N):
            best = None
            for s in rng.sample(pool, 4):
                t = rng.choices(range(4), p)[0]
                k = val[(s, t)] * (1 + t)
                if best is None or k > best[0]:
                    best = (k, val[(s, t)])
            tot += best[1]
        return tot / self.UP_RR_N - sc[cur], sc[cur]

    def _up_rr(self, m):
        """True when the level-up offer should be rerolled."""
        inv = m["inv"]; rp = m.get("reroll_price")
        if (not self.UP_RR or rp is None or getattr(self, "team_n", 0) < 2 or inv["wave"] < self.UP_RR_FROM
                or len(m["options"]) < 2):
            return False
        key = (inv["wave"], m.get("level", inv.get("level")))
        if key != getattr(self, "_uprr_key", None):
            self._uprr_key, self._uprr_n = key, 0
        if self._uprr_n >= self.UP_RR_MAX or inv["gold"] < rp + self.UP_RR_RES:
            return False
        vpg = next(v for w, v in self.UP_RR_VPG if inv["wave"] <= w)
        if self._up_rr_gain(m)[0] < self.UP_RR_K * vpg * rp:
            return False
        self._uprr_n += 1
        return True

    def upgrade(self, m):
        r = super().upgrade(m)
        if self._up_rr(m):
            r = dict(r, action="reroll")
        return r

    LOCK2 = True
    LOCK_MAX = 2
    LOCK_WAVES = 2

    def _lock_rank(self, it, inv, own, kind):
        """0 = do not lock; weapon 3/2/1 (id in hands / set / type), item 0 < v/(1+v) < 1."""
        if it["category"] == "weapon":
            if not it.get("can_buy", False):
                return 0.0
            if it.get("weapon_id") in own:
                return 3.0
            sets = collections.Counter(s for w in inv["weapons"] for s in (w.get("sets") or []))
            top = sets.most_common(1)[0][0] if sets else None
            if top is not None and top in (it.get("sets") or []):
                return 2.0
            return 1.0 if it.get("type") == kind else 0.0
        v = self._score(it, inv) / max(it["price"], 1) * 10.0
        return v / (1.0 + v) if v >= self._item_floor(inv["wave"] + 1) and v > 0.0 else 0.0

    def _lock2(self, m, inv, own, kind):
        if not hasattr(self, "lock_log"):
            self.lock_log, self.lock_wave, self.extra = [], {}, {}
        wave, gold, items = inv["wave"], inv["gold"], m["items"]
        held = [i for i, it in enumerate(items) if it["active"] and it.get("locked")]
        # Lock age only for items still locked: after a purchase the id stayed in lock_wave and the same weapon from a new
        # offer immediately got an unlock (age >= LOCK_WAVES) and a lock again (L-U-L, flickering padlock in the native game).
        live = {items[i]["id"] for i in held}
        for k in [k for k in self.lock_wave if k not in live]:
            del self.lock_wave[k]
        for i in held:
            age = wave - self.lock_wave.get(items[i]["id"], wave)
            rank_i = self._lock_rank(items[i], inv, own, kind)
            no_reroll = wave in self.extra or gold < m["reroll_price"]
            if age >= self.LOCK_WAVES and rank_i > 0.0 and no_reroll and len(held) - 1 < self.LOCK_MAX:
                # An expired lock would return right away (there will be no extra reroll of the wave, the item is still the best):
                # without U-L, only a new age.
                cand = [(self._lock_rank(it, inv, own, kind), j) for j, it in enumerate(items)
                        if it["active"] and (j == i or not it.get("locked")) and it["price"] > gold]
                cand = [c for c in cand if c[0] > 0.0]
                if cand and max(cand)[1] == i:
                    self.lock_wave[items[i]["id"]] = wave
                    continue
            if age >= self.LOCK_WAVES or rank_i <= 0.0:
                self.lock_log.append((wave, items[i]["id"], "unlock"))
                self.lock_wave.pop(items[i]["id"], None)
                return {"action": "lock", "slot": i}
        if wave not in self.extra:
            # extra reroll once per shop; reroll does nothing when all items are locked (base_shop.gd:409)
            if gold >= m["reroll_price"] + self._rr_keep(m) and len(held) < len(items):
                self.extra[wave] = (gold, m["reroll_price"])
                return {"action": "reroll"}
            self.extra[wave] = None
        if len(held) >= self.LOCK_MAX:
            return None
        cand = [(self._lock_rank(it, inv, own, kind), i) for i, it in enumerate(items)
                if it["active"] and not it.get("locked") and it["price"] > gold]
        cand = [c for c in cand if c[0] > 0.0]
        if not cand:
            return None
        _, i = max(cand)
        self.lock_log.append((wave, items[i]["id"], "lock"))
        self.lock_wave.setdefault(items[i]["id"], wave)
        return {"action": "lock", "slot": i}

    # h2tier (47, d6_bc: a weapon of a higher tier than all of ours on waves 4-6 gives ΔDPS 19% at v 2.6 after selling
    # the weakest, and heur2 without selling does not buy it from wave 7). With full slots and a weapon that can be neither
    # added nor merged (can_buy false): swap the weakest weapon (DPS·hits) when
    # v = K_DPS·100·ΔDPS%/(price - sale)·10 >= max(SWAP_MIN_V, best item v above the threshold).
    # Any weapon type (SWAP_ANY_TYPE above 20). Sale: inv.weapons[k].sell (bridge 530962f).
    SWAP_MIN_V = 1.0
    SWAP_ANY_TYPE = 99  # without a type restriction; a weapon outside the build loses through lack of scaling in ΔDPS
    SWAP_TIER_UP = True   # the weapon being bought must have a higher tier than the one being sold (no side swaps)
    SWAP_DEF = True       # defense from the swap (sets, weapon stats) via surv_value; False = ΔDPS alone as in h2tier

    def _swap(self, m, inv, item_v):
        if not hasattr(self, "swaps"):
            self.swaps = []
        ws = inv["weapons"]
        if len(ws) < wvalue.MAX_SLOTS or inv.get("effects", {}).get("lock_current_weapons"):
            return None
        st, lvl, wave = inv["stats"], inv.get("level", 0), inv.get("wave", 1)
        kind = weapon_kind(inv)
        # team DPS as in _team (with piercing and bounces from items) and with scaling from items
        bonus = self._bonus(inv)
        ws_s = self._wscal(inv, ws)
        base = self._team(dict(inv, weapons=ws_s), st, bonus)
        one = [wvalue.weapon_dps(w, st, lvl, len(ws)) * wvalue._hits(w, wave) for w in ws_s]
        j = min(range(len(ws)), key=one.__getitem__)
        sell = ws[j].get("sell", 0)
        best, bv = None, 0.0
        # tier 4 (legendary): threshold = item basket (best item v, at least the wave threshold), because at a price
        # of about 320 v per gold is about 0.4, and ΔDPS per 100 gold is like the heur2 purchase basket (4.6 vs 5.2, d6_bc)
        need = {3: max(self._item_floor(wave), item_v)}
        for it in m["items"]:
            if not it["active"] or it["category"] != "weapon" or it.get("can_buy", False):
                continue
            if it["price"] > inv["gold"] + sell or (wave > self.SWAP_ANY_TYPE and it.get("type") != kind):
                continue
            if self.SWAP_TIER_UP and it.get("tier", 0) <= ws[j].get("tier", 0):
                continue
            new = ws[:j] + [it] + ws[j + 1:]
            if (self._ff_on() and wave >= self.FF_FROM
                    and len({w.get("weapon_id") for w in new}) > max(self.FF_MAXF, len({w.get("weapon_id") for w in ws}))):
                continue
            st_new = wvalue._stats_after(st, ws, new)
            after = self._team(dict(inv, weapons=self._wscal(inv, new)), st_new, bonus)
            # Defense from the swap: _stats_after recomputes sets and the weapon's own stats, but _team
            # sees only damage; max HP, armor, dodge, regeneration and lifesteal go through surv_value (the same
            # scale as K_DPS·100·ΔDPS%). On d6_bc a defensive set change in 48.7% of candidates, |surv| about 27% of |ΔDPS|.
            sv = 0.0
            if self.SWAP_DEF:
                dfx = [[k, st_new.get(k, 0) - st.get(k, 0), ""] for k in surv.SURV_KEYS if st_new.get(k, 0) != st.get(k, 0)]
                if dfx:
                    sv = self._sv(dfx, dict(inv, weapons=new))
            v = (self.K_DPS * 100 * (after - base) / max(base, 1e-6) + sv) / max(it["price"] - sell, 1) * 10.0
            if v >= need.get(it.get("tier", 0), max(self.SWAP_MIN_V, item_v)) and v > bv:
                best, bv = it["id"], v
        return (j, best) if best is not None else None

    def _wscal(self, inv, ws):
        """Weapons with extra scaling from owned items: EFFECT_WEAPON_SCALING_STATS (Nail +20% engineering,
        Frozen Heart +10% elementals) is added to the scaling_stats of every weapon (weapon_service.gd:620)."""
        add = [(key, val / 100.0) for iid in inv.get("items", []) for key, val, tk in self.fx.get(iid, [])
               if tk == "EFFECT_WEAPON_SCALING_STATS"]
        if not add:
            return ws
        out = []
        for w in ws:
            b = dict(w.get("base") or {})
            sc = [list(x) for x in (b.get("scaling_stats") or [])]
            for key, c in add:
                e = next((x for x in sc if x[0] == key), None)
                if e:
                    e[1] += c
                else:
                    sc.append([key, c])
            b["scaling_stats"] = sc
            out.append(dict(w, base=b))
        return out

    def _proj_mult(self, w, bonus, wave):
        b = w["base"]
        g = 0 if wave <= 5 else 1 if wave <= 12 else 2
        q = self.Q.get(w.get("weapon_id"), (0.3, 0.3, 0.3))[g]
        pc = b.get("piercing", 0) + int(bonus["piercing"])
        red = min(1.0, max(0.0, b.get("piercing_dmg_reduction", 0.5) - bonus["piercing_damage"] / 100))
        bo = b.get("bounce", 0) + int(bonus["bounce"]) if b.get("can_bounce", True) else 0
        bred = min(1.0, max(0.0, b.get("bounce_dmg_reduction", 0.5) - bonus["bounce_damage"] / 100))
        m, d = 1.0, 1.0
        for _ in range(bo):
            d *= 1 - bred
            m += d * self.ANY2[g]
        for k in range(1, pc + 1):
            m += d * (1 - red) ** k * q ** k
        return m

    def _team(self, inv, st, bonus):
        ws, lvl, wave = inv["weapons"], inv.get("level", 0), inv.get("wave", 1)
        tot = 0.0
        for w in ws:
            if w.get("type") != "melee" and "piercing" in (w.get("base") or {}):
                h = self._proj_mult(w, bonus, wave)
            else:
                h = wvalue._hits(w, wave)
            tot += wvalue.weapon_dps(w, st, lvl, len(ws)) * h
        return tot

    def _lock_pen(self, E, inv):
        """LOCK_PRICE: K_DPS·100·relative team DPS gain from merging the current weapons up to LK_TIER, weighted by the rest of the game."""
        if not any(key == "lock_current_weapons" and val for key, val, _ in E):
            return 0.0
        ws, wave = inv.get("weapons") or [], inv.get("wave", 1)
        if not ws or inv.get("effects", {}).get("lock_current_weapons"):
            return 0.0
        frac = max(0.0, self.LK_END - wave) / max(self.LK_END - 1, 1)
        if frac <= 0.0:
            return 0.0
        st, lvl, bonus = inv["stats"], inv.get("level", 0), self._bonus(inv)
        base = gain = 0.0
        for w in ws:
            # weapon's share in team DPS as in _team
            if w.get("type") != "melee" and "piercing" in (w.get("base") or {}):
                h = self._proj_mult(w, bonus, wave)
            else:
                h = wvalue._hits(w, wave)
            d = wvalue.weapon_dps(w, st, lvl, len(ws)) * h
            m = 1.0
            for t in range(int(w.get("tier", 0)), int(self.LK_TIER)):
                m *= wvalue.TIER_UP.get(t, 1.5)
            base += d
            gain += (m - 1.0) * d
        return self.LK_K * self.K_DPS * 100 * gain / max(base, 1e-6) * frac

    def _min_cd_pen(self, E, inv):
        """MIN_CD: K_DPS·100·relative team DPS drop from the cooldown floor from an item effect (0 when absent)."""
        mc = max([val for key, val, _ in E if key == "minimum_weapon_cooldowns"] or [0])
        if not mc or not inv.get("weapons"):
            return 0.0
        held = max([val for iid in inv.get("items", []) for key, val, _ in self.fx.get(iid, [])
                    if key == "minimum_weapon_cooldowns"] or [0])
        if mc <= held:
            return 0.0
        bonus = self._bonus(inv)
        st = dict(inv["stats"]); st["stat_attack_speed"] = max(st.get("stat_attack_speed", 0), self.MCD_AS)
        base = self._team(inv, dict(st, _min_cd=held), bonus)
        after = self._team(inv, dict(st, _min_cd=mc), bonus)
        return self.K_DPS * 100 * (base - after) / max(base, 1e-6)

    def _bonus(self, inv, extra=()):
        b = {k: 0.0 for k in self.PROJ_KEYS}
        for iid in inv.get("items", []):
            for key, val, _ in self.fx.get(iid, []):
                if key in b:
                    b[key] += val
        for key, val, _ in extra:
            if key in b:
                b[key] += val
        return b

    # d6_val: effects that _score counted as 0 (gold, healing, hit block, damage against Boss, per-wave stats).
    # Gold from subsequent waves x VAL_G, protection as max HP equivalent in surv_value (risk wave from target_state).
    VAL = True

    def _val(self, E, inv):
        u = max(1, min(inv.get("wave", 1), 20)); fut = range(u + 1, 21); st = inv["stats"]
        gold = lambda per_wave: sum(per_wave(k) * VAL_G[k] for k in fut)
        kw = max(1, min(int(surv.target_state(st, u)[1]), 20))
        hp_eq = lambda dhp: self._sv([["stat_max_hp", dhp, ""]], inv) if dhp > 0 else 0.0
        v = 0.0
        for key, val, tk in E:
            if key == "gain_pct_gold_start_wave" and val > 0:        # Piggy Bank, main.gd:1430: +val% gold at the start of the wave
                v += gold(lambda k: VAL_GOLD_START[k] * val / 100.0)
            elif key == "items_price" and val < 0:                    # Coupon, item_service.gd:726: prices of items and weapons
                v += gold(lambda k: VAL_SPEND[k] * -val / 100.0)
            elif key == "item_box_gold":                              # Bag, main.gd:702: +val gold per crate
                v += gold(lambda k: VAL_CRATES[k] * val)
            elif key == "recycling_gains":                            # Recycling Machine, item_service.gd:766
                v += gold(lambda k: VAL_CRATES[k] * 0.25 * (k + 50 * (1 + 0.11 * k)) * val / 100.0)
            elif key == "free_rerolls":                               # Dangerous Bunny, base_shop.gd:49: first reroll of the wave
                v += gold(lambda k: val * (int(0.75 * k) + max(1, int(0.4 * k))))
            elif key == "gold_on_crit_kill":                          # Hunting Trophy, unit.gd:367: val% on +1 gold
                cc = min(1.0, statistics.mean([w.get("base", {}).get("crit_chance", 0.0) for w in inv["weapons"]] or [0.0])
                         + st.get("stat_crit_chance", 0) / 100.0)
                v += gold(lambda k: VAL_KILLS[k] * cc * val / 100.0)
            elif key == "heal_when_pickup_gold":                      # Cute Monkey, main.gd:849: val% on +1 HP with gold
                v += hp_eq(VAL_MATS[kw] * val / 100.0 / wave_duration(kw) * surv.T_WIN)
            elif key == "hit_protection":                             # Tardigrade, player.gd:305: blocks val hits per wave
                v += hp_eq(val * VAL_DMG[kw] * surv.armor_coef(st.get("stat_armor", 0)))
            elif key == "damage_against_bosses":                      # Silver Bullet, boss.gd:57: elites and the wave 20 boss are Boss
                v += self.K_DPS * val * sum(VAL_ELITE[k] for k in fut) / max(len(fut), 1)
            elif key == "gain_random_primary_stats_on_go_to_next_wave":  # Candy Bag, main.gd:260: val random stats per wave
                w = dict(STAT_W); w["stat_melee_damage" if weapon_kind(inv) == "melee" else "stat_ranged_damage"] = 1.5
                w.update({k: self._sv([[k, 1, ""]], inv) for k in surv.SURV_KEYS})
                v += val * sum(w.get(k, 0.0) for k in VAL_PRIMARY) / len(VAL_PRIMARY) * (len(fut) + 1) / 2.0
        return v

    def _score(self, it, inv):
        E = it.get("effects", [])
        if self.CHAR_GAINS and inv.get("gains"):
            g = inv["gains"]
            E = [[k, v * g[k] if k in g and (not tk or tk in self.SAME_MEANING) else v, tk] for k, v, tk in E]
            it = dict(it, effects=E)
        if self._hide and it.get("id") in self._hide:
            return -1000.0
        if self.NW_EARLY and it.get("id") in self.NW_EARLY_IDS and inv.get("wave", 1) + 1 <= self.NW_EARLY:
            return -1000.0
        for key, val, _ in E:
            if (key == "hp_start_next_wave" and val < 0) or (key == "lose_hp_per_second" and val > 0):
                return -1000.0
            if (self.EP_CELERY_BAN and key == "enemy_health" and _ == "effect_stat_next_wave"
                    and inv.get("wave", 1) >= self.EP_CELERY_BAN):
                return -1000.0
        w = dict(STAT_W)
        w["stat_melee_damage" if weapon_kind(inv) == "melee" else "stat_ranged_damage"] = 1.5
        w.update({k: self._sv([[k, 1, ""]], inv) for k in surv.SURV_KEYS})
        if self.d6:
            for k in self.DMG_KEYS:
                w[k] *= self.K_DPS / wvalue.K_DPS
            if inv.get("wave", 1) >= 5:
                w["stat_harvesting"] = 0.0
            # Movement speed: survival to 16 on entering 13
            # +0.027 per point of speed vs +0.015 per point of max HP; max HP in _score about 0.78 per point on waves 6-15,
            # so speed 0.78 · 0.027 / 0.015 = 1.4 (STAT_W 0.4). d6_sp (1.4 from the start): deaths on 16 12% vs 33%,
            # but on 10-15 45% vs 37%, because speed took damage; d6_sp2: 1.4 only from wave 12.
            if inv.get("wave", 1) >= self.SPEED_FROM:
                w["stat_speed"] = self.SPEED_CO_W if self.SPEED_CO else self.SPEED_W
        if (self.DMG_MARG and self.DM_TK and inv.get("wave", 1) >= self.DM_FROM and inv.get("weapons")
                and any(tk and tk not in self.SAME_MEANING for _, _, tk in E)):
            # DM_TK: DM_KEYS weights for text_key effects (textkey.TEXT_KEY_SCORE takes w) from marginal DPS per 1 point
            b4 = self._bonus(inv); base4 = self._team(inv, inv["stats"], b4)
            for k in self.DM_KEYS:
                st4 = dict(inv["stats"]); st4[k] = st4.get(k, 0) + 1
                w[k] = self.DM_K * self.K_DPS * 100 * (self._team(inv, st4, b4) - base4) / max(base4, 1e-6)
        proj = any(key in self.PROJ_KEYS for key, _, _ in E)
        s = 0.0
        if proj:
            st2 = dict(inv["stats"])
            for key, val, tk in E:
                if str(key).startswith("stat_") and (not tk or tk in self.SAME_MEANING):
                    st2[key] = st2.get(key, 0) + val
            base = self._team(inv, inv["stats"], self._bonus(inv))
            s += self.K_DPS * 100 * (self._team(inv, st2, self._bonus(inv, E)) - base) / max(base, 1e-6)
        dm = self.DMG_MARG and inv.get("wave", 1) >= self.DM_FROM and inv.get("weapons")
        if dm and not proj:
            st3 = dict(inv["stats"]); ch = False
            for key, val, tk in E:
                if key in self.DM_KEYS and (not tk or tk in self.SAME_MEANING):
                    st3[key] = st3.get(key, 0) + val; ch = True
            if ch:
                b = self._bonus(inv); base = self._team(inv, inv["stats"], b)
                s += self.DM_K * self.K_DPS * 100 * (self._team(inv, st3, b) - base) / max(base, 1e-6)
        for key, val, tk in E:
            if proj and key in self.PROJ_KEYS + ("stat_percent_damage",):
                continue
            if dm and key in self.DM_KEYS and (not tk or tk in self.SAME_MEANING):
                continue
            if self.ENEMY_PRICE or self.EP_CELERY or self.ENEMY_SLOW or self.EP_NUM or self._ct():
                pen = self._enemy_pen(key, val, tk, inv)
                if pen is not None:
                    s -= pen
                    continue
            if not tk or tk in self.SAME_MEANING:
                if key not in surv.SURV_KEYS:
                    s += w.get(key, 0.0) * val
            elif tk in textkey.TEXT_KEY_SCORE and tk != "EFFECT_DEAL_DMG_WHEN_DODGE":
                s += textkey.TEXT_KEY_SCORE[tk](key, val, it, inv, w)
        if self.VAL:
            s += self._val(E, inv)
        if self.PETS:
            s += self._pet(it, inv)
        if self.PD_VAL:
            s += self._pd_val(it, E, inv, w)
        if self.EVO_W:
            s -= self._evo_cost(E)
        if self.LATE_PRICE and inv.get("wave", 1) >= self.LATE_FROM:
            s -= self.LATE_W * self.LATE_D.get(it.get("id"), 0.0)
        if self.MIN_CD:
            s -= self._min_cd_pen(E, inv)
        if self.LOCK_PRICE:
            s -= self._lock_pen(E, inv)
        return s + self._sv(E, inv) + surv.riposte_value(E, inv, self.K_DPS)

    # Enemy evolution 1.2.0.1: stat_evolution (meca +, mutant −) raises the enemy evolution chance
    # (1 − 1/(1 + |evo|/50))/2 and its strength (HP +44…+110%, damage +18…+40%), enemy_evolution_chance multiplies it
    # by (1 + v/100). Penalty EVO_W per unit of |stat_evolution| and EVO_W/EVO_CH_DIV per point of enemy_evolution_chance
    # (run.py --evo-w; 0 = no penalty, bit for bit). The weight is a guess: one evo unit is about 1% more enemy HP on the map,
    # comparable to 1% damage (stat_percent_damage 0.8–1.0).
    EVO_W = 0.0
    EVO_CH_DIV = 10.0

    def _evo_cost(self, E):
        c = 0.0
        for key, val, _ in E:
            if key == "stat_evolution":
                c += self.EVO_W * abs(val)
            elif key == "enemy_evolution_chance" and val > 0:
                c += self.EVO_W / self.EVO_CH_DIV * val
        return c

    # c3pets: pets and Alien Eyes via the team's marginal DPS (_team, K_DPS). Stats from the game code
    # (entities/units/pet/*, items/all/alien_eyes): (damage, scaling stat, coefficient, cooldown in frames, number of
    # hits per cycle). A pet gets % damage, no AS (weapon_service.gd init_base_stats, is_pet). PET_HIT_W: ratio of
    # damage dealt (RunData.tracked_item_effects) to the model at 100% hits, probe (3 × 40 games s101–140),
    # wave bands from 6, 10, 14, 17; > 1, because an attack hits several enemies (ratzilla area 150). PET_HIT as a number overrides the table.
    PETS = True
    PET_HIT = None
    PET_HIT_W = {"item_bonk_dog": ((6, 0.85), (10, 1.25), (14, 1.6)),
                 "item_ratzilla": ((6, 1.0), (10, 1.3), (14, 1.5)),
                 "item_alien_eyes": ((6, 0.45), (10, 0.5), (14, 0.5), (17, 0.7))}
    PET = {"item_bonk_dog": ((10, "stat_melee_damage", 0.6, 28, 1), (8, "stat_melee_damage", 0.4, 300, 1)),
           "item_ratzilla": ((4, "stat_max_hp", 0.1, 25, 1),),
           "item_alien_eyes": ((1, "stat_max_hp", 0.5, 180, 6),)}

    def _pet_hit(self, iid, wave):
        if self.PET_HIT is not None:
            return self.PET_HIT
        h = 0.0
        for w0, v in self.PET_HIT_W[iid]:
            if wave >= w0 or h == 0.0:
                h = v
        return h

    def _pet(self, it, inv):
        parts = self.PET.get(it.get("id"))
        if not parts or not inv.get("weapons"):
            return 0.0
        st = inv["stats"]
        pct = 1.0 + st.get("stat_percent_damage", 0) / 100.0
        dps = sum(max(1.0, round((d + c * st.get(k, 0)) * pct)) * n / (cd / 60.0) for d, k, c, cd, n in parts)
        dps *= self._pet_hit(it["id"], inv.get("wave", 1))
        ws = self._wscal(inv, inv["weapons"])
        base = self._team(dict(inv, weapons=ws), st, self._bonus(inv))
        return self.K_DPS * 100 * dps / max(base, 1e-6)


    # PD_VAL: price the Primal Dread items that _score counted as 0 or only with their penalty (text_key without
    # TEXT_KEY_SCORE). The numbers come from the game code (build 26406319):
    # - smelly_rafflesia: percent_damage_effect.gd and percent_damage_taken_enemy_effect_behavior.gd, a hit with a 25%
    #   chance (each further copy +25) gives the enemy +25% damage taken for 5 s. Share of hits on already marked
    #   enemies with PD_K hits per enemy: mean of 1 - (1 - p)^(j-1), j = 1..PD_K.
    # - raptor_eye: weapon_service.gd:270, weapon crit_damage += bonus_crit_damage / 100 (marginal DPS from _team).
    # - mosquitor: pet mosquitor (5 + 0.75 ranged damage, cooldown 45 frames, range 400) and
    #   mosquitor_damage_taken_effect.tres (+30% damage taken for 5 s on every shot); PD_MQ_U is a guessed share of
    #   the player's damage dealt to marked enemies.
    # - hungry_hungry_dinosaur: pet hungry_hungry_dinosaur (12 + 0.25 max HP, cooldown 28 frames, range 150); it also
    #   chases fruit (eat, despawn_consumable), hence the hit share PD_HHD_HIT.
    # - dart_trap: structures/dart_trap/dart_trap.gd, 6 darts of 8 + engineering when an enemy steps off the plate,
    #   a trap every 12 s (spawn_cooldown), no % damage; PD_DT_HIT darts hit.
    # - fossil_*: gain_stat_for_every_stat_effect.gd with stat_scaled fossil_count: every fossil raises the
    #   per-fossil bonus of all owned fossils; value = own bonus x (fossils after the purchase) + the bonus gain of the
    #   owned ones.
    # - cybernetic_arm: weapon_slot +1 (a seventh slot): PD_SLOT_K x the share of one weapon in DPS (1 / weapons).
    # Effects on evolved enemies use their share from _pd_evo (measured in 4-player games: about 1% on waves 6-12,
    # about 4.5% from wave 13, about 2/3 mutants and 1/3 meca); kills, damage and materials per wave from VAL_*.
    # - bleeding_turret: structures/turret/bleeding_turret (8 + engineering every 32 frames, range 300) and
    #   blood_turret_damage_taken_effect.tres (+10% damage taken for 5 s); PD_BT_U is a guessed share of the
    #   player's damage.
    # - dino_egg (_2, _1): run_data.gd advance_dino_eggs, an egg that survives a wave advances one stage, after the
    #   third an ammosaurus (pet/ammosaurus.gd: a copy of the player's best weapon) = PD_EGG_K x the share of one
    #   weapon in DPS.
    # - eldritch_figurine: mutant_enemy_effect_behavior.gd:40, 50% chance of 1 HP when a mutant is killed.
    # - jamming_backpack: enemy.gd:368, a hit meca gets -50% speed for 2 s; half of the damage from meca.
    # - virus: charm_enemy_effect_behavior.gd:61, an evolved enemy below 50% HP is charmed with a 25% chance per hit;
    #   half of the damage from evolved enemies.
    # - exothermic_reaction: 33% chance that an evolved enemy explodes on death, 10 + stat_evolution, PD_EXO_HIT
    #   enemies hit.
    # - mud_lover: player.gd:1415, +60% damage in a puddle; PD_PUD is a guessed share of time in puddles.
    # - pocket_watch: slow_time_when_below_hp_effect.gd, time slowed by 75% for 5 s below 40% HP, once per wave.
    # - failsafe_core: player.gd:494, lethal excess damage is taken from materials; protection = half of the wave's
    #   materials, at most max HP.
    # - pyromaniac: unit.gd:739, burning stacks: a second burning stack (2 x the burning part in wvalue).
    # - wildfire_mutation: run_data.gd:333, a better tier when an item mutates; the mutation fruit is 2%
    #   (dlc_2_data.gd), priced 0.
    # PD_VAL = False gives the same decisions as the shop without it.
    PD_VAL = True
    PD_K, PD_MQ_U, PD_HHD_HIT, PD_DT_HIT, PD_SLOT_K = 4, 0.15, 0.5, 2.0, 0.5
    PD_BT_U, PD_EGG_K, PD_EXO_HIT, PD_PUD = 0.1, 0.5, 3.0, 0.02

    @staticmethod
    def _pd_evo(k):
        return 0.0 if k <= 5 else 0.01 if k <= 12 else 0.045

    def _pd_u(self, p):
        k = self.PD_K
        return sum(1 - (1 - p) ** j for j in range(k)) / k

    def _pd_val(self, it, E, inv, w):
        ws = inv.get("weapons")
        if not ws:
            return 0.0
        iid, st, v = it.get("id"), inv["stats"], 0.0
        ws2 = self._wscal(inv, ws)
        bonus = self._bonus(inv)
        base = self._team(dict(inv, weapons=ws2), st, bonus)
        rel = lambda d: self.K_DPS * 100 * d / max(base, 1e-6)
        owned = inv.get("items", [])
        for key, val, tk in E:
            if tk == "EFFECT_ENEMY_PERCENT_DAMAGE_TAKEN_CHANCE":
                c = sum(1 for i in owned if i == iid)
                p0, p1 = min(1.0, 0.25 * c), min(1.0, 0.25 * (c + 1))
                v += self.K_DPS * val * (self._pd_u(p1) - self._pd_u(p0))
            elif key == "bonus_crit_damage":
                ws3 = [dict(x, base=dict(x.get("base") or {}, crit_damage=(x.get("base") or {}).get("crit_damage", 1.5) + val / 100.0))
                       if x.get("base") else x for x in ws2]
                v += rel(self._team(dict(inv, weapons=ws3), st, bonus) - base)
            elif key == "weapon_slot":
                v += self.K_DPS * 100 * self.PD_SLOT_K * val / max(len(ws), 1)
            elif tk == "EFFECT_GAIN_STAT_FOR_EVERY_FOSSIL":
                n = sum(vv for i in owned for kk, vv, _ in self.fx.get(i, []) if kk == "fossil_count")
                n += sum(vv for kk, vv, _ in E if kk == "fossil_count")
                v += w.get(key, 0.0) * val * n
        fnew = sum(vv for kk, vv, _ in E if kk == "fossil_count")
        if fnew:
            for i in owned:
                for kk, vv, tk in self.fx.get(i, []):
                    if tk == "EFFECT_GAIN_STAT_FOR_EVERY_FOSSIL":
                        v += w.get(kk, 0.0) * vv * fnew
        pct = 1.0 + st.get("stat_percent_damage", 0) / 100.0
        if iid == "item_mosquitor":
            d = max(1.0, round((5 + 0.75 * st.get("stat_ranged_damage", 0)) * pct)) / (45 / 60.0)
            v += rel(d) + self.K_DPS * 30 * self.PD_MQ_U
        elif iid == "item_hungry_hungry_dinosaur":
            d = max(1.0, round((12 + 0.25 * st.get("stat_max_hp", 0)) * pct)) / (28 / 60.0) * self.PD_HHD_HIT
            v += rel(d)
        elif iid == "item_dart_trap":
            v += rel(max(1, 8 + st.get("stat_engineering", 0)) * self.PD_DT_HIT / 12.0)
        u = max(1, min(inv.get("wave", 1), 20)); kw = max(1, min(int(surv.target_state(st, u)[1]), 20))
        hp_eq = lambda dhp: self._sv([["stat_max_hp", dhp, ""]], inv) if dhp > 0 else 0.0
        ev = self._pd_evo(kw); ac = surv.armor_coef(st.get("stat_armor", 0))
        for key, val, tk in E:
            if tk == "effect_turret_damage_taken":
                v += rel(max(1, 8 + st.get("stat_engineering", 0)) * 60 / 32.0) + self.K_DPS * 10 * self.PD_BT_U
            elif key == "heal_on_mutant_kill":
                v += hp_eq(VAL_KILLS[kw] * ev * 2 / 3 * val / 100.0 / wave_duration(kw) * surv.T_WIN)
            elif key == "slow_meca_on_hit":
                v += hp_eq(0.5 * VAL_DMG[kw] * ev / 3 * ac)
            elif key == "charm_evolved_on_hit":
                v += hp_eq(0.5 * VAL_DMG[kw] * ev * ac)
            elif key == "explode_on_evolved_death":
                dmg = max(1, 10 + st.get("stat_evolution", 0))
                v += rel(VAL_KILLS[kw] * ev * 0.33 * dmg * self.PD_EXO_HIT / wave_duration(kw))
            elif key == "stat_percent_damage" and tk == "effect_temp_stat_while_being_in_puddle":
                v += w.get(key, 0.0) * val * self.PD_PUD
            elif key == "slow_time_when_below_hp":
                v += hp_eq(VAL_DMG[kw] / wave_duration(kw) * 5 * val / 100.0 * ac)
            elif key == "damage_taken_on_materials":
                v += hp_eq(min(VAL_MATS[kw] * 0.5, st.get("stat_max_hp", 10)))
            elif key == "burning_stacks":
                ws4 = []
                for x in ws2:
                    b = dict(x.get("base") or {})
                    if b.get("burning"):
                        b["burning"] = dict(b["burning"], damage=2 * b["burning"].get("damage", 0))
                    det = [dict(e, burning=dict(e["burning"], damage=2 * e["burning"].get("damage", 0)))
                           if e.get("class") == "burning_effect" and e.get("burning") else e for e in x.get("effects_detail") or []]
                    ws4.append(dict(x, base=b, effects_detail=det))
                v += rel(self._team(dict(inv, weapons=ws4), st, bonus) - base)
        if iid in ("item_dino_egg", "item_dino_egg_2", "item_dino_egg_1"):
            wait = {"item_dino_egg": 3, "item_dino_egg_2": 2, "item_dino_egg_1": 1}[iid]
            left = max(20 - u, 1)
            v += self.K_DPS * 100 * self.PD_EGG_K / max(len(ws), 1) * max(0, left - wait) / left
        return v


class HumanShop(HeurShop2):
    """Human stand-in shop: heur2 with random purchases. At every shop decision with
    probability RAND_P, at most RAND_MAX times per wave shop, it buys a random available offer (a weapon only
    with can_buy) in place of the heur2 choice. Upgrades and crates as in heur2. run.py gives this shop to the human movement policy."""

    RAND_P, RAND_MAX = 0.3, 1
    _STANDIN = True
    # helper switches (--move-set) do not apply to the human stand-in
    UP_RR = property(lambda self: False, lambda self, v: None)
    # nw variant: humans do buy celery and peacock, so the human stand-in stays bit for bit
    EP_CELERY_BAN = property(lambda self: 0.0, lambda self, v: None)
    NW_PEACOCK = property(lambda self: 0, lambda self, v: None)
    NW_EL = property(lambda self: 0.0, lambda self, v: None)
    NW_EARLY = property(lambda self: 0, lambda self, v: None)
    # MIN_CD prices the Helper's shop; the human stand-in stays bit for bit
    MIN_CD = property(lambda self: False, lambda self, v: None)

    def __init__(self, seed, **kw):
        super().__init__(seed, **kw)
        self._seed = seed
        self._hrng = random.Random(seed * 2003 + 11)
        self._hwave, self._hn = None, 0

    def coop_index(self, k):
        self._hrng = random.Random(self._seed * 2003 + 11 + 101 * (k or 0))

    def shop(self, m):
        w = m["inv"]["wave"]
        if w != self._hwave:
            self._hwave, self._hn = w, 0
        if self._hn < self.RAND_MAX and self._hrng.random() < self.RAND_P:
            gold = m["inv"]["gold"]
            if m.get("hp_shop"):
                # Demon: prices in max HP, currency = max HP (bridge: currency), HP_SHOP_MIN remains as in heur2
                gold = int(m.get("currency", 0)) - self.HP_SHOP_MIN
            can = [i for i, it in enumerate(m["items"]) if it["active"] and it["price"] <= gold
                   and (it["category"] != "weapon" or it.get("can_buy", False))]
            if can:
                self._hn += 1
                return {"action": "buy", "slot": self._hrng.choice(can)}
        return super().shop(m)


class MLShop(HeurShop2):
    """Model shop (--shop-policy ml --model weights .npz from mlshop.py;.

    Decision in the shop loop: argmax of 16 logits (buy/lock 0–3, reroll, go, discard 0–5) after the mask of legal actions
    from shopenc. Upgrade and crate from the model with weights enc >= 4 (S4), with older weights from HeurShop2; starting
    weapon from HeurShop2. The loop always ends: reroll at most
    MAX_REROLLS per shop, lock at most ML_LOCKS, discard at most ML_DISC, after ML_STEPS decisions in the shop go.
    numpy is imported only here (image brotato-botplayer/ml)."""

    ML_LOCKS, ML_DISC, ML_STEPS = 6, 2, 60
    # ML_MECA: S4 has no meca action (shop_prep4 drops those rows), so the RL CPU did not spend the meca parts of the
    # Primal Dread DLC: c4rl_s4d 0.06 meca weapons per player and 2.3 parts left at the end of a game against 1.2 and 0.2
    # for the Helper (c4hh_ur8, s101-200). With 1 the meca and meca_pick actions and the effect of a meca weapon in a buy
    # come from the heur2 rules (_meca, _meca_opts); the model makes the other decisions. Off by default (series pass
    # --move-set ML_MECA=1).
    ML_MECA = 0
    # RL_BAN_NW (a celery_tea buyer dies in the next wave in 25 of 77 cases, Helper 20 of 66; replaying the shop on
    # recorded co-op games changes only purchases of the masked items, 2/1741 and 9/3152 decisions): with 1 the model
    # does not buy effect_stat_next_wave items that buff enemies (enemy_health, enemy_damage, enemy_speed > 0: celery_tea,
    # peacock, scarf). bait is not masked. Default 0 (--move-set RL_BAN_NW=1)
    RL_BAN_NW = 0
    NW_KEYS = ("enemy_health", "enemy_damage", "enemy_speed")

    def _ban_nw(self, o):
        return any(len(e) >= 3 and e[2] == "effect_stat_next_wave" and e[0] in self.NW_KEYS and (e[1] or 0) > 0
                   for e in o.get("effects") or [])

    # RL_MINCD (the RL counterpart of the Helper's MIN_CD): ball_and_chain has minimum_weapon_cooldowns 45, which cuts
    # fast weapons (knife: DPS x0.88 on wave 12, x0.77 on 17). With 1 the model does not buy or take from a crate an
    # item with this effect when the heur2 _min_cd_pen (team DPS drop at attack speed >= MCD_AS) is > 0.
    # On by default since v1.2.13; --move-set RL_MINCD=0 restores the old shop.
    RL_MINCD = 1

    def _ban_mincd(self, o, inv):
        return self._min_cd_pen(o.get("effects") or [], inv) > 0

    BACKEND = "mlshop"  # module with load and forward: mlshop (numpy) or mlshopc (C kernel in mlk2.dll, BotPlayer.exe)

    def __init__(self, seed, model=None, **kw):
        super().__init__(seed, **kw)
        import importlib
        mlshop = importlib.import_module(self.BACKEND)
        if not model:
            raise ValueError("--shop-policy ml needs --model <weights .npz>")
        self.mlshop, self.W = mlshop, mlshop.load(model)
        self.model_path = model  # run.py: sha256 of the RL CPU shop weights in the summary (rl_shop_sha256)
        self._mlw, self._mln = None, collections.Counter()

    def _shop_one(self, m):
        import shopenc
        self._seen(m["items"])
        inv = m["inv"]
        if self._mlw != inv["wave"]:
            self._mlw, self._mln = inv["wave"], collections.Counter()
            self.rerolls_wave, self.rerolls, self.bought = inv["wave"], 0, 0
        if self.ML_MECA:
            # meca parts by the heur2 rule before the model (also the effect choice after a meca action: meca_offer);
            # MECA_MAX as the safety limit
            mc = self._meca(m, inv)
            if mc is not None:
                return mc
        self._mln["n"] += 1
        if self._mln["n"] > self.ML_STEPS:
            return {"action": "go"}
        picks = self._meca_opts(m)[1] if self.ML_MECA and any(it.get("options") for it in m["items"]) else {}
        cat, ids, X, tm, legal = shopenc.encode(m, self.rerolls, max(getattr(self, "team_n", 0), 1), self.W["vocab"],
                                                 self.W.get("enc", 1), self._mln["xr"])
        if self.rerolls >= self.MAX_REROLLS:
            legal[shopenc.ACT_REROLL] = 0
        if self._mln["lock"] >= self.ML_LOCKS:
            for s in range(shopenc.N_O):
                legal[shopenc.ACT_LOCK + s] = 0
        if self._mln["discard"] >= self.ML_DISC:
            for k in range(shopenc.N_W):
                legal[shopenc.ACT_DISC + k] = 0
        if self._hide:
            # shop allies: RISKY purchases (and Blood items with own ghost) masked, the rest of the model unchanged
            for s_, it in enumerate(m["items"][:shopenc.N_O]):
                if it.get("id") in self._hide:
                    legal[shopenc.ACT_BUY + s_] = 0
        if self.RL_BAN_NW:
            for s, o in enumerate(m["items"][:shopenc.N_O]):
                if self._ban_nw(o):
                    legal[shopenc.ACT_BUY + s] = 0
        if self.RL_MINCD:
            for s, o in enumerate(m["items"][:shopenc.N_O]):
                if self._ban_mincd(o, inv):
                    legal[shopenc.ACT_BUY + s] = 0
        logits, _v = self.mlshop.forward(self.W, cat, ids, X, tm)
        a = max((k for k in range(shopenc.A) if legal[k]), key=lambda k: (float(logits[k]), -k))
        kind = shopenc.kind(a)
        self._mln[kind] += 1
        if kind == "buy":
            self.bought += 1
            s = a - shopenc.ACT_BUY
            # a meca weapon on offer: the effect (0/1) from the heur2 pricing; without the field the bridge takes 0
            return {"action": "buy", "slot": s} if picks.get(s) is None else {"action": "buy", "slot": s, "effect": picks[s]}
        if kind == "lock":
            return {"action": "lock", "slot": a - shopenc.ACT_LOCK}
        if kind == "reroll":
            self.rerolls += 1
            if shopenc.margins(m)[0] < 0:
                self._mln["xr"] = 1
            return {"action": "reroll"}
        if kind == "discard":
            return {"action": "discard", "weapon": a - shopenc.ACT_DISC}
        return {"action": "go"}

    def _ml_pick(self, enc):
        cat, ids, X, tm, legal = enc
        logits, _v = self.mlshop.forward(self.W, cat, ids, X, tm)
        return max((k for k in range(len(legal)) if legal[k]), key=lambda k: (float(logits[k]), -k)), logits

    def upgrade(self, m):
        """enc >= 4 (S4): upgrade choice and reroll from the model (at most one per upgrade, key wave and level as in
        UP_RR); with a reroll the fallback pick is the model's best option. Older weights: HeurShop2."""
        import shopenc
        if self.W.get("enc", 1) < 4:
            return super().upgrade(m)
        inv = m["inv"]
        key = (inv["wave"], m.get("level", inv.get("level")))
        if key != getattr(self, "_mlup_key", None):
            self._mlup_key, self._mlup_rr = key, 0
        enc = shopenc.encode_up(m, max(getattr(self, "team_n", 0), 1), self.W["vocab"], self._mlup_rr)
        a, logits = self._ml_pick(enc)
        best = max(range(min(len(m["options"]), shopenc.N_O)), key=lambda s: (float(logits[shopenc.ACT_BUY + s]), -s))
        if a == shopenc.ACT_REROLL:
            self._mlup_rr += 1
            return {"action": "reroll", "pick": best}
        return {"pick": a - shopenc.ACT_BUY}

    def item_box(self, m):
        """enc >= 4 (S4): take or recycle from the model; older weights: HeurShop2."""
        import shopenc
        if self.W.get("enc", 1) < 4:
            return super().item_box(m)
        self._seen([m["item"]])
        if self.RL_MINCD and self._ban_mincd(m["item"], m["inv"]):
            return {"take": False}
        a, _ = self._ml_pick(shopenc.encode_box(m, max(getattr(self, "team_n", 0), 1), self.W["vocab"]))
        return {"take": a == shopenc.ACT_BUY}


class MLCShop(MLShop):
    """MLShop through the C kernel (mlshopc, mlk2.dll) without numpy; --shop-policy mlc --model weights .npz."""

    BACKEND = "mlshopc"


class RLShop(MLShop):
    """Shop of the RL CPU type in BotPlayer.exe: the S3 shop model through the C kernel with the weights shop_rl.npz next to
    the exe (mlshopc.shop_weights). Without the weights or mlk2.dll it uses the heur2 shop (HeurShop2) for the whole run,
    with one log line and no exception; then upgrade and crate come from HeurShop2 too."""

    BACKEND = "mlshopc"
    # meca by the heur2 rule by default in the RL CPU (v1.2.8): c2/c4rl_mc against c*rl_s4d, differing wins 42/17 in total
    # (p 0.002); temporary, until a shop model with meca actions; the exe gets no --move-set
    ML_MECA = 1

    def __init__(self, seed, model=None, **kw):
        import mlshopc
        try:
            super().__init__(seed, model=model or mlshopc.shop_weights(), **kw)
            self.use = "ml"
        except (OSError, ValueError, KeyError) as e:
            HeurShop2.__init__(self, seed, **kw)
            self.use = "heur2"
            print(f"RL: shop model unavailable ({ascii(e)}), shop heur2", flush=True)

    def _shop_one(self, m):
        return super()._shop_one(m) if self.use == "ml" else HeurShop2._shop_one(self, m)

    def upgrade(self, m):
        return super().upgrade(m) if self.use == "ml" else HeurShop2.upgrade(self, m)

    def item_box(self, m):
        return super().item_box(m) if self.use == "ml" else HeurShop2.item_box(self, m)


SHOP = {"random": RandomShop, "heur": HeurShop, "heur2": HeurShop2, "human": HumanShop, "ml": MLShop, "mlc": MLCShop,
        "rl": RLShop}


def _model_shop(seed, **kw):
    # --shop-policy model: imported on use, because modelshop needs the systemone client
    import modelshop
    return modelshop.ModelShop(seed, **kw)


SHOP["model"] = _model_shop
