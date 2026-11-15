"""Brotato movement state description for the model: relative positions, compass directions, time to contact.

Time to contact concerns a single threat with the character standing still (kinematics.py).
There is no rating of directions ("move W: contact in X s") and no indication of the safest direction here.
North is the top of the screen (y decreases).
"""
import math

import kinematics

N_THREATS = 8
N_MATERIALS = 3
# Projectiles with no contact while standing hit behind 8 threat lines (in the probe set 1717 of 1910 projectiles closer than
# 200 px), although the movement may enter them; we show the nearest ones within this radius separately.
N_PROJ_NEAR = 4
PROJ_RADIUS = 250.0
BIRTH_RADIUS = 250.0

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

INSTRUCTIONS = (
    "You control the character in Brotato, a top-down arena shooter. Your weapons aim and fire on their own; "
    "you only choose where to move. Each step lasts 0.1 s and the chosen move is held for the whole step. "
    "Enemies hurt you when they touch you and enemy projectiles hurt you when they hit you. "
    "Survive until the wave timer runs out. Pick up materials when it is safe; they pay for upgrades after the wave. "
    "Corners and map edges leave fewer ways to escape. "
)
CHOOSE = "Choose the single best next move."

# Rating levels of one direction in the score_each variant (like systemone.SCORE_LEVELS in DRL, words from Brotato).
SCORE_LEVELS = ["a mistake that can get the character hit", "a bad move", "neutral, neither helps nor hurts",
                "a good move", "the best move in this situation"]

MOVE_OPTIONS = [
    ("stay", "stay in place"), ("N", "move north"), ("NE", "move north-east"), ("E", "move east"),
    ("SE", "move south-east"), ("S", "move south"), ("SW", "move south-west"), ("W", "move west"),
    ("NW", "move north-west"),
]
DIR_OF = {oid: i for i, (oid, _) in enumerate(MOVE_OPTIONS)}

# Switch (run.py/probe.py --option-contact): for every option, stay too, the same formula with the number
# from kinematics.first_contact_pursuit (enemy pursuit, bounds from the game); without a rating, ranking or words
# like safe/best. Until 7935a18 the number came from the enemies' straight path (first_contact), which herded into a corner.
OPTION_CONTACT = False
CONTACT_HORIZON = 1.0
# --option-crowd: distance to the nearest enemy after 1 s; --option-material: time to a material within
# pickup range. The same simulation (kinematics.pursuit_facts), separate switches for A/B measurement.
OPTION_CROWD = False
OPTION_MATERIAL = False

# --facts2 (run.py): facts from the bridge fields cddbe6d–cb45842 for the model, without ratings: the charge path and its nearest pass
# by a standing character, the enemy's movement behavior (move_kind), the character's weapon range. It also enables
# kinematics.MODEL_PATHS in the numbers for options. Off by default: the description as before (snap2 fingerprint).
FACTS2 = False

MOVE_KIND_TEXT = {
    "target_rand_pos": "wanders between random points on the map",
    "target_rand_pos_around_player": "moves between random points near you",
    "follow_rand_pos_around_player": "follows a point at a fixed offset from you",
    "stay_in_range_from_player": "keeps its distance from you",
}


# --move-v2: for each option facts from kinematics.move_facts (contact with an enemy, projectile or slash within 0.6 s,
# gap to the nearest threat after 0.5 s, map edge, material and fruit). Only numbers and names, no direction rating.
MOVE_V2 = False


def v2_text(f):
    h, g, ge = f"{kinematics.V2_HORIZON:.1f} s", f"{kinematics.V2_DANGER_T:.1f} s", f"{kinematics.V2_GAP_T:.1f} s"
    c = f["contact"]
    if c is None:
        out = [f"no contact within {h}"]
    else:
        what = {"projectile": "an enemy projectile", "slash": "an enemy slash"}.get(c[1], f"a {c[1]}")
        out = [f"touches {what} in {c[0]:.2f} s"]
    out.append("nothing dangerous on the map" if f["gap"] is None else f"nearest danger {f['gap']:.0f} px away after {g}")
    if f["edge_t"] is not None:
        out.append(f"reaches the {f['edge_t'][1]} edge in {f['edge_t'][0]:.2f} s")
    if f["edges"]:
        out.append(f"after {ge} " + " and ".join(f"{v:.0f} px from the {k} edge" for k, v in f["edges"].items()))
    if f["material"] is not None:
        out.append(f"a material comes within pickup range in {f['material']:.2f} s")
    if f["fruit"] is not None:
        out.append(f"a {f['fruit'][1]} comes within pickup range in {f['fruit'][0]:.2f} s")
    return "; ".join(out)


def option_texts(s, opts):
    if MOVE_V2:
        return [(oid, f"{text}: {v2_text(kinematics.move_facts(s, DIR_OF[oid]))}") for oid, text in opts]
    if not (OPTION_CONTACT or OPTION_CROWD or OPTION_MATERIAL):
        return opts
    h = f"{CONTACT_HORIZON:.0f} s"
    out = []
    for oid, text in opts:
        f = kinematics.pursuit_facts(s, DIR_OF[oid], CONTACT_HORIZON)
        clauses = []
        if OPTION_CONTACT:
            clauses.append(f"no contact with an enemy or projectile within {h}" if f["contact"] is None else
                           f"first contact with an enemy or projectile in {f['contact']:.2f} s")
        if OPTION_CROWD:
            clauses.append("no enemies on the map" if f["gap"] is None else
                           f"nearest enemy {f['gap']:.0f} px away after {h}")
        if OPTION_MATERIAL:
            clauses.append(f"no new material comes within pickup range within {h}" if f["material"] is None else
                           f"a new material comes within pickup range in {f['material']:.2f} s")
        way = "if you stay" if oid == "stay" else "if you keep moving this way"
        out.append((oid, f"{text}; {', '.join(clauses)} {way}"))
    return out


def compass(dx, dy):
    a = math.degrees(math.atan2(dx, -dy)) % 360.0
    return COMPASS[int((a + 22.5) // 45) % 8]


def name(t):
    return (t or "enemy").replace("_stats", "").replace("_", " ")


def motion(th, px, py):
    """Threat velocity relative to the character in words: the direction of movement and whether it approaches the character."""
    vx, vy = th["vel"]
    sp = math.hypot(vx, vy)
    if sp < 5:
        return "standing still"
    dx, dy = px - th["pos"][0], py - th["pos"][1]
    d = math.hypot(dx, dy) or 1.0
    cos = (vx * dx + vy * dy) / (sp * d)
    if cos > 0.9:
        rel = "straight toward you"
    elif cos > 0.3:
        rel = "roughly toward you"
    elif cos > -0.3:
        rel = "across your position"
    else:
        rel = "away from you"
    return f"moving {compass(vx, vy)} at {sp:.0f} px/s, {rel}"


def facts2_enemy(th, px, py, s):
    """--facts2 facts about an enemy: the charge (direction, start, flight, nearest pass by a standing character) and movement."""
    out = []
    plan = kinematics.charge_plan(th)
    if plan is not None:
        t0, t1, d, v = plan
        gap, t = kinematics.charge_pass(s, th, plan)
        head = (f"its charge goes {compass(*d)} at {v:.0f} px/s, starting in {t0:.2f} s and lasting {t1 - t0:.2f} s"
                if th.get("state") == "winding_up" else
                f"its charge goes {compass(*d)} at {v:.0f} px/s for another {t1:.2f} s")
        out.append(head + (f"; if you stay, the charge hits you in {t:.2f} s" if gap <= 0 else
                           f"; if you stay, the charge passes {gap:.0f} px from you"))
    elif th.get("attack") == "charge" and th.get("charge_cd") is not None:
        out.append(f"charges at you, next charge possible in {th['charge_cd']:.1f} s")
    kind = th.get("move_kind")
    if kind in MOVE_KIND_TEXT and plan is None:
        txt = MOVE_KIND_TEXT[kind]
        tgt = th.get("move_target")
        if tgt:
            dx, dy = tgt[0] - px, tgt[1] - py
            txt += f", heading to a point {math.hypot(dx, dy):.0f} px {compass(dx, dy)} of you"
        out.append(txt)
    return out


def weapons_line(s):
    """--facts2: the character's weapon range (bridge: player.weapons). A weapon shoots at a target in [min_range, max_range + 50]
    from its own position (weapon.gd should_shoot). Ranges only: the wording "fire on their own … in reach of N"
    pushed "stay" up in the choice question (nimble, 40 oab/s101 states: 24/40 vs 14/40 without the line, 17/40 in this form)."""
    ws = s["player"].get("weapons") or []
    if not ws:
        return None
    groups = {}
    for w in ws:
        key = (w["id"], w["max_range"] + 50, w.get("min_range") or 0)
        groups[key] = groups.get(key, 0) + 1
    parts = []
    for (wid, reach, mn), n in groups.items():
        nm = wid.removeprefix("weapon_").replace("_", " ") + (f" x{n}" if n > 1 else "")
        parts.append(f"{nm} {reach:.0f} px" + (f" (not closer than {mn:.0f} px)" if mn else ""))
    return "Weapon ranges: " + ", ".join(parts) + "."


def threat_line(k, th, px, py, s=None):
    dx, dy = th["pos"][0] - px, th["pos"][1] - py
    where = f"{max(th['dist'], 0):.0f} px {compass(dx, dy)}"
    if th["kind"] == "projectile":
        what = "enemy projectile" + (" (wavy path)" if th.get("sinus") else "")
        if th.get("orbit"):
            # Predator spoke: a path along a circle, contact with kinematics.ttc_orbit
            what += f" circling the boss {th['orbit'][6]:.0f} px from its center"
    else:
        what = name(th.get("type")) + (" (boss)" if th.get("boss") else "") + (" (boosted)" if th.get("boosted") else "")
    parts = [f"{k}. {what} {where}", motion(th, px, py)]
    if th.get("arming"):
        # Invoker pillar before the hitbox is enabled (the bridge gives the time to activation)
        parts.append(f"arming, becomes harmful in {th['t_active']:.2f} s")
    if th.get("on_death_spawn"):
        # spawner.gd / bloated_spawner.gd: enemies at a random place within 200 px of it
        parts.append(f"when killed releases {th['on_death_spawn']} more enemies ({name(th.get('spawn_type'))}) within 200 px")
    if th.get("harmless"):
        # knockback stronger than the movement: hitbox disabled (enemy.gd), touching does not hurt now
        parts.append("knocked back, its touch is harmless for now")
    if th.get("state") == "winding_up":
        parts.append("winding up a charge")
    elif th.get("state") == "charging":
        parts.append("charging")
    elif th.get("state") == "aiming" and th.get("shot_in") is not None:
        # the shoot animation is in progress, the projectile leaves on its shoot key (bridge: shot_in)
        parts.append(f"aiming, fires in {th['shot_in']:.1f} s")
    elif th.get("attack") == "shoot":
        cd = th.get("shoot_cd")
        parts.append("shoots projectiles" + (f", next shot possible in {cd:.1f} s" if cd else ""))
    if FACTS2 and s is not None and th["kind"] == "enemy":
        parts += facts2_enemy(th, px, py, s)
    # in a charge the straight-line contact time by velocity contradicts the path from charge_pass, so it skips it
    charge = FACTS2 and s is not None and kinematics.charge_plan(th) is not None
    if th["ttc"] is not None and not (charge and th["ttc"] > 0):
        if th["ttc"] <= 0:
            parts.append("you are inside its area now" if th.get("arming") else "touching you now")
        else:
            parts.append(f"contact in {th['ttc']:.1f} s if you stay")
    return ", ".join(parts) + "."


def describe(s):
    p = s["player"]
    px, py = p["pos"]
    ox, oy = kinematics.hurt_offset(s)
    hx, hy = px + ox, py + oy  # threats from the hurtbox center (like kinematics), map and items from pos
    b = kinematics.bounds(s)
    lines = [
        f"Wave {s['wave']}, {s['t_left']:.1f} s left.",
        f"You: HP {p['hp']}/{p['max_hp']}, speed {p['speed']:.0f} px/s ({p['speed'] / 10:.0f} px per step), "
        f"armor {p['armor']}, dodge {round(100 * p['dodge'])}%.",
    ]
    if FACTS2 and weapons_line(s):
        lines.append(weapons_line(s))
    if p.get("iframes"):
        # get_iframes: also after a dodge (0.2 s)
        lines.append(f"You were just hit or dodged a hit: nothing can hurt you for the next {p['iframes']:.2f} s.")
    if p.get("hit_prot"):
        n = p["hit_prot"]
        lines.append(f"Hit protection: the next {n} hit{'s' if n > 1 else ''} deal{'' if n > 1 else 's'} you no damage.")
    lines += [
        f"Map edges: north {py - b[1]:.0f} px, south {b[3] - py:.0f} px, west {px - b[0]:.0f} px, east {b[2] - px:.0f} px.",
    ]
    rows = kinematics.time_to_contact(s, n=10 ** 6)
    shown = rows[:N_THREATS]
    if shown:
        lines.append("Threats (sooner contact first, then nearer):")
        lines += [threat_line(k + 1, th, hx, hy, s) for k, th in enumerate(shown)]
        rest = rows[N_THREATS:]
        near_proj = sorted((r for r in rest if r["kind"] == "projectile" and r["dist"] <= PROJ_RADIUS),
                           key=lambda r: r["dist"])[:N_PROJ_NEAR]
        if near_proj:
            lines.append(f"Other enemy projectiles within {PROJ_RADIUS:.0f} px (no contact if you stay):")
            lines += [threat_line(k + 1, th, hx, hy, s) for k, th in enumerate(near_proj, start=len(shown))]
            rest = [r for r in rest if not any(r is q for q in near_proj)]
        if rest:
            near = min(rest, key=lambda r: r["dist"])
            lines.append(f"{len(rest)} more threats, the nearest {max(near['dist'], 0):.0f} px "
                         f"{compass(near['pos'][0] - hx, near['pos'][1] - hy)}.")
    else:
        lines.append("No enemies or enemy projectiles on the map.")
    if "births_info" in s:
        # the bridge gives the kind of birth: trees, structures, pets and charmed enemies are not a threat
        foes = [bi for bi in s["births_info"] if bi.get("kind") in ("enemy", "boss") and not bi.get("charmed")]
        births = [(bi["pos"][0], bi["pos"][1], bi.get("t_left"), bi.get("unit")) for bi in foes]
    else:
        births = [(bp[0], bp[1], None, None) for bp in s.get("births", [])]
    births = [bp for bp in births if math.hypot(bp[0] - px, bp[1] - py) <= BIRTH_RADIUS]
    if births:
        bp = min(births, key=lambda q: math.hypot(q[0] - px, q[1] - py))
        what = f" ({name(bp[3])})" if bp[3] else ""
        when = f", appears in {bp[2]:.1f} s" if bp[2] is not None else ""
        lines.append(f"Enemies about to appear: {len(births)} within {BIRTH_RADIUS:.0f} px, the nearest{what} "
                     f"{math.hypot(bp[0] - px, bp[1] - py):.0f} px {compass(bp[0] - px, bp[1] - py)}{when}.")
    mats = sorted(s["materials"], key=lambda m: math.hypot(m[0] - px, m[1] - py))
    if mats:
        near = ", ".join(f"{math.hypot(m[0] - px, m[1] - py):.0f} px {compass(m[0] - px, m[1] - py)}"
                         for m in mats[:N_MATERIALS])
        lines.append(f"Materials: {len(mats)} on the map, nearest at {near}. "
                     f"You collect them within {p.get('pickup_r') or 0:.0f} px.")
    trees = s.get("neutrals") or []
    if trees:
        t = min(trees, key=lambda t: math.hypot(t["pos"][0] - px, t["pos"][1] - py))
        dx, dy = t["pos"][0] - px, t["pos"][1] - py
        # hits_left without a description: in p11_r15 a tree vanished with hits_left 8 (cause not established)
        lines.append(f"Trees: {len(trees)}, nearest {math.hypot(dx, dy):.0f} px {compass(dx, dy)}. "
                     f"They do not block or hurt you; "
                     f"a destroyed tree drops materials and a fruit or a crate.")
    fruit = [c for c in s["consumables"] if "item_box" not in (c.get("type") or "")]
    boxes = [c for c in s["consumables"] if "item_box" in (c.get("type") or "")]
    for label, group in (("Fruit (heals)", fruit), ("Crate (item after the wave)", boxes)):
        if group:
            c = min(group, key=lambda c: math.hypot(c["pos"][0] - px, c["pos"][1] - py))
            dx, dy = c["pos"][0] - px, c["pos"][1] - py
            lines.append(f"{label}: {len(group)}, nearest {math.hypot(dx, dy):.0f} px {compass(dx, dy)}.")
    return "\n".join(lines)
