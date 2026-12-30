# Weapon evaluation in the shop by team DPS increase. A pure function on bridge data bed09c3:
# it = _item(weapon) with the "price" field from the shop, inv = _inventory(). No game files.
# Formulas from weapon_service.gd (init_base_stats, init_burning_data, structures) and melee_shooting_data.gd.
import math

K_DPS = 0.8          # 1% of team DPS weighs as much as 1% damage in STAT_W (stat_percent_damage 0.8)
MAX_SLOTS = 6
# DPS multiplier when merging to tier t+1, when the bridge does not give the higher-tier weapon (it["next"]); median
# of DPS(t+1)/DPS(t) over pool weapons at the average-game profile (quartiles 1.3-1.6, 1.3-1.6, 1.46-1.87).
TIER_UP = {0: 1.43, 1: 1.41, 2: 1.62}
# Hits per attack by weapon_id and wave group (1-5, 6-12, 13-20): melee hitbox moved along the attack path,
# piercing projectiles; measured on fx_m1 states. Missing from the table = 1.0.
HITS = {
    "weapon_cacti_club": (0.96, 1.08, 1.3),
    "weapon_dagger": (1.11, 1.15, 1.21),
    "weapon_fist": (1.08, 1.11, 1.18),
    "weapon_ghost_axe": (0.96, 1.08, 1.3),
    "weapon_ghost_flint": (1.12, 1.17, 1.23),
    "weapon_hand": (1.0, 1.05, 1.14),
    "weapon_icicle": (1.12, 1.16, 1.18),
    "weapon_jousting_lance": (1.32, 1.46, 1.51),
    "weapon_knife": (1.17, 1.24, 1.3),
    "weapon_laser_gun": (1.21, 1.28, 1.32),
    "weapon_lightning_shiv": (1.09, 1.12, 1.18),
    "weapon_pistol": (1.12, 1.16, 1.18),
    "weapon_plank": (1.33, 1.4, 1.62),
    "weapon_pruner": (1.11, 1.15, 1.21),
    "weapon_rock": (1.03, 1.08, 1.17),
    "weapon_scissors": (1.11, 1.15, 1.21),
    "weapon_screwdriver": (1.1, 1.13, 1.2),
    "weapon_sharp_tooth": (1.11, 1.15, 1.21),
    "weapon_shredder": (1.38, 1.56, 1.65),
    "weapon_slingshot": (1.99, 2.0, 2.0),
    "weapon_spear": (1.33, 1.46, 1.49),
    "weapon_stick": (1.15, 1.21, 1.28),
    "weapon_torch": (1.01, 1.09, 1.27),
    "weapon_wand": (1.11, 1.15, 1.15),
    "weapon_wrench": (0.99, 1.07, 1.27),
}
NORMAL_TK = ("effect_consumable_heal", "effect_pickup_range")
# Ranged weapon recoil (recoil_duration, s): cooldown stands for 2 · recoil_duration / (1 + AS)
# (ranged_weapon_shooting_behavior.gd, weapon_service.gd:231). Missing from the table = 0.1.
RECOIL = {"weapon_smg": 0.05, "weapon_chain_gun": 0.02, "weapon_flamethrower": 0.02, "weapon_gatling_laser": 0.02,
          "weapon_minigun": 0.02, "weapon_crossbow": 0.15, "weapon_shredder": 0.15, "weapon_slingshot": 0.15,
          "weapon_sniper_gun": 0.15, "weapon_laser_gun": 0.2, "weapon_obliterator": 0.2, "weapon_nuclear_launcher": 0.142,
          "weapon_particle_accelerator": 0.142, "weapon_rocket_launcher": 0.142}
# Accuracy: spread ±(1 - accuracy) rad uniformly (weapon.gd update_current_spread). A target of radius about 30 px at
# the distance from the fx_m1 decile centers (waves 15-18, nearest enemy up to 450 px); a miss hits an enemy farther on the line with p. MISS_HIT.
TARGET_D = (80, 126, 160, 186, 208, 229, 250, 272, 301, 356)
MISS_HIT = 0.35


def _p_hit(acc):
    sp = 1 - acc
    if sp <= 0:
        return 1.0
    p = sum(min(1.0, math.atan(30.0 / d) / sp) for d in TARGET_D) / len(TARGET_D)
    return p + (1 - p) * MISS_HIT


def _mean_cd_frames(c, nw):
    # weapon.gd get_next_cooldown: rand_range(max(1, c - m), c + m), m = min(nw · c / 5, nw · 5); the shot in the frame
    # in which the cooldown dropped to 0, so the mean of ceil
    m = min(nw * c / 5.0, nw * 5.0); lo = max(1.0, c - m); hi = c + m
    return sum(math.ceil(lo + (hi - lo) * (i + 0.5) / 40) for i in range(40)) / 40


def _scaled(base, scaling, st, level):
    v = base + sum((level if k == "stat_levels" else st.get(k, 0)) * c for k, c in (scaling or []))
    return max(1.0, v)


def weapon_period(w, st, nw=6):
    """Mean time between weapon attacks (s)."""
    s = w.get("base") or {}
    atk = st.get("stat_attack_speed", 0) / 100
    cd = max(2, s["cooldown"])
    cd = cd / (1 + atk) if atk >= 0 else cd * (1 + abs(atk))
    cd = max(2, int(cd))
    x, m = s.get("additional_cooldown_every_x_shots", -1), s.get("additional_cooldown_multiplier", -1)
    rec = 0.0
    if w.get("type") != "melee":
        rd = s.get("recoil_duration")                  # bridge -brbridge cb45842; older states: table
        if rd is None:
            rd = RECOIL.get(w.get("weapon_id"), 0.1)
        rec = 2 * math.ceil(rd / (1 + max(atk, 0)) * 60 - 1e-9) / 60
    period = _mean_cd_frames(cd, nw) / 60 + rec
    if x and x > 0 and m and m > 0:
        period = ((x - 1) * period + math.ceil(cd * m) / 60 + rec) / x   # long reload every x shots
    if w.get("type") == "melee":
        # the cooldown stands during the attack: the time of the lunge, return and recoil is added
        rng = s.get("max_range", 150) + st.get("stat_range", 0) / 2
        rf = max(0.0, rng / min(120.0, max(70.0, 70.0 * (1 + atk / 3))))
        ad = max(0.01, 0.2 - atk / 10) + rf * 0.15
        back = 0.2 / (1 + atk * 3) if atk > 0 else 0.2
        period += ad / 2 + back + 0.1 / (1 + max(atk, 0))
    if st.get("_min_cd"):
        # minimum_weapon_cooldowns (ball_and_chain 45; key only from HelperShop.BALL_CHAIN_PRICE): weapon_service.gd 607–632
        # adds ceil(45 − cycle) to the cooldown when the cycle (attack time + cooldown, after AS) is shorter than 45 frames
        #, for melee and ranged; here a floor on the mean period
        period = max(period, st["_min_cd"] / 60.0)
    return period


def weapon_dps(w, st, level, nw=6):
    """DPS of one weapon (dict from the bridge: base, effects_detail, type) at stats st."""
    s = w.get("base") or {}
    if not s:
        return 0.0
    pct = 1 + st.get("stat_percent_damage", 0) / 100
    dmg = max(1, round(int(_scaled(s["damage"], s.get("scaling_stats"), st, level)) * pct))
    crit = min(1.0, s.get("crit_chance", 0) + st.get("stat_crit_chance", 0) / 100)
    rate = 1 / weapon_period(w, st, nw)
    hit = dmg * (1 + crit * (s.get("crit_damage", 1.5) - 1)) * s.get("nb_projectiles", 1)
    if w.get("type") != "melee":
        hit *= _p_hit(s.get("accuracy", 1.0))
    total = hit * rate
    burn_seen = False
    for e in w.get("effects_detail") or []:
        c = e.get("class")
        if c == "burning_effect" and e.get("burning"):
            b = e["burning"]; burn_seen = True
            bd = max(1, round(int(_scaled(b["damage"], b.get("scaling_stats"), st, level)) * pct))
            total += 2 * bd * min(1.0, b.get("chance", 1))     # tick every 0.5 s on a burning target
        elif c == "turret_effect" and (e.get("stats") or {}).get("damage"):
            t = e["stats"]                                      # structures: without %dmg and without attack speed
            td = max(1, int(_scaled(t["damage"], t.get("scaling_stats"), st, level)))
            total += td * 60 / max(2, t["cooldown"]) * t.get("nb_projectiles", 1)
        elif c == "structure_effect" and (e.get("stats") or {}).get("damage"):
            t = e["stats"]
            td = max(1, int(_scaled(t["damage"], t.get("scaling_stats"), st, level)))
            total += td / max(1, e.get("spawn_cooldown", 12))
        elif c == "dart_trap_effect" and e.get("hits") and e.get("stats"):
            t = e["stats"]                                      # hits per second set by HelperShop._traps; without them 0
            total += max(1, int(_scaled(t["damage"], t.get("scaling_stats"), st, level))) * e["hits"]
        elif c == "projectiles_on_hit_effect" and e.get("stats"):
            t = e["stats"]
            td = max(1, round(int(_scaled(t["damage"], t.get("scaling_stats"), st, level)) * pct))
            total += td * e.get("value", 1) * rate
        elif c == "exploding_effect":
            total += e.get("chance", 0) * hit * rate
    if not burn_seen and s.get("burning"):
        b = s["burning"]
        bd = max(1, round(int(_scaled(b["damage"], b.get("scaling_stats"), st, level)) * pct))
        total += 2 * bd * min(1.0, b.get("chance", 1))
    return total


def _hits(w, wave):
    g = 0 if wave <= 5 else 1 if wave <= 12 else 2
    return HITS.get(w.get("weapon_id"), (1.0, 1.0, 1.0))[g]


def team_dps(weapons, st, level, wave):
    return sum(weapon_dps(w, st, level, len(weapons)) * _hits(w, wave) for w in weapons)


def _set_stats(weapons):
    """Set bonuses (run_data.gd update_sets): each weapon counts separately, from 2 pieces element n-2."""
    cnt, bon = {}, {}
    for w in weapons:
        for s in w.get("sets") or []:
            cnt[s] = cnt.get(s, 0) + 1
            if s not in bon and (w.get("set_bonuses") or {}).get(s):
                bon[s] = w["set_bonuses"][s]
    out = {}
    for s, n in cnt.items():
        if n >= 2 and s in bon:
            for k, v in bon[s][min(n - 2, len(bon[s]) - 1)]:
                out[k] = out.get(k, 0) + v
    return out


def _own_stats(w):
    out = {}
    for k, v, tk in w.get("effects") or []:
        if str(k).startswith("stat_") and (not tk or tk in NORMAL_TK):
            out[k] = out.get(k, 0) + v
    return out


def _stats_after(st, old_ws, new_ws):
    # inv.stats already contains set bonuses and effects of owned weapons; the difference is substituted
    out = dict(st)
    for sign, ws in ((-1, old_ws), (1, new_ws)):
        for k, v in _set_stats(ws).items():
            out[k] = out.get(k, 0) + sign * v
        for w in ws:
            for k, v in _own_stats(w).items():
                out[k] = out.get(k, 0) + sign * v
    return out


def weapon_value(it, inv, k=K_DPS):
    """Value of a weapon purchase on the item_score / price · 10 scale. Full slots without merging: 0 (no room)."""
    ws = inv["weapons"]; st = inv["stats"]; level = inv.get("level", 0); wave = inv.get("wave", 1)
    price = max(it.get("price", it.get("value", 1)), 1)
    before = team_dps(ws, st, level, wave)
    if len(ws) < MAX_SLOTS:
        new_ws = ws + [it]
        after = team_dps(new_ws, _stats_after(st, ws, new_ws), level, wave)
    else:
        idx = next((i for i, w in enumerate(ws) if w["id"] == it["id"]), None)
        if idx is None or it.get("tier", 0) >= 3:      # tier IV does not merge
            return 0.0
        if it.get("next"):
            new_ws = ws[:idx] + [it["next"]] + ws[idx + 1:]
            after = team_dps(new_ws, _stats_after(st, ws, new_ws), level, wave)
        else:
            old = ws[idx]
            after = before + (TIER_UP.get(it.get("tier", 0), 1.5) - 1) * weapon_dps(old, st, level, len(ws)) * _hits(old, wave)
    if before <= 0:
        return 100.0                                    # first weapon in empty slots
    return k * 100 * (after - before) / before / price * 10.0
