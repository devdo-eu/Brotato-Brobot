# Survivability pricing: effective HP in the HP-loss window, on the item_score scale.
# A pure function on bridge data bed09c3 (inv.stats, inv.weapons, inv.wave). Formulas from the game code:
# - dodge: a hit is avoided with p = min(dodge, cap)/100, cap 60 (player.gd:302, utils.gd get_capped_stat, dodge_cap 60);
# dodge comes before protection and armor, an avoided hit deals zero damage;
# - armor: damage = max(1, round(raw · c)), c = 10 / (10 + |a| / 1.5), for a < 0: c = 2 - 10 / (10 + |a| / 1.5)
# (run_data.gd:1429);
# - max HP: at the start of every wave HP = max HP (main.gd:1405);
# - regeneration: 1 HP every 5 / (1 + |R - 1| / 2.25) s, R <= 0: every 99 s (run_data.gd:1442);
# - lifesteal: every weapon hit heals 1 HP with p = weapon lifesteal + stat/100, at most once per 0.1 s
# (run_data.gd manage_life_steal, LifestealTimer 0.1 s).
# EHP = (max HP + healing/s · T_WIN) / ((1 - p) · c): the raw damage the character withstands in the HP-loss window.
# T_WIN = 10 s: median time from the last HP >= 90% max HP to death is 12.1 s in s3shop, 7.7 s in nf_shop (dmgwin.py).
# Pricing: K_SURV · 100 · ΔEHP / EHP, the same scale as weapon ΔDPS (1% = 0.8); in a typical late-game state
# +1 max HP comes out at about 1.0, the same as STAT_W.
import math
import weapon_value

K_SURV = 0.8
DODGE_CAP = 60
T_WIN = 10.0
SURV_KEYS = ("stat_max_hp", "stat_armor", "stat_dodge", "stat_hp_regeneration", "stat_lifesteal")
# Target state: defense bought before wave 15 counts in the state of the risk waves (deaths are on waves 16-20).
# Median gain (max HP, armor, dodge, regeneration, lifesteal) from the shop after wave w to the shop after wave 15, s3shop
# (proj16.py, n=398). PROJECT = False restores pricing in the current state.
PROJECT = True
RISK_WAVE = 16
PROJ16 = {1: (46, 5, 23, 11, 5), 2: (44, 5, 22, 11, 4), 3: (41, 5, 20, 10, 4), 4: (38, 4, 19, 10, 4),
          5: (35, 4, 18, 9, 4), 6: (32, 4, 17, 9, 4), 7: (28, 3, 15, 8, 3), 8: (25, 3, 13, 7, 2),
          9: (20, 2, 11, 6, 2), 10: (16, 2, 8, 4, 2), 11: (12, 1, 6, 3, 1), 12: (8, 1, 4, 2, 0),
          13: (4, 0, 0, 0, 0), 14: (1, 0, 0, 0, 0)}
# Player hit attempts per second by wave (avoided + taken, s3shop and nf_shop): 2-9, 10-14, 15-19, 20.
HIT_ATTEMPTS = (0.005, 0.011, 0.052, 0.063)


def armor_coef(a):
    c = 10.0 / (10.0 + abs(a) / 1.5)
    return c if a >= 0 else 2.0 - c


def regen_rate(r):
    r = int(r)
    return 1.0 / 99.0 if r <= 0 else (1.0 + abs(r - 1) / 2.25) / 5.0


def lifesteal_rate(st, weapons, wave):
    hits = 0.0
    for w in weapons:
        if not w.get("base"):
            continue
        ch = min(1.0, max(0.0, w["base"].get("lifesteal", 0) + st.get("stat_lifesteal", 0) / 100.0))
        hits += ch / weapon_value.weapon_period(w, st, len(weapons)) * weapon_value._hits(w, wave)
    return min(10.0, hits)


def ehp(st, weapons, wave):
    p = min(max(st.get("stat_dodge", 0), 0), DODGE_CAP) / 100.0
    heal = regen_rate(st.get("stat_hp_regeneration", 0)) + lifesteal_rate(st, weapons, wave)
    return (max(1, st.get("stat_max_hp", 1)) + heal * T_WIN) / ((1 - p) * armor_coef(st.get("stat_armor", 0)))


def _attempts(wave):
    return HIT_ATTEMPTS[0 if wave <= 9 else 1 if wave <= 14 else 2 if wave <= 19 else 3]


def riposte_dps(st, wave, n_riposte=1):
    """Riposte damage per second: at dodge 300% melee · (1 + %dmg) to the attacker (player.gd:444-456)."""
    p = min(max(st.get("stat_dodge", 0), 0), DODGE_CAP) / 100.0
    hit = max(1, 3.0 * st.get("stat_melee_damage", 0)) * (1 + st.get("stat_percent_damage", 0) / 100.0)
    return n_riposte * _attempts(wave) * p * hit


def _apply(st, effects):
    out = dict(st)
    for k, v, tk in effects:
        if k in SURV_KEYS and (not tk or tk in weapon_value.NORMAL_TK):
            out[k] = out.get(k, 0) + v
    return out


def target_state(st, wave):
    """Stats predicted for the risk wave: current plus the median gain up to wave 16."""
    if not PROJECT or wave >= 15:
        return st, wave
    out = dict(st)
    for key, d in zip(SURV_KEYS, PROJ16.get(max(1, wave), PROJ16[1])):
        out[key] = out.get(key, 0) + d
    return out, RISK_WAVE


def surv_value(effects, inv, k=K_SURV):
    """Value of changes to max HP, armor, dodge, regeneration and lifesteal from a list [key, value, text_key],
    computed in the target state (target_state)."""
    st, wave = target_state(inv["stats"], inv.get("wave", 1)); ws = inv["weapons"]
    st2 = _apply(st, effects)
    if st2 == st:
        return 0.0
    e1 = ehp(st, ws, wave)
    return k * 100 * (ehp(st2, ws, wave) - e1) / e1


def riposte_value(effects, inv, k=weapon_value.K_DPS):
    """Riposte as a team DPS increase: buying Riposte, or changing dodge/melee/%dmg when Riposte is already owned."""
    st = inv["stats"]; wave = inv.get("wave", 1); level = inv.get("level", 0)
    n_own = sum(1 for i in inv.get("items", []) if i == "item_riposte")
    n_new = n_own + sum(1 for key, v, tk in effects if tk == "EFFECT_DEAL_DMG_WHEN_DODGE")
    if n_new == 0:
        return 0.0
    st2 = dict(st)
    for key, v, tk in effects:
        if str(key).startswith("stat_") and (not tk or tk in weapon_value.NORMAL_TK):
            st2[key] = st2.get(key, 0) + v
    team = weapon_value.team_dps(inv["weapons"], st, level, wave)
    d = riposte_dps(st2, wave, n_new) - riposte_dps(st, wave, n_own)
    return k * 100 * d / max(team, 1e-6)
