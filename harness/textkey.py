# Measurements from the h2/nf_shop series (heur2 movement and shop, 134 games), index 0 = wave 1. Recompute after changing HeurMove2.
WAVE_T = [20, 25, 30, 35, 40, 45, 50, 55] + [60] * 11 + [90]
N_EN = [5.7, 4.9, 8.9, 11.7, 12.4, 12.1, 23.2, 19.3, 19.8, 32.3, 21.6, 23.2, 29.6, 31.0, 53.1, 34.2, 23.1, 40.3, 55.7, 20.3]
STILL_EN = [.07, .08, .12, .14, .09, .06, .07, .17, .02, .07, .07, .05, .07, .22, .10, .05, .08, .06, .08, .25]
HITS = [.01, .19, .02, 0, .02, .09, .15, .09, .28, .77, .51, .46, .44, .18, .48, 1.80, 1.15, 2.28, 5.02, 3.35]
HITS_STILL = [0] * 14 + [.01, 0, 0, .01, .02, .53]
DMG = [0, .4, .1, 0, .1, .4, .7, .6, 1.7, 5.2, 4.9, 3.7, 4.4, 1.7, 4.5, 26.9, 19.4, 39.5, 83.4, 71.1]
MATS = [26, 46, 64, 72, 137, 151, 192, 178, 370, 368, 299, 359, 304, 273, 287, 399, 391, 355, 484, 394]
LEVELS_PER_WAVE = 1.1
LEVEL_VALUE = 7.5     # mean result of the chosen upgrade (about 6.5) + 1 max HP per upgrade
DPS_W = 0.8           # points per 1% DPS, as in the weapon step


def _future(inv):
    return range(min(inv["wave"], 19), 20)


def _avg(tab, inv):
    r = _future(inv)
    return sum(tab[i] for i in r) / len(r)


def _left(inv):
    return max(20 - inv["wave"], 1)


def _stat(inv, it, key):
    """Stats after a purchase: inv plus the ordinary effects of this item."""
    return inv["stats"].get(key, 0) + sum(v for k, v, tk in it.get("effects", []) if k == key and not tk)


def _drain(inv):
    return inv.get("effects", {}).get("lose_hp_per_second", 0) > 0


def tk_still(key, val, it, inv, w):
    if key in ("stat_armor", "stat_dodge"):
        r = _future(inv)
        share = sum(HITS_STILL[i] for i in r) / max(sum(HITS[i] for i in r), 1e-9)
    else:
        share = _avg(STILL_EN, inv)
    return w.get(key, 0.0) * val * share


def tk_next_wave(key, val, it, inv, w):
    nxt = min(inv["wave"], 19)
    if key == "xp_gain":
        return val / 100 * LEVELS_PER_WAVE * LEVEL_VALUE
    if key == "enemy_damage":
        return -val / 100 * DMG[nxt]
    if key == "enemy_health":
        return -DPS_W * 100 * val / (100 + val) / _left(inv)
    return w.get(key, 0.0) * val / _left(inv)


def tk_end_of_wave(key, val, it, inv, w):
    return w.get(key, 0.0) * val * (_left(inv) - 1) / 2


def tk_interval(key, val, it, inv, w):
    return w.get(key, 0.0) * val * (_avg(WAVE_T, inv) / 5 - 1) / 2


def tk_level_up(key, val, it, inv, w):
    return w.get(key, 0.0) * val * LEVELS_PER_WAVE * _left(inv) / 2


def tk_on_hit(key, val, it, inv, w):
    hits = _avg(HITS, inv) + (_avg(WAVE_T, inv) if _drain(inv) else 0)
    return w.get(key, 0.0) * val * hits / 2


def tk_unique_weapon(key, val, it, inv, w):
    return w.get(key, 0.0) * val * len({x["weapon_id"] for x in inv["weapons"]})


def tk_stomach(key, val, it, inv, w, fruits=4):
    return w.get(key, 0.0) * val * min(8, fruits) * _left(inv) / 2


LINKS = {  # my_id -> function X(inv, it) and nb
    "item_stone_skin": (lambda inv, it: inv["stats"].get("stat_armor", 0), 1),
    "item_power_generator": (lambda inv, it: _stat(inv, it, "stat_speed"), 1),
    "item_retromations_hoodie": (lambda inv, it: inv["stats"].get("stat_dodge", 0), 1),
    "item_lucky_coin": (lambda inv, it: inv["stats"].get("stat_crit_chance", 0), 1),
    "item_padding": (lambda inv, it: inv["gold"] + MATS[min(inv["wave"], 19)] / 2, 80),
    "item_coil": (lambda inv, it: 5, 1),
    "item_community_support": (lambda inv, it: _avg(N_EN, inv), 1),
    "item_estys_couch": (lambda inv, it: _stat(inv, it, "stat_speed"), -1),
    "item_fried_rice": (lambda inv, it: 0, 1),
}


def tk_link(key, val, it, inv, w):
    x, nb = LINKS.get(it.get("id", ""), (lambda inv, it: 0, 1))
    return w.get(key, 0.0) * int(val * x(inv, it) / nb)


def tk_zero(key, val, it, inv, w):
    """Riposte, Improved Tools, Cyberball, Baby Elephant: with dodge ~ 0, no structures and no Luck they give 0."""
    return 0.0


TEXT_KEY_SCORE = {
    "effect_stat_while_not_moving": tk_still,
    "effect_stat_next_wave": tk_next_wave,
    "effect_gain_stat_end_of_wave": tk_end_of_wave,
    "EFFECT_TEMP_STATS_PER_INTERVAL": tk_interval,
    "EFFECT_STAT_ON_LEVEL_UP": tk_level_up,
    "effect_on_hit": tk_on_hit,
    "effect_unique_weapon_bonus": tk_unique_weapon,
    "EFFECT_CONSUMABLE_STAT_WHILE_MAX_LIMITED": tk_stomach,
    "EFFECT_GAIN_STAT_FOR_EVERY_STAT": tk_link,
    "EFFECT_GAIN_STAT_FOR_EVERY_PERM_STAT": tk_link,
    "EFFECT_GAIN_STAT_FOR_EVERY_ENEMY": tk_link,
    "EFFECT_GAIN_STAT_FOR_EVERY_BURNING_ENEMY": tk_link,
    "EFFECT_DEAL_DMG_WHEN_DODGE": tk_zero,
    "effect_structures_cooldown_reduction": tk_zero,
    "EFFECT_DEAL_DMG_WHEN_DEATH": tk_zero,
    "EFFECT_DEAL_DMG_WHEN_PICKUP_GOLD": tk_zero,
}
