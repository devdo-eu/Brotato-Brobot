"""Brotato shop state encoder without numpy, like encode.py for movement.

Input: a bridge message of type shop (msg: inv, items, reroll_price) plus the number of rerolls in this shop and the number of players.
Tokens: 0 player, then weapons (up to 6, order as in inv.weapons, index = discard argument), offers (4 slots),
inventory items (unique ids with counts, up to N_INV). Each token: category, id (VOCAB dictionary, 0 unknown),
F numeric features. Actions (A = 16): buy 0–3, lock 0–3, reroll, go, discard 0–5; mask of legal ones.
"""
import math

CATS = ("player", "weapon", "offer", "item")
N_W, N_O, N_INV = 6, 4, 32
T = 1 + N_W + N_O + N_INV
A = 16
ACT_BUY, ACT_LOCK, ACT_REROLL, ACT_GO, ACT_DISC = 0, 4, 8, 9, 10
STATS = ("stat_armor", "stat_attack_speed", "stat_crit_chance", "stat_dodge", "stat_elemental_damage", "stat_engineering",
         "stat_harvesting", "stat_hp_regeneration", "stat_lifesteal", "stat_luck", "stat_max_hp", "stat_melee_damage",
         "stat_percent_damage", "stat_range", "stat_ranged_damage", "stat_speed")
# effect keys of offers and items (most frequent in m1_teach s1001–1029); the rest into the "other" bucket
EFF = STATS + ("knockback", "consumable_heal", "xp_gain", "fossil_count", "stat_all", "stat_curse", "effect_burning",
               "number_of_enemies", "effect_lightning_on_hit", "effect_gain_stat_every_killed_enemies", "effect_landmines",
               "pickup_range", "fog_visibility", "gold_on_crit_kill", "pierce_on_crit", "effect_garden", "bounce_on_crit",
               "effect_explode", "items_price", "effect_turret", "timed_slow_on_hit", "bonus_damage_against_targets_below_hp",
               "bonus_damage_against_targets_above_hp", "enemy_health", "enemy_damage", "enemy_speed", "harvesting_growth",
               "lock_current_weapons", "minimum_weapon_cooldowns", "extra_enemies_next_wave", "hp_start_next_wave",
               "dodge_cap", "hp_cap", "speed_cap", "free_rerolls", "reroll_price", "materials_on_kill", "structure")
EFF_I = {k: i for i, k in enumerate(EFF)}
N_EFF = len(EFF) + 1  # + other
# features: shared (12) + weapon (8) + effects (N_EFF) + player (8 + 16 stats)
F_COM, F_W, F_P = 12, 8, 24
F = F_COM + F_W + N_EFF + F_P
O_W, O_E, O_P = F_COM, F_COM + F_W, F_COM + F_W + N_EFF


def slog(x):
    return math.copysign(math.log1p(abs(x)), x)


def eff_vec(effects, out, scale=1.0):
    for e in effects or []:
        k = e[0] if e[0] else e[2]
        try:
            v = float(e[1])
        except (TypeError, ValueError):
            v = 1.0
        i = EFF_I.get(k, len(EFF))
        out[O_E + i] += slog(v) * scale / 3.0


def weapon_feats(w, out, gold):
    st = w.get("stats") or {}
    out[O_W + 0] = slog(st.get("damage", 0)) / 4
    out[O_W + 1] = slog(st.get("cooldown", 0)) / 4
    out[O_W + 2] = st.get("crit_chance", 0)
    out[O_W + 3] = slog(st.get("max_range", 0)) / 6
    out[O_W + 4] = st.get("lifesteal", 0)
    out[O_W + 5] = 1.0 if w.get("type") == "melee" else 0.0
    out[O_W + 6] = slog(w.get("dmg_last_wave", 0) or 0) / 8
    out[O_W + 7] = slog(w.get("sell", 0) or 0) / 5


def fam_set(ws):
    """Number of weapons per family (weapon_id) and per set (sets) in the inventory."""
    fam, sets = {}, {}
    for w in ws:
        f = w.get("weapon_id") or w["id"]
        fam[f] = fam.get(f, 0) + 1
        for z in w.get("sets") or []:
            sets[z] = sets.get(z, 0) + 1
    return fam, sets


def margins(msg):
    """Gold margin for a reroll in HelperShop rule units: m1 = gold − reroll price − max(30, cheapest offer)
    (ordinary reroll), m2 = gold − reroll price − cheapest offer (extra LOCK2 reroll in co-op)."""
    gold, rp = msg["inv"].get("gold", 0), msg.get("reroll_price") or 0
    minp = min((it.get("price", 0) for it in msg.get("items") or []), default=0)
    return gold - rp - max(30, minp), gold - rp - minp


def encode(msg, rerolls, team_n, vocab, ver=1, xr=0):
    """-> (cat [T], ids [T], feats [T][F], tokmask [T], legal [A]).
    ver 3 (S3, 10.11): features of weapon families and sets in free shared fields (player 0–3, weapon and offer 10–11),
    gold margin for a reroll (player 4–5, margins) and xr: 1 when a reroll at m1 < 0 already happened in this wave (player 6)."""
    inv = msg["inv"]
    gold = inv.get("gold", 0)
    cat, ids, X, tm = [0] * T, [0] * T, [[0.0] * F for _ in range(T)], [0] * T
    p = X[0]
    tm[0] = 1
    p[O_P + 0] = slog(gold) / 6
    p[O_P + 1] = inv.get("wave", 0) / 20
    p[O_P + 2] = inv.get("level", 0) / 20
    p[O_P + 3] = rerolls / 5
    p[O_P + 4] = slog(msg.get("reroll_price") or 0) / 5
    p[O_P + 5] = team_n / 4
    evo = inv.get("evolution") or {}
    p[O_P + 6] = evo.get("stat_curse", 0) / 10
    p[O_P + 7] = evo.get("stat_evolution", 0) / 5
    stats = inv.get("stats") or {}
    for i, k in enumerate(STATS):
        p[O_P + 8 + i] = slog(stats.get(k, 0)) / 4
    ef = inv.get("effects") or {}
    p[O_E + EFF_I["hp_start_next_wave"]] = (ef.get("hp_start_next_wave", 100) - 100) / 100
    p[O_E + EFF_I["lock_current_weapons"]] = 1.0 if ef.get("lock_current_weapons") else 0.0
    legal = [0] * A
    ws = inv.get("weapons") or []
    fam, sets = fam_set(ws)
    if ver >= 3:
        p[0] = len(fam) / 6
        p[1] = max(fam.values(), default=0) / 6
        p[2] = max(sets.values(), default=0) / 6
        p[3] = len(ws) / 6
        m1, m2 = margins(msg)
        p[4] = max(-2.0, min(2.0, m1 / 50))
        p[5] = max(-2.0, min(2.0, m2 / 50))
        p[6] = 1.0 if xr else 0.0
    for k, w in enumerate(ws[:N_W]):
        t = 1 + k
        cat[t], ids[t], tm[t] = 1, vocab.get(w.get("weapon_id") or w["id"], 0), 1
        x = X[t]
        x[0] = (w.get("tier", 0) or 0) / 3
        x[1] = slog(w.get("value", 0) or 0) / 5
        x[2] = 1.0
        weapon_feats(w, x, gold)
        eff_vec(w.get("effects"), x)
        if ver >= 3:
            x[10] = fam.get(w.get("weapon_id") or w["id"], 0) / 6
            x[11] = max((sets.get(z, 0) for z in w.get("sets") or []), default=0) / 6
        if not ef.get("lock_current_weapons"):
            legal[ACT_DISC + k] = 1
    for s, o in enumerate(msg["items"][:N_O]):
        t = 1 + N_W + s
        cat[t], tm[t] = 2, 1
        ids[t] = vocab.get(o.get("weapon_id") or o["id"], 0)
        x = X[t]
        x[0] = (o.get("tier", 0) or 0) / 3
        x[1] = slog(o.get("price", 0)) / 5
        x[2] = 1.0 if o.get("category") == "weapon" else 0.0
        x[3] = 1.0 if o.get("locked") else 0.0
        x[4] = 1.0 if o.get("active") else 0.0
        x[5] = 1.0 if o.get("can_buy", True) else 0.0
        x[6] = min(o.get("price", 0) / max(gold, 1), 4.0) / 4
        x[7] = 1.0 if o.get("price", 0) <= gold else 0.0
        x[8] = (o.get("max_nb", -1) or -1) / 5
        if o.get("category") == "weapon":
            weapon_feats(o, x, gold)
            if ver >= 3:
                x[10] = fam.get(o.get("weapon_id") or o["id"], 0) / 6
                x[11] = max((sets.get(z, 0) for z in o.get("sets") or []), default=0) / 6
        eff_vec(o.get("effects"), x)
        if o.get("active"):
            legal[ACT_LOCK + s] = 1
            if o.get("price", 0) <= gold and o.get("can_buy", True) is not False:
                legal[ACT_BUY + s] = 1
    cnt = {}
    for it in inv.get("items") or []:
        cnt[it] = cnt.get(it, 0) + 1
    for j, (it, n) in enumerate(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:N_INV]):
        t = 1 + N_W + N_O + j
        cat[t], ids[t], tm[t] = 3, vocab.get(it, 0), 1
        X[t][9] = slog(n) / 2
    legal[ACT_REROLL] = 1 if gold >= (msg.get("reroll_price") or 0) else 0
    legal[ACT_GO] = 1
    return cat, ids, X, tm, legal


def label(reply):
    a = reply.get("action", "go")
    if a == "buy":
        return ACT_BUY + int(reply["slot"])
    if a == "lock":
        return ACT_LOCK + int(reply["slot"])
    if a == "reroll":
        return ACT_REROLL
    if a == "discard":
        return ACT_DISC + int(reply["weapon"])
    return ACT_GO


def kind(lab):
    return "buy" if lab < 4 else "lock" if lab < 8 else "reroll" if lab == 8 else "go" if lab == 9 else "discard"


# enc 4 (S4: upgrade and crate from the model in the RL CPU). Same network, tokens and 16 actions as the shop. Player
# token: field 7 = 1 upgrade, field 8 = 1 crate, field 9 = 1 after a reroll of this upgrade, field 10 = slog(recycle) / 5.
# Upgrade: options in the offer slots (price 0), buy 0–3 = pick, reroll = reroll (the bridge sends reroll_price),
# the rest forbidden. Crate: the item in slot 0, buy 0 = take, go = recycle. The shop in enc 4 as in enc 3.
P_UP, P_BOX, P_RR, P_REC = 7, 8, 9, 10


def _as_shop(msg, items):
    return {"inv": msg["inv"], "items": [dict(o, active=True, price=0, can_buy=True) for o in items[:N_O]],
            "reroll_price": msg.get("reroll_price") or 0}


def encode_up(msg, team_n, vocab, rr_used=0):
    """Upgrade state -> (cat, ids, X, tm, legal); legal: buy 0..len(options)-1, reroll with reroll_price and gold >= price
    if this upgrade was not rerolled yet."""
    cat, ids, X, tm, _ = encode(_as_shop(msg, msg["options"]), 0, team_n, vocab, 3, 0)
    X[0][P_UP], X[0][P_RR] = 1.0, 1.0 if rr_used else 0.0
    legal = [0] * A
    for s in range(min(len(msg["options"]), N_O)):
        legal[ACT_BUY + s] = 1
    rp = msg.get("reroll_price")
    if rp is not None and not rr_used and msg["inv"].get("gold", 0) >= rp:
        legal[ACT_REROLL] = 1
    return cat, ids, X, tm, legal


def encode_box(msg, team_n, vocab):
    """Crate state -> (cat, ids, X, tm, legal); legal: buy 0 (take) and go (recycle)."""
    cat, ids, X, tm, _ = encode(_as_shop(msg, [msg["item"]]), 0, team_n, vocab, 3, 0)
    X[0][P_BOX], X[0][P_REC] = 1.0, slog(msg.get("recycle", 0) or 0) / 5
    legal = [0] * A
    legal[ACT_BUY] = legal[ACT_GO] = 1
    return cat, ids, X, tm, legal


def label_up(reply):
    return ACT_REROLL if reply.get("action") == "reroll" else ACT_BUY + int(reply.get("pick", 0))


def label_box(reply):
    return ACT_BUY if reply.get("take") else ACT_GO
