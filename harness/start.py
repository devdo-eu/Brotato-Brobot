"""Brotato starting weapon choice (bridge: a "start" message with starting_weapons, answer {"weapon": id}).

Heuristics choose in the shop classes (policies.*Shop.choose_start), the model gets a choice question with a weapon
per option. The option description is only the weapon data from the bridge (_item): name, type, damage, time between attacks, range,
scaling, number of projectiles and price, without heuristic ratings or hints.
"""
import hashlib
import json
import random

START_INSTRUCTIONS = (
    "You are about to start a run of Brotato, a top-down arena shooter. Your weapons aim and fire on their own at "
    "nearby enemies; you only choose where to move. A run lasts 20 waves; between waves you spend materials on "
    "items and more weapons, and two copies of the same weapon merge into a stronger one. "
)
START_CHOOSE = "Choose the weapon to start the run with."

STAT_NAMES = {
    "stat_melee_damage": "Melee Damage", "stat_ranged_damage": "Ranged Damage",
    "stat_elemental_damage": "Elemental Damage", "stat_engineering": "Engineering", "stat_max_hp": "Max HP",
    "stat_armor": "Armor", "stat_attack_speed": "Attack Speed", "stat_levels": "your level",
    "stat_dodge": "Dodge", "stat_range": "Range", "stat_speed": "Speed", "stat_luck": "Luck",
}


def weapon_name(it):
    wid = it.get("weapon_id") or it["id"]
    return wid.removeprefix("weapon_").replace("_", " ")


def weapon_text(it, price=True):
    """Weapon description for the model from the _item and _wstats (base) fields; the in-game cooldown in frames at 60/s."""
    b = it.get("base") or {}
    parts = [f"{weapon_name(it)}: {'melee' if it.get('type') == 'melee' else 'ranged'}",
             f"{b.get('damage')} damage per hit"]
    if b.get("nb_projectiles", 1) and b.get("nb_projectiles", 1) > 1:
        parts.append(f"{b['nb_projectiles']} projectiles per shot")
    if b.get("cooldown") is not None:
        parts.append(f"one attack every {b['cooldown'] / 60.0:.2f} s")
    if b.get("max_range") is not None:
        parts.append(f"range {b['max_range']}")
    sc = [f"{round(k[1] * 100)}% of {STAT_NAMES.get(k[0], k[0])}" for k in b.get("scaling_stats", [])]
    if sc:
        parts.append("damage grows with " + " and ".join(sc))
    if price:
        parts.append(f"shop price {it.get('value')}")
    return ", ".join(parts)


def state_text(msg):
    ch = (msg.get("char") or "").removeprefix("character_").replace("_", " ")
    return f"Character: {ch}. Danger level 0. {len(msg['starting_weapons'])} starting weapons are offered."


class ModelStart:
    """A choice question to /v1/systemone, options shuffled by a seed-dependent permutation (like ModelMove)."""

    def __init__(self, seed, model, endpoint=None):
        import systemone  # client from the DRL harness, copied into the image
        self.systemone = systemone
        self.seed, self.model, self.endpoint = seed, model, endpoint
        self.last = None

    def choose_start(self, msg):
        opts = [(w["id"], weapon_text(w)) for w in msg["starting_weapons"]]
        key = json.dumps([self.seed, "start"])
        random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")).shuffle(opts)
        res = self.systemone.choose(self.model, state_text(msg), START_INSTRUCTIONS + START_CHOOSE, opts,
                                    endpoint=self.endpoint)
        choice = res.get("choice")
        ids = [o for o, _ in opts]
        self.last = {"choice": choice, "latency_s": res.get("latency_s"), "order": ids,
                     "probabilities": res.get("probabilities")}
        if choice not in ids:
            # answer outside the options: the character's first weapon (like the bridge without a choice), recorded as invalid
            self.last["invalid_choice"] = choice
            choice = msg["starting_weapons"][0]["id"]
        return choice
