"""Brotato shop decided by the system one model (--shop-policy model).

Three decisions through /v1/systemone: upgrade (options from the bridge), crate (take or recycle) and shop (buy a slot,
reroll, next wave). Option descriptions are just game data from the bridge: name, tier, price, effect text from the game
(effects_detail, Effect.get_text), for weapons data from start.weapon_text and merging with the owned weapon.
Without item_score and without heuristic hints. The score_each question in two orders: list in game order
and reversed, option score = mean of both (probe goprobe3: the "go" score depends on position in the list, 1.2 at the end
versus 2.5 at the start). Rerolls limited to MAX_REROLLS per shop so that the shop always ends.
"""
import re

import start

SHOP_INSTRUCTIONS = (
    "You are playing Brotato, a top-down arena shooter. Your weapons aim and fire on their own at nearby enemies; "
    "you only choose where to move during a wave. A run lasts 20 waves; between waves you spend materials on items "
    "and weapons. You can hold at most 6 weapons. Buying a weapon you own at the same tier merges the two into the "
    "next tier only when all 6 weapon slots are full; with a free slot the new copy takes that slot. "
    "When all 6 weapon slots are full and the shop offers a weapon you cannot add or merge, you can sell a weapon "
    "you hold for materials, which frees its slot. "
)
UPGRADE_CHOOSE = "You leveled up. Choose one stat upgrade."
BOX_CHOOSE = "You found a crate. Take the item or recycle it for materials."
SHOP_CHOOSE = "You are in the shop between waves. Choose your next action."

STAT_LABEL = dict(start.STAT_NAMES, stat_hp_regeneration="HP Regeneration", stat_lifesteal="Life Steal",
                  stat_percent_damage="Damage %", stat_crit_chance="Crit Chance", stat_harvesting="Harvesting")
TIERS = ["I", "II", "III", "IV"]
MAX_WEAPONS = 6  # weapon_slot of the starting character (character_well_rounded)
# Levels of scoring one shop option in score_each (words as describe.SCORE_LEVELS, for purchases).
SCORE_LEVELS = ["a mistake that makes the run worse", "a bad choice", "neutral, neither helps nor hurts",
                "a good choice", "the best choice in this situation"]


def item_name(it):
    return (it.get("weapon_id") or it["id"]).split("_", 1)[-1].replace("_", " ")


def plain(txt):
    """Effect text from the game without BBCode: the stat icon replaced by its name, colours removed."""
    txt = re.sub(r"\[img=[^\]]*\]res://items/stats/([a-z_]+)\.png\[/img\]",
                 lambda m: " " + STAT_LABEL.get("stat_" + m.group(1), m.group(1).replace("_", " ")), txt)
    return " ".join(re.sub(r"\[/?[a-z]+(=[^\]]*)?\]", "", txt).split())


def effects_text(it):
    """Effect texts from the game (effects_detail[].text); an effect without text as key and value."""
    det = it.get("effects_detail")
    if det is None:
        det = [{"key": k, "value": v} for k, v, _ in it.get("effects", [])]
    out = []
    for e in det:
        if e.get("text"):
            out.append(plain(e["text"]))
        elif e.get("key"):
            out.append(f"{STAT_LABEL.get(e['key'], e['key'])} {e['value']:+}")
    return "; ".join(out) or "no effects"


def option_text(it, inv):
    tier = TIERS[min(it.get("tier", 0), 3)]
    if it.get("category") == "weapon":
        txt = f"weapon {start.weapon_text(it, price=False)}, tier {tier}"
        same = sum(1 for w in inv.get("weapons", []) if w.get("weapon_id") == it.get("weapon_id")
                   and w.get("tier") == it.get("tier"))
        # base_shop.gd buy_weapon: merging on purchase only without a free slot (my_id with tier, tier IV without
        # upgrades_into); with a free slot a second copy, and the bridge has no merge action. Full slots without a pair: can_buy false.
        full = len(inv.get("weapons", [])) >= MAX_WEAPONS
        if same and full and it.get("tier", 0) < 3:
            txt += f"; you own {same} of this weapon at this tier and all {MAX_WEAPONS} slots are full, buying merges them into tier {TIERS[it.get('tier', 0) + 1]}"
        elif same and not full:
            txt += f"; you own {same} of this weapon at this tier, buying adds a separate copy in a free slot"
        if it.get("effects_detail"):
            txt += "; " + effects_text(it)
        return txt
    txt = f"{item_name(it)} (tier {tier}): {effects_text(it)}"
    if it.get("max_nb", -1) > 0:
        txt += f"; limit {it['max_nb']} per run"
    return txt


def state_text(inv, extra=""):
    st = inv.get("stats", {})
    stats = ", ".join(f"{STAT_LABEL.get(k, k)} {v}" for k, v in st.items() if v)
    ws = ", ".join(f"{item_name(w)} tier {TIERS[min(w.get('tier', 0), 3)]} ({w.get('dmg_last_wave', 0)} damage last wave)"
                   for w in inv.get("weapons", []))
    counts = {}
    for i in inv.get("items", []):
        counts[i] = counts.get(i, 0) + 1
    items = ", ".join(i.split("_", 1)[-1].replace("_", " ") + (f" x{n}" if n > 1 else "") for i, n in counts.items())
    return (f"Wave {inv.get('wave')} of 20 finished, level {inv.get('level')}, {inv.get('gold')} materials. "
            f"Stats: {stats or 'all zero'}. Weapons ({len(inv.get('weapons', []))} of 6): {ws or 'none'}. "
            f"Items: {items or 'none'}.{extra}")


class ModelShop:
    MAX_REROLLS = 5
    MAX_SELLS = 2

    def __init__(self, seed, model=None, endpoint=None, **_):
        import systemone  # client from the DRL harness, copied into the image
        if not model:
            raise ValueError("--shop-policy model wymaga --model")
        self.systemone = systemone
        self.seed, self.model, self.endpoint = seed, model, endpoint
        self.last = None
        self.latencies = []
        self.invalid = 0
        self.rerolls_wave, self.rerolls, self.sells = None, 0, 0

    def score(self, text, choose, opts):
        """One score_each query: a score for each option in the given order."""
        questions = {f"o{k}": {"type": "score", "criteria": SCORE_LEVELS, "instructions":
                               SHOP_INSTRUCTIONS + choose + f" How good is this action now? Action: {t}"}
                     for k, (_, t) in enumerate(opts)}
        data, times, failed = self.systemone.ask(self.model, text, questions, endpoint=self.endpoint)
        return {oid: float(data["answers"][f"o{k}"]["score"]) for k, (oid, _) in enumerate(opts)}, times["total"]

    def ask(self, kind, text, choose, opts, fallback):
        """opts in game order; choice = highest mean score from the straight and reversed lists,
        on a tie the option earlier in game order. A response error falls back."""
        ids = [o for o, _ in opts]
        try:
            fwd, t1 = self.score(text, choose, opts)
            rev, t2 = self.score(text, choose, opts[::-1])
            vals = {o: (fwd[o] + rev[o]) / 2 for o in ids}
            choice = max(ids, key=lambda o: (vals[o], -ids.index(o)))
        except Exception as e:  # noqa: BLE001
            fwd = rev = vals = None
            t1, t2 = 0.0, 0.0
            choice = f"error: {e}"[:200]
        lat = round(t1 + t2, 3)
        self.latencies.append(lat)
        # State and option text in the record: the question of what the model saw is settled from the log (e.g. the Weird Ghost effect).
        self.last = {"choice": choice, "latency_s": lat, "order": ids, "values": vals, "values_fwd": fwd,
                     "values_rev": rev, "text": text, "options": dict(opts)}
        if choice not in ids:
            self.invalid += 1
            self.last["invalid_choice"] = choice
            choice = fallback
        return choice

    def choose_start(self, weapons):
        return weapons[0]["id"]

    def upgrade(self, m):
        opts = [(f"u{i}", option_text(o, m["inv"])) for i, o in enumerate(m["options"])]
        c = self.ask("upgrade", state_text(m["inv"]), UPGRADE_CHOOSE, opts, "u0")
        return {"pick": int(c[1:])}

    def item_box(self, m):
        opts = [("take", "take " + option_text(m["item"], m["inv"])),
                ("recycle", f"recycle it for {m.get('recycle')} materials")]
        return {"take": self.ask("box", state_text(m["inv"]), BOX_CHOOSE, opts, "take") == "take"}

    def shop(self, m):
        inv = m["inv"]
        if self.rerolls_wave != inv["wave"]:
            self.rerolls_wave, self.rerolls, self.sells = inv["wave"], 0, 0
        gold = inv["gold"]
        opts = []
        for i, it in enumerate(m["items"]):
            if not it["active"] or it["price"] > gold or (it["category"] == "weapon" and not it.get("can_buy", False)):
                continue
            opts.append((f"b{i}", f"buy for {it['price']} materials: " + option_text(it, inv)))
        if self.rerolls < self.MAX_REROLLS and gold >= m["reroll_price"]:
            opts.append(("reroll", f"reroll the shop for {m['reroll_price']} materials (new random offers)"))
        # Selling a weapon (bridge discard action, the recycle button in the game shop): price from inv.weapons[k].sell.
        # Under the same conditions as the heur2 swap (HeurShop2._swap, user decision 26.10): full weapon slots,
        # an offered weapon that can be neither added nor merged (can_buy false), without lock_current_weapons. The tier and v
        # thresholds from heur2 are absent here, the model judges profitability. At most MAX_SELLS per shop. When selling with 1-2 weapons
        # (bm/_sell, nimble s101-104) the model sold a freshly bought weapon for 3-5 materials.
        ws = inv.get("weapons", [])
        blocked = [it for it in m["items"] if it["active"] and it["category"] == "weapon" and not it.get("can_buy", True)]
        if (self.sells < self.MAX_SELLS and len(ws) >= MAX_WEAPONS and blocked
                and not inv.get("effects", {}).get("lock_current_weapons")):
            names = " or ".join(f"{item_name(it)} tier {TIERS[min(it.get('tier', 0), 3)]} for {it['price']} materials"
                                for it in blocked)
            for k, w in enumerate(ws):
                if "sell" in w:
                    opts.append((f"s{k}", f"sell your {item_name(w)} tier {TIERS[min(w.get('tier', 0), 3)]} for "
                                          f"{w['sell']} materials; the free slot would let you buy {names} from the shop"))
        opts.append(("go", "leave the shop and start the next wave, keeping the materials"))
        n_off = sum(1 for it in m["items"] if it["active"])
        extra = f" The shop has {n_off} offers left, {sum(1 for o, _ in opts if o.startswith('b'))} affordable."
        if blocked:
            extra += f" {len(blocked)} weapon offers cannot be bought while all {MAX_WEAPONS} weapon slots are full."
        c = self.ask("shop", state_text(inv, extra), SHOP_CHOOSE, opts, "go")
        if c == "reroll":
            self.rerolls += 1
            return {"action": "reroll"}
        if c.startswith("b"):
            return {"action": "buy", "slot": int(c[1:])}
        if c.startswith("s"):
            self.sells += 1
            return {"action": "discard", "weapon": int(c[1:])}
        return {"action": "go"}
