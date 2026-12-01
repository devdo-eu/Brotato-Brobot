"""The "what the bot sees" stream for viewer mode (run.py --watch-feed PORT).

Read-only: explanations are computed after the reply is sent to the bridge, on the same policy methods (_gap, _contact_w,
_extra_cost, _prox, _place_cost, _goal, _score, _lock_rank), without changing its state. Without the run.py flag this module is
not imported. Server (stdlib http.server in a thread): / panel (watch_panel.html), /feed SSE with the latest state, /state JSON,
/bag backpack wave by wave (: what arrived in the wave and from where, solo valuation, rejected offers; separate from /feed,
because it grows with the game, while /feed runs 10 times per second; the panel fetches it when bag_v changes).
POST /pause toggles the viewer pause (?on=1 or ?on=0 sets it directly): after sending the reply run.py
calls hold(), which waits until resumed. The bridge then stands in _ask on the next message, so the game, the pacer.gd tempo
and the policy stand still together; run.py subtracts the pause time from the limit and wall_s.
"""
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import kinematics
import policies
import survival
import weapon_value

DIRS = kinematics.DIRS
PANEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watch_panel.html")
TRACK_R = 900.0     # threat tracks up to this distance from the character
MAX_ITEMS = 400     # materials and fruits on the map (message size limit)


def _r(x, n=1):
    return round(x, n) if isinstance(x, float) else x


class Feed:
    def __init__(self, host, port, seed):
        self.seed = seed
        self.cond = threading.Condition()
        self.seq = 0
        self.state = {"seed": seed, "move": None, "shop": None, "bar": {}, "shop_log": []}
        self.inv = None
        self.dps = self.ehp = None
        self.bag = []       # backpack waves: {wave, got, rejected, sold, rerolls, locks}
        self.view = None    # offers of the current shop roll (for the rejected ones on reroll or exit)
        self.paused = False
        self.paused_s = 0.0  # total time of pauses in the game
        feed = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/feed"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    last = -1
                    try:
                        while True:
                            with feed.cond:
                                feed.cond.wait_for(lambda: feed.seq != last, timeout=15)
                                seq, body = feed.seq, json.dumps(feed.state)
                            if seq == last:
                                self.wfile.write(b": ping\n\n")
                            else:
                                self.wfile.write(b"data: " + body.encode() + b"\n\n")
                                last = seq
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionError):
                        return
                elif self.path.startswith("/state"):
                    with feed.cond:
                        body = json.dumps(feed.state).encode()
                    self._send(body, "application/json")
                elif self.path.startswith("/bag"):
                    with feed.cond:
                        body = json.dumps(feed.bag).encode()
                    self._send(body, "application/json")
                elif self.path == "/" or self.path.startswith("/?"):
                    with open(PANEL, "rb") as f:
                        self._send(f.read(), "text/html; charset=utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if not self.path.startswith("/pause"):
                    self.send_response(404)
                    self.end_headers()
                    return
                q = self.path.partition("?")[2]
                on = None if "on=" not in q else q.split("on=", 1)[1][:1] == "1"
                feed.set_pause(on)
                self._send(json.dumps({"paused": feed.paused}).encode(), "application/json")

            def _send(self, body, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer((host, port), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def _push(self, **kw):
        with self.cond:
            self.state.update(kw)
            self.state["t"] = time.time()
            self.seq += 1
            self.cond.notify_all()

    # ---- viewer pause ----
    def set_pause(self, on=None):
        """on None toggles; the state goes to /feed, at the moment of the pause the panel refreshes the character card and the backpack."""
        with self.cond:
            self.paused = (not self.paused) if on is None else bool(on)
            self.state["paused"] = self.paused
            self.state["paused_s"] = _r(self.paused_s)
            self.state["t"] = time.time()
            self.seq += 1
            self.cond.notify_all()

    def hold(self):
        """Called by run.py after every reply to the bridge: waits while the pause lasts; returns the waiting time in s."""
        with self.cond:
            if not self.paused:
                return 0.0
            t = time.monotonic()
            self.cond.wait_for(lambda: not self.paused)
            dt = time.monotonic() - t
            self.paused_s += dt
            self.state["paused_s"] = _r(self.paused_s)
            return dt

    def _guard(self, fn, *a):
        try:
            fn(*a)
        except Exception as e:  # the explanation never interrupts the game
            self._push(error=f"{fn.__name__}: {type(e).__name__}: {e}"[:300])

    # ---- movement ----
    def on_move(self, pol, s, reply, prev_dir):
        self._guard(self._move, pol, s, reply, prev_dir)

    def _move(self, pol, s, reply, prev_dir):
        p = s["player"]
        bar = dict(self.state.get("bar") or {}, wave=s.get("wave"), t_left=_r(s.get("t_left")), hp=p.get("hp"),
                   max_hp=p.get("max_hp"), gold=p.get("gold"))
        mv = {"f": s.get("f"), "dir": reply.get("dir", 0), "map": kinematics.bounds(s), "player": {
            "pos": p["pos"], "r": p.get("r") or 20.0, "speed": p.get("speed")}}
        if isinstance(pol, policies.BasicMove):
            mv.update(explain_move(pol, s, prev_dir))
            mv["agree"] = mv["best"] == reply.get("dir", 0)
            self.n_move = getattr(self, "n_move", 0) + 1
            self.n_disagree = getattr(self, "n_disagree", 0) + (not mv["agree"])
            mv["n_move"], mv["n_disagree"] = self.n_move, self.n_disagree
        mv["enemies"] = [{"pos": e["pos"], "r": e.get("r") or 16.0, "type": (e.get("type") or "").replace("_stats", ""),
                          "boosted": bool(e.get("boosted")), "state": e.get("state"), "hp": e.get("hp")}
                         for e in s["enemies"]]
        mv["projectiles"] = [{"pos": q["pos"], "r": q.get("r") or 8.0, "slash": q.get("slash", {}).get("seg") if q.get("slash") else None}
                             for q in s["projectiles"]]
        mv["materials"] = [m[:2] for m in s.get("materials", [])[:MAX_ITEMS]]
        mv["consumables"] = [c["pos"] for c in s.get("consumables", [])[:MAX_ITEMS]]
        st = dict(self.state.get("stats") or {})
        st["live"] = {k: p.get(k) for k in ("hp", "max_hp", "armor", "dodge", "speed", "level", "xp", "gold")}
        self._push(move=mv, bar=bar, stats=st)

    # ---- shop, upgrades, crates ----
    def on_shop(self, pol, typ, m, reply):
        self._guard(self._shop, pol, typ, m, reply)

    def _shop(self, pol, typ, m, reply):
        inv = m.get("inv") or {}
        st = dict(self.state.get("stats") or {}, wave=inv.get("wave"), stat=inv.get("stats") or {})
        if not isinstance(pol, policies.HelperShop):
            self._push(shop={"type": typ, "reply": reply}, stats=st)
            return
        with self.cond:
            self._bag(pol, typ, m, reply)
            self.bag_v = getattr(self, "bag_v", 0) + 1
        self.dps, self.ehp, pet = team_dps_ehp(pol, inv)
        bar = dict(self.state.get("bar") or {}, wave=inv.get("wave"), gold=inv.get("gold"), dps=_r(self.dps),
                   ehp=_r(self.ehp), pet_pct=_r(pet), level=inv.get("level"))
        ex = explain_shop(pol, typ, m, reply)
        log = (self.state.get("shop_log") or [])[-59:] + [{"wave": inv.get("wave"), "type": typ, "what": ex["what"]}]
        self._push(shop=ex, bar=bar, shop_log=log, stats=st, bag_v=self.bag_v)

    # ---- backpack ----
    def _bag_wave(self, w):
        if not self.bag or self.bag[-1]["wave"] != w:
            self.bag.append({"wave": w, "got": [], "rejected": [], "sold": [], "rerolls": 0, "locks": 0})
        return self.bag[-1]

    def _bag(self, pol, typ, m, reply):
        """Backpack entry from a decision: purchase, upgrade, crate, sale; on reroll or exit the roll offers that
        were not bought go to rejected with a reason. Wave 0: weapon and items from the first inv (start). Valuation before the
        decision, on the inv from the message (m). Wave w = shop, upgrades and crates after wave w."""
        inv = m.get("inv") or {}
        if not self.bag and inv:
            b0 = self._bag_wave(0)
            b0["got"] += [{"src": "start", "name": _item_name(w), "cat": "weapon", "tier": w.get("tier", 0)} for w in inv.get("weapons", [])]
            b0["got"] += [{"src": "start", "name": _item_name({"id": i}), "cat": "item"} for i in inv.get("items", [])]
        b = self._bag_wave(inv.get("wave", 0))
        if typ == "upgrade":
            k = reply.get("pick")
            for i, o in enumerate(m["options"]):
                e = dict(price_row(pol, o, inv), src="upgrade")
                if i == k:
                    b["got"].append(e)
                else:
                    b["rejected"].append(dict(e, why="other upgrade", affordable=True))
            return
        if typ == "item_box":
            e = dict(price_row(pol, m["item"], inv), src="crate")
            if reply.get("take"):
                b["got"].append(e)
            else:
                b["rejected"].append(dict(e, why="melted down", affordable=True))
            return
        gold, floor = inv.get("gold", 0), pol._item_floor(inv.get("wave", 1))
        a = reply.get("action")
        if self.view is None:
            self.view = set()
        self.view |= {i for i, it in enumerate(m["items"]) if it["active"]}
        if a == "buy":
            it = m["items"][reply["slot"]]
            b["got"].append(dict(price_row(pol, it, inv), src="purchase"))
            self.view.discard(reply["slot"])
        elif a == "discard":
            w = (inv.get("weapons") or [{}])[reply.get("weapon", 0)]
            b["sold"].append({"name": _item_name(w), "tier": w.get("tier", 0), "sell": w.get("sell", 0)})
        elif a == "lock":
            b["locks"] += 1
        elif a in ("reroll", "go"):
            own = {w["weapon_id"] for w in inv.get("weapons", [])}
            kind = policies.weapon_kind(inv)
            for i in sorted(self.view):
                if i >= len(m["items"]) or not m["items"][i]["active"]:
                    continue
                it = m["items"][i]
                e = dict(price_row(pol, it, inv), src="shop", affordable=it["price"] <= gold)
                if it.get("locked"):
                    why = "locked"
                elif it["price"] > gold:
                    why = "too expensive"
                elif it["category"] == "weapon" and not it.get("can_buy", False):
                    why = "no slot"
                elif it["category"] == "weapon" and it.get("weapon_id") not in own and it.get("type") != kind:
                    why = "weapon of another type (v 0)"
                elif it["category"] != "weapon" and (e.get("v") or 0.0) < floor:
                    why = f"below threshold {floor}"
                else:
                    why = "lower v"
                row = dict(e, why=why)
                if row not in b["rejected"]:  # a locked offer carries over through consecutive rolls
                    b["rejected"].append(row)
            self.view = None
            if a == "reroll":
                b["rerolls"] += 1


def team_dps_ehp(pol, inv):
    ws, st = inv.get("weapons") or [], inv.get("stats") or {}
    if not ws:
        return None, None, None
    dps = pol._team(dict(inv, weapons=pol._wscal(inv, ws)), st, pol._bonus(inv))
    pet = sum(pol._pet({"id": iid}, inv) for iid in inv.get("items", []) if iid in getattr(pol, "PET", {})) if getattr(pol, "PETS", False) else 0.0
    return dps, survival.ehp(st, ws, inv.get("wave", 1)), pet


def explain_move(pol, s, prev_dir):
    """Costs of the 9 directions as in BasicMove.decide (same arithmetic, slow path) broken down into components."""
    p = s["player"]
    px, py = p["pos"]
    speed = p["speed"]
    pr = p["r"] or 20.0
    bounds = kinematics.bounds(s)
    threats = kinematics.threats(s)
    ox, oy = kinematics.hurt_offset(s)
    ttc_now = min((t["ttc"] for t in kinematics.time_to_contact(s, threats)), default=None)
    safe = ttc_now is None or ttc_now > pol.SAFE_TTC
    goal = pol._goal(s, safe) if threats or s["materials"] or s["consumables"] else None
    gkind = goal_kind(pol, s, goal)
    steps = int(pol.HORIZON / pol.DT)
    opts, raw = [], []
    for d, (dx, dy) in enumerate(DIRS):
        c = {"contact": 0.0, "projectile": 0.0, "spawn": 0.0, "pillar": 0.0, "proximity": 0.0, "edge": 0.0, "corner": 0.0,
             "charge": 0.0, "goal": 0.0, "course": 0.0}
        hit_t = None
        for k in range(1, steps + 1):
            t = k * pol.DT
            x = min(max(px + dx * speed * t, bounds[0] + pr), bounds[2] - pr)
            y = min(max(py + dy * speed * t, bounds[1] + pr), bounds[3] - pr)
            for th in threats:
                gap = pol._gap(th, t, x + ox, y + oy, pr)
                if gap is not None and gap < pol.MARGIN:
                    v = pol._contact_w(th) * 100.0 / (t + 0.05) * (1.0 + max(0.0, -gap) / 30.0) * pol.DT
                    c["contact" if th["kind"] == "enemy" else "projectile" if th["kind"] == "projectile" else "spawn"] += v
                    if hit_t is None or t < hit_t:
                        hit_t = t
        c["pillar"] = pol._extra_cost(threats, dx, dy, px, py, speed, bounds, ox, oy, pr)
        for th in threats:
            if th["kind"] != "enemy":
                continue
            ex = th["pos"][0] + th["vel"][0] * pol.HORIZON
            ey = th["pos"][1] + th["vel"][1] * pol.HORIZON
            c["proximity"] += pol._prox(th, math.hypot(x + ox - ex, y + oy - ey) - pr - th["r"])
        place = pol._place_cost(x, y, bounds)
        if isinstance(pol, policies.SoloMove):
            n = getattr(pol, "_crowd", 0)
            ew = pol.EDGE_W * (1.0 + n / pol.CROWD_K)
            ed = pol.CROWD_EDGE_D if n >= pol.CROWD_N else pol.EDGE_D
            edge = min(x - bounds[0], bounds[2] - x, y - bounds[1], bounds[3] - y)
            corner = min(math.hypot(x - cx, y - cy) for cx in (bounds[0], bounds[2]) for cy in (bounds[1], bounds[3]))
            c["edge"] = ew * math.exp(-edge / ed)
            c["corner"] = pol.CORNER_W * math.exp(-corner / pol.CORNER_D)
            c["charge"] = place - c["edge"] - c["corner"]
        else:
            c["edge"] = place
        if goal is not None:
            gx, gy, gw = goal
            c["goal"] = gw * math.hypot(x - gx, y - gy) / max(speed, 1.0)
        if d == prev_dir:
            c["course"] = -0.5
        total = sum(c.values())
        raw.append(total)
        opts.append({"d": d, "total": round(total, 2), "parts": {k: round(v, 2) for k, v in c.items() if abs(v) >= 0.005},
                     "hit_t": hit_t, "end": [round(x, 1), round(y, 1)]})
    best = min(range(len(opts)), key=lambda i: raw[i])
    n = getattr(pol, "_crowd", 0)
    tracks = []
    for th in threats:
        if th["kind"] == "birth" or math.hypot(th["pos"][0] - px, th["pos"][1] - py) > TRACK_R:
            continue
        pts = []
        for k in range(0, steps + 1, 2):
            t = k * pol.DT
            if th.get("slash"):
                break
            e = getattr(pol, "_charge", {}).get(th.get("id")) if th["kind"] == "enemy" else None
            if e is not None:
                if e["state"] == "winding_up":
                    run = min(max(t - (e.get("wind_left") or 0.0), 0.0), e.get("charge_duration") or 0.0)
                else:
                    run = min(t, e.get("charge_left") or 0.0)
                v = (e.get("charge_v") or 0.0) * run
                pts.append([round(th["pos"][0] + e["charge_dir"][0] * v, 1), round(th["pos"][1] + e["charge_dir"][1] * v, 1)])
            else:
                ex, ey = kinematics.at(th, t)
                pts.append([round(ex, 1), round(ey, 1)])
        if len(pts) > 1:
            tracks.append({"kind": th["kind"], "pts": pts, "charge": th.get("id") in getattr(pol, "_charge", {}),
                           "boosted": bool(th.get("boosted"))})
    lanes = []
    for e in getattr(pol, "_br", None) or []:
        if e.get("state") in ("winding_up", "charging") and e.get("charge_dir"):
            L = (e.get("charge_v") or 0.0) * ((e.get("charge_left") if e["state"] == "charging" else e.get("charge_duration")) or 0.0)
            lanes.append({"from": e["pos"], "to": [e["pos"][0] + e["charge_dir"][0] * L, e["pos"][1] + e["charge_dir"][1] * L],
                          "state": e["state"]})
    edge_d = None
    if isinstance(pol, policies.SoloMove):
        edge_d = pol.CROWD_EDGE_D if n >= pol.CROWD_N else pol.EDGE_D
    return {"options": opts, "best": best, "safe": safe, "ttc": ttc_now, "crowd": n, "edge_d": edge_d,
            "goal": {"pos": [goal[0], goal[1]], "w": goal[2], "kind": gkind} if goal else None,
            "tracks": tracks, "lanes": lanes, "horizon": pol.HORIZON}


def goal_kind(pol, s, goal):
    if goal is None:
        return None
    gx, gy, w = goal
    b = kinematics.bounds(s)
    if abs(gx - (b[0] + b[2]) / 2) < 1e-6 and abs(gy - (b[1] + b[3]) / 2) < 1e-6:
        return "center"
    if w == getattr(pol, "BUF_W", None):
        return "buffer"
    if any(abs(c["pos"][0] - gx) < 1e-6 and abs(c["pos"][1] - gy) < 1e-6 for c in s.get("consumables", [])):
        return "fruit"
    return "material"


def price_row(pol, it, inv):
    """solo valuation of one position: v as in HelperShop.shop, the _score result with a breakdown (val = VAL, pet = PETS, surv =
    survival and Riposte, stat = the rest: stats, text_key effects, pierce and bounce ΔDPS from weapon_value), for weapons the team ΔDPS%
    after adding to a free slot (weapon_value via _team, without merging)."""
    row = {"name": _item_name(it), "cat": it.get("category", "item"), "tier": it.get("tier", 0)}
    if it.get("price") is not None:
        row["price"] = it["price"]
    if it.get("category") == "weapon":
        own = {w["weapon_id"] for w in inv.get("weapons", [])}
        row["v"] = round((3.0 if it.get("weapon_id") in own else (1.5 if it.get("type") == policies.weapon_kind(inv) else 0.0))
                         + 0.2 * it.get("tier", 0), 2)
        ws = inv.get("weapons") or []
        if ws and len(ws) < weapon_value.MAX_SLOTS and it.get("base"):
            st = inv.get("stats") or {}
            base = pol._team(dict(inv, weapons=pol._wscal(inv, ws)), st, pol._bonus(inv))
            new = ws + [it]
            after = pol._team(dict(inv, weapons=pol._wscal(inv, new)), weapon_value._stats_after(st, ws, new), pol._bonus(inv))
            row["dps_pct"] = round(100 * (after - base) / max(base, 1e-6), 1)
        return row
    E = it.get("effects", [])
    sc = pol._score(it, inv)
    row["score"] = round(sc, 2)
    if it.get("price"):
        row["v"] = round(sc / max(it["price"], 1) * 10.0, 2)
    if sc > -1000.0:
        val = pol._val(E, inv) if getattr(pol, "VAL", False) else 0.0
        pet = pol._pet(it, inv) if getattr(pol, "PETS", False) else 0.0
        sv = survival.surv_value(E, inv, pol.K_SURV) + survival.riposte_value(E, inv, pol.K_DPS)
        row["parts"] = {"stat": round(sc - val - pet - sv, 2), "val": round(val, 2), "pet": round(pet, 2), "surv": round(sv, 2)}
    return row


def _item_name(it):
    return (it.get("id") or "").replace("item_", "").replace("weapon_", "")


def explain_shop(pol, typ, m, reply):
    inv = m.get("inv") or {}
    if typ == "upgrade":
        opts = [{"name": _item_name(o), "tier": o.get("tier", 0), "score": round(pol._score(o, inv), 2),
                 "v": round(pol._score(o, inv) * (1 + o.get("tier", 0)), 2)} for o in m["options"]]
        k = reply.get("pick")
        return {"type": typ, "wave": inv.get("wave"), "options": opts, "pick": k,
                "what": f"upgrade: {opts[k]['name']} (score × (1 + tier) {opts[k]['v']})" if k is not None else "upgrade"}
    if typ == "item_box":
        sc = pol._score(m["item"], inv)
        return {"type": typ, "wave": inv.get("wave"), "item": _item_name(m["item"]), "score": round(sc, 2), "take": reply.get("take"),
                "what": f"crate: {_item_name(m['item'])} {'takes' if reply.get('take') else 'recycles'} (score {sc:.2f})"}
    gold = inv.get("gold", 0)
    own = {w["weapon_id"] for w in inv.get("weapons", [])}
    kind = policies.weapon_kind(inv)
    floor = pol._item_floor(inv.get("wave", 1))
    offers = []
    for i, it in enumerate(m["items"]):
        o = {"slot": i, "name": _item_name(it), "cat": it.get("category"), "tier": it.get("tier", 0), "price": it["price"],
             "active": it["active"], "locked": bool(it.get("locked")), "afford": it["price"] <= gold}
        if it["category"] == "weapon":
            o["v"] = round((3.0 if it.get("weapon_id") in own else (1.5 if it.get("type") == kind else 0.0)) + 0.2 * it.get("tier", 0), 2)
            o["can_buy"] = bool(it.get("can_buy", False))
        else:
            sc = pol._score(it, inv)
            o["score"] = round(sc, 2)
            o["v"] = round(sc / max(it["price"], 1) * 10.0, 2)
            if getattr(pol, "PETS", False) and it.get("id") in getattr(pol, "PET", {}):
                o["pet"] = round(pol._pet(it, inv), 2)
            o["above_floor"] = o["v"] >= floor
        o["lock_rank"] = round(pol._lock_rank(it, inv, own, kind), 3) if it["active"] else 0.0
        offers.append(o)
    a = reply.get("action")
    if a == "buy":
        o = offers[reply["slot"]]
        what = f"buys {o['name']} for {o['price']} (v {o['v']}, highest available{' above floor ' + str(floor) if o['cat'] != 'weapon' else ''})"
    elif a == "reroll":
        what = (f"reroll for {m.get('reroll_price')}: nothing to buy above threshold {floor}, "
                f"{'gold ≥ price + 30' if gold >= (m.get('reroll_price') or 0) + 30 else 'extra LOCK2 reroll before leaving'}")
    elif a == "lock":
        o = offers[reply["slot"]]
        what = (f"{'unlocks' if o['locked'] else 'locks'} {o['name']} "
                f"({'too expensive: ' + str(o['price']) + ' > ' + str(gold) + ', ' if not o['locked'] else ''}rank {o['lock_rank']})")
    elif a == "discard":
        w = (inv.get("weapons") or [{}])[reply.get("weapon", 0)]
        what = f"sells {_item_name(w)} to swap for {_item_name({'id': getattr(pol, 'pending', None) or ''})} (the tier swap)"
    elif a == "go":
        what = "leaves the shop"
    else:
        what = json.dumps(reply)
    return {"type": typ, "wave": inv.get("wave"), "gold": gold, "floor": floor, "reroll_price": m.get("reroll_price"),
            "offers": offers, "reply": reply, "what": what, "rerolls": getattr(pol, "rerolls", None)}
