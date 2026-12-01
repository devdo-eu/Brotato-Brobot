# DAgger S3 labels; used by shop_prep.py.
"""HelperShop teacher label on game states of another policy (DAgger S3), with the teacher state tracked
according to the actual game actions: wave reroll counter, extra LOCK2 reroll (extra), lock age (lock_wave), pending.
Without this the teacher "uses up" the extra reroll and remembers locks in states the game did not visit,
and in subsequent states answers lock/go instead of reroll (artifact of the first version, 10.11)."""
import policies


def relabel(recs, seed, team_n=2):
    """recs: shop records from teacher.jsonl.gz (in order). Returns a list (wave, game action, label or None, msg, rerolls in the state)."""
    T = policies.HelperShop(seed, danger=6)
    T.team_n = team_n
    T.lock_log, T.lock_wave, T.extra = [], {}, {}
    T.pending = None
    out = []
    cw, rr, bb = None, 0, 0
    for r in recs:
        m, rep = r["msg"], r["reply"]
        w = m["inv"]["wave"]
        if w != cw:
            cw, rr, bb = w, 0, 0
        lw, ex = dict(T.lock_wave), dict(T.extra)
        T.rerolls_wave, T.rerolls, T.bought = w, rr, bb
        try:
            t = T.shop(m)
        except Exception:  # noqa
            t = None
        extra_now = w in T.extra and w not in ex and T.extra[w] is not None
        new_pend = getattr(T, "pending", None)
        out.append((w, rep, t, m, rr))
        # teacher state according to game actions
        T.lock_wave, T.extra, T.pending = lw, ex, None
        a = rep["action"]
        if a == "reroll":
            if t is not None and t.get("action") == "reroll" and extra_now:
                T.extra[w] = (m["inv"]["gold"], m.get("reroll_price"))
            else:
                rr += 1
        elif a == "buy":
            bb += 1
        elif a == "lock":
            it = m["items"][rep["slot"]]
            if it.get("locked"):
                T.lock_wave.pop(it["id"], None)
            else:
                T.lock_wave.setdefault(it["id"], w)
        elif a == "discard" and t == rep:
            T.pending = new_pend
    return out
