# Evaluation of a Brotato co-op series.
# Team result from the game's summary.json: win = run_won (without it, won or end_reason "won"), last_wave capped at 20.
# Pairs by seed only with the same number of players (coop_players in the summary, without the count field from --coop-players in args).
# Combined reference "a+b" as in winpairs.py: the mean of the references per seed.
# Usage: coopeval.py <reference|a+b> <series>; directories under /b. Last line: RESULT.
# The team summary format is set by ; fields are read defensively, because I do not know it before the thumbnail run.
import collections, json, math, random, sys
from pathlib import Path

REF, SER = sys.argv[1], sys.argv[2]


def players(j):
    for k in ("coop_players", "players_n", "n_players"):
        if isinstance(j.get(k), int):
            return j[k]
    if isinstance(j.get("players"), list):
        return len(j["players"])
    a = j.get("args") or []
    if isinstance(a, list) and "--coop-players" in a:
        return int(a[a.index("--coop-players") + 1])
    return None


def metrics(j):
    # team metrics: ally_dist mean and lt200, cells_visited_team, per-player means of path_px_per_wave and chase_share
    m = {}
    ad = j.get("ally_dist") or {}
    for k in ("mean", "lt200"):
        if isinstance(ad.get(k), (int, float)):
            m[f"ally_{k}"] = float(ad[k])
    if isinstance(j.get("cells_visited_team"), (int, float)):
        m["cells_team"] = float(j["cells_visited_team"])
    pl = [p for p in j.get("players") or [] if isinstance(p, dict)]
    for k, key in (("path_px_per_wave", "path_pw"), ("chase_share", "chase")):
        v = [float(p[k]) for p in pl if isinstance(p.get(k), (int, float))]
        if v:
            m[key] = sum(v) / len(v)
    return m


def max_wave(gdir):
    import gzip
    mw = 0
    for sp in gdir.glob("p*/steps.jsonl.gz"):
        with gzip.open(sp, "rt", encoding="utf-8") as fh:
            for line in fh:
                w = json.loads(line).get("wave")
                if isinstance(w, int) and w > mw:
                    mw = w
    return mw


def same_target(gdir):
    # "same target": share of frames with at least two players that have a target (the hold field in move steps,
    # copy a533e0c) in which two players hold the same target. Without the hold field (heur2br, heur3): None.
    import gzip
    fr = collections.defaultdict(list)
    for sp in sorted(gdir.glob("p*/steps.jsonl.gz")):
        seen = False
        with gzip.open(sp, "rt", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                r = json.loads(line)
                if "hold" in r:
                    seen = True
                elif i > 200 and not seen:
                    break
                if r.get("t") == "move" and r.get("hold") is not None:
                    fr[r["f"]].append(json.dumps(r["hold"]))
    multi = [v for v in fr.values() if len(v) >= 2]
    if not multi:
        return None
    return sum(len(set(v)) < len(v) for v in multi) / len(multi)


METRICS = (("same_tgt", "same target", "{:.3f}"),("ally_mean", "ally_dist avg.", "{:.0f}"), ("ally_lt200", "ally_dist <200", "{:.3f}"),
           ("cells_team", "cells_visited_team", "{:.0f}"), ("path_pw", "path_px_per_wave", "{:.0f}"),
           ("chase", "chase_share", "{:.3f}"))


def load(name):
    d, bad = {}, 0
    for p in Path("/b", name).glob("s*/summary.json"):
        try:
            j = json.load(open(p, encoding="utf-8"))
            won = j.get("run_won", j.get("won"))
            if won is None:
                won = j.get("end_reason") == "won"
            seed = int(j.get("seed", p.parent.name[1:]))
            if not j.get("last_wave") or str(j.get("end_reason", "")).startswith("socket"):
                # 4.11 coop2_heur2 s153: socket:TimeoutError at wave 28, team summary last_wave 0, won false;
                # wave from the players' steps, an endless win = passing wave 20 (as run_won)
                mw = max_wave(p.parent)
                if mw:
                    print(f"warning: {name} s{seed}: end_reason {j.get('end_reason')}, last_wave {j.get('last_wave')}"
                          f" -> from steps wave {mw}, won {mw > 20}")
                    j["last_wave"] = mw; won = mw > 20
            lw = int(j["last_wave"])
        except (KeyError, ValueError, TypeError, json.JSONDecodeError):
            bad += 1
            continue
        m = metrics(j)
        st = same_target(p.parent)
        if st is not None:
            m["same_tgt"] = st
        d[seed] = dict(won=bool(won), lw20=min(lw, 20), lw=lw, np=players(j), m=m)
    if bad:
        print(f"warning: {name}: {bad} summary without won/last_wave/seed fields")
    return d


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0


def perm(d, it=20000):
    rnd = random.Random(12345); t0 = abs(sum(d)); hit = 0
    for _ in range(it):
        hit += abs(sum(v if rnd.random() < 0.5 else -v for v in d)) >= t0 - 1e-9
    return (hit + 1) / (it + 1)


parts = REF.split("+")
refs = [load(p) for p in parts]
s = load(SER)
nps = {v["np"] for v in s.values()}
print(f"{SER}: games {len(s)}, player count {sorted(nps, key=str)}")
seeds = sorted(set(s).intersection(*refs))
mix = [x for x in seeds if any(g[x]["np"] != s[x]["np"] for g in refs)]
if mix:
    print(f"warning: {len(mix)} pairs with a different player count (e.g. s{mix[0]}: {s[mix[0]]['np']} vs "
          f"{[g[mix[0]]['np'] for g in refs]}), skipped")
    seeds = [x for x in seeds if x not in set(mix)]
n = len(seeds)
if not n:
    print(f"RESULT no common seeds with the same player count (series {len(s)}, reference {[len(g) for g in refs]})")
    sys.exit(0)
avg = lambda x, k: sum(float(g[x][k]) for g in refs) / len(refs)
avg_m = lambda x, k: sum(g[x]["m"][k] for g in refs) / len(refs)
ws = sum(s[x]["won"] for x in seeds); wr = sum(avg(x, "won") for x in seeds)
dw = [s[x]["won"] - avg(x, "won") for x in seeds]
dl = [s[x]["lw20"] - avg(x, "lw20") for x in seeds]
np_ = s[seeds[0]]["np"]
line = (f"players {np_}, common {n} (s{seeds[0]}–s{seeds[-1]}), wins {ws} vs {wr:g}, permutation p {perm(dw):.3f}")
if len(refs) == 1:
    r = refs[0]
    b = sum(s[x]["won"] and not r[x]["won"] for x in seeds); c = sum(r[x]["won"] and not s[x]["won"] for x in seeds)
    line += f", McNemar p {mcnemar(b, c):.3f}"
line += (f"; last_wave capped at 20: {sum(s[x]['lw20'] for x in seeds) / n:.2f} vs {sum(avg(x, 'lw20') for x in seeds) / n:.2f},"
         f" Δ {sum(dl) / n:+.2f}, permutacja p {perm(dl):.3f}")
# RL criterion (user, 13.11): last_wave without a cap in pairs, permutation p < 0.1, wins not lower
du = [s[x]["lw"] - avg(x, "lw") for x in seeds]
line += (f"; last_wave uncapped: {sum(s[x]['lw'] for x in seeds) / n:.2f} vs {sum(avg(x, 'lw') for x in seeds) / n:.2f},"
         f" Δ {sum(du) / n:+.2f}, permutacja p {perm(du):.3f}")
for k, lab, fmt in METRICS:
    xs = [x for x in seeds if k in s[x]["m"] and all(k in g[x]["m"] for g in refs)]
    if xs:
        a = sum(s[x]["m"][k] for x in xs) / len(xs); b = sum(avg_m(x, k) for x in xs) / len(xs)
        line += f"; {lab} {fmt.format(a)} vs {fmt.format(b)}"
    else:
        # a measure only on the series side (e.g. the helper's same target against heur2 without the hold field)
        xs = [x for x in seeds if k in s[x]["m"]]
        if xs:
            line += f"; {lab} {fmt.format(sum(s[x]['m'][k] for x in xs) / len(xs))} (reference without this metric)"
print(f"RESULT {line}")
