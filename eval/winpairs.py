# Working criterion (c3petpk3 extension): wins in pairs first, mean wave ≥ −0.1 as a safeguard.
# Common seeds of the series and the reference (a contiguous prefix is not required: all common finished games are counted).
# Endless mode: win = run_won (the run_won field, and without it won/end_reason "won"),
# the previous measure = waves capped at 20, plus last_wave without a cap (Δ, MW), ≥21 and the mean of waves after 20 among winners.
# Usage: winpairs.py <reference> <series>; directories under /b.
import collections, json, math, sys
from pathlib import Path
REF, SER = sys.argv[1], sys.argv[2]


def load(name):
    d = {}
    for p in Path("/b", name).glob("s*/summary.json"):
        j = json.load(open(p, encoding="utf-8"))
        won = bool(j.get("run_won", j["won"]))
        ws = j["waves_survived"]
        d[j["seed"]] = dict(won=won, endless=bool(j.get("endless")), lw=j["last_wave"], ws=ws,
                            lw20=min(j["last_wave"], 20), ws20=20 if won else min(ws, 19))
    return d


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0


def fisher(a, n1, c, n2):
    # two-sided exact Fisher test for the table [[a, n1-a], [c, n2-c]]
    k, n = a + c, n1 + n2
    pr = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def mw(a, b):
    # two-sided Mann–Whitney, normal approximation with tie correction (as in split.py)
    x = sorted([(v, 0) for v in a] + [(v, 1) for v in b]); r = [0.0] * len(x); i = 0
    while i < len(x):
        j = i
        while j < len(x) and x[j][0] == x[i][0]: j += 1
        for k in range(i, j): r[k] = (i + j + 1) / 2
        i = j
    n1, n2 = len(a), len(b); n = n1 + n2
    u = sum(r[k] for k in range(n) if x[k][1] == 0) - n1 * (n1 + 1) / 2
    ties = collections.Counter(v for v, _ in x)
    sd = math.sqrt(n1 * n2 / 12 * ((n + 1) - sum(t ** 3 - t for t in ties.values()) / (n * (n - 1))))
    z = (u - n1 * n2 / 2) / sd if sd else 0.0
    return math.erfc(abs(z) / math.sqrt(2))


def reach(w, key="lw"):
    a = sum(s[x][key] >= w for x in seeds); e = sum(r[x][key] >= w for x in seeds)
    bb = sum(s[x][key] >= w and r[x][key] < w for x in seeds); cc = sum(r[x][key] >= w and s[x][key] < w for x in seeds)
    return f"≥{w}: {a} vs {e} (McNemar p {mcnemar(bb, cc):.3f})"


def wilcoxon(d):
    # two-sided Wilcoxon signed-rank, zeros dropped, normal approximation with tie correction
    d = [v for v in d if v]
    if not d:
        return 1.0
    x = sorted(d, key=abs); rk = [0.0] * len(x); i = 0
    while i < len(x):
        j = i
        while j < len(x) and abs(x[j]) == abs(x[i]): j += 1
        for k in range(i, j): rk[k] = (i + j + 1) / 2
        i = j
    m = len(x); w = sum(rk[k] for k in range(m) if x[k] > 0)
    ties = collections.Counter(abs(v) for v in x)
    sd = math.sqrt(m * (m + 1) * (2 * m + 1) / 24 - sum(t ** 3 - t for t in ties.values()) / 48)
    return math.erfc(abs(w - m * (m + 1) / 4) / sd / math.sqrt(2)) if sd else 1.0


def perm(d, it=20000):
    # sign permutation test for the mean of paired differences, two-sided, fixed seed
    import random
    rnd = random.Random(12345); t0 = abs(sum(d)); hit = 0
    for _ in range(it):
        hit += abs(sum(v if rnd.random() < 0.5 else -v for v in d)) >= t0 - 1e-9
    return (hit + 1) / (it + 1)


if "+" in REF:
    # Combined reference: REF = "a+b", e.g. d6p_fogr250+d6p_fogr250_aa. For each seed the reference
    # result is the mean of the games (win 0/0.5/1, wave capped at 20 averaged). Test: Wilcoxon and permutation of the paired
    # series − mean differences. Second line: McNemar against the last component (A/A).
    parts = REF.split("+"); refs = [load(p) for p in parts]; s = load(SER)
    seeds = sorted(set(s).intersection(*refs)); n = len(seeds)
    avg = lambda x, k: sum(float(g[x][k]) for g in refs) / len(refs)
    print(f"{SER} vs pooled {REF}: common {n} (s{seeds[0]}–s{seeds[-1]}), endless {sum(s[x]['endless'] for x in seeds)}")
    dw = [s[x]["won"] - avg(x, "won") for x in seeds]
    print(f"wins {sum(s[x]['won'] for x in seeds)} vs average {sum(avg(x, 'won') for x in seeds):.1f}"
          f" ({' / '.join(str(sum(g[x]['won'] for x in seeds)) for g in refs)}); Δ {sum(dw):+.1f}, Wilcoxon p {wilcoxon(dw):.3f}, permutacja p {perm(dw):.3f}")
    d = [s[x]["ws20"] - avg(x, "ws20") for x in seeds]
    print(f"Δ waves capped at 20 vs average {sum(d) / n:+.2f} (safeguard ≥ −0.1: {'yes' if sum(d) / n >= -0.1 else 'no'}),"
          f" Wilcoxon p {wilcoxon(d):.3f}, permutacja p {perm(d):.3f}")
    for w in (19, 18):
        print(f"≥{w}: {sum(s[x]['lw20'] >= w for x in seeds)} vs average {sum(sum(g[x]['lw20'] >= w for g in refs) / len(refs) for x in seeds):.1f}")
    k = next((i for i, p in enumerate(parts) if p.endswith("_aa")), len(parts) - 1)  # McNemar against A/A, when present
    r = refs[k]
    b = sum(s[x]["won"] and not r[x]["won"] for x in seeds); c = sum(r[x]["won"] and not s[x]["won"] for x in seeds)
    print(f"vs {parts[k]} alone: wins {sum(s[x]['won'] for x in seeds)} vs {sum(r[x]['won'] for x in seeds)}, McNemar p {mcnemar(b, c):.3f}")
    sys.exit(0)

r, s = load(REF), load(SER)
seeds = sorted(set(r) & set(s))
n = len(seeds)
end_s, end_r = sum(s[x]["endless"] for x in seeds), sum(r[x]["endless"] for x in seeds)
ws, wr = sum(s[x]["won"] for x in seeds), sum(r[x]["won"] for x in seeds)
b = sum(s[x]["won"] and not r[x]["won"] for x in seeds)
c = sum(r[x]["won"] and not s[x]["won"] for x in seeds)
d20 = sum(s[x]["ws20"] - r[x]["ws20"] for x in seeds) / n
print(f"{SER} vs {REF}: common {n} (s{seeds[0]}–s{seeds[-1]}), endless {end_s}/{end_r}")
if end_s and end_r and (end_s < n or end_r < n) or bool(end_s) != bool(end_r):
    print("warning: game modes differ within pairs (endless and regular), the uncapped comparison makes no sense")
print(f"wins {ws} vs {wr}; series only {b}, reference only {c}, McNemar p {mcnemar(b, c):.3f}, Fisher p {fisher(ws, n, wr, n):.3f}")
print(f"Δ waves capped at 20 (waves_survived, as evalser in regular mode) {d20:+.2f} (safeguard ≥ −0.1: {'yes' if d20 >= -0.1 else 'no'})")
print(reach(19, "lw20")); print(reach(18, "lw20"))
if end_s or end_r:
    a, e = [s[x]["lw"] for x in seeds], [r[x]["lw"] for x in seeds]
    print(f"last_wave uncapped: Δ {(sum(a) - sum(e)) / n:+.2f}, MW p {mw(a, e):.3f}")
    print(reach(21))
    for name, g in ((SER, s), (REF, r)):
        w = [g[x]["ws"] - 20 for x in seeds if g[x]["won"]]
        print(f"{name}: waves completed after 20 among winners on average {sum(w) / len(w):.2f} (n {len(w)})" if w else f"{name}: no wins")
