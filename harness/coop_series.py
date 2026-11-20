"""Co-op series in a container (run.py --coop-players N --coop-policies a,b,...): one Godot with the bridge
--bridge-coop-series=1 and N harnesses, one per CPU player. Player 0 is the run.py process that starts the game; players
1..N-1 are child run.py --external-game processes on ports --port + k. Each harness writes its own directory <out>/p<k> (steps,
the player's summary), and player 0 after the game ends assembles the team summary in <out>/summary.json (team_summary).

The bridge asks the harnesses in turn in the same physics frame (_coop_physics), so the game is as reproducible as solo."""
import gzip
import json
import math
import os
import statistics
import subprocess
import sys
import time

# names from the co-op menu (BotPlayer.exe --policy): heur2 is heur2br
ALIAS = {"heur2": "heur2br"}
CELL = 100  # px, map cell for the "visited map"
NEAR = 200  # px, CPU–CPU proximity threshold

# run.py options that the child harness does not inherit (it gets its own)
_OWN = {"--coop-players": 1, "--coop-policies": 1, "--out": 1, "--port": 1, "--move-policy": 1, "--external-game": 0,
        "--accept-s": 1}


def policies_of(a, moves):
    """List of movement policies per player from --coop-policies (menu names or policies.MOVE) and --coop-players."""
    pols = [p.strip() for p in a.coop_policies.split(",") if p.strip()] if a.coop_policies else []
    n = a.coop_players or len(pols)
    if not pols:
        pols = [a.move_policy] * n
    if len(pols) != n or not 2 <= n <= 4:
        raise SystemExit(f"--coop-players {a.coop_players} and --coop-policies {a.coop_policies}: 2–4 players, one list entry per player")
    pols = [ALIAS.get(p, p) for p in pols]
    for p in pols:
        if p not in moves:
            raise SystemExit(f"--coop-policies: unknown move policy {p}")
    return pols


def check_chars(a, n):
    """--coop-chars and --coop-weapons: a per-player list of length n; --weapon is mutually exclusive with --coop-chars."""
    if a.coop_weapons and not a.coop_chars:
        raise SystemExit("--coop-weapons only with --coop-chars")
    if not a.coop_chars:
        return
    chars = a.coop_chars.split(",")
    if len(chars) != n or not all(c.strip() for c in chars):
        raise SystemExit(f"--coop-chars {a.coop_chars}: {n} characters, one per player")
    if a.weapon:
        raise SystemExit("--weapon with --coop-chars: per-player weapon through --coop-weapons")
    if a.coop_weapons and len(a.coop_weapons.split(",")) != n:
        raise SystemExit(f"--coop-weapons {a.coop_weapons}: {n} fields (empty field = the character's first weapon)")
    if a.coop_weapons and a.start_policy:
        raise SystemExit("--coop-weapons and --start-policy are mutually exclusive")


def child_argv(argv):
    """argv of run.py without the options from _OWN (both the --option value and --option=value forms)."""
    out, i = [], 0
    while i < len(argv):
        t = argv[i]
        k = t.split("=", 1)[0]
        if k in _OWN:
            i += 1 if "=" in t else 1 + _OWN[k]
            continue
        out.append(t)
        i += 1
    return out


def spawn_children(argv, team_out, port, pols):
    """Child harnesses of players 1..N-1; they wait for the listener to be ready (the "waiting for the game" line in their log)."""
    procs = []
    for k in range(1, len(pols)):
        d = os.path.join(team_out, f"p{k}")
        os.makedirs(d, exist_ok=True)
        cmd = [sys.executable, "-u", os.path.abspath(sys.argv[0])] + child_argv(argv) + [
            "--external-game", "--series-child", "--accept-s", "120", "--port", str(port + k), "--out", d,
            "--move-policy", pols[k]]
        log = open(os.path.join(d, "harness.log"), "w")
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, d))
    t0 = time.time()
    for p, _, d in procs:
        while True:
            try:
                if "waiting for the game" in open(os.path.join(d, "harness.log"), encoding="utf-8").read():
                    break
            except OSError:
                pass
            if p.poll() is not None or time.time() - t0 > 60:
                raise SystemExit(f"coop: harness {d} did not come up (exit {p.poll()})")
            time.sleep(0.05)
    return procs


def wait_children(procs, timeout=60):
    for p, log, _ in procs:
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        log.close()


def _moves(d):
    """Player movement steps: {(wave, frame): (pos, n_tgt)}."""
    r = {}
    f = os.path.join(d, "steps.jsonl.gz")
    if not os.path.exists(f):
        return r
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            if s.get("t") == "move":
                r[(s["wave"], s["f"])] = (s["pos"], s.get("n_tgt"))
    return r


def team_summary(team_out, pols, t0):
    """Team summary from the players' summaries and their movement steps (position every decision step, living players only)."""
    dirs = [os.path.join(team_out, f"p{k}") for k in range(len(pols))]
    sums = []
    for d in dirs:
        try:
            sums.append(json.load(open(os.path.join(d, "summary.json"))))
        except (OSError, ValueError):
            sums.append(None)
    mv = [_moves(d) for d in dirs]
    # CPU–CPU distance in the steps where both are alive (steps in the same frame, because the bridge asks everyone at once)
    dist = []
    for i in range(len(mv)):
        for j in range(i + 1, len(mv)):
            for key, (pi, _) in mv[i].items():
                q = mv[j].get(key)
                if q is not None:
                    dist.append(math.hypot(pi[0] - q[0][0], pi[1] - q[0][1]))
    allcells = set()
    tgt_tot = 0
    players = []
    for k, (s, m) in enumerate(zip(sums, mv)):
        path, cells, tgt = {}, set(), 0
        prev = None
        for (w, f), (pos, nt) in sorted(m.items()):
            if prev is not None and prev[0] == w:
                path[w] = path.get(w, 0.0) + math.hypot(pos[0] - prev[1][0], pos[1] - prev[1][1])
            prev = (w, pos)
            cells.add((int(pos[0] // CELL), int(pos[1] // CELL)))
            tgt += nt or 0
        allcells |= cells
        tgt_tot += tgt
        s = s or {}
        players.append({
            "player": k, "dir": f"p{k}", "move_policy": pols[k], "cpu_index": s.get("cpu_index"),
            "end_reason": s.get("end_reason"), "waves_survived": s.get("waves_survived"), "last_wave": s.get("last_wave"),
            "won": s.get("won"), "cpu_deaths": s.get("cpu_deaths"), "materials_total": s.get("materials_total"),
            "damage_total": s.get("damage_total"), "start_weapon": s.get("start_weapon"),
            "char": s.get("char"), "weapon": s.get("weapon"),
            "path_px_per_wave": round(statistics.mean(path.values()), 1) if path else None,
            "cells_visited": len(cells), "chase_steps": tgt})
    for p in players:
        p["chase_share"] = round(p["chase_steps"] / tgt_tot, 3) if tgt_tot else None
    ok = [s for s in sums if s]
    p0 = ok[0] if ok else {}
    won = any(s.get("won") for s in ok)
    ends = [s.get("end_reason") for s in ok]
    # resource exists only on Unix; BotPlayer.exe (Windows) imports run.py, and with it this module, so the import here
    import resource
    ru = resource.getrusage(resource.RUSAGE_CHILDREN), resource.getrusage(resource.RUSAGE_SELF)
    cpu_s = sum(r.ru_utime + r.ru_stime for r in ru)
    wall = time.time() - t0
    team = {
        "seed": p0.get("seed"), "coop": True, "coop_players": len(pols), "coop_policies": pols,
        "move_policy": "coop:" + ",".join(pols), "shop_policy": p0.get("shop_policy"),
        "game_build": p0.get("game_build"), "game_version": p0.get("game_version"), "char": p0.get("char"),
        # sha256 of the binary and pck from the player who started the game (the others only connect and have None)
        "game_sha256": next((s.get("game_sha256") for s in ok if s.get("game_sha256")), None),
        "danger": p0.get("danger"), "enemy_scaling": p0.get("enemy_scaling"), "dlc": p0.get("dlc"), "dlcs": p0.get("dlcs"), "zone": p0.get("zone"),
        "pool": p0.get("pool"), "endless": p0.get("endless"), "fog_honest": p0.get("fog_honest"),
        "view_honest": p0.get("view_honest"), "threat_r": p0.get("threat_r"), "fast_base": p0.get("fast_base"),
        "harness_commit": p0.get("harness_commit"),
        # team: a win when the run was won; the end according to player 0 (everyone ends on the same screen)
        "end_reason": "won" if won else ("dead" if ends and all(e == "dead" for e in ends) else (ends[0] if ends else "no_summary")),
        "won": won, "last_wave": max((s.get("last_wave") or 0) for s in ok) if ok else None,
        "waves_survived": max((s.get("waves_survived") or 0) for s in ok) if ok else None,
        "materials_total": sum(s.get("materials_total") or 0 for s in ok),
        "damage_total": sum(s.get("damage_total") or 0 for s in ok),
        # position k = player k; a missing player summary = None (no shift of the following players' indexes)
        "cpu_deaths": [s.get("cpu_deaths") if s is not None else None for s in sums],
        "ally_dist": {"n": len(dist), "mean": round(statistics.mean(dist), 1) if dist else None,
                      "median": round(statistics.median(dist), 1) if dist else None,
                      f"lt{NEAR}": round(sum(x < NEAR for x in dist) / len(dist), 3) if dist else None},
        "cells_visited_team": len(allcells), "cell_px": CELL,
        "players": players,
        "wall_s": round(wall, 1), "cpu_s": round(cpu_s, 1), "cpu_cores": round(cpu_s / wall, 2) if wall else None,
    }
    with open(os.path.join(team_out, "summary.json"), "w") as f:
        json.dump(team, f, indent=1)
    return team
