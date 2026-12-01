"""PPO of the movement model on games with the ml policy in sampling mode (RL stage 2).

Actors are ordinary co-op games (run.py --move-policy ml --model <--export> --move-set SAMPLE=1 --dump-states 1): every
movement step has in steps.jsonl.gz a model field {lp, v} (logp of the executed direction and the value from the weights the game played with),
and states.jsonl.gz has the same state. The student collects finished games it has not used yet and, with at least --min-games,
makes one update: reward per step, GAE advantage from the actor value, PPO with ratio clipping, value loss,
entropy bonus and a KL penalty to the reference policy (BC r4) decreasing with every update. After the update the fp32 weights
go atomically to --export (games started later play with the new ones), the checkpoint and state to --out.

Reward (agreed with the user): −lost HP / max HP (a drop, healing is not rewarded), +WAVE_BONUS for
moving to the next wave, +1 for a win (passing wave 20 onward in endless or the end of a won game), the end of the
trajectory at player death or game end.

Usage (container brotato-botplayer/train):
  python train_rl.py --games '/r/m1_rl/s*/p*' --init /o/r4/net.pt --export /rl/current_fp32.npz --out /o/rl1 \
      --device cuda --min-games 16 --loop
  smoke test: --once (one update on the games that exist) and --device cpu.
"""
import argparse
import glob
import gzip
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_bc  # noqa: E402
from train_bc import K, Net, encode, mlmodel  # noqa: E402

WAVE_BONUS = 0.1


def load_player(pd, every, n_tok, death_pen=0.0, late_bonus=WAVE_BONUS, late_every=0, late_wave=24, mid_waves=()):
    """Trajectory of one player: rewards, actor lp and v for every step, encoded states every every-th step.

    death_pen: penalty for every player death from cpu_deaths (in co-op the player comes back in the next wave); the
    death step is the last movement step of the death wave, it has done (GAE without bootstrapping through the death)
    and no wave bonus.
    late_bonus: bonus for moving to a wave > 20 (endless); up to 20 WAVE_BONUS.
    late_every: from wave late_wave, every late_every-th step goes to the gradient (denser than every), 0 = every;
    mid_waves (rl4b): extra waves with the same dense sampling (17-19: losses on wave 18)."""
    gsum = json.load(open(os.path.join(os.path.dirname(pd), "summary.json")))
    ps = json.load(open(os.path.join(pd, "summary.json")))
    steps = [json.loads(l) for l in gzip.open(os.path.join(pd, "steps.jsonl.gz"), "rt")]
    steps = [s for s in steps if s.get("t") == "move"]
    hp, wave, lp, v, dirs, mhp = [], [], [], [], [], []
    feat, cat, typ, lens, idx = [], [], [], [], []
    prev = 0
    for i, l in enumerate(gzip.open(os.path.join(pd, "states.jsonl.gz"), "rt")):
        if i >= len(steps):
            break
        st = steps[i]
        m = st.get("model")
        if not m:
            raise RuntimeError(f"{pd}: step {i} without a model field (game without --move-set SAMPLE=1?)")
        if i % (late_every if late_every and (st["wave"] >= late_wave or st["wave"] in mid_waves) else every) == 0:
            s = json.loads(l)["state"]
            if s["f"] != st["f"]:
                raise RuntimeError(f"{pd}: states/steps mismatch at row {i} (f {s['f']} vs {st['f']})")
            vw = K.threat_view(K.honest_view(s, ps.get("view_honest", True), ps.get("fog_honest", True)),
                               ps.get("threat_r", 250.0), ps.get("threat_r_late") or 0.0, ps.get("threat_r_wave") or 0)
            f_, c_, y_ = encode.encode(vw, prev, n_tok)
            feat.extend(f_)
            cat.extend(c_)
            typ.extend(y_)
            lens.append(len(f_))
            idx.append(i)
            mhp.append(s["player"]["max_hp"])
        hp.append(st["hp"])
        wave.append(st["wave"])
        lp.append(m["lp"])
        v.append(m["v"])
        dirs.append(st["dir"])
        prev = st["dir"]
    n = len(hp)
    if n < 2:
        return None
    # max HP between samples: the last known value (changes only in the shop)
    mh = np.interp(np.arange(n), idx, mhp) if idx else np.full(n, 50.0)
    hp, wave = np.asarray(hp, np.float64), np.asarray(wave)
    r = np.zeros(n)
    r[:-1] -= np.clip(hp[:-1] - hp[1:], 0, None) / np.maximum(mh[:-1], 1)
    hp_lost = float(-r.sum())
    up = wave[1:] > wave[:-1]
    r[:-1] += np.where(wave[1:] > 20, late_bonus, WAVE_BONUS) * up
    win_step = np.flatnonzero((wave[:-1] == 20) & (wave[1:] > 20))
    won = bool(gsum.get("won"))
    if len(win_step):
        r[win_step[0]] += 1.0
    elif won:
        r[-1] += 1.0
    done = np.zeros(n, bool)
    deaths = 0
    if death_pen:
        for dw, _ in ps.get("cpu_deaths") or []:
            ii = np.flatnonzero(wave == dw)
            if not len(ii):
                continue
            k = ii[-1]
            if k < n - 1 and up[k]:  # passing a wave after a death (an ally survived) gives no bonus to the dead player
                r[k] -= late_bonus if wave[k + 1] > 20 else WAVE_BONUS
                if len(win_step) and k == win_step[0]:
                    r[k] -= 1.0
            r[k] -= death_pen
            done[k] = True
            deaths += 1
    return {"r": r, "done": done, "lp": np.asarray(lp), "v": np.asarray(v), "dir": np.asarray(dirs),
            "idx": np.asarray(idx), "feat": np.asarray(feat, np.float32).reshape(-1, encode.F),
            "cat": np.asarray(cat, np.int64), "typ": np.asarray(typ, np.int64), "lens": np.asarray(lens, np.int64),
            "won": won, "last_wave": int(gsum.get("last_wave") or wave[-1]), "hp_lost": hp_lost, "deaths": deaths}


def gae(r, v, gamma, lam, done=None):
    """The trajectory end and done steps (player death in co-op, rl3) are terminal states: the value after them is 0, no
    advantage is carried through a death."""
    n = len(r)
    adv = np.zeros(n)
    last = 0.0
    for t in range(n - 1, -1, -1):
        term = t + 1 >= n or (done is not None and done[t])
        nv = 0.0 if term else v[t + 1]
        delta = r[t] + gamma * nv - v[t]
        last = delta + (0.0 if term else gamma * lam * last)
        adv[t] = last
    return adv, adv + v


class Batch:
    def __init__(self, T, dev):
        self.F = torch.from_numpy(np.concatenate([t["feat"] for t in T])).to(dev)
        self.C = torch.from_numpy(np.concatenate([t["cat"] for t in T])).to(dev)
        self.Y = torch.from_numpy(np.concatenate([t["typ"] for t in T])).to(dev)
        lens = np.concatenate([t["lens"] for t in T])
        self.len = torch.from_numpy(lens).to(dev)
        self.off = torch.from_numpy(np.concatenate([[0], np.cumsum(lens)[:-1]])).to(dev)
        self.n = len(lens)

    def get(self, idx):
        L = self.len[idx]
        ar = torch.arange(int(L.max()), device=L.device)
        m = ar[None, :] < L[:, None]
        gi = torch.where(m, self.off[idx][:, None] + ar[None, :], 0)
        return self.F[gi], self.C[gi], self.Y[gi], m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True, help="glob of player directories of RL games, several separated by semicolons")
    ap.add_argument("--init", required=True, help="net.pt startu (np. d256 r4)")
    ap.add_argument("--ref", default="", help="net.pt of the KL reference policy (default --init)")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--export", required=True, help="path of fp32 weights for actors (atomic write)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--min-games", type=int, default=16)
    ap.add_argument("--every", type=int, default=3, help="every which step goes to the gradient (GAE on all)")
    ap.add_argument("--n-tok", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--kl0", type=float, default=0.1, help="KL weight towards the reference in the first update")
    ap.add_argument("--beta-min", type=float, default=0.0, help="dolna granica wagi KL")
    ap.add_argument("--kl-decay", type=float, default=0.97, help="KL weight multiplier per update")
    ap.add_argument("--vf-warm", type=int, default=2, help="first N updates train only the values")
    ap.add_argument("--death-pen", type=float, default=0.0, help="penalty for every player death (cpu_deaths), a terminal step in GAE (rl3)")
    ap.add_argument("--late-bonus", type=float, default=WAVE_BONUS, help="bonus for moving to a wave > 20 (rl3: 0.5)")
    ap.add_argument("--late-every", type=int, default=0, help="from wave --late-wave every n-th step goes to the gradient (rl4: 1), 0 = --every")
    ap.add_argument("--late-wave", type=int, default=24, help="first wave of denser sampling (rl4: 24)")
    ap.add_argument("--mid-waves", type=lambda s: tuple(range(int(s.split('-')[0]), int(s.split('-')[-1]) + 1)), default=(), help="waves with dense sampling besides --late-wave, e.g. 17-19 (rl4b)")
    ap.add_argument("--vf-lr", type=float, default=1e-3, help="lr of the v head during warm-up")
    ap.add_argument("--target-kl", type=float, default=0.02, help="abort the update when the batch approx_kl exceeds")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--max-updates", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1, help="procesy wczytywania gier")
    a = ap.parse_args()
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(a.workers)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    net = Net(a.d, a.L).to(dev)
    ref = Net(a.d, a.L).to(dev)
    st_path = os.path.join(a.out, "state.json")
    ck = os.path.join(a.out, "ckpt.pt")
    opt = torch.optim.AdamW([p for n_, p in net.named_parameters() if not n_.startswith("okh")], lr=a.lr, weight_decay=0.0)
    # value warm-up: only the v head (10.11: value through the shared trunk shifted the policy, KL to r4 0.12 in the 1st update)
    vopt = torch.optim.AdamW([net.v], lr=a.vf_lr, weight_decay=0.0)
    ref.load_state_dict(torch.load(a.ref or a.init, map_location=dev))
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    if os.path.exists(ck):
        S = torch.load(ck, map_location=dev)
        net.load_state_dict(S["net"])
        opt.load_state_dict(S["opt"])
        state = json.load(open(st_path))
    else:
        net.load_state_dict(torch.load(a.init, map_location=dev))
        state = {"update": 0, "used": []}
    used = set(state["used"])
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    while state["update"] < a.max_updates:
        pds = sorted(pd for g in a.games.split(";") for pd in glob.glob(g)
                     if os.path.exists(os.path.join(os.path.dirname(pd), "summary.json")) and pd not in used)
        games = sorted({os.path.dirname(pd) for pd in pds})
        if len(games) < (1 if a.once else a.min_games):
            if a.once or not a.loop:
                print(json.dumps({"wait": len(games)}), flush=True)
                return
            time.sleep(60)
            continue
        t0 = time.time()
        # loading games in parallel
        T = [x for x in pool.starmap(load_player, [(pd, a.every, a.n_tok, a.death_pen, a.late_bonus, a.late_every, a.late_wave, a.mid_waves) for pd in pds]) if x is not None]
        t_load = round(time.time() - t0)
        lp_old, adv, ret, act = [], [], [], []
        for t in T:
            A, R = gae(t["r"], t["v"], a.gamma, a.lam, t["done"])
            i = t["idx"]
            lp_old.append(t["lp"][i])
            adv.append(A[i])
            ret.append(R[i])
            act.append(t["dir"][i])
        B = Batch(T, dev)
        lp_old = torch.tensor(np.concatenate(lp_old), dtype=torch.float32, device=dev)
        adv_np = np.concatenate(adv)
        adv_t = torch.tensor((adv_np - adv_np.mean()) / (adv_np.std() + 1e-8), dtype=torch.float32, device=dev)
        ret_t = torch.tensor(np.concatenate(ret), dtype=torch.float32, device=dev)
        act_t = torch.tensor(np.concatenate(act), dtype=torch.int64, device=dev)
        beta = max(a.kl0 * a.kl_decay ** state["update"], a.beta_min)  # lower bound (11.11: KL to r4 > 0.05 without a rise in wins)
        pg_on = state["update"] >= a.vf_warm
        M = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl_ref": 0.0, "clipfrac": 0.0, "approx_kl": 0.0, "n": 0}
        stop = False
        for ep in range(a.epochs):
            perm = torch.randperm(B.n, device=dev)
            for j in range(0, B.n, a.bs):
                idx = perm[j:j + a.bs]
                lg, v, _ = net(*B.get(idx))
                v = v[:, 0]
                lps = torch.log_softmax(lg, -1)
                lp = lps.gather(1, act_t[idx][:, None])[:, 0]
                ratio = torch.exp(lp - lp_old[idx])
                A = adv_t[idx]
                pg = -torch.min(ratio * A, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * A).mean()
                vf = 0.5 * ((v - ret_t[idx]) ** 2).mean()
                ps_ = lps.exp()
                ent = -(ps_ * lps).sum(-1).mean()
                with torch.no_grad():
                    rl = torch.log_softmax(ref(*B.get(idx))[0], -1)
                kl = (ps_ * (lps - rl)).sum(-1).mean()
                net.zero_grad()
                if pg_on:
                    loss = 0.5 * vf + pg - a.ent * ent + beta * kl
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                else:
                    (0.5 * vf).backward()
                    vopt.step()
                with torch.no_grad():
                    M["pg"] += float(pg)
                    M["vf"] += float(vf)
                    M["ent"] += float(ent)
                    M["kl_ref"] += float(kl)
                    M["clipfrac"] += float(((ratio - 1).abs() > a.clip).float().mean())
                    M["approx_kl"] += float((lp_old[idx] - lp).mean())
                    M["n"] += 1
                    stop = pg_on and float((lp_old[idx] - lp).mean()) > a.target_kl
                if stop:
                    break
            if stop:
                break
        k = max(M.pop("n"), 1)
        M = {x: round(y / k, 5) for x, y in M.items()}
        state["update"] += 1
        used.update(pds)
        state["used"] = sorted(used)
        W = net.export()
        tmp = a.export + ".tmp.npz"
        mlmodel.save(W, tmp, "fp32")
        os.replace(tmp, a.export)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict()}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        torch.save(net.state_dict(), os.path.join(a.out, "net.pt"))
        json.dump(state, open(st_path + ".tmp", "w"))
        os.replace(st_path + ".tmp", st_path)
        rec = {"update": state["update"], "games": len(games), "players": len(T), "steps": int(sum(len(t["r"]) for t in T)),
               "grad_states": B.n, "won": round(float(np.mean([t["won"] for t in T])), 3),
               "last_wave": round(float(np.mean([t["last_wave"] for t in T])), 2),
               "ret": round(float(np.mean([t["r"].sum() for t in T])), 3),
               "hp_lost": round(float(np.mean([t["hp_lost"] for t in T])), 3), "deaths": round(float(np.mean([t["deaths"] for t in T])), 3), "beta": round(beta, 4), "pg_on": pg_on,
               "s": round(time.time() - t0), "load_s": t_load, "kl_stop": stop, "batches": k, **M, "export": a.export}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        # between updates keep only the model on the GPU
        del B, T, lp_old, adv, ret, act
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if a.once:
            return


if __name__ == "__main__":
    main()
