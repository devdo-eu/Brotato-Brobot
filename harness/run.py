"""One Brotato game: TCP server for the bridge, movement and shop policy, step log and summary.json.

Runs in a container (run.sh). Game files are mounted read-only in /game,
Godot in /godot; the bridge from /app/godot is copied next to the PCK, because Godot reads override.cfg from the PCK directory.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import traceback

# One BLAS thread for the ml movement model: set before the first import of anything that could pull in numpy.
# mlmodel.py does the same, but only when numpy is not loaded yet; after an earlier import OpenBLAS takes threads on all
# cores and a d256 L4 decision takes about 1.5 s instead of about 7 ms (measured on 1 core). A value from the
# environment takes precedence.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coop_series  # noqa: E402
import kinematics  # noqa: E402
import lag_predict  # noqa: E402
import policies  # noqa: E402

# sha256 of the engine binary and game pck this run plays from (prepare_game); without them a wrong binary left no
# trace in the data. A native game (--external-game) copies no files, so None there
GAME_SHA = {}
GAME_BUILD = os.environ.get("BROTATO_BUILD", "26406319")  # 1.2.0.1 (Primal Dread); 23429717 is 1.1.15.4
WORK = "/tmp/g"


class SafeWriter:
    """Native game (--external-game, bug hunt 8.11): a result file that after a write error (OSError, e.g. full disk)
    stops writing instead of interrupting the CPU player's game mid-wave. The first error goes to the log."""

    def __init__(self, f, name):
        self.f, self.name, self.dead = f, name, False

    def write(self, s):
        if self.dead:
            return
        try:
            self.f.write(s)
        except OSError as e:
            self.dead = True
            log_line(f"harness: saving {self.name} disabled: {e!r}")

    def close(self):
        try:
            self.f.close()
        except OSError:
            pass


def log_line(msg):
    try:
        print(msg, flush=True)
    except OSError:
        pass


class NullWriter:
    """Step record sink for --no-files: accepts writes and keeps nothing."""

    def write(self, s):
        pass

    def close(self):
        pass


def native_call(a, errs, what, fn, default):
    """Policy decision; in a native game an exception yields a fallback answer (default) and a log entry, because without an answer
    the CPU player would stand still until the end of the game. Series (without --external-game, also the child harnesses of a
    co-op series with --series-child) unchanged: the exception propagates, as for player 0."""
    if not a.external_game or a.series_child:
        return fn()
    try:
        return fn()
    except Exception as e:
        errs[what] = errs.get(what, 0) + 1
        if errs[what] <= 3:
            log_line(f"harness: policy error ({what}), fallback answer {default}: {e!r}")
            try:
                traceback.print_exc()
            except OSError:
                pass
        return default


def recv_text(conn):
    """Text of the next message (bytes), None when the bridge closed the connection."""
    head = b""
    while len(head) < 4:
        chunk = conn.recv(4 - len(head))
        if not chunk:
            return None
        head += chunk
    (n,) = struct.unpack("<I", head)
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def recv_msg(conn):
    raw = recv_text(conn)
    return None if raw is None else json.loads(raw)


def send_msg(conn, obj):
    b = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack("<I", len(b)) + b)


FAST_BASE_PARTS = ("bvh", "fx", "shake", "snd", "dmg", "aud")
# all = series bundle (decision ): without aud, which has no measurement yet (waves 1–9 had no dig_site or brachiosaur foot)
FAST_BASE_ALL = ("bvh", "fx", "shake", "snd", "dmg")


def hc_per_wave(hc_waves, hc_w, hc_live, hc_base):
    """h_count_per_wave for the summary: counters of finished waves plus the current one (difference from the state at the start of the wave), wave
    key as a string (JSON). Without a counter (policy without h_count) None."""
    if hc_live is None:
        return None
    out = {str(k): v for k, v in hc_waves.items()}
    if hc_w is not None:
        out[str(hc_w)] = dict(collections.Counter(hc_live) - hc_base)
    return out


def fast_base_parts(v):
    """--fast-base: "all" (FAST_BASE_ALL) or a comma-separated list of parts from FAST_BASE_PARTS; empty string = disabled."""
    if not v:
        return []
    parts = list(FAST_BASE_ALL) if v == "all" else [p for p in v.split(",") if p]
    bad = [p for p in parts if p not in FAST_BASE_PARTS]
    if bad:
        raise SystemExit(f"--fast-base: unknown parts {bad}")
    return parts


def prepare_game(fast_base=()):
    os.makedirs(WORK + "/godot", exist_ok=True)
    shutil.copy("/godot/Godot_v3.7-dev1_linux_server.64", WORK + "/godot_bin")
    os.chmod(WORK + "/godot_bin", 0o755)
    shutil.copy("/game/Brotato.pck", WORK + "/Brotato.pck")
    for key, path in (("godot_bin", WORK + "/godot_bin"), ("pck", WORK + "/Brotato.pck")):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        GAME_SHA[key] = h.hexdigest()
    shutil.copy("/app/godot/bridge.gd", WORK + "/godot/bridge.gd")
    shutil.copy("/app/godot/override.cfg", WORK + "/override.cfg")
    # Platform stub for running the game without Steam (godot/platform_local.gd, LOCAL platform, no DLC):
    # autoloaded before the bridge when present.
    if os.path.exists("/app/godot/platform_local.gd"):
        shutil.copy("/app/godot/platform_local.gd", WORK + "/godot/platform_local.gd")
        cfg = open(WORK + "/override.cfg").read().replace(
            'Bridge="*', 'Platform="*/tmp/g/godot/platform_local.gd"\nBridge="*', 1)
        open(WORK + "/override.cfg", "w").write(cfg)
    # The player's own save (run.sh BROTATO_SAVE, mounted read-only at /save) is copied into the game's user dir, so
    # headless games play only what that save has unlocked. Without it the game starts from a fresh profile.
    os.environ["XDG_DATA_HOME"] = WORK + "/data"
    user_dir = WORK + "/data/Brotato/user"
    os.makedirs(user_dir, exist_ok=True)
    if os.path.isdir("/save"):
        for f in os.listdir("/save"):
            if f.endswith(".json"):
                shutil.copy(os.path.join("/save", f), user_dir)
    if "bvh" in fast_base:
        # fast base bundle: BVH instead of the hashing grid (the game has /use_bvh=false); the project setting must be
        # in override.cfg, because Physics2DServer reads it at engine start
        with open(WORK + "/override.cfg", "a") as fh:
            fh.write("\n[physics]\n\n2d/use_bvh=true\n")


def latency_stats(xs):
    """Median, p95 and the share of answers fitting in the 100 ms step (would the model make it in real time)."""
    if not xs:
        return None
    ys = sorted(xs)
    pick = lambda q: ys[min(len(ys) - 1, int(q * len(ys)))]
    return {"n": len(ys), "median_s": pick(0.5), "p95_s": pick(0.95), "max_s": ys[-1],
            "within_100ms": round(sum(1 for y in ys if y <= 0.1) / len(ys), 4)}


def rl_shop_sha(shop):
    """sha256 of the RL CPU shop weights file when RLShop plays with the model; None without weights."""
    if getattr(shop, "use", None) != "ml":
        return None
    try:
        import hashlib
        return hashlib.sha256(open(shop.model_path, "rb").read()).hexdigest()
    except (OSError, AttributeError, TypeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--move-policy", default="stand", choices=sorted(policies.MOVE))
    ap.add_argument("--shop-policy", default="helper_shop", choices=sorted(policies.SHOP))
    ap.add_argument("--char", default="character_well_rounded")
    ap.add_argument("--weapon", default="",
                    help="starting weapon from the character's starting_weapons (weapon_pistol or weapon_pistol_1); "
                         "defaults to the first on the list; summary: start_weapon (requested), weapon (actual)")
    ap.add_argument("--start-policy", default="", choices=["", "shop"],
                    help="starting weapon chosen by the policy: shop = choose_start of the shop policy; empty = no question (the bridge takes --weapon or the first)")
    ap.add_argument("--start-weapon", default="",
                    help="fixed starting weapon for shop policies with START_WEAPON (helper_shop), weapon_id or my_id")
    ap.add_argument("--start-only", action="store_true",
                    help="start choice only: the game ends after the meta message (weapon question probes)")
    ap.add_argument("--zone", type=int, default=0,
                    help="map zone (bridge --bridge-zone): 0 base, 1 abyss, 2 jungle; the save must have it unlocked")
    ap.add_argument("--no-evolution", action="store_true",
                    help="test: no random Primal Dread enemy evolution on respawn (bridge --bridge-no-evolution)")
    ap.add_argument("--bridge-prof", action="store_true",
                    help="measurement: bridge section timings per wave in the game log (BRIDGE prof rows)")
    ap.add_argument("--no-shared", action="store_true", help="measurement: co-op without the shared part of the state (bridge --bridge-no-shared)")
    ap.add_argument("--async-q", action="store_true", help="co-op ASYNC_Q: the reply to the move state is received in the next frame (bridge --bridge-async-q)")
    ap.add_argument("--cpu-stagger", action="store_true", help="co-op: CPU k asks on frames wave_frame ≡ k (mod step), at most one question per frame (bridge --bridge-cpu-stagger)")
    ap.add_argument("--enemy-cache", action="store_true", help="co-op: constant enemy fields from memory in the state (bridge --bridge-enemy-cache), the same JSON; with --check-fast a byte comparison")
    ap.add_argument("--net-fields", action="store_true",
                    help="co-op test, all players RL: enemies in the state cut to the fields the nets read, as in the native game (bridge NET_KEYS)")
    ap.add_argument("--json-thread", action="store_true", help="co-op with --async-q: JSON of the shared part of the state in a thread (bridge --bridge-json-thread), the same bytes; sent in _process of the same frame")
    ap.add_argument("--check-shared", action="store_true",
                    help="co-op test: byte comparison of the state with the shared part against a state built from scratch (BRIDGE check-shared)")
    ap.add_argument("--check-fast", action="store_true",
                    help="test: fast bridge paths compared in the same game with the old path (BRIDGE check-fast)")
    ap.add_argument("--hello-token", default="", help="bridge handshake token (native game: the bridge passes it to Brobot.exe)")
    ap.add_argument("--hidden-ui", action="store_true",
                    help="hidden UI with _process as in the game (without it the bridge disables _process of hidden layout controls)")
    ap.add_argument("--fast-base", nargs="?", const="all", default="",
                    help="fast base package (shifts RNG and collision order, new references): all (without aud) or a list "
                         "bvh,fx,shake,snd,dmg,aud (2D physics BVH, game options visual_effects, screenshake and damage_display "
                         "disabled, SoundManager sound queue without playback, dig_site sound and brachiosaur feet without a stream)")
    ap.add_argument("--check-hui", action="store_true",
                    help="test: the bridge calls _process of disabled hidden controls and compares state and RNG (BRIDGE check-hui)")
    ap.add_argument("--external-game", action="store_true",
                    help="game from outside (bridge --bridge-cpu=1, “CPU Player” in the menu): the harness only listens, does not start Godot")
    ap.add_argument("--host", default="127.0.0.1", help="listen address (in a container with --external-game 0.0.0.0)")
    ap.add_argument("--accept-s", type=int, default=60, help="how many seconds to wait for the game to connect")
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--series-child", action="store_true",
                    help="harness of player 1..N-1 of a co-op series (coop_series.spawn_children): --external-game without "
                         "the native mode (a policy exception stops the game as for player 0, no fallback answer)")
    ap.add_argument("--out", default="", help="result directory (required unless --no-files)")
    ap.add_argument("--no-files", action="store_true",
                    help="native game only: write no files at all (no result directory, steps, states, msgs, meta, summary)")
    ap.add_argument("--limit-s", type=int, default=7200, help="wall-clock time limit per game")
    ap.add_argument("--trace", type=int, default=0, help="per-frame trace to /out/trace.jsonl (reproducibility)")
    ap.add_argument("--hit-log", type=int, default=0,
                    help="character hits with hitbox and hurtbox geometry at the hit frame to /out/hits.jsonl")
    ap.add_argument("--quit-frame", type=int, default=0)
    ap.add_argument("--model", help="weights .npz of the learned movement model for --move-policy nn (and the nn shop)")
    ap.add_argument("--dump-states", type=int, default=0,
                    help="full state every Nth move decision to states.jsonl.gz (offline probe set)")
    ap.add_argument("--dump-msgs", action="store_true",
                    help="every bridge message other than move (meta, start, shop, upgrade, item_box, end) to msgs.jsonl.gz; "
                         "comparison of menu and series state fields (native/state_cmp.py)")
    ap.add_argument("--dump-teacher", action="store_true",
                    help="teacher labels to teacher.jsonl.gz: helper move (direction costs, veto, "
                         "goal, choice), shop with the full bridge message, reply and v of HelperShop offers; decisions unchanged")
    ap.add_argument("--commit", default=os.environ.get("HARNESS_COMMIT", "unknown"))
    ap.add_argument("--start-wave", type=int, default=1,
                    help="control games for bridge fields only: start from this wave (result scripts skip start_wave != 1)")
    ap.add_argument("--danger", type=int, default=0, help="danger level 0-6, 6 is Nightmare (bridge --bridge-danger)")
    ap.add_argument("--enemy-scaling", default="",
                    help="H,D,S: enemy scaling from the game options (health, damage, speed; bridge --bridge-enemy-scaling), "
                         "empty = the game's settings (1,1,1); summary: enemy_scaling")
    ap.add_argument("--boss", default="", help="control games only: wave 20 boss, boss_crab (Predator) or boss_wizard (Invoker)")
    ap.add_argument("--endless", action="store_true",
                    help="endless mode: endless button in the shop after wave 19, waves without the cap of 20 (bridge --bridge-endless)")
    # Player view enabled by default (user's decision 30.10); --no-fog-honest and --no-view-honest for comparisons
    # with series from before a test series
    ap.add_argument("--fog-honest", action=argparse.BooleanOptionalAction, default=True,
                    help="in fog waves the move policy gets only objects in the character's light (kinematics.honest_view); "
                         "states.jsonl stays full; summary: fog_honest")
    ap.add_argument("--view-honest", action=argparse.BooleanOptionalAction, default=True,
                    help="the move policy gets only objects in the 1920×1080 camera frame (kinematics.camera_rect); "
                         "states.jsonl stays full; summary: view_honest")
    # Far-threat cutoff 250 px by default (a test series, 30.10); --threat-r 0 for backward comparisons
    ap.add_argument("--threat-r", type=float, default=kinematics.THREAT_R,
                    help="the move policy gets no enemies and projectiles farther than r px from the character (kinematics.threat_view), "
                         "after the frame and fog; 0 disables; states.jsonl stays full; summary: threat_r")
    ap.add_argument("--threat-r-late", type=float, default=0.0,
                    help="cutoff radius from wave --threat-r-wave (e.g. --threat-r 300 --threat-r-late 250); 0 disables; "
                         "summary: threat_r_late")
    ap.add_argument("--threat-r-wave", type=int, default=11,
                    help="first wave with the --threat-r-late radius; summary: threat_r_wave")
    # Reaction delay like a human's (user 30.10, 200–300 ms): the decision step unchanged, the movement policy decides
    # on the view from N decisions earlier (N × --step frames); shop without delay
    ap.add_argument("--react-lag", type=int, default=0,
                    help="the move policy gets the view from N move decisions ago (with --step 6: N × 100 ms); at the start of "
                         "a wave the oldest view of that wave; 0 disables; summary: react_lag")
    ap.add_argument("--react-lag-self", choices=["stale", "now"], default="stale",
                    help="character in the lagged view: stale = from N decisions ago like the whole state, now = current (position, HP, "
                         "speed; enemies, projectiles and materials from N decisions ago); summary: react_lag_self")
    ap.add_argument("--react-lag-pred", action="store_true",
                    help="prediction with --react-lag (current character): the world from N decisions ago advanced by the lag "
                         "with the solo movement model (lag_predict.predict: chase, charges, projectiles, orbits, timers); "
                         "summary: react_lag_pred")
    ap.add_argument("--react-lag-infl", type=float, default=0.0,
                    help="with --react-lag-pred the enemy radius in the predicted state + K × lag × enemy speed "
                         "(prediction uncertainty grows with speed); summary: react_lag_infl")
    ap.add_argument("--move-set", action="append", default=[],
                    help="move policy attribute NAME=number set on the object (e.g. MARGIN=30, SAFE_TTC=1.4) for robustness trials "
                         "with --react-lag; can be repeated; summary: move_set")
    ap.add_argument("--lag-predict-set", action="append", default=[],
                    help="lag_predict module constant NAME=number (e.g. SHOT_ON_TARGET_R=120) for trials with --react-lag-pred; "
                         "can be repeated; summary: lag_predict_set")
    ap.add_argument("--structures", action="store_true",
                    help="move state with the list of the player's structures: turrets, mines, robots (bridge --bridge-structures)")
    ap.add_argument("--save-states", action="store_true",
                    help="state at the start of each wave to <out>/wave_states/wave_NN.json (for --resume)")
    ap.add_argument("--audio-lock", choices=["auto", "1", "0"], default="auto",
                    help="audio thread lock for the whole game (bridge --bridge-audio-lock): auto = on with --wave-seed "
                         "or --resume; without it the run depends on CPU load; summary: audio_lock")
    ap.add_argument("--save-wave", type=int, default=0,
                    help="save the state of wave N only to <out>/wave_states/wave_NN.json (saving changes the run from the saved wave; "
                         "earlier waves as without saving); summary: save_wave")
    ap.add_argument("--resume", default="",
                    help="resume from the start of a wave from a --save-states file (partial tests; summary: resume_from, start_wave)")
    ap.add_argument("--wave-seed", action="store_true",
                    help="reseed the RNG for each wave from (seed, wave), so --resume reproduces the full game (bridge --bridge-wave-seed)")
    ap.add_argument("--watch-feed", type=int, default=0,
                    help="viewer mode: port of the “what the bot sees” stream (watchfeed.py, panel on /); 0 = disabled")
    ap.add_argument("--watch-feed-host", default="127.0.0.1",
                    help="stream address in the container; 0.0.0.0 only with -p 127.0.0.1:PORT:PORT")
    ap.add_argument("--coop-players", type=int, default=0,
                    help="co-op series without a menu: N CPU players (2–4) in one game, one harness per player (coop_series.py)")
    ap.add_argument("--coop-humans", default="",
                    help="co-op series: indices of players marked in the state as humans from the menu (allies is_cpu False), "
                         "e.g. 0,1; usually with the human policy for those players; summary: coop_humans")
    ap.add_argument("--coop-chars", default="",
                    help="co-op series: character per player, e.g. character_king,character_brawler,character_well_rounded "
                         "(length as --coop-policies; replaces --char and --weapon); player summary: char, weapon")
    ap.add_argument("--coop-weapons", default="",
                    help="co-op series with --coop-chars: starting weapon per player (my_id or weapon_id from the character's starting_weapons "
                         "character); empty field: the character's first weapon or the --start-policy choice")
    ap.add_argument("--log-allies", action="store_true",
                    help="co-op: in every move step an al field with the non-CPU players (humans): [index, x, y, vx, vy, hp, max_hp, "
                         "distance to the nearest enemy or -1]; native release (brobot_main), disabled by default in series")
    ap.add_argument("--coop-policies", default="",
                    help="move policies per player, e.g. helper,helper,solo; defaults to --move-policy")
    # Enemy evolution 1.2.0.1 with primal_dread: solo switches, by default decisions as before
    ap.add_argument("--evo-fruit-skip", action="store_true",
                    help="solo: the move goal skips evolution fruit (meca/mutant/mutation_consumable_fruit); summary: evo_fruit_skip")
    ap.add_argument("--evo-w", type=float, default=0.0,
                    help="helper_shop: penalty for |stat_evolution| (and /10 for enemy_evolution_chance); summary: evo_w")
    ap.add_argument("--puddle-k", type=float, default=1.0,
                    help="solo: puddle cost multiplier (0 disables); summary: puddle_k")
    ap.add_argument("--heal-goal-only", action="store_true",
                    help="solo and helper: move goal only on healing consumables (fruit, crates); summary: heal_goal_only")
    ap.add_argument("--chg-view", type=int, default=0, choices=(0, 1, 2),
                    help="solo and helper: a charge from outside the view radius stays when the lane passes by the character: 1 only at another player (co-op), 2 all; summary: chg_view")
    ap.add_argument("--fast-tr", type=float, default=0.0,
                    help="solo and helper: a chasing enemy at least as fast as the character stays in the threat view up to R px (0 disables); summary: fast_tr")
    ap.add_argument("--fast-k", type=float, default=0.0,
                    help="solo and helper: proximity and contact of enemies at least as fast as the character (0 disables); summary: fast_k")
    ap.add_argument("--evo-touch-k", type=float, default=0.0,
                    help="solo and helper: cost of touching meca/mutant fruit on the step path (0 disables); summary: evo_touch_k")
    a = ap.parse_args()
    policies.SoloMove.EVO_FRUIT_SKIP = a.evo_fruit_skip
    policies.SoloMove.EVO_TOUCH_K = a.evo_touch_k
    policies.SoloMove.FAST_K = a.fast_k
    kinematics.FAST_TR = a.fast_tr
    kinematics.CHG_VIEW = a.chg_view
    policies.SoloMove.HEAL_GOAL_ONLY = a.heal_goal_only
    policies.SoloMove.PUD_K = a.puddle_k
    policies.HelperShop.EVO_W = a.evo_w
    coop_pols, coop_procs, team_out = None, [], None
    if a.coop_players or a.coop_policies:
        if a.external_game:
            raise SystemExit("--coop-players: the game is started by run.py, without --external-game")
        coop_pols = coop_series.policies_of(a, policies.MOVE)
        coop_series.check_chars(a, len(coop_pols))
        team_out = a.out
        a.out = os.path.join(team_out, "p0")
        a.move_policy = coop_pols[0]

    if a.no_files:
        if not a.external_game:
            raise SystemExit("--no-files works only with --external-game")
        a.dump_states = 0
        a.dump_msgs = a.dump_teacher = False
    elif not a.out:
        raise SystemExit("--out is required (or --no-files with --external-game)")
    else:
        os.makedirs(a.out, exist_ok=True)
    fast_base = fast_base_parts(a.fast_base)
    if not a.external_game:
        prepare_game(fast_base)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if os.name != "nt":
        # Brobot.exe (report from the v1.2.1 zip): on Windows SO_REUSEADDR lets a socket bind a port another program
        # listens on, and connections may go to that program; without the option bind on a taken port fails and the
        # exe ends (the bridge takes the next port). SO_EXCLUSIVEADDRUSE under Wine dropped the accepted connection.
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.host, a.port))
    srv.listen(1)
    srv.settimeout(a.accept_s if a.external_game else 60)

    log = None if a.external_game else open(os.path.join(team_out or a.out, "godot.log"), "w")
    cmd = [WORK + "/godot_bin", "--main-pack", WORK + "/Brotato.pck", "--fixed-fps", "60",
           f"--bridge-port={a.port}", f"--bridge-seed={a.seed}", f"--bridge-char={a.char}",
           f"--bridge-step={a.step}", f"--bridge-quit-frame={a.quit_frame}"]
    if a.start_wave > 1:
        cmd.append(f"--bridge-start-wave={a.start_wave}")
    if a.zone:
        cmd.append(f"--bridge-zone={a.zone}")
    if a.danger:
        cmd.append(f"--bridge-danger={a.danger}")
    if a.enemy_scaling:
        try:
            es = [float(x) for x in a.enemy_scaling.split(",")]
        except ValueError:
            es = []
        if len(es) != 3 or min(es) <= 0:
            raise SystemExit(f"--enemy-scaling: H,D,S, three numbers > 0 with a decimal point (got {a.enemy_scaling!r})")
        cmd.append(f"--bridge-enemy-scaling={a.enemy_scaling}")
    if a.endless:
        cmd.append("--bridge-endless=1")
    if a.structures:
        cmd.append("--bridge-structures=1")
    if a.no_evolution:
        cmd.append("--bridge-no-evolution=1")
    if a.bridge_prof:
        cmd.append("--bridge-prof=1")
    if a.no_shared:
        cmd.append("--bridge-no-shared=1")
    if a.async_q:
        cmd.append("--bridge-async-q=1")
    if a.cpu_stagger:
        cmd.append("--bridge-cpu-stagger=1")
    if a.enemy_cache:
        cmd.append("--bridge-enemy-cache=1")
    if a.json_thread:
        cmd.append("--bridge-json-thread=1")
    if a.check_shared:
        cmd.append("--bridge-check-shared=1")
    if a.check_fast:
        cmd.append("--bridge-check-fast=1")
    if a.hidden_ui:
        cmd.append("--bridge-hidden-ui=1")
    if a.check_hui:
        cmd.append("--bridge-check-hui=1")
    if fast_base:
        cmd.append("--bridge-fast-base=" + ",".join(fast_base))
    if a.weapon and a.start_policy:
        raise SystemExit("--weapon and --start-policy are mutually exclusive")
    if a.weapon:
        cmd.append(f"--bridge-weapon={a.weapon}")
    if a.start_policy:
        cmd.append("--bridge-ask-weapon=1")
    if a.boss:
        cmd.append(f"--bridge-boss={a.boss}")
    if a.save_states or a.save_wave:
        os.makedirs(os.path.join(a.out, "wave_states"), exist_ok=True)
        cmd.append("--bridge-save-states=" + os.path.join(os.path.abspath(a.out), "wave_states"))
    if a.save_wave:
        cmd.append(f"--bridge-save-wave={a.save_wave}")
    if a.resume:
        cmd.append("--bridge-resume=" + os.path.abspath(a.resume))
    if a.wave_seed:
        cmd.append("--bridge-wave-seed=1")
    if a.audio_lock != "auto":
        cmd.append("--bridge-audio-lock=" + a.audio_lock)
    if a.trace:
        cmd.append("--bridge-trace=" + os.path.join(os.path.abspath(a.out), "trace.jsonl"))
    if a.hit_log:
        cmd.append("--bridge-hit-log=" + os.path.join(os.path.abspath(a.out), "hits.jsonl"))
    if coop_pols:
        cmd += ["--bridge-coop-series=1", "--bridge-coop-policies=" + ",".join(coop_pols)]
        if a.coop_humans:
            cmd.append("--bridge-coop-humans=" + a.coop_humans)
        if a.coop_chars:
            cmd.append("--bridge-coop-chars=" + a.coop_chars)
        if a.coop_weapons:
            cmd.append("--bridge-coop-weapons=" + a.coop_weapons)
    if os.environ.get("BROTATO_NOASLR") == "1":
        cmd = ["setarch", "x86_64", "-R"] + cmd
    t0 = time.time()
    if coop_pols:
        coop_procs = coop_series.spawn_children(sys.argv[1:], team_out, a.port, coop_pols)
    proc = None
    if a.external_game:
        # game from the menu: a human may stand a long time in the shop or in pause, so no time limits on answers and on the game
        print(f"harness: waiting for the game on {a.host}:{a.port}", flush=True)
        conn, _ = srv.accept()
        # one game per harness: without a listening socket the bridge, after the run ends, will not connect to this harness, which is
        # just finishing (restart from pause), but will wait for a new one
        srv.close()
        print('harness: game connected', flush=True)
        conn.settimeout(None)
        a.limit_s = 10 ** 9
    else:
        proc = subprocess.Popen(cmd, cwd=WORK, stdout=log, stderr=subprocess.STDOUT)
        conn, _ = srv.accept()
        # co-op series: the bridge does not ask the dead player 0, and the others play on (an endless wave under load lasts
        # minutes), so 120 s of silence does not mean a hung game
        conn.settimeout(1800 if coop_pols else 120)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    move = policies.MOVE[a.move_policy](a.seed, model=a.model)
    # human stand-in (human movement) gets helper_shop with random purchases (HumanShop); also with --shop-policy rl:
    # in CPU RL series all players get --shop-policy rl, and the human does not buy with the CPU RL model
    shop_name = "human" if a.move_policy == "human" and a.shop_policy in ("helper_shop", "rl") else a.shop_policy
    # --model is the movement weights (RL actors: --move-policy nn --model move_rl.npz); the rl shop reads its weights from
    # MLSHOP_RL_WEIGHTS or next to the exe, so --model does not apply to it (a movement .npz in RLShop: KeyError vocab)
    shop = policies.SHOP[shop_name](a.seed, danger=a.danger, model=None if shop_name == "rl" else a.model)
    move_set = {}
    for kv in a.move_set:
        k, v = kv.split("=", 1)
        # NAME.key=number: an entry of the policy dictionary (e.g. VAL.enemy=3 in HelperMove), a copy on the object;
        # shop attribute (e.g. ENEMY_PRICE) when the movement policy does not have it
        base, _, sub = k.partition(".")
        shadow = getattr(move, "shadow", None)  # shadow helper of the ml policy (DAgger)
        tgt = (move if hasattr(move, base) else shadow if shadow is not None and hasattr(shadow, base)
               else shop if hasattr(shop, base) else None)
        if tgt is None:
            if a.external_game or coop_pols:
                # co-op series: --move-set goes to the harnesses of all players, a policy without the attribute skips it
                print(f"--move-set: neither move policy {a.move_policy} nor shop policy {a.shop_policy} has attribute {base}, skipping", flush=True)
                continue
            raise SystemExit(f"--move-set: neither move policy {a.move_policy} nor shop policy {a.shop_policy} has attribute {base}")
        move_set[k] = float(v)
        if sub:
            dv = dict(getattr(tgt, base))
            if sub not in dv:
                raise SystemExit(f"--move-set: {base} of policy {a.move_policy} has no key {sub}")
            dv[sub] = move_set[k]
            setattr(tgt, base, dv)
        else:
            setattr(tgt, k, move_set[k])
    if hasattr(move, "set_zone") and "SHOT_PRED" not in move_set:
        move.set_zone(a.zone)  # helper's SHOT_PRED by zone (SP_ZONES)
    lag_predict_set = {}
    for kv in a.lag_predict_set:
        k, v = kv.split("=", 1)
        if not hasattr(lag_predict, k):
            raise SystemExit(f"--lag-predict-set: lag_predict has no constant {k}")
        lag_predict_set[k] = float(v)
        setattr(lag_predict, k, lag_predict_set[k])
    if a.start_weapon:
        if not hasattr(shop, "START_WEAPON"):
            raise SystemExit(f"--start-weapon: shop policy {a.shop_policy} has no START_WEAPON")
        shop.START_WEAPON = a.start_weapon
    feed = None
    if a.watch_feed:
        # spectator mode only: decision explanations after sending the answer, no effect on the policy
        import watchfeed
        feed = watchfeed.Feed(a.watch_feed_host, a.watch_feed, a.seed)
    start_rec = None
    lag_buf = collections.deque(maxlen=a.react_lag + 1)  # --react-lag: movement states of the last N+1 decisions of the wave
    states =gzip.open(os.path.join(a.out, "states.jsonl.gz"), "wt", encoding="utf-8") if a.dump_states else None
    msgs = gzip.open(os.path.join(a.out, "msgs.jsonl.gz"), "wt", encoding="utf-8") if a.dump_msgs else None
    teacher = gzip.open(os.path.join(a.out, "teacher.jsonl.gz"), "wt", encoding="utf-8") if a.dump_teacher else None
    if teacher:
        for pol in (move, shop):
            if hasattr(pol, "TEACH"):
                pol.TEACH = True
    steps = NullWriter() if a.no_files else gzip.open(os.path.join(a.out, "steps.jsonl.gz"), "wt", encoding="utf-8")
    if a.external_game:
        steps = SafeWriter(steps, "steps.jsonl.gz")
        states = SafeWriter(states, "states.jsonl.gz") if states else None
        msgs = SafeWriter(msgs, "msgs.jsonl.gz") if msgs else None
    perr = {}  # native game: number of policy exceptions by decision type (native_call)
    decisions = []
    meta, end = None, None
    seen_wave = None  # wave from the last movement step (last_wave, when the game breaks off without an end message)
    # h_count of the movement policy (HelperMove: full veto, no target, edge, ...): summary h_count and h_count_per_wave
    hc_live = getattr(move, "h_count", None)
    hc_waves, hc_w, hc_base = {}, None, collections.Counter()
    counts = {"move": 0, "upgrade": 0, "item_box": 0, "shop": 0}
    dec_time = {"move": 0.0, "shop": 0.0}
    # the RL net in C straight from the text of the state (policies.RLMove.decide_text): only with the views of the release;
    # the message is parsed after the answer, and only when something reads it
    move_text = getattr(move, "decide_text", None)
    if (not a.view_honest or not a.fog_honest or a.threat_r <= 0 or a.threat_r_late or a.react_lag or feed is not None
            or a.dump_teacher or kinematics.FAST_TR or kinematics.CHG_VIEW):
        move_text = None
    log_steps = not a.no_files

    def log_state(msg):
        if states and counts["move"] % a.dump_states == 0:
            states.write(json.dumps({"seed": a.seed, "state": msg}) + "\n")

    def log_step(msg, reply):
        """Step record of a movement decision, written after the answer (the game does not wait for it)."""
        rec = {"t": "move", "f": msg["f"], "wave": msg["wave"], "hp": msg["player"]["hp"],
               "pos": msg["player"]["pos"], "n_en": len(msg["enemies"]), "n_pr": len(msg["projectiles"]),
               "n_mat": len(msg["materials"]), "dir": reply.get("dir", 0)}
        # armor (with items and upgrades), max HP and dodge from the player's current stats; enemies within 250 px
        # of the player from the bridge's full state (no fog), for the breakdown of deaths in native games
        pl = msg["player"]
        rec["max_hp"], rec["armor"], rec["dodge"] = pl.get("max_hp"), pl.get("armor"), pl.get("dodge")
        px, py = pl["pos"]
        # an enemy without a position (bad bridge state) is skipped: the step record must not interrupt a native game
        rec["n_en250"] = sum(1 for e in msg["enemies"]
                             if "pos" in e and (e["pos"][0] - px) ** 2 + (e["pos"][1] - py) ** 2 <= 62500.0)
        if "self_index" in msg:
            # co-op: enemies whose chase target is this player (enemy target, bridge)
            rec["n_tgt"] = sum(1 for e in msg["enemies"] if e.get("target") == msg["self_index"])
        if hasattr(move, "_hold"):
            # helper: held target (key from HelperMove._target, e.g. ["t", x, y] for a tree) and the kind of movement
            # target in this step (last_tgt, null for a solo move); measure of the CPUs' shared target from steps after f
            rec["hold"] = move._hold
            rec["tgt"] = getattr(move, "last_tgt", None)
        if a.log_allies and "allies" in msg:
            # humans in the team (is_cpu false): movement, HP and distance to the enemy from the bridge's full state (no fog),
            # for calibrating the human policy from native games; a dead one has hp -1
            al = []
            for p in msg["allies"]:
                if p.get("is_cpu"):
                    continue
                px, py = p["pos"]
                de = min((math.hypot(e["pos"][0] - px, e["pos"][1] - py) for e in msg["enemies"] if "pos" in e),
                         default=-1)
                al.append([p["index"], round(px), round(py), round(p["vel"][0]), round(p["vel"][1]),
                           p["hp"] if p.get("alive", True) else -1, p.get("max_hp"), round(de)])
            rec["al"] = al
        if move.last_note:
            rec["note"] = move.last_note
        if getattr(move, "last", None):
            rec["model"] = move.last
        steps.write(json.dumps(rec) + "\n")

    def log_move(msg, reply):
        log_state(msg)
        log_step(msg, reply)

    end_reason = "ok"
    try:
        while True:
            if time.time() - t0 > a.limit_s:
                end_reason = "time_limit"
                break
            raw = recv_text(conn)
            if raw is None:
                end_reason = "bridge_closed"
                break
            if move_text is not None:
                t1 = time.perf_counter()
                out = native_call(a, perr, "move text", lambda: move_text(raw, a.threat_r), None)
                if out is not None:
                    reply = {"dir": out[0]}
                    send_msg(conn, reply)
                    dec_time["move"] += time.perf_counter() - t1
                    seen_wave = out[1]
                    if out[2] is not None and hasattr(shop, "team_n"):
                        shop.team_n = 1 + out[2]
                    if log_steps:
                        native_call(a, perr, "step record", lambda: log_move(json.loads(raw), reply), None)
                    counts["move"] += 1
                    continue
            try:
                msg = json.loads(raw)
            except ValueError as e:
                # a broken state (cut text, nan or inf from the game): in a native game the CPU player stands for one decision;
                # without an answer the bridge would start a new Brobot.exe, 3-4 s without movement. The bridge sorts the keys, so
                # "type" is near the end and a cut text may miss it; no other message has "enemies"
                if not a.external_game or a.series_child or not (b'"type":"move"' in raw or b'"enemies":' in raw):
                    raise
                perr["message"] = perr.get("message", 0) + 1
                if perr["message"] <= 3:
                    log_line(f"harness: broken movement message, {len(raw)} bytes: {e!r}")
                send_msg(conn, {"dir": 0})
                continue
            typ = msg.get("type")
            if typ == "hello":
                # bridge handshake in the native game: the bridge checks that the solo it started listens on the port
                # (nonce and the --hello-token token; os.getppid under Wine fails on PssCaptureSnapshot); containers do
                # not send it
                send_msg(conn, {"type": "hello", "app": "brotato-brobot", "nonce": msg.get("nonce"),
                                "token": a.hello_token})
                continue
            if msgs is not None and typ != "move":
                msgs.write(json.dumps(msg) + "\n")
            if typ == "meta":
                meta = msg
                if hasattr(shop, "events"):
                    shop.events = msg.get("events")  # NEXT_WAVE_PENALTY: elite or horde in the next wave
                try:
                    if not a.no_files:
                        with open(os.path.join(a.out, "meta.json"), "w") as f:  # incl. starting_weapons with weapon data
                            json.dump(msg, f)
                except OSError as e:
                    if not a.external_game or a.series_child:
                        raise
                    log_line(f"harness: writing meta.json failed: {e!r}")
                if a.external_game:
                    print(f"harness: meta danger {msg.get('danger')}, zone {msg.get('zone')}, dlcs {msg.get('dlcs')}, "
                          f"variant {msg.get('variant')} (move {a.move_policy}), player {msg.get('cpu_index')}", flush=True)
                    if msg.get("zone") is not None and hasattr(move, "set_zone") and "SHOT_PRED" not in move_set:
                        move.set_zone(msg["zone"])  # zone chosen in the game menu
                        print(f"harness: strefa {msg['zone']}, SHOT_PRED {move.SHOT_PRED}", flush=True)  # checked by the smoke test
                if a.external_game and msg.get("danger") is not None and msg["danger"] != a.danger:
                    # difficulty chosen by the human in the menu (HelperShop: d6 pricing from danger 5)
                    a.danger = msg["danger"]
                    if hasattr(shop, "d6"):  # fields depend on danger; a new instance would lose the policy state
                        shop.d6 = a.danger >= 5
                        shop.K_DPS = 1.0 if shop.d6 else policies.weapon_value.K_DPS
                for pol in (move, shop):  # human stand-in: draws by player index
                    if hasattr(pol, "coop_index"):
                        pol.coop_index(msg.get("cpu_index"))
                ack = {"ok": True}
                # net files the RL CPU plays without (policies.net_note): the bridge shows them to the player
                notes = [n for pol in (move, shop) for n in getattr(pol, "notes", None) or []]
                if notes:
                    ack["notes"] = notes
                if move_text is not None and (a.net_fields or a.external_game and not states):
                    # RL net: shorter enemy descriptions from the bridge (0 = all fields, e.g. when the RL files are missing)
                    ack["net_f"] = move.net_f()
                send_msg(conn, ack)
                if a.start_only:
                    end_reason = "start_only"
                    break
                continue
            if typ == "start":
                # the bridge asks for the starting weapon (--bridge-ask-weapon) before adding it to the character
                t1 = time.perf_counter()
                wid = native_call(a, perr, "start", lambda: shop.choose_start(msg["starting_weapons"]),
                                  ((msg.get("starting_weapons") or [{}])[0]).get("id", ""))
                rec = {"chooser": f"shop:{a.shop_policy}", "choice": wid}
                rec["decision_s"] = round(time.perf_counter() - t1, 3)
                # subsequent choices with several starting weapons (Survivor, field pick > 0) appended to the first
                if msg.get("pick", 0) > 0 and start_rec is not None:
                    start_rec.setdefault("more", []).append(rec)
                else:
                    start_rec = rec
                send_msg(conn, {"weapon": wid})
                continue
            if typ == "end":
                end = msg
                if a.external_game:
                    print(f"harness: game over, wave {msg.get('wave')}, won {msg.get('won')}, aborted {bool(msg.get('aborted'))}", flush=True)
                break
            if typ in ("upgrade", "item_box", "shop") and not getattr(shop, "team_n", 1) and (meta or {}).get("players"):
                # Continue from a save in the shop or at a level-up: the first decision comes before any movement, so
                # team_n (from the movement's allies) was 0 and that shop ran without the team value, FAMILY_FOCUS and
                # UP_RR. The player count from meta; in a normal game movement always comes first, so decisions are the same.
                shop.team_n = int(meta["players"])
            t1 = time.perf_counter()
            if typ == "move":
                if "allies" in msg and hasattr(shop, "team_n"):
                    shop.team_n = 1 + len(msg["allies"])  # COOP_TEAM: number of players for pricing team effects
                log_state(msg)
                if feed is not None:
                    prev_dir = getattr(move, "prev_dir", None)
                # --view-honest, --fog-honest: the policy sees only objects in the camera frame and, in a wave with fog, in the character's
                # light; --threat-r cuts off far enemies and projectiles; states.jsonl and the step record from the full state
                seen = msg
                if a.react_lag:
                    if lag_buf and lag_buf[-1]["wave"] != msg["wave"]:
                        lag_buf.clear()
                    lag_buf.append(msg)
                    seen = lag_buf[0]
                    if a.react_lag_pred and seen is not msg:
                        f0 = seen["f"]
                        seen = lag_predict.predict(seen, msg["player"], (msg["f"] - f0) / 60.0,
                                               [((m["f"] - f0) / 60.0, m["player"]["pos"]) for m in lag_buf], a.react_lag_infl)
                    elif a.react_lag_self == "now" and seen is not msg:
                        seen = dict(seen, player=msg["player"])
                view = native_call(a, perr, "view", lambda: kinematics.threat_view(
                    kinematics.honest_view(seen, a.view_honest, a.fog_honest), a.threat_r, a.threat_r_late, a.threat_r_wave), None)
                if hc_live is not None and msg["wave"] != hc_w:
                    # counter of helper decision paths per wave (difference of the counter state from the start of the wave)
                    if hc_w is not None:
                        hc_waves[hc_w] = dict(collections.Counter(hc_live) - hc_base)
                    hc_w, hc_base = msg["wave"], collections.Counter(hc_live)
                try:
                    reply = (native_call(a, perr, "move", lambda: move.decide(view), {"dir": 0}) if view is not None
                             else {"dir": 0})
                except Exception as e:  # a model error ends the game, it does not guess a move
                    end_reason = f"model_error:{type(e).__name__}"
                    print("model error:", repr(e)[:500], flush=True)
                    break
                dec_time["move"] += time.perf_counter() - t1
                send_msg(conn, reply)
                seen_wave = msg.get("wave", seen_wave)
                # a record of a broken state must not end the player program: the answer is already sent
                native_call(a, perr, "step record", lambda: log_step(msg, reply), None)
                if teacher:
                    teacher.write(json.dumps({"t": "move", "f": msg["f"], "wave": msg["wave"], "dir": reply.get("dir", 0),
                                              "teacher": getattr(move, "teach", None)}) + "\n")
                    move.teach = None
            elif typ == "upgrade":
                reply = native_call(a, perr, "upgrade", lambda: shop.upgrade(msg), {"pick": 0})
            elif typ == "item_box":
                reply = native_call(a, perr, "item_box", lambda: shop.item_box(msg), {"take": False})
            elif typ == "shop":
                reply = native_call(a, perr, "shop", lambda: shop.shop(msg), {"action": "go"})
            else:
                reply = {}
            if typ != "move":
                dec_time["shop"] += time.perf_counter() - t1
                rec = {"t": typ, "wave": msg.get("inv", {}).get("wave"), "gold": msg.get("inv", {}).get("gold"),
                       "reply": reply}
                # weapons before the decision in RunData order: the discard and combine indices refer to it
                if msg.get("inv", {}).get("weapons") is not None:
                    rec["w"] = [[w["id"], w.get("tier", 0)] for w in msg["inv"]["weapons"]]
                if msg.get("inv", {}).get("evolution"):
                    # 1.2.0.1: player's stat_evolution (enemy evolution chance grows with |evo|) before the decision
                    rec["evo"] = msg["inv"]["evolution"].get("stat_evolution")
                if typ == "upgrade":
                    rec["options"] = [o["id"] for o in msg["options"]]
                elif typ == "item_box":
                    rec["item"] = msg["item"]["id"]
                elif typ == "shop":
                    rec["items"] = [[o["id"], o["price"], o["active"]] for o in msg["items"]]
                if getattr(shop, "last", None):
                    rec["model"] = shop.last
                    shop.last = None
                decisions.append(rec)
                if teacher:
                    teacher.write(json.dumps({"t": typ, "msg": msg, "reply": reply,
                                              "teacher": getattr(shop, "teach", None) if typ == "shop" else None}) + "\n")
                    if typ == "shop":
                        shop.teach = None
                steps.write(json.dumps(rec) + "\n")
            counts[typ] = counts.get(typ, 0) + 1
            if typ != "move":  # a movement answer is sent before its step record
                send_msg(conn, reply)
            if feed is not None:
                if typ == "move":
                    feed.on_move(move, view, reply, prev_dir)
                elif typ in ("upgrade", "item_box", "shop"):
                    feed.on_shop(shop, typ, msg, reply)
                # spectator pause: the bridge waits in _ask for the next answer, the game stands still; pause time outside the limit and wall_s
                t0 += feed.hold()
    except (socket.timeout, ConnectionError) as e:
        end_reason = f"socket:{type(e).__name__}"
    finally:
        steps.close()
        if states:
            states.close()
        if teacher:
            teacher.close()
        if msgs:
            msgs.close()
        if proc is not None:
            if end is None:
                proc.kill()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log.close()

    waves = end["waves"] if end else []
    won = bool(end and end.get("won"))
    if end is None and a.endless and seen_wave and seen_wave > 20:
        # game broken off without end (socket, closed bridge) already after wave 20 of endless: a win as in RunData.run_won
        won = True
    if end and (end.get("dead") or (a.quit_frame and not won)):
        # the wave in which the game ended (death or frame limit) is not survived
        survived = max(0, end["wave"] - 1)
    elif end and end.get("aborted") and waves and waves[-1].get("partial"):
        # co-op: run interrupted mid-wave (exit to menu, restart, closing the game), wave unfinished
        survived = max(0, end["wave"] - 1)
    elif end:
        survived = end["wave"]
    elif seen_wave is not None:
        # without an end message: wave from the last step, unfinished
        survived = max(0, seen_wave - 1)
    else:
        survived = None
    summary = {
        "seed": a.seed, "move_policy": a.move_policy, "shop_policy": a.shop_policy,
        "game_build": GAME_BUILD, "game_version": meta.get("version") if meta else None,
        "game_sha256": dict(GAME_SHA) or None,
        # --coop-chars: the player's character and weapon from meta (bridge, per player); without a list as before from arguments
        "char": (meta or {}).get("char") or a.char if a.coop_chars else a.char,
        "start_weapon": ((start_rec or {}).get("choice") or (meta or {}).get("weapon") or None) if a.coop_chars
        else (start_rec or {}).get("choice") or a.weapon or None,
        "start_chooser": (start_rec or {}).get("chooser") or ("arg" if a.weapon else "default"),
        "start_choice": start_rec, "weapon": meta.get("weapon") if meta else None, "danger": meta.get("danger") if meta else None,
        "dlc": bool(meta.get("dlcs")) if meta else False, "enemy_scaling": a.enemy_scaling or None, "dlcs": meta.get("dlcs") if meta else None, "zone": meta.get("zone") if meta else None, "step_frames": a.step,
        "harness_commit": a.commit, "end_reason": end_reason if end is None else ("won" if won else "dead" if end.get("dead")
                                                                               else "aborted" if end.get("aborted") else "ended"),
        "waves_survived": survived, "won": won, "last_wave": end.get("wave") if end else seen_wave,
        "damage_per_wave": [w["damage_taken"] for w in waves], "materials_per_wave": [w["materials"] for w in waves],
        "healed_per_wave": [w["healed"] for w in waves],
        "materials_total": sum(w["materials"] for w in waves), "damage_total": sum(w["damage_taken"] for w in waves),
        "decisions": counts, "model": a.model,
        "shop_latency": latency_stats(getattr(shop, "latencies", [])), "shop_invalid": getattr(shop, "invalid", None),
        "move_latency": latency_stats(getattr(move, "latencies", [])),
        # purchase threshold: item purchases cut off by threshold v by shop wave
        "shop_cut_per_wave": getattr(shop, "cut", None),
        "shop_swaps": getattr(shop, "swaps", None),
        "shop_meca": getattr(shop, "meca_log", None),
        "shop_meca_buy": getattr(shop, "meca_buys", None),
        # shop allies: CPU waits in the shop for the humans before a RISKY purchase (wave, s, ready/timeout/ban)
        "shop_waits": getattr(shop, "wait_log", None),
        "invalid_choices": getattr(move, "invalid", None), "decision_time_s": {k: round(v, 3) for k, v in dec_time.items()},
        # sha256 of the RL CPU shop weights (shop_rl.npz): the review replays the shop on these weights (the pin in
        # move_rl.txt at the exe's source commit could be older than the weights in the release package)
        "rl_shop_sha256": rl_shop_sha(shop) if a.shop_policy == "rl" else None,
        "shop_team_meta": True,  # team_n from meta before the first movement (shop_replay also replays the old behavior)
        "wall_s": round(time.time() - t0, 1), "godot_exit": proc.returncode if proc is not None else None,
        "death": end.get("last_hit") if end and end.get("dead") else None,
        "death_wave_frame": end["waves"][-1]["frames"] if end and end.get("dead") and end.get("waves") else None,
        "damage_by_source_per_wave": [w.get("damage_by_source", {}) for w in waves],
        "dodged_per_wave": [w.get("dodged", 0) for w in waves],
        # game counters (RunData.tracked_item_effects, cumulative): damage of pets and items at the end of the wave
        "tracked_per_wave": [w.get("tracked", {}) for w in waves],
        "final_inventory": end.get("inv") if end else None,
        # co-op from the menu (bridge --bridge-cpu): the CPU variant from the game, the CPU player's index and the number of players; waves with a CPU death
        # (the game revives a dead co-op player in the next wave) and death frames in them
        "cpu_variant": meta.get("variant") if meta else None, "cpu_index": meta.get("cpu_index") if meta else None,
        "coop_players": meta.get("players") if meta else None,
        "cpu_deaths": [[w["wave"], w["death_wf"]] for w in waves if "death_wf" in w] if meta and meta.get("coop") else None,
        "start_wave": meta.get("start_wave", a.start_wave) if meta else a.start_wave, "boss": a.boss or None,
        "resume_from": a.resume or None, "wave_seed": a.wave_seed, "save_wave": a.save_wave or None,
        "audio_lock": a.audio_lock == "1" or (a.audio_lock == "auto" and bool(a.wave_seed or a.resume)),
        "pool": (meta or {}).get("pool", "save"),
        "endless": a.endless, "no_evolution": a.no_evolution,
        "fog_honest": a.fog_honest, "view_honest": a.view_honest, "threat_r": a.threat_r, "fast_base": ",".join(fast_base_parts(a.fast_base)) or None,
        "evo_fruit_skip": a.evo_fruit_skip, "heal_goal_only": a.heal_goal_only, "evo_touch_k": a.evo_touch_k, "fast_k": a.fast_k, "fast_tr": a.fast_tr, "chg_view": a.chg_view, "evo_w": a.evo_w, "puddle_k": a.puddle_k,
        "threat_r_late": a.threat_r_late or None, "threat_r_wave": a.threat_r_wave if a.threat_r_late else None,
        "react_lag": a.react_lag, "react_lag_self": a.react_lag_self if a.react_lag else None,
        "react_lag_pred": a.react_lag_pred if a.react_lag else None, "react_lag_infl": a.react_lag_infl or None,
        "move_set": move_set or None, "lag_predict_set": lag_predict_set or None,
        # event schedule (bridge _events): at the end of the run, otherwise from the start
        "events": (end or {}).get("events") or (meta or {}).get("events"),
        # movement policy decision paths (HelperMove.h_count): total and per wave (key = wave number as text)
        "h_count": dict(hc_live) if hc_live is not None else None,
        "h_count_per_wave": hc_per_wave(hc_waves, hc_w, hc_live, hc_base),
    }
    if a.coop_humans:
        summary["coop_humans"] = [int(x) for x in a.coop_humans.split(",") if x.strip()]  # only with the flag
    if feed is not None:
        summary["watch_paused_s"] = round(feed.paused_s, 1)  # spectator mode only; wall_s without pauses
    if a.external_game:
        summary["policy_errors"] = perr  # native game: fallback answers after a policy exception (native_call)
    if (meta or {}).get("test"):
        summary["test"] = True  # native test run (bridge --bridge-cpu-test, meta "test"); only in a test
    if not a.no_files:
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("seed", "move_policy", "shop_policy", "end_reason", "waves_survived",
                                               "won", "materials_total", "damage_total", "wall_s")}))
    if coop_pols:
        coop_series.wait_children(coop_procs)
        team = coop_series.team_summary(team_out, coop_pols, t0)
        print(json.dumps({k: team[k] for k in ("seed", "move_policy", "end_reason", "waves_survived", "won",
                                                "last_wave", "ally_dist", "wall_s", "cpu_cores")}))


if __name__ == "__main__":
    main()
