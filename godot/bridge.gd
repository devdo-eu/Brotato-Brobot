extends Node

# Brotato <-> harness bridge. Autoload from override.cfg, a file outside the game's PCK.
# The game is a TCP client of the harness (127.0.0.1). Frame: 4 bytes of length (little-endian) + JSON in UTF-8.
# With --fixed-fps 60 game time stands still while the bridge waits for a reply.
# Arguments: --bridge-port=N --bridge-seed=N --bridge-char=character_well_rounded --bridge-zone=0
# --bridge-dlc=0|1 --bridge-step=6 --bridge-max-waves=20
# Only for field-control games (never in comparison series): --bridge-start-wave=N,
# --bridge-boss=boss_crab|boss_wizard (Predator | Invoker, my_id from boss/all/*_data.tres)
# State at the start of every wave to a directory: --bridge-save-states=DIR (wave_NN.json), with --bridge-save-wave=N
# only wave N;
# resuming from such a file: --bridge-resume=FILE (partial tests, outside comparison series)

# Package version, stamped by native/package_release.sh ("dev" in the repository). The launcher compares it with the
# VERSION file to catch a package unpacked over an older one and interrupted halfway (files of two versions).
const PACKAGE_VERSION := "dev"

const DIRS := {
	0: [], 1: ["button_move_up"], 2: ["button_move_up", "button_move_right"], 3: ["button_move_right"],
	4: ["button_move_down", "button_move_right"], 5: ["button_move_down"], 6: ["button_move_down", "button_move_left"],
	7: ["button_move_left"], 8: ["button_move_up", "button_move_left"],
}

var args := {}
var phase := "boot"
var menu_frames := 0
var frame := 0
var wave_frame := 0
var step := 6
var tcp := StreamPeerTCP.new()
var pressed := []
var want_dir := 0
var hits_by_source := {}
var last_hit := {}
var prev_pos := {}
var last_hp := -1
var last_gold := -1
var wave_stats := {}
var waves := []
var shop_wave := -1
var weapon_id := "-"
var trace := File.new()
var trace_on := false
var hit_log := File.new()
var hit_log_on := false
var quit_frame := 0
# --bridge-cpu=1 (the "CPU player" mode, game started from the menu): the bridge does not skip the menu and does not connect at startup. On the character
# selection screen in co-op every free slot gets the buttons "+ CPU helper", a CPU slot gets a "Remove" button (mouse
# and player 0's focus emulator, i.e. pad and keyboard like the rest of the menu; F9 adds a helper). Each CPU plays on its own
# virtual device from CPU_DEVS (outside pads 0–7 and debug devices 8–11, so humans can join freely), with its
# own Brobot.exe --policy <variant> on port --bridge-port + (device − 12). The CPU character is Well Rounded, the weapon is
# chosen by the policy ("start" message), the rest (difficulty, zone) by the human in the menu. The state of each CPU (BOT_VARS) lives
# in bots and is loaded into the script fields for the duration of its step (_bot_load / _bot_store), so the rest of the bridge works on
# a single player B as before. Without the flag B = 0 and the bridge works as before.
# 15 only in series mode (--bridge-coop-series, 4 CPUs with no human); from the menu at most 3 CPUs behind the human
const CPU_DEVS := [12, 13, 14, 15]
const CPU_VARIANTS := ["helper", "rl"]
# CPU types in the character selection panel: Helper and RL (policies.RLMove)
const CPU_PUBLIC := ["helper", "rl"]
const CPU_CHAR := "character_well_rounded"
const BOT_VARS := ["B", "phase", "frame", "wave_frame", "tcp", "pressed", "want_dir", "hits_by_source", "last_hit",
	"prev_pos", "prev_gen", "last_hp", "last_gold", "wave_stats", "waves", "shop_wave", "weapon_id", "meta_sent", "ask_us",
	"cpu_proc_pid", "cpu_proc_t0", "cpu_proc_kill_at", "cpu_connecting", "cpu_retry_at", "cpu_weapon_done", "dev", "variant",
	"port", "cpu_msg", "dead_wave", "main_id", "run_retries", "run_pd", "last_inv", "shop_fail", "run_starts"]
var coop := false
var B := 0
var bots := []
var cur := -1
var dev := -1
var variant := "helper"
var port := 7777
var cpu_msg := ""
# wave of the CPU's last death, 0 when alive (death in co-op: summary with the death wave)
var dead_wave := 0
# the main scene in which the current wave started, and RunData.retries from its start (detecting a restart from pause)
var main_id := 0
var run_retries := 0
# RunData.players_data[B] from the start of the wave: a new object after RunData.reset(true) (restart from pause or from the end screen) and after
# resume_from_state (wave replay), the same across the shop -> wave transition (run_data.gd set_player_count, resume_from_state)
var run_pd := 0
# the last CPU equipment sent to the harness (end of an interrupted run outside the run scene)
var last_inv := {}
# purchases rejected by the game in a row (the shop then asks about the same offer again): after SHOP_FAIL_MAX the bridge moves on
var shop_fail := 0
# mecha action in the shop: player B -> [weapon, meca_item preview, index], the effect is chosen by this player's next question
# (in co-op one bridge serves several CPU players)
var meca_pending := {}
const SHOP_FAIL_MAX := 3
# Brobot.exe after "end": [pid, kill time] (_cpu_proc_release)
var cpu_proc_reap := []
# --bridge-cpu-test-abort: wave 2 frames in main and a marker of the abort having been performed
var test_main_frames := 0
var test_aborted := false
var seen_devs := []  # player devices from the previous character selection frame (a player leaving through the game)
var test_end_frames := 0  # --bridge-cpu-test: physics frames on the coop_end_run screen (team death or win)
var mouse_shown := false  # last mouse input (cursor on character selection in co-op, _process)
var mouse_logged := false
var test_crates := {}  # --bridge-cpu-test: CPU devices with a test crate in wave 1 of this run
var test_pad_ok := true  # --bridge-cpu-test-pad: all pad steps with the expected number of CPUs
var human_wave_id := 0  # _human_watch: the main scene and wave of the humans' last wave_start
var human_wave := -1
var human_dead := {}  # human player index -> death in the previous frame
var human_src := {}  # human player index -> source of the last hit in this wave
# Without the native class type: a typed field creates an object at script compile time and shifts enemy ids in the benchmark
var cpu_ui = null
var cpu_label = null
var cpu_panel = null
# Messages for the player about CPU errors: device -> {"text", "until"}. Technical state
# (port, paths) goes only to the log; the screen keeps one short line per CPU with an error. until 0: until the connection
# succeeds; after the CPU is removed the message stays for CPU_NOTE_MS.
var cpu_notes := {}
const CPU_NOTE_MS := 10000
var cpu_scene = null
var cpu_resume_map := {}  # CPU slot map from cpu_slots.json on the resume screen (_cpu_resume_screen)
var cpu_resume_at := 0
var test_resumed := false
var cpu_frames := 0
var cpu_scene_ms := 0  # when the CPU entered the current menu scene (OS.get_ticks_msec)
var phys_flush := true
# the JSON thread finished serializing (set at the end of _jt_ser); a physics tick sends only then, without waiting
var jt_done := false
var test_t0 := 0
var test_fps := -1  # --bridge-cpu-test-fps (0: no limit)
var cpu_weapon_done := false
var cpu_test := 0
var cpu_test_runs := 0  # test runs already finished (--bridge-cpu-test-runs)
# robustness test (--bridge-cpu-test-cpu_kill): moment of the kill marker, moment of connection loss, resumption of queries
var test_kill_ms := 0
var test_lost_ms := 0
var test_kill_resumed := false
var meta_sent := false
var ask_us := []
# Brobot.exe next to the game (--bridge-Brobot=path, "none" to not launch): the bridge launches it when a CPU joins, connects
# to it without blocking the menu and closes it after the game ends (with a margin for writing the result) and when the game exits.
const CPU_PROC_WAIT_MS := 60000  # first onefile start on the host 26.9 s (Defender, unpacking), later ones about 1.2 s
var cpu_proc_pid := 0
var cpu_proc_t0 := 0
var cpu_proc_kill_at := 0
var cpu_connecting := false
var cpu_retry_at := 0
var holes_n := 0  # number of Jungle holes in the last state (logged on change)
var run_starts := 0  # failed Brobot.exe starts in a row during a run (after losing the harness)
# Native game (report from the v1.2.1 zip: another program listened on a CPU port, the bridge connected to it and
# waited for a reply without a limit, the game stood still): a CPU connects only to its own Brobot.exe, started on a port
# checked with TCP_Server, and the connection becomes tcp only after a handshake (hello with a nonce, a reply with app,
# nonce and the token given to Brobot.exe in --hello-token) on a separate bot socket (hs); replies are read with the
# RECV_MS limit. The handshake state lives only in the bot dictionary (bots[cur]), without _bot_load/_bot_store.
# join window after a CPU that completed all picks: end time of the window (ms) or 0
const CPU_JOIN_GRACE_MS := 3000
var join_grace_until := 0
var test_retries := 0  # --bridge-cpu-test-retry: how many wave replay windows the stand-in humans closed with Retry
# Containers and series (--bridge-Brobot=none or without --bridge-cpu) are unchanged.
var cpu_native := false
const HELLO_MS := 3000  # reply to hello after connecting
const RECV_MS := 10000  # Brobot reply to a game message; longer: connection lost, the CPU stands, a new Brobot.exe
const CPU_TRIES := 4  # starts on the next ports in one attempt (wrong reply, exe ended before connecting)
# macOS (PR #1): a non-blocking connect to a localhost port nobody listens on yet can end in STATUS_CONNECTED (the next
# connect() returns EISCONN, which Godot 3 takes as connected), so the hello goes nowhere while Brobot is still starting.
# With --bridge-cpu-hs-same=1 (the default on OSX, 0 elsewhere) a handshake that ends without any reply bytes (dropped
# or HELLO_MS without a reply) while the started Brobot still runs connects again on the same port, every 250 ms, for
# up to HS_SAME_MS from the start of that Brobot; only then the next port and a new Brobot, as before.
const HS_SAME_MS := 20000
# Start retries in a run without a limit: the first CPU_RUN_STARTS attempts every 1 s, then every CPU_RETRY_SLOW_MS.
const CPU_RUN_STARTS := 3
const CPU_RETRY_SLOW_MS := 5000
const NET_NOTE_MS := 15000  # how long _cpu_net_notes stays on screen
# A CPU without Brobot for longer than CPU_AUTO_MS in the shop or on the upgrade screen confirms by itself (Go, first upgrade, crate
# taken), so the game does not wait for it; reconnecting under Wine takes 2–2.6 s
const CPU_AUTO_MS := 5000
var test_fail_left := -1  # --bridge-cpu-test-cpu_fail=N: N starts after the loss in the robustness test end with an error
# --bridge-coop-series=1: co-op series without the menu (run.py --coop-players): N CPUs with --bridge-coop-policies, start like
# _start_run, the game ends after all CPUs' runs finish
var series := false
var series_started := false
var series_frames := 0
# --bridge-coop-humans=k,k (co-op series, Z3): players with these indices have is_cpu false in the other CPUs' state,
# like humans from the menu (human stand-ins in series). Empty list: state unchanged.
var coop_humans := []
# --bridge-no-evolution=1 (test, run.py --no-evolution): no random evolution of Primal Dread enemies; the bridge disconnects
# EvolutionSceneEffectBehavior from the enemy_respawned signal (main.gd creates it every run in $EffectBehaviors).
# Evolution fruits still drop and change the player's stat_evolution, but no enemy evolves on respawn.
var evo_blocked = null  # the EvolutionSceneEffectBehavior node is already disconnected in this run
# Co-op with N > 1 CPUs: all CPUs queried in the same physics frame see the same game, so the positions from _store_pos
# (prev_pos) and the player-independent part of the state (enemies, projectiles, materials, fruits, births, trees, structures,
# puddles) are built once per frame. prev_gen: number of the prev_pos dictionary (0 = empty after wave start); the shared part is
# kept in memory under (physics frame, prev_gen), because enemy velocities depend on prev_pos. The state goes to the harness with
# placeholders "@@BPS_<key>@@", which _send replaces with the ready JSON of the shared part (the same bytes as to_json
# of the whole). --bridge-check-shared=1: in every query also the old state from scratch and a byte comparison (counter in the log).
var prev_gen := 0
var gen_next := 0
var pos_frame := -1
var pos_cache := {}
var pos_gen := 0
var sh_frame := -1
var sh_gen := -1
var sh_ph := {}
var sh_json := {}
var splice := false
var check_shared := false
var no_shared := false  # --bridge-no-shared=1: co-op the old way (before/after measurement on the same code)
var check_ref := ""
var check_n := 0
var check_bad := 0
# --bridge-check-fast=1: in the same game also computes the old path of the bridge's fast paths (set/get BOT_VARS, splice via
# replace) and compares; a BRIDGE check-fast line at the end of the run
var check_fast := false
var fast_chk := {}
# Hidden UI without _process. Scripts from HUI_SCRIPTS (and their subclasses) compute in _process
# only layout: button size, popup position, font color, scrolling with the right stick; no RNG and no game state.
# In main the game keeps about 70 such hidden nodes (shop and co-op upgrades), which costs 0.35–0.58 ms per frame. The bridge disables
# their _process while they are hidden in the tree and enables it when shown; the check happens at the start of idle, before the scene nodes.
# item_description and entity_description are toggled by the game itself, so they are not here. --bridge-hidden-ui=1: the old behaviour.
# --bridge-check-hui=1: for disabled nodes the bridge itself calls _process and compares the game state and the global RNG before and after.
const HUI_SCRIPTS := ["button_with_icon", "base_popup", "recycle_value_display", "meca_upgrade_value_display",
		"upgrades_ui_player_container", "menu_codex", "fps_label"]
var hui_on := true
var check_hui := false
var hui_match := {}  # script -> bool
var hui_new := []
var hui_nodes := []
var hui_off := []  # parallel to hui_nodes: true when the bridge disabled _process
var hui_chk := {"frames": 0, "calls": 0, "state_bad": 0, "rng_bad": 0}
# --bridge-prof=1: timings of bridge parts in µs per wave (a BRIDGE prof line on wave change and at the end of the run)
var prof_on := false
var prof := {}
var prof_wave := -1
var prof_t := 0  # OS.get_ticks_msec() at the start of the wave (wall in the prof line)
var wave_seed := false  # --bridge-wave-seed=1: a seed for every wave (_wave_seed_added)
# --bridge-audio-lock=1|0: AudioServer.lock() for the whole game, the audio mixer thread stands still. On by default with
# --bridge-wave-seed=1 or --bridge-resume, otherwise off (series without resumes stay bit-for-bit as before the change).
# Without the lock the run depends on how much time the audio thread gets under CPU load: resume pairs diverged
# in lines 119–2460, with the lock 3/3 pairs agree to the end of the game (s101, s102). A game with the lock is a different realization than
# one without it (s101 departs at line 119), the influence path lies outside the game scripts (in the scripts finished only joins the pools
# of SoundManager and MusicManager); paired comparisons only with the lock on both sides.
var audio_lock := false


func _init() -> void:
	pause_mode = PAUSE_MODE_PROCESS
	for a in OS.get_cmdline_args():
		if a.begins_with("--bridge-") and "=" in a:
			var kv = a.trim_prefix("--bridge-").split("=", true, 1)
			args[kv[0]] = kv[1]
	# Mod through Godot Mod Loader (mod_main.gd sets the meta before the bridge is created): the Steam game has no
	# --bridge-* options, so native co-op settings with CPU as in start_coop.ps1; command-line options take precedence.
	if Engine.has_meta("bot_player_mod"):
		for kv in [["cpu", "1"], ["async-q", "1"], ["enemy-cache", "1"], ["json-thread", "1"], ["cpu-matrix", "1"]]:
			if not args.has(kv[0]):
				args[kv[0]] = kv[1]
	step = int(_arg("step", "6"))
	phys_flush = _arg("phys-flush", "1") != "0"
	quit_frame = int(_arg("quit-frame", "0"))
	if _arg("trace", "") != "":
		trace_on = trace.open(_arg("trace", ""), File.WRITE) == OK
	if _arg("hit-log", "") != "":
		hit_log_on = hit_log.open(_arg("hit-log", ""), File.WRITE) == OK
	prof_on = _arg("prof", "0") == "1"
	check_shared = _arg("check-shared", "0") == "1"
	check_fast = _arg("check-fast", "0") == "1"
	hui_on = _arg("hidden-ui", "0") != "1"
	check_hui = _arg("check-hui", "0") == "1"
	no_shared = _arg("no-shared", "0") == "1"
	series = _arg("coop-series", "0") == "1"
	coop = _arg("cpu", "0") == "1" or series
	cpu_native = _arg("cpu", "0") == "1" and _arg("cpu-exe", "") != "none"
	if series:
		# co-op series: connecting to the player harnesses in _start_coop_run
		B = -1
		return
	if coop:
		# --bridge-cpu-test=1: walking through the menu without a human (test in a container), the human stands still
		cpu_test = int(_arg("cpu-test", "0"))
		test_fail_left = int(_arg("cpu-test-cpu_fail", "0"))
		# --bridge-cpu-test-fps=N: screen frame limit like the game option (Engine.target_fps) without vsync, a test of
		# fps independence. Godot 3 runs at most 8 physics ticks per frame, so with N < 8 the game cannot keep 60 ticks/s
		# (weak hardware).
		if _arg("cpu-test-fps", "") != "":
			test_fps = int(_arg("cpu-test-fps", "0"))
		test_t0 = OS.get_ticks_msec()
		if cpu_test and int(_arg("cpu-test-wave", "0")) > 1:
			# --bridge-cpu-test-wave=N: run from wave N with DebugService.invulnerable (run_data.gd reset: starting_wave; hurtbox disabled only until the first hit),
			# e.g. waves with Jungle holes 4/10/16 without playing from the start
			DebugService.starting_wave = int(_arg("cpu-test-wave", "0"))
			DebugService.invulnerable = true
			print("BRIDGE cpu test wave=", DebugService.starting_wave)
		B = -1
		phase = "menu"
		_mei_cleanup()
		return
	print("BRIDGE dlcs owned=", ProgressData.available_dlc_ids)
	_connect()


func _arg(k: String, d: String) -> String:
	return args[k] if args.has(k) else d


func _connect(limit_ms: int = 20000) -> bool:
	# co-op: CPU port loaded by _bot_load
	var p := port if coop else int(_arg("port", "7777"))
	var _e = tcp.connect_to_host("127.0.0.1", p)
	var t := 0
	while tcp.get_status() == StreamPeerTCP.STATUS_CONNECTING and t < limit_ms:
		OS.delay_msec(10)
		t += 10
	if tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		printerr("BRIDGE no harness on port ", p)
		if coop:
			tcp.disconnect_from_host()
			return false
		get_tree().quit(3)
		return false
	tcp.set_no_delay(true)
	print("BRIDGE connected port=", p)
	return true


func _send(msg: Dictionary) -> void:
	if coop and tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		splice = false
		return
	var t0 := OS.get_ticks_usec() if prof_on else 0
	var s := to_json(msg)
	if splice:
		splice = false
		var s0 := s
		s = _splice(s)
		if check_fast:
			for ph in sh_json:
				s0 = s0.replace(ph, sh_json[ph])
			_fc("splice", s0 == s)
		if check_shared and msg.get("type", "") == "move":
			check_n += 1
			if s != check_ref:
				check_bad += 1
				if check_bad <= 3:
					printerr("BRIDGE check-shared MISMATCH dev=", dev, " f=", frame, " len=", s.length(), "/", check_ref.length())
	var b := s.to_utf8()
	if prof_on:
		_pa("json", t0)
		t0 = OS.get_ticks_usec()
	# a single put_data with a header checked 5.11: io unchanged (4.4 s vs 4.05 s on 20,000 coop2 frames)
	tcp.put_32(b.size())
	var _e = tcp.put_data(b)
	if prof_on:
		_pa("io", t0)


# Inserting the shared part's JSON in place of the markers: one assembly of the text from pieces instead of a replace over the whole
# text for every key (replace rewrites the whole state once per key). A marker occurs in the state at most
# once (a key of the state dictionary); --bridge-check-fast compares the result with replace.
func _splice(s: String) -> String:
	var at := []
	for ph in sh_json:
		var i := s.find(ph)
		if i >= 0:
			at.append([i, ph])
	at.sort_custom(self, "_by_first")
	var parts := PoolStringArray()
	var pos := 0
	for x in at:
		parts.append(s.substr(pos, x[0] - pos))
		parts.append(sh_json[x[1]])
		pos = x[0] + x[1].length()
	parts.append(s.substr(pos, s.length() - pos))
	return parts.join("")


func _by_first(a: Array, b: Array) -> bool:
	return a[0] < b[0]


# --bridge-json-thread=1 (with --bridge-async-q, native game): the shared part's JSON (to_json, about 40% of the first
# CPU's query) is computed by a thread, and the CPU movement states with markers wait in the bot dictionary (q_out) until _jt_flush: in _process
# of the same frame (the thread computes during game physics time), at the latest before receiving the reply, before the next build of
# the shared part and before another query. The thread gets fresh dictionaries of the part that the main thread no longer touches,
# so the bytes are the same as to_json in place (--bridge-check-shared compares on send). No new bridge fields (thread
# in metadata, state in the bot dictionary).
func _jt_on() -> bool:
	return coop and _arg("async-q", "0") == "1" and _arg("json-thread", "0") == "1"


func _jt_ser(parts: Dictionary) -> Dictionary:
	var out := {}
	for k in parts:
		out["\"@@BPS_%s@@\"" % k] = to_json(parts[k])
	jt_done = true
	return out


func _jt_join() -> void:
	if has_meta("bp_jt"):
		var t0 := OS.get_ticks_usec() if prof_on else 0
		var th: Thread = get_meta("bp_jt")
		remove_meta("bp_jt")
		sh_json = th.wait_to_finish()
		if prof_on:
			_pa("jt_join", t0)


func _jt_flush() -> void:
	if not has_meta("bp_jt"):
		var any := false
		for b in bots:
			if b.get("q_out", "") != "":
				any = true
		if not any:
			return
	var t0 := OS.get_ticks_usec() if prof_on else 0
	_jt_join()
	for b in bots:
		var s: String = b.get("q_out", "")
		if s == "":
			continue
		b["q_out"] = ""
		var t1 := OS.get_ticks_usec()
		s = _splice(s)
		if check_shared:
			check_n += 1
			if s != b.get("q_ref", ""):
				check_bad += 1
				if check_bad <= 3:
					printerr("BRIDGE check-shared MISMATCH (json-thread) dev=", b["dev"], " len=", s.length(), "/", str(b.get("q_ref", "")).length())
		var t: StreamPeerTCP = b["tcp"]
		if t.get_status() == StreamPeerTCP.STATUS_CONNECTED:
			var by := s.to_utf8()
			t.put_32(by.size())
			var _e = t.put_data(by)
		b["q_us"] = int(b.get("q_us", 0)) + OS.get_ticks_usec() - t1
	if prof_on:
		_pa("jt_flush", t0)


func _fc(k: String, ok: bool) -> void:
	var c: Array = fast_chk.get(k, [0, 0])
	c[0] += 1
	if not ok:
		c[1] += 1
		if c[1] <= 3:
			printerr("BRIDGE check-fast MISMATCH ", k, " dev=", dev, " f=", frame)
	fast_chk[k] = c


func _pa(k: String, t0: int) -> void:
	prof[k] = prof.get(k, 0) + OS.get_ticks_usec() - t0


func _prof_flush(w: int) -> void:
	if not prof_on or prof.empty():
		return
	var ks := prof.keys()
	ks.sort()
	var out := ""
	for k in ks:
		out += " %s=%d" % [k, prof[k] / 1000 if not (k in ["asks", "frames", "shared_n", "sh_mat_n"]) else prof[k]]
	var now := OS.get_ticks_msec()
	if prof_t > 0:
		out += " wall=%d" % (now - prof_t)
	print("BRIDGE prof wave=", w, out, " (ms)")
	prof = {}


# --bridge-cpu-test-cpu_kill=wave|shop|upgrade (robustness test, release_smoke.sh option kill=...): the first CPU once per
# process prints a marker at 10 s of wave 1, in the shop after wave 1 or on the first upgrade screen, and the smoke test then kills
# its Brobot.exe. In the shop and upgrade the CPU holds the query for 2 s so that it hits an already dead process.
func _test_h2kill(at: String) -> bool:
	if not cpu_test or cur != 0 or _arg("cpu-test-cpu_kill", "") != at or not _cpu_active():
		return false
	var now := OS.get_ticks_msec()
	if test_kill_ms == 0:
		test_kill_ms = now
		printerr("BRIDGE cpu test cpu_kill at=", at, " dev=", dev, " port=", port, " pid=", cpu_proc_pid)
		# game stdout under Wine goes to a buffered file (the marker in godot.log only after the game exits), so the smoke test
		# waits for a separate file cpu_kill.txt in the dump directory
		var mf := File.new()
		if mf.open(_arg("cpu-test-shots", "user://") + "/cpu_kill.txt", File.WRITE) == OK:
			mf.store_line("at=%s dev=%d port=%d" % [at, dev, port])
			mf.close()
	return now - test_kill_ms < 2000


func _ask(msg: Dictionary) -> Dictionary:
	_jt_flush()
	if coop and tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		splice = false
		_q_set(false)
		return {}
	if _q_pending():
		var _q := _q_recv()
	_send(msg)
	return _recv(msg)


# --bridge-async-q=1 (ASYNC_Q, co-op): the movement state is sent in the decision-step frame, the reply is received in this bot's next physics
# frame, so waiting for the harness does not fall into the sending frame (Brobot computes in the rest of the frame time); the direction
# takes effect 1 frame later. Without the flag the query blocks as before. The pending state lives in the bot dictionary (q_pending,
# q_us), with no new bridge fields: merely adding fields changes the memory layout and the course of the det game (cf 9.11 divergence at frame 2059).
func _q_pending() -> bool:
	return cur >= 0 and cur < bots.size() and bots[cur].get("q_pending", false)


# us: time to build and send the state, added to ask_us on receipt; the keys appear only at the first send.
func _q_set(on: bool, us: int = 0) -> void:
	if cur >= 0 and cur < bots.size() and (on or bots[cur].has("q_pending")):
		bots[cur]["q_pending"] = on
		bots[cur]["q_us"] = us


# ASYNC_Q: receiving the reply to the sent movement state; ask_us as for a blocking query (build, send, wait).
func _q_recv() -> Dictionary:
	_jt_flush()
	var us: int = bots[cur].get("q_us", 0)
	_q_set(false)
	if tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return {}
	var t0 := OS.get_ticks_usec()
	var r := _recv({"type": "move"})
	ask_us.append(us + OS.get_ticks_usec() - t0)
	return r


# The harness's reply to the sent message msg (blocks until received).
func _recv(msg: Dictionary) -> Dictionary:
	if cpu_native:
		return _recv_native(msg)
	var t0 := OS.get_ticks_usec() if prof_on else 0
	var n := tcp.get_32()
	var r = tcp.get_data(n)
	if prof_on:
		_pa("wait", t0)
	if r[0] != OK or tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		printerr("BRIDGE harness gone")
		if coop:
			# the game goes on, the CPU player stands still
			_cpu_lost("Harness Brobot disconnected: the CPU player stands still.")
			return {}
		get_tree().quit(4)
		return {}
	var p = parse_json(r[1].get_string_from_utf8())
	if cpu_test and test_lost_ms > 0 and not test_kill_resumed and cur == 0 and str(msg.get("type", "")) != "meta":
		test_kill_resumed = true
		printerr("BRIDGE cpu test cpu_kill resumed dev=", dev, " type=", msg.get("type", ""), " ms=", OS.get_ticks_msec() - test_lost_ms)
	return p if p is Dictionary else {}


func _cpu_active() -> bool:
	return coop and B >= 0 and tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED


func _dev_index(d: int) -> int:
	for i in CoopService.connected_players.size():
		if CoopService.connected_players[i][0] == d:
			return i
	return -1


func _cpu_index() -> int:
	return _dev_index(dev)


func _bot_of_dev(d: int) -> int:
	for k in bots.size():
		if bots[k]["dev"] == d:
			return k
	return -1


# State of CPU no. k into the script fields (the rest of the bridge works on a single player B) and back. Explicit field assignments
# of BOT_VARS (the same list and order) instead of set/get by name: every frame for each CPU, set/get went through
# name lookup (load+store 2.85 s -> 1.26 s on 20,000 coop2 frames, measured 5.11); --bridge-check-fast compares with BOT_VARS.
func _bot_load(k: int) -> void:
	cur = k
	var b: Dictionary = bots[k]
	B = b["B"]
	phase = b["phase"]
	frame = b["frame"]
	wave_frame = b["wave_frame"]
	tcp = b["tcp"]
	pressed = b["pressed"]
	want_dir = b["want_dir"]
	hits_by_source = b["hits_by_source"]
	last_hit = b["last_hit"]
	prev_pos = b["prev_pos"]
	prev_gen = b["prev_gen"]
	last_hp = b["last_hp"]
	last_gold = b["last_gold"]
	wave_stats = b["wave_stats"]
	waves = b["waves"]
	shop_wave = b["shop_wave"]
	weapon_id = b["weapon_id"]
	meta_sent = b["meta_sent"]
	ask_us = b["ask_us"]
	cpu_proc_pid = b["cpu_proc_pid"]
	cpu_proc_t0 = b["cpu_proc_t0"]
	cpu_proc_kill_at = b["cpu_proc_kill_at"]
	cpu_connecting = b["cpu_connecting"]
	cpu_retry_at = b["cpu_retry_at"]
	cpu_weapon_done = b["cpu_weapon_done"]
	dev = b["dev"]
	variant = b["variant"]
	port = b["port"]
	cpu_msg = b["cpu_msg"]
	dead_wave = b["dead_wave"]
	main_id = b["main_id"]
	run_retries = b["run_retries"]
	run_pd = b["run_pd"]
	last_inv = b["last_inv"]
	shop_fail = b["shop_fail"]
	run_starts = b["run_starts"]
	if check_fast:
		_bot_chk(b)


func _bot_store() -> void:
	if cur >= 0 and cur < bots.size():
		var b: Dictionary = bots[cur]
		b["B"] = B
		b["phase"] = phase
		b["frame"] = frame
		b["wave_frame"] = wave_frame
		b["tcp"] = tcp
		b["pressed"] = pressed
		b["want_dir"] = want_dir
		b["hits_by_source"] = hits_by_source
		b["last_hit"] = last_hit
		b["prev_pos"] = prev_pos
		b["prev_gen"] = prev_gen
		b["last_hp"] = last_hp
		b["last_gold"] = last_gold
		b["wave_stats"] = wave_stats
		b["waves"] = waves
		b["shop_wave"] = shop_wave
		b["weapon_id"] = weapon_id
		b["meta_sent"] = meta_sent
		b["ask_us"] = ask_us
		b["cpu_proc_pid"] = cpu_proc_pid
		b["cpu_proc_t0"] = cpu_proc_t0
		b["cpu_proc_kill_at"] = cpu_proc_kill_at
		b["cpu_connecting"] = cpu_connecting
		b["cpu_retry_at"] = cpu_retry_at
		b["cpu_weapon_done"] = cpu_weapon_done
		b["dev"] = dev
		b["variant"] = variant
		b["port"] = port
		b["cpu_msg"] = cpu_msg
		b["dead_wave"] = dead_wave
		b["main_id"] = main_id
		b["run_retries"] = run_retries
		b["run_pd"] = run_pd
		b["last_inv"] = last_inv
		b["shop_fail"] = shop_fail
		b["run_starts"] = run_starts
		if check_fast:
			_bot_chk(b)
	cur = -1


func _bot_chk(b: Dictionary) -> void:
	# keys outside BOT_VARS (q_pending, q_us, off_ms) live in the same dictionary, so there is no size comparison
	var ok := true
	for v in BOT_VARS:
		var x = get(v)
		if not b.has(v) or typeof(x) != typeof(b[v]) or x != b[v]:
			ok = false
	_fc("botvars", ok)


func _bot_new(d: int, v: String) -> Dictionary:
	return {"B": -1, "phase": "menu", "frame": 0, "wave_frame": 0, "tcp": StreamPeerTCP.new(), "pressed": [],
		"want_dir": 0, "hits_by_source": {}, "last_hit": {}, "prev_pos": {}, "prev_gen": 0, "last_hp": -1, "last_gold": -1,
		"wave_stats": {}, "waves": [], "shop_wave": -1, "weapon_id": "-", "meta_sent": false, "ask_us": [],
		"cpu_proc_pid": 0, "cpu_proc_t0": 0, "cpu_proc_kill_at": 0, "cpu_connecting": false, "cpu_retry_at": 0, "run_starts": 0,
		"cpu_weapon_done": false, "dev": d, "variant": v, "port": _port_base() + d - CPU_DEVS[0],
		"cpu_msg": "", "dead_wave": 0, "main_id": 0, "run_retries": 0, "run_pd": 0, "last_inv": {}, "shop_fail": 0,
		"hs": null, "hs_at": 0, "hs_nonce": 0, "hs_buf": PoolByteArray(), "hs_token": "", "cpu_tries": 0}


# Device actions (button_move_up_12, ui_accept_12 etc.) without events, from the keyboard action names (_7) with
# input_service.gd _copy_device_actions: character movement and the focus emulators query the actions of every player, and a missing action
# is an error on every query. InputMap.load_from_globals (changing controls in options) clears them, so they are checked
# at every CPU step.
func _ensure_actions(d: int) -> void:
	if InputMap.has_action("button_move_up_%d" % d):
		return
	var n := 0
	for a in InputMap.get_actions():
		if a.ends_with("_7") and not a.ends_with("_17"):
			var nm: String = a.substr(0, a.length() - 2) + "_%d" % d
			if not InputMap.has_action(nm):
				InputMap.add_action(nm, InputMap.action_get_deadzone(a))
				n += 1
	print("BRIDGE actions dev=", d, " added=", n)


# CPU state: text for the log; user_pl/user_en (non-empty only on error) is the on-screen message for the player in the game's language
# (_tr at display time), without ports and paths. The message is removed only by a successful connection (_cpu_note_clear); the next
# start attempt ("starting Brobot...") leaves it.
func _cpu_say(text: String, user_pl := "", user_en := "") -> void:
	cpu_msg = user_en
	var t := text if dev < 0 else "CPU %s: %s" % [variant, text]
	print("BRIDGE cpu dev=", dev, " ", t)
	if dev < 0:
		return
	if user_pl != "":
		var who_pl := "Gracz %d (CPU %s)" % [B + 1, variant] if B >= 0 else "CPU %s" % variant
		var who_en := "Player %d (CPU %s)" % [B + 1, variant] if B >= 0 else "CPU %s" % variant
		cpu_notes[dev] = {"pl": "%s: %s" % [who_pl, user_pl], "en": "%s: %s" % [who_en, user_en], "until": 0}
		print("BRIDGE cpu note dev=", dev, " ", _tr(cpu_notes[dev]["pl"], cpu_notes[dev]["en"]))


# Failed Brobot.exe start during a run: the bridge retries by itself (no limit), and the shop and upgrade are confirmed by the CPU itself after
# CPU_AUTO_MS, so the message does not tell the player to add the CPU again.
func _cpu_say_retry(text: String) -> void:
	_cpu_say(text + ", retrying start", "nie wystartował, ponawiam; sklep i awans wybiera sam",
		"did not start, retrying; shop and level-up are picked automatically")


func _cpu_note_clear() -> void:
	if cpu_notes.has(dev):
		cpu_notes.erase(dev)
		print("BRIDGE cpu note dev=", dev, " removed")


# Net files the RL CPU plays without (notes in Brobot's reply to meta: [{use, file, why}], policies.net_note): on screen
# for NET_NOTE_MS at the start of the run, a line per file. In the mod the .ok mark of the unpacked program is removed,
# so mod_main compares every file at the next game start and puts the right one back.
func _cpu_net_notes(notes: Array) -> void:
	var files := {}
	for n in notes:
		if n is Dictionary and n.has("file"):
			if not files.has(n["file"]):
				files[n["file"]] = [str(n.get("why", "")), []]
			files[n["file"]][1].append(str(n.get("use", "")))
	if files.empty():
		return
	var pl := []
	var en := []
	for f in files:
		var why: String = files[f][0]
		var use: Array = files[f][1]
		var both: bool = "move" in use and "shop" in use
		en.append("%s %s, so it %s" % [f, "is missing" if why == "missing" else "cannot be loaded" if why == "unusable" else "is damaged",
			"moves and shops like Helper" if both else "moves like Helper" if "move" in use else "shops like Helper" if "shop" in use
			else "plays this map with the base net"])
		pl.append("%s %s, więc %s" % ["brak pliku" if why == "missing" else "nie działa plik" if why == "unusable" else "uszkodzony plik", f,
			"rusza się i kupuje jak Helper" if both else "rusza się jak Helper" if "move" in use else "kupuje jak Helper" if "shop" in use
			else "gra na tej mapie siecią podstawową"])
	var hint_pl := "Rozpakuj paczkę Brobota jeszcze raz."
	var hint_en := "Unpack the Brobot package again to fix it."
	if OS.get_name() == "OSX":
		hint_pl = "Pobierz pliki sieci jeszcze raz (docs/MACOS.md)."
		hint_en = "Download the net files again (docs/MACOS.md)."
	var ok: String = str(Engine.get_meta("brobot_exe_dir")).plus_file(".ok") if Engine.has_meta("brobot_exe_dir") else ""
	if ok != "":
		var _r := Directory.new().remove(ok)
		hint_pl = "Naprawi się przy następnym uruchomieniu gry."
		hint_en = "It will be repaired at the next game start."
	_cpu_say("net files " + to_json(notes), PoolStringArray(pl + [hint_pl]).join("\n"), PoolStringArray(en + [hint_en]).join("\n"))
	cpu_notes[dev]["until"] = OS.get_ticks_msec() + NET_NOTE_MS


# Text of the CPU caption: error messages per device, expired ones removed.
func _cpu_notes_text() -> String:
	var now := OS.get_ticks_msec()
	var lines := []
	var ds := cpu_notes.keys()
	ds.sort()
	for d in ds:
		var u: int = cpu_notes[d]["until"]
		if u > 0 and now > u:
			cpu_notes.erase(d)
			print("BRIDGE cpu note dev=", d, " expired")
		else:
			lines.append(_tr(cpu_notes[d]["pl"], cpu_notes[d]["en"]))
	return PoolStringArray(lines).join("\n")


# The harness vanished during the game: the CPU stands still, and after 1 s the bridge connects it to a new Brobot.exe; the run is counted from scratch (meta at the
# start of the next wave in _in_main, waves from zero).
func _cpu_lost(text: String) -> void:
	_q_set(false)
	if cpu_test and test_kill_ms > 0 and test_lost_ms == 0:
		test_lost_ms = OS.get_ticks_msec()
		printerr("BRIDGE cpu test cpu_kill lost dev=", dev, " after marker ms=", test_lost_ms - test_kill_ms, " phase=", phase)
	tcp.disconnect_from_host()
	_set_move(0)
	_cpu_say(text, "stracił połączenie i stoi, łączę ponownie", "lost connection and stands still, reconnecting")
	_cpu_proc_release()
	# the death wave is game state, not harness state: during a run it stays, so a new harness for a dead CPU gets dead
	# true (without this wave_stats.skip blocked setting it again and _finish reported dead false); phase change below
	if not _in_run():
		dead_wave = 0
	# end of wave and the upgrade screen stay in their own phase: "menu" moved the CPU back to the wave phase on the upgrade screen (movement queries
	# during a wave scene being cleaned up, the game crashed under Wine in 2 of 3 robustness tests); meta goes at the wave start
	if phase != "wave_end" and phase != "upgrades":
		phase = "menu"
	meta_sent = false
	waves = []
	frame = 0
	wave_stats = {}
	# first attempt of the new Brobot.exe immediately (resume 3.4–3.8 s under Wine with a 1 s wait, test limit 3 s)
	cpu_retry_at = OS.get_ticks_msec()


# The message on its own autoload layer (no changes to game scenes); slot buttons in _cpu_slot_ui.
func _cpu_make_ui() -> void:
	cpu_ui = CanvasLayer.new()
	cpu_ui.layer = 100
	add_child(cpu_ui)
	# dark bar at the top of the screen with messages (position in _cpu_note_place), visible only on error
	cpu_panel = PanelContainer.new()
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0, 0, 0, 0.8)
	for m in ["content_margin_left", "content_margin_right", "content_margin_top", "content_margin_bottom"]:
		sb.set(m, 10)
	cpu_panel.add_stylebox_override("panel", sb)
	cpu_panel.visible = false
	cpu_ui.add_child(cpu_panel)
	cpu_label = Label.new()
	cpu_label.rect_scale = Vector2(1.6, 1.6)
	cpu_panel.add_child(cpu_label)


# The message bar at the top center: in the menu and shop at the edge, in a wave under the wave counter (player HUDs at the sides).
func _cpu_note_place(fn: String) -> void:
	var w: float = cpu_label.get_combined_minimum_size().x * cpu_label.rect_scale.x + 20
	var h: float = cpu_label.get_combined_minimum_size().y * cpu_label.rect_scale.y + 20
	cpu_panel.rect_size = Vector2(w, h)
	cpu_panel.rect_min_size = Vector2(w, h)
	var vw: float = get_viewport().get_visible_rect().size.x
	cpu_panel.rect_position = Vector2((vw - w) / 2, 170 if fn.ends_with("main.tscn") else 4)


# CPU buttons in the character selection slots: in the first free slot "+ CPU <variant>" from CPU_VARIANTS, in a CPU slot
# the variant, state and "Remove". The boxes are added to the game panels (CoopJoinPanel, CharacterPanelUI), and the panels to the bases of
# player 0's focus emulator (FocusEmulator1), so the buttons work with player 0's mouse, pad and keyboard.
func _cpu_slot_ui(cs) -> void:
	var joins: Array = cs._get_coop_join_panels()
	var panels: Array = cs._get_panels()
	var n: int = CoopService.connected_players.size()
	var free: bool = n < CoopService.get_max_players()
	for i in joins.size():
		var jb = _cpu_box(cs, joins[i], i, true)
		jb.visible = RunData.is_coop_run and free and i == n and not _humans().empty()
		var pb = _cpu_box(cs, panels[i], i, false)
		var k := _bot_of_dev(CoopService.connected_players[i][0]) if i < n else -1
		pb.visible = k >= 0
		_cpu_panel_fit(panels[i], k >= 0)
		if k >= 0:
			var b: Dictionary = bots[k]
			var st := "connecting"
			if not b["cpu_connecting"]:
				st = "ready" if b["tcp"].get_status() == StreamPeerTCP.STATUS_CONNECTED else "no Brobot"
			pb.get_node("Info").text = "CPU %s (%s)" % [b["variant"], st] if _arg("cpu-variants", "0") == "1" else "CPU %d %s" % [_cpu_no(k) + 1, _cpu_label(b["variant"])]
			pb.get_node("Info").add_color_override("font_color", _cpu_color(k))
	# player 0's focus on a CPU button that has just disappeared (slot taken or freed): onto a player 0 character grid element
	# (their current character or the first element), because focus on another CPU button made Enter add a CPU
	var fe = cs.get_node_or_null("FocusEmulator1")
	if fe == null or fe.focused_control == null or not is_instance_valid(fe.focused_control):
		return
	var fc = fe.focused_control
	if fc.get_parent() == null or fc.get_parent().name != "BrobotCpu" or fc.is_visible_in_tree():
		return
	var target = null
	var c0 = cs._player_characters[0] if "_player_characters" in cs and not cs._player_characters.empty() else null
	if c0 != null and cs.has_method("_find_inventory_element_by_id"):
		target = cs._find_inventory_element_by_id(c0.my_id_hash, 0)
	if target == null and cs.has_method("_get_inventories") and not cs._get_inventories().empty():
		for el in cs._get_inventories()[0].get_children():
			if target == null and el is Control and el.is_visible_in_tree():
				target = el
	if target != null:
		fe.focused_control = target


func _cpu_box(cs, panel, i: int, join: bool):
	var box = panel.get_node_or_null("BrobotCpu")
	if box != null:
		return box
	box = VBoxContainer.new()
	box.name = "BrobotCpu"
	box.alignment = BoxContainer.ALIGN_END
	box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	panel.add_child(box)
	if join:
		# "+ CPU Helper" and "+ CPU RL" buttons (CPU_PUBLIC); all variants (CPU_VARIANTS) with --bridge-cpu-variants=1
		var vs: Array = CPU_VARIANTS if _arg("cpu-variants", "0") == "1" else CPU_PUBLIC
		# the box must not be wider than the game's panel (370 px): PanelContainer grows to its widest child, so the hint
		# in the base font (about 490 px) widened the join panel and pushed "Run Options" past the right edge of the
		# screen (user report); buttons with clip_text, the hint in a small font with wrapping
		for v in vs:
			var btn = Button.new()
			btn.name = "Add_" + v
			btn.text = "+ CPU " + _cpu_label(v)
			btn.clip_text = true
			btn.focus_mode = Control.FOCUS_ALL
			var _e = btn.connect("pressed", self, "_on_cpu_add_pressed", [v])
			box.add_child(btn)
		var hint = Label.new()
		hint.name = "Hint"
		hint.align = Label.ALIGN_CENTER
		hint.autowrap = true
		var th = load("res://resources/themes/small_label_theme.tres")
		if th != null:
			hint.theme = th
		hint.text = _cpu_keys_hint()
		box.add_child(hint)
	else:
		var lb = Label.new()
		lb.name = "Info"
		lb.align = Label.ALIGN_CENTER
		box.add_child(lb)
		# fixed CPU character (CPU_CHAR, its name in the panel header), weapon from the policy (_cpu_pick_weapon); no
		# "weapon picked by CPU" caption (report from the v1.2.1 zip): with 4 players it covered the character stats
		var btn = Button.new()
		btn.name = "Remove"
		btn.text = _tr("Usuń (L3)", "Remove (L3)")
		btn.clip_text = true
		btn.focus_mode = Control.FOCUS_ALL
		var _e = btn.connect("pressed", self, "_on_cpu_remove_pressed", [i])
		box.add_child(btn)
	_focus_base_add(cs, panel)
	return box


# CPU character panel with 4 players (CharacterPanelUI, about 360 px): the character name in font size 60 ("Well-Rounded"
# about 400 px) is cut by ScrollContainer_name, which a player scrolls with the right stick and a CPU cannot; a smaller
# copy of the font fits the name. The big ready checkmark (Checkmark, 256 px in the middle) covered the stats, and a CPU
# is ready at once, so for a CPU it is transparent (self_modulate, the game controls visible); the "CPU n" label shows
# that the CPU is ready. A slot that is freed or taken by a human gets the game's font and checkmark back.
func _cpu_panel_fit(panel, cpu: bool) -> void:
	var cm = panel.get_node_or_null("Checkmark")
	if cm != null:
		cm.self_modulate.a = 0.0 if cpu else 1.0
	var lb = panel.get_node_or_null("vboxContainer/ScrollContainer_name/CharacterName")
	if lb == null:
		return
	if not lb.has_meta("bp_font"):
		if not cpu:
			return
		lb.set_meta("bp_font", lb.get_font("font"))
	var orig = lb.get_meta("bp_font")
	var f = orig
	if cpu and orig is DynamicFont:
		var avail: float = lb.get_parent().rect_size.x - 8
		# Label shows tr(text): text is the translation key (CHARACTER_WELL_ROUNDED)
		var w: float = orig.get_string_size(tr(lb.text)).x
		if avail > 0 and w > avail:
			var s := int(floor(orig.size * avail / w))
			var key := "bp_font_%d" % s
			if not lb.has_meta(key):
				var nf: DynamicFont = orig.duplicate()
				nf.size = s
				nf.outline_size = int(max(1, round(orig.outline_size * float(s) / orig.size))) if orig.outline_size > 0 else 0
				lb.set_meta(key, nf)
			f = lb.get_meta(key)
	if lb.get_font("font") != f:
		lb.add_font_override("font", f)


# Text in the game's language (TranslationServer locale): Polish for pl, otherwise English.
func _tr(pl: String, en: String) -> String:
	return pl if TranslationServer.get_locale().begins_with("pl") else en


# The panel as an extra base of player 0's focus emulator (data like the Inventory1 base, without direction restrictions).
func _focus_base_add(cs, node) -> void:
	var fe = cs.get_node_or_null("FocusEmulator1")
	if fe == null or fe.focus_base_data.empty():
		return
	var data := []
	for j in fe._focus_base_nodes.size():
		data.append(fe.focus_base_data[j])
	data.append(fe.focus_base_data[0].duplicate())
	fe.focus_base_data = data
	fe._focus_base_nodes.append(node)


func _cpu_label(v: String) -> String:
	return "RL" if v == "rl" else "Helper" if v == "helper" else v


# type of the CPU added with F9 and the gamepad: --bridge-cpu-policy (launcher -CpuPolicy), helper by default
func _cpu_policy() -> String:
	var v := _arg("cpu-policy", "helper")
	return v if v in CPU_VARIANTS else "helper"


# Second CPU variant (R3 on the pad, Shift+F9 on the keyboard): the one that View / F9 does not add
func _cpu_alt() -> String:
	return "helper" if _cpu_policy() == "rl" else "rl"


func _cpu_keys_hint() -> String:
	return _tr("View / F9: + CPU %s\nR3 / Shift+F9: + CPU %s\nL3: usuń CPU", "View / F9: + CPU %s\nR3 / Shift+F9: + CPU %s\nL3: remove CPU") \
		% [_cpu_label(_cpu_policy()), _cpu_label(_cpu_alt())]


func _on_cpu_add_pressed(v: String) -> void:
	_cpu_join(v)


func _on_cpu_remove_pressed(i: int) -> void:
	if i < CoopService.connected_players.size():
		var k := _bot_of_dev(CoopService.connected_players[i][0])
		if k >= 0:
			_cpu_remove(k)


func _in_coop_resume() -> bool:
	var cs = get_tree().current_scene
	return cs != null and cs.filename.ends_with("coop_resume.tscn")


# Resuming a run from the main menu (Continue, a user report): the game saves the run state in the shop but does not
# know which slots a CPU played, and the coop_resume.tscn screen waits until each player joins with their device in
# turn. In the native game the bridge saves the CPU slot map at every co-op shop (cpu_slots.json); on the resume screen
# a CPU slot from the map (same player count and characters) joins by itself, otherwise F9/View adds a CPU to the
# current slot.
func _cpu_slots_path() -> String:
	var p := _arg("cpu-slots", "")
	if p != "":
		return p
	var la := OS.get_environment("LOCALAPPDATA")
	if la == "":
		la = OS.get_environment("HOME")  # Linux: ~/BrotatoBrobot/cpu_slots.json
	if la == "":
		return ""
	return la.replace("\\", "/").plus_file("BrotatoBrobot").plus_file("cpu_slots.json")


func _cpu_run_chars() -> Array:
	var chs := []
	for i in RunData.get_player_count():
		var c = RunData.get_player_character(i)
		chs.append(c.my_id if c != null else "")
	return chs


func _cpu_slots_save() -> void:
	var p := _cpu_slots_path()
	if p == "":
		return
	var cpu := {}
	for b in bots:
		var j := _dev_index(b["dev"])
		if j >= 0:
			cpu[str(j)] = b["variant"]
	var _d = Directory.new().make_dir_recursive(p.get_base_dir())
	var f := File.new()
	if f.open(p, File.WRITE) != OK:
		print("BRIDGE cpu slots: save failed ", p)
		return
	f.store_string(to_json({"players": RunData.get_player_count(), "wave": RunData.current_wave,
		"chars": _cpu_run_chars(), "cpu": cpu}))
	f.close()
	print("BRIDGE cpu slots saved wave=", RunData.current_wave, " cpu=", cpu)


func _cpu_slots_load() -> Dictionary:
	var p := _cpu_slots_path()
	var f := File.new()
	if p == "" or not f.file_exists(p) or f.open(p, File.READ) != OK:
		return {}
	var r := JSON.parse(f.get_as_text())
	f.close()
	if r.error != OK or typeof(r.result) != TYPE_DICTIONARY:
		return {}
	var m: Dictionary = r.result
	if int(m.get("players", -1)) != RunData.get_player_count() or str(m.get("chars", [])) != str(_cpu_run_chars()):
		print("BRIDGE cpu slots: map does not match the saved run ", m)
		return {}
	return m.get("cpu", {}) if typeof(m.get("cpu", {})) == TYPE_DICTIONARY else {}


# coop_resume.tscn screen, every frame: the next slot to join is the number of joined players (the game asks in turn).
func _cpu_resume_screen(cs) -> void:
	if cpu_frames == 0:
		cpu_resume_map = _cpu_slots_load()
		print("BRIDGE cpu resume screen players=", RunData.get_player_count(), " map=", cpu_resume_map)
		var vv := [_cpu_label(_cpu_policy()), _cpu_label(_cpu_alt())]
		var pl := "Wznowienie: View / F9 dodaje CPU %s, R3 / Shift+F9 CPU %s w slocie, na który czeka gra" % vv
		var en := "Resume: View / F9 adds CPU %s, R3 / Shift+F9 CPU %s to the slot the game is waiting for" % vv
		cpu_notes[-1] = {"pl": pl, "en": en, "until": OS.get_ticks_msec() + 20000}
	var n: int = CoopService.connected_players.size()
	if n == 0 or n >= RunData.get_player_count() or cpu_frames < 10:
		return
	var v = cpu_resume_map.get(str(n), "")
	if v != "" and OS.get_ticks_msec() >= cpu_resume_at:
		cpu_resume_at = OS.get_ticks_msec() + 500
		_cpu_resume_join(str(v), "map")


# A CPU joins the slot the resume screen waits for: the player with weapons and items from the save, Brobot at once
# (meta before the first shop, _in_shop); the resume screen moves to the next slot after connected_players_updated.
func _cpu_resume_join(v: String, why: String) -> void:
	if not v in CPU_VARIANTS:
		v = _cpu_policy()
	var n: int = CoopService.connected_players.size()
	if n == 0 or n >= RunData.get_player_count():
		return
	var d := -1
	for x in CPU_DEVS:
		if d < 0 and _bot_of_dev(x) < 0 and not CoopService.is_device_assigned(x):
			d = x
	if d < 0:
		return
	bots.append(_bot_new(d, v))
	_bot_load(bots.size() - 1)
	_ensure_actions(dev)
	CoopService._add_player(dev, CoopService.PlayerType.GAMEPAD_XBOX)
	B = _cpu_index()
	# the run goes on: without this the first wave after resuming would look like a run restart to the CPU (_in_main, run_pd)
	run_pd = _run_pd()
	run_retries = RunData.retries
	print("BRIDGE cpu resume join dev=", dev, " slot=", B, " variant=", v, " (", why, ")")
	var ok := _cpu_connect_start()
	_bot_store()
	if not ok:
		print("BRIDGE cpu resume: Brobot did not start, the CPU stands until the next attempt in the shop")


# --bridge-cpu-test on the resume screen: the human (keyboard) joins in frame 5, CPUs from the map by themselves; without
# the map the test presses F9 every 0.5 s while the game waits for the next slot.
func _test_coop_resume(cs) -> void:
	var kb: int = CoopService.KEYBOARD_REMAPPED_DEVICE_ID
	if cpu_frames == 5 and not CoopService.is_device_assigned(kb):
		_ensure_actions(kb)
		CoopService._add_player(kb, CoopService.PlayerType.KEYBOARD_AND_MOUSE)
		printerr("BRIDGE cpu test resume human joined players=", RunData.get_player_count())
	if _arg("cpu-test-resume-map", "1") == "0" and cpu_frames >= 15 and cpu_frames % 30 == 15:
		_cpu_resume_join(_cpu_policy(), "test F9")
	if cpu_frames % 60 == 30:
		printerr("BRIDGE cpu test resume screen frame=", cpu_frames, " players=", CoopService.connected_players,
			" bots=", bots.size())


func _in_char_selection() -> bool:
	var cs = get_tree().current_scene
	return cs != null and cs.filename.ends_with("character_selection.tscn") and RunData.is_coop_run


# Adding a CPU without aiming at a slot button (report 8.11: hard with a pad): on co-op character selection F9 (F8 in the game opens the bug report window) or
# the pad's Back/View button (index 10, no action in the game) adds a helper CPU, pressing the left stick (index 8, also no
# action) removes the most recently added CPU. The slot buttons (mouse and player 0's focus) stay.
const CPU_PAD_ADD := 10
const CPU_PAD_REMOVE := 8
const CPU_PAD_ADD_ALT := 9  # R3: the second variant (_cpu_alt); like 8 and 10 it has no action in the game input map


func _input(event: InputEvent) -> void:
	if coop:
		# cursor on character selection (user report): mouse movement or a click shows it in _process, a pad or
		# keyboard hands the decision back to the game (input_service.gd hides the cursor in co-op with more than one player)
		if event is InputEventMouseMotion or event is InputEventMouseButton:
			mouse_shown = true
		elif event is InputEventKey or event is InputEventJoypadButton or Utils.is_valid_joypad_motion_event(event):
			mouse_shown = false
	if not coop or not event.is_pressed() or event.is_echo() or not (_in_char_selection() or _in_coop_resume()):
		return
	# pad only of a player in the team (pad 0 is GAMEPAD_REMAPPED_DEVICE_ID in the game): an accidental L3 or View from a pad that
	# has not joined neither adds nor removes a CPU
	var pad: bool = event is InputEventJoypadButton
	if pad:
		var d: int = CoopService.GAMEPAD_REMAPPED_DEVICE_ID if event.device == 0 else event.device
		if not CoopService.is_device_assigned(d):
			return
	var f9: bool = event is InputEventKey and (event.scancode == KEY_F9 or event.physical_scancode == KEY_F9)
	var alt: bool = (f9 and event.shift) or (pad and event.button_index == CPU_PAD_ADD_ALT)
	if alt or f9 or (pad and event.button_index == CPU_PAD_ADD):
		var v: String = _cpu_alt() if alt else _cpu_policy()
		if _in_coop_resume():
			_cpu_resume_join(v, "Shift+F9/R3" if alt else "F9/View")
		else:
			_cpu_join(v)
		get_tree().set_input_as_handled()
	elif _in_coop_resume():
		return
	elif pad and event.button_index == CPU_PAD_REMOVE and not bots.empty():
		_cpu_remove(bots.size() - 1)
		get_tree().set_input_as_handled()


# Joining a CPU with variant v: a player on a free device from CPU_DEVS right away (slot taken, character chosen), then the
# harness: already listening (Docker) or Brobot.exe and connecting in the background (_cpu_poll_connect).
func _cpu_join(v: String) -> void:
	if not _in_char_selection():
		return
	# player 0 controls the menu (focus emulator 1, run options), so a CPU joins only behind the human
	if CoopService.connected_players.size() >= CoopService.get_max_players() or _humans().empty():
		print("BRIDGE cpu: no free slot or no human in the team")
		return
	var d := -1
	for x in CPU_DEVS:
		if d < 0 and _bot_of_dev(x) < 0 and not CoopService.is_device_assigned(x):
			d = x
	if d < 0:
		return
	bots.append(_bot_new(d, v))
	_bot_load(bots.size() - 1)
	var cs = get_tree().current_scene
	_cpu_seat(cs)
	# a CPU confirms at once; when it completes all picks, the game starts the 0.8 s start timer and stops listening for
	# joins (base_selection._set_selected_element), so a human could not join after F9. The bridge stops the timer,
	# listens for joins for CPU_JOIN_GRACE_MS, then starts like the game if everyone is still confirmed (_cpu_join_grace)
	if "_selections_completed_timer" in cs and not cs._selections_completed_timer.is_stopped():
		cs._selections_completed_timer.stop()
		CoopService.listening_for_inputs = true
		join_grace_until = OS.get_ticks_msec() + CPU_JOIN_GRACE_MS
		print("BRIDGE cpu join grace ", CPU_JOIN_GRACE_MS, " ms players=", CoopService.connected_players)
		if cpu_test:
			printerr("BRIDGE cpu test join grace frame=", cpu_frames)
	var ok := _cpu_connect_start()
	_bot_store()
	if not ok:
		_cpu_remove(_bot_of_dev(d))
	_cpu_slot_ui(cs)


# The current CPU takes the next slot in CoopService with the CPU_CHAR character (on joining and after "New run", because character
# selection without returning from the menu clears the players: character_selection.gd _play_mode_init → clear_coop_players).
func _cpu_seat(cs) -> void:
	_ensure_actions(dev)
	CoopService._add_player(dev, CoopService.PlayerType.GAMEPAD_XBOX)
	B = _cpu_index()
	_cpu_select_char(cs, B)
	_cpu_say("joined as player %d" % (B + 1))


# CPU character: CPU_CHAR (unlocked by default); _cpu_select_char confirms it in the slot and at character selection.
func _cpu_char() -> String:
	return CPU_CHAR


func _cpu_select_char(cs, i: int) -> void:
	for c in ItemService.characters:
		if c.my_id == _cpu_char():
			cs._player_characters[i] = c
			_cpu_show_panel(cs, i, c)
	cs._set_selected_element(i)


# Removing CPU no. k: harness and Brobot.exe closed, the player leaves CoopService. During a run (exit to the main
# menu from pause) the harness first gets the end of the interrupted run (_finish with aborted), and the exe is closed after 5 s.
# At character selection the game shifts player indices after _remove_player, and the selection arrays (_has_player_selected,
# _player_characters in base_selection.gd and character_selection.gd clears only at 0 players): a player behind the CPU would get
# its confirmed character, and a new player in the freed slot an already chosen character. So the bridge clears the selection of the CPU slot
# and all behind it, and re-confirms the remaining CPUs behind it at the new indices; humans behind it choose again.
func _cpu_remove(k: int) -> void:
	_bot_load(k)
	if _in_run():
		_finish(get_tree().current_scene, false, true)
	cpu_connecting = false
	tcp.disconnect_from_host()
	_cpu_proc_kill()
	_set_move(0)
	var cs = get_tree().current_scene
	var sel: bool = _in_char_selection()
	var idx := _cpu_index()
	if idx >= 0:
		if sel:
			for i in range(idx, RunData.get_player_count()):
				cs._clear_selected_element(i)
		CoopService._remove_player(dev)
	# the error message of the removed CPU stays for another CPU_NOTE_MS (without _cpu_say, which would remove it)
	cpu_msg = ""
	print("BRIDGE cpu dev=", dev, " CPU %s: disconnected" % variant)
	if cpu_notes.has(dev):
		cpu_notes[dev]["until"] = OS.get_ticks_msec() + CPU_NOTE_MS
	cur = -1
	bots.remove(k)
	if sel:
		if idx >= 0:
			for b in bots:
				var j := _dev_index(b["dev"])
				b["B"] = j
				if j >= idx:
					_cpu_select_char(cs, j)
		_cpu_slot_ui(cs)
	seen_devs = []
	for p in CoopService.connected_players:
		seen_devs.append(p[0])


# Connection to the current CPU's harness: immediately if it is already listening (Docker, test in a container), otherwise Brobot.exe
# --policy <variant> --port <port> and connecting in _cpu_poll_connect. Also after a run, when the CPU stays in the team.
# false: no harness and no Brobot.exe.
func _cpu_connect_start() -> bool:
	if cpu_connecting:
		return true
	if cpu_native:
		return _cpu_native_start(false)
	if tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		_cpu_free_port()
	if tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED or _connect(300):
		_cpu_say("connected (port %d)" % port)
		_cpu_note_clear()
		return true
	var prog := _cpu_program()
	var exe: String = prog[0]
	if cpu_test and test_lost_ms > 0 and test_fail_left > 0 and cur == 0:
		# robustness test: a start after the loss ends as if the Brobot.exe file were missing
		test_fail_left -= 1
		printerr("BRIDGE cpu test cpu_fail start failed dev=", dev, " left=", test_fail_left)
		exe = ""
	if exe == "" or not File.new().file_exists(exe):
		_cpu_say("no %s (%s) and no harness on 127.0.0.1:%d" % [_cpu_exe(), exe, port],
			"nie wystartował, brak pliku %s obok gry" % _cpu_exe(), "did not start, %s is missing next to the game" % _cpu_exe())
		return false
	_cpu_proc_kill()
	# --bridge-cpu-log=1 (launcher -Log): the CPU exe writes its run log; by default it writes no files
	var cpu_args := ["--policy", variant, "--port", str(port)]
	if _arg("cpu-log", "0") == "1":
		cpu_args.append("--log")
	var pargs: Array = prog.duplicate()
	pargs.pop_front()
	cpu_proc_pid = OS.execute(exe, PoolStringArray(pargs + cpu_args), false)
	print("BRIDGE Brobot pid=", cpu_proc_pid, " dev=", dev, " policy=", variant, " port=", port)
	cpu_proc_t0 = OS.get_ticks_msec()
	cpu_retry_at = 0
	cpu_connecting = true
	_cpu_say("starting Brobot...")
	return true


# CPU player process: on Windows since v1.2.19 the official Python embeddable (python/pythonw.exe with
# app/native/brobot_main.py), Brobot.exe of older packages; Brobot (no extension) on Linux and Steam Deck
# (OS.get_name() "X11"; experimental). An archive or a Workshop copy may drop the executable bit, so on Linux the bridge
# sets it (chmod u+x) once per file before its first start.
const CPU_EXE_WIN := "Brobot.exe"
const CPU_EXE_LINUX := "Brobot"
var cpu_exe_chmod := {}  # Linux program paths already given the executable bit


# Name of the CPU program in messages.
func _cpu_exe() -> String:
	return "Brobot" if OS.get_name() == "Windows" else CPU_EXE_LINUX


# Argument of a blocking OS.execute outside Windows: Godot 3 (OS_Unix::execute) builds the command for popen, i.e.
# sh -c, with every argument in double quotes and nothing escaped. $(...), `...` and $X in a path would run, and " or \
# would break the argument. Escaping \ " $ ` keeps the text literal inside the quotes. Windows (CreateProcessW) and a
# non-blocking execute (fork and execvp) go without a shell and get the path unchanged.
static func _sh_dq(s: String) -> String:
	return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("$", "\\$").replace("`", "\\`")


# Path of the CPU program (for messages), "" when switched off.
func _cpu_exe_path() -> String:
	return _cpu_program()[0]


# The CPU program and its leading arguments: [pythonw.exe, brobot_main.py] for the embeddable Python, [path] otherwise.
# Without the program the expected path (for the message): the Workshop copy when the mod unpacked one, else next to
# the game.
func _cpu_program() -> Array:
	var p := _arg("cpu-exe", "")
	if p == "none":
		return [""]
	if p != "":
		return [p]
	# the copy the Workshop mod unpacked from its zip (mod_main.gd, brobot_exe_dir meta), next to the game or (mod through
	# Mod Loader) in the mods/ directory next to the mod zip. Without the file the path next to the game (for the message).
	var d := OS.get_executable_path().get_base_dir()
	# Windows since v1.2.19 (release zip and Workshop): the official Python embeddable (python/pythonw.exe, no console
	# window) with our scripts (app/native/brobot_main.py) in place of Brobot.exe, in the directory the Workshop mod
	# unpacked or next to the game (the launcher's package directory)
	var win := OS.get_name() == "Windows"
	if win:
		var bases := [d]
		if Engine.has_meta("brobot_exe_dir"):
			bases.push_front(str(Engine.get_meta("brobot_exe_dir")))
		for w in bases:
			var py: String = w.plus_file("python").plus_file("pythonw.exe")
			var sc: String = w.plus_file("app").plus_file("native").plus_file("brobot_main.py")
			if File.new().file_exists(py) and File.new().file_exists(sc):
				return [py, sc]
	var n := CPU_EXE_WIN if win else CPU_EXE_LINUX
	var cands := [d.plus_file(n), d.plus_file("mods").plus_file(n)]
	if Engine.has_meta("brobot_exe_dir"):
		cands.push_front(str(Engine.get_meta("brobot_exe_dir")).plus_file(n))
	for c in cands:
		if File.new().file_exists(c):
			if not win and not cpu_exe_chmod.has(c):
				cpu_exe_chmod[c] = true
				var _rc := OS.execute("chmod", PoolStringArray(["u+x", _sh_dq(c)]), true)
			return [c]
	var base: String = str(Engine.get_meta("brobot_exe_dir")) if Engine.has_meta("brobot_exe_dir") else d
	return [base.plus_file("python").plus_file("pythonw.exe") if win else base.plus_file(n)]


# Harness without menu (--bridge-danger=N, 0-6, default 0): danger level through the RunData API and difficulty effects
# from ItemService.difficulties (new enemies, elites, HP and damage; 6 is Nightmare). In a game from the menu the player picks it.
func _apply_danger() -> void:
	var danger := int(_arg("danger", "0"))
	var diff = null
	for d in ItemService.difficulties:
		if d.value == danger:
			diff = d
	RunData.current_difficulty = danger
	RunData.reset_elites_spawn()
	RunData.init_elites_spawn()
	RunData.init_events_nightmare()
	RunData.enabled_dlcs = ProgressData.available_dlc_ids.duplicate()
	for effect in diff.effects:
		effect.apply(0)


# Closing a CPU's Brobot.exe (removal, no reply, game exit). Brobot.exe is a PyInstaller onefile: OS.kill on
# the launcher process skips cleanup of the unpacked _MEI directory in %TEMP%, and the child process ends only on its own.
# So first the connection is dropped (Brobot ends by itself: bridge_closed, and without a connection after accept_s), and OS.kill
# only after CPU_PROC_GRACE_MS and only for a process that is still running (OS.is_process_running), no kill on a pid that the
# system may have already given to another process.
const CPU_PROC_GRACE_MS := 3000


func _cpu_proc_kill() -> void:
	if cpu_native and cur >= 0 and cur < bots.size():
		_hs_close(bots[cur])
	var was: bool = tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED
	tcp.disconnect_from_host()
	if cpu_proc_pid > 0:
		# an unconnected Brobot waits in accept for up to 60 s: a short connect and disconnect ends it at once (bridge_closed,
		# c7); attempts every 250 ms, because the exe may still be unpacking (not listening yet)
		_cpu_proc_reap_add(cpu_proc_pid, CPU_PROC_GRACE_MS, was, 0)
	cpu_proc_pid = 0
	cpu_proc_kill_at = 0


# cpu_proc_reap list entry: [pid, kill deadline, port, connection succeeded, connection attempt deadline, StreamPeerTCP or null].
# done: Brobot already knows about the drop (there was a connection), no attempts; poke_ms: time until the first connection attempt.
func _cpu_proc_reap_add(pid: int, kill_ms: int, done: bool, poke_ms: int) -> void:
	var now := OS.get_ticks_msec()
	cpu_proc_reap.append([pid, now + kill_ms, port, done, now + poke_ms, null])


# After "end" Brobot.exe writes the summary and exits by itself; the bridge kills it after 5 s in case it hangs (cpu_proc_reap list,
# independent of the CPU, because the CPU may already be gone or may have started a new exe).
func _cpu_proc_release() -> void:
	if cpu_proc_pid > 0:
		_cpu_proc_reap_add(cpu_proc_pid, 5000, false, 5000)
	cpu_proc_pid = 0
	cpu_proc_kill_at = 0


# Every frame: processes that finished by themselves drop out of the list. An entry without a successful connection connects from the attempt deadline
# to the Brobot port without blocking (up to 300 ms per attempt, then the next after 250 ms); a successful connect and disconnect ends
# Brobot, which then gets CPU_PROC_GRACE_MS to exit and clean up _MEI. OS.kill after the deadline, when no attempt
# is in progress; with all, OS.kill immediately.
func _cpu_proc_reap_due(all: bool) -> void:
	var keep := []
	for r in cpu_proc_reap:
		var now := OS.get_ticks_msec()
		var gone: bool = not OS.is_process_running(r[0])
		if r[5] != null and (gone or all):
			r[5].disconnect_from_host()
			r[5] = null
		if gone:
			print("BRIDGE Brobot exited pid=", r[0])
		elif all:
			print("BRIDGE Brobot kill pid=", r[0], " poked=", r[3], " ", OS.kill(r[0]))
		else:
			if not r[3]:
				if r[5] != null:
					var st: int = r[5].get_status()
					if st == StreamPeerTCP.STATUS_CONNECTED:
						# Brobot accepted the connection: after the disconnect it ends by itself and cleans up _MEI; time for that before the kill
						r[5].disconnect_from_host()
						r[5] = null
						r[3] = true
						r[1] = int(max(r[1], now + CPU_PROC_GRACE_MS))
						print("BRIDGE Brobot poke port=", r[2], " connected pid=", r[0])
					elif st != StreamPeerTCP.STATUS_CONNECTING or now >= r[4]:
						r[5].disconnect_from_host()
						r[5] = null
						r[4] = now + 250
				elif now >= r[4]:
					var s := StreamPeerTCP.new()
					if s.connect_to_host("127.0.0.1", r[2]) == OK:
						r[5] = s
						r[4] = now + 300
					else:
						r[4] = now + 250
			if r[5] == null and now >= r[1]:
				print("BRIDGE Brobot kill pid=", r[0], " poked=", r[3], " ", OS.kill(r[0]))
			else:
				keep.append(r)
	cpu_proc_reap = keep


# CPU run in progress (wave, end of wave, upgrades, shop).
func _in_run() -> bool:
	return phase in ["wave", "wave_end", "upgrades", "shop", "leaving_shop"]


# Every frame while connecting to a launched Brobot.exe: an attempt every 250 ms up to CPU_PROC_WAIT_MS. false: the limit passed at
# character selection (CPU to be removed); further in the menu the CPU stays and stands still.
func _cpu_poll_connect() -> bool:
	if cpu_native:
		return _cpu_native_poll()
	var st := tcp.get_status()
	if st == StreamPeerTCP.STATUS_CONNECTED:
		cpu_connecting = false
		tcp.set_no_delay(true)
		print("BRIDGE connected Brobot dev=", dev, " after ms=", OS.get_ticks_msec() - cpu_proc_t0)
		if cpu_test and test_lost_ms > 0:
			printerr("BRIDGE cpu test cpu_kill reconnected dev=", dev, " ms=", OS.get_ticks_msec() - test_lost_ms)
		_cpu_say("connected (port %d)" % port)
		_cpu_note_clear()
		return true
	if OS.get_ticks_msec() - cpu_proc_t0 > CPU_PROC_WAIT_MS:
		cpu_connecting = false
		tcp.disconnect_from_host()
		_cpu_proc_kill()
		if _in_char_selection() or B < 0:
			_cpu_say("%s is not responding on 127.0.0.1:%d (log in the BrotatoBrobot/runs folder)" % [_cpu_exe(), port],
				"nie wystartował w %d s, spróbuj dodać go jeszcze raz" % (CPU_PROC_WAIT_MS / 1000),
				"did not start within %d s, try adding it again" % (CPU_PROC_WAIT_MS / 1000))
		else:
			_cpu_say_retry("%s is not responding on 127.0.0.1:%d" % [_cpu_exe(), port])
		return not _in_char_selection()
	if st != StreamPeerTCP.STATUS_CONNECTING and OS.get_ticks_msec() >= cpu_retry_at:
		_q_set(false)
		tcp.disconnect_from_host()
		var _e = tcp.connect_to_host("127.0.0.1", port)
		cpu_retry_at = OS.get_ticks_msec() + 250
	return true


# Game exit: CPUs in the middle of a run send the end of an interrupted run, the bridge waits 1.5 s for the summary to be written, then drops
# the connections and waits up to CPU_PROC_GRACE_MS for Brobot.exe to end by itself, and OS.kill closes the rest.
func _notification(what: int) -> void:
	if coop and (what == NOTIFICATION_WM_QUIT_REQUEST or what == NOTIFICATION_PREDELETE):
		_bot_store()
		var sent := false
		for k in bots.size():
			_bot_load(k)
			if _in_run() and tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED and is_inside_tree():
				_finish(get_tree().current_scene, false, true)
				sent = true
			_bot_store()
		if sent:
			OS.delay_msec(1500)
		for k in bots.size():
			_bot_load(k)
			_cpu_proc_kill()
			_bot_store()
		# time to end by itself (dropped connection) before OS.kill, so that PyInstaller cleans up _MEI
		var t0 := OS.get_ticks_msec()
		# up to 2 × CPU_PROC_GRACE_MS: the exe is still unpacking, the connection succeeds later, then its CPU_PROC_GRACE_MS
		while not cpu_proc_reap.empty() and OS.get_ticks_msec() - t0 < 2 * CPU_PROC_GRACE_MS:
			OS.delay_msec(50)
			_cpu_proc_reap_due(false)
		_cpu_proc_reap_due(true)


# Indices of human players (devices outside CPU_DEVS).
func _humans() -> Array:
	var r := []
	for i in CoopService.connected_players.size():
		if not CoopService.connected_players[i][0] in CPU_DEVS:
			r.append(i)
	return r


# Menu in CPU mode, every frame: buttons in the character selection slots, each CPU's weapon at weapon selection; with
# --bridge-cpu-test=1 the bridge walks through the menu for the humans (co-op, keyboard, with --bridge-cpu-test-humans=2 also debug
# device 8, CPUs from --bridge-cpu-test-cpus, Well Rounded, first weapon, difficulty --bridge-danger).
func _cpu_menu() -> void:
	var cs = get_tree().current_scene
	var new_scene: bool = cs != cpu_scene
	if new_scene:
		cpu_scene = cs
		cpu_frames = 0
		cpu_scene_ms = OS.get_ticks_msec()
		if cpu_test and cs != null:
			printerr("BRIDGE cpu scene ", cs.filename)
			# the Xvfb/Xvnc cursor stands in the middle of the screen: in the co-op shop hovering over a CPU element (popup_manager.gd
			# _on_element_hovered) gives native focus without the emulator and the game error "Focus emulator signal not triggered"
			# on entering the shop and on Go; in the test the cursor goes to a corner (--bridge-cpu-test-mouse=keep: unchanged)
			if _arg("cpu-test-mouse", "corner") == "corner":
				Input.warp_mouse_position(Vector2(1, 1))
			if _arg("cpu-test-focus-log", "0") == "1":
				_focus_log_connect(cs)
			# --bridge-cpu-test-meca-focus=1: in every co-op shop each CPU gets 2 meca parts (two upgrades
			# costing 1 in one shop), mouse hidden as with a pad; result in the "BRIDGE cpu test meca focus" line
			if _arg("cpu-test-meca-focus", "0") == "1" and cs.filename.ends_with("coop_shop.tscn"):
				Input.set_mouse_mode(Input.MOUSE_MODE_HIDDEN)
				for b in bots:
					RunData.add_meca_parts(2, b["B"])
				printerr("BRIDGE cpu test meca parts +2 cpus=", bots.size(), " mouse=hidden")
	else:
		cpu_frames += 1
	# --bridge-cpu-test-manual-aim=1: the game option "manual aim" (Options, ProgressData.settings.manual_aim) enabled
	if cpu_test and _arg("cpu-test-manual-aim", "0") == "1" and not ProgressData.settings.manual_aim:
		ProgressData.settings.manual_aim = true
	if cpu_test and Engine.get_idle_frames() % 300 == 0:
		var st := []
		for b in bots:
			st.append([b["dev"], b["variant"], b["B"], b["phase"], b["waves"].size(), b["tcp"].get_status(), b["dead_wave"]])
		# in a wave: each player's HP and death, time to the end of the wave, wave replay window (retry_wave.gd after all players die)
		var cs0 = get_tree().current_scene
		var fl := ""
		if cs0 != null and "_wave_timer" in cs0 and "_players" in cs0:
			var hp := []
			for p in cs0._players:
				hp.append([p.player_index, p.current_stats.health, p.dead] if is_instance_valid(p) else null)
			fl = " hp=%s t_left=%.1f stopped=%s retry=%s" % [str(hp), cs0._wave_timer.time_left,
				cs0._wave_timer.is_stopped(), cs0._retry_wave.visible if "_retry_wave" in cs0 else "-"]
		printerr("BRIDGE cpu test diag paused=", get_tree().paused, " wave=", RunData.current_wave, " bots=", st,
			" players=", CoopService.connected_players, fl)
	_cpu_proc_reap_due(false)
	var drop := []
	for k in bots.size():
		_bot_load(k)
		if not _bot_menu(cs, new_scene):
			drop.append(dev)
		_bot_store()
	for d in drop:
		_cpu_remove(_bot_of_dev(d))
	if cs == null:
		return
	var fn: String = cs.filename
	if cpu_ui == null:
		_cpu_make_ui()
	_cpu_marks(cs, fn)
	_cpu_side_panels(cs, fn)
	var nt := _cpu_notes_text()
	var changed: bool = nt != cpu_label.text
	if changed:
		cpu_label.text = nt
	# the message also in a wave
	cpu_panel.visible = nt != ""
	if nt != "":
		_cpu_note_place(fn)
	if changed and cpu_test:
		printerr("BRIDGE cpu test label=", nt.replace("\n", " | "), " @", fn.get_file(), " panel=", cpu_panel.is_visible_in_tree())
	if cpu_test:
		_cpu_test_shots(cs, fn)
	if cpu_native and cpu_frames == 0 and fn.ends_with("/coop_shop.tscn"):
		_cpu_slots_save()
	if fn.ends_with("coop_resume.tscn"):
		_cpu_resume_screen(cs)
		if cpu_test:
			_test_coop_resume(cs)
	if fn.ends_with("title_screen.tscn"):
		# exit to the main menu (CoopService.clear): CPUs leave together with the humans, Brobot.exe closed
		while not bots.empty():
			_cpu_remove(0)
		if cpu_test and cpu_frames == 10 and test_aborted and _arg("cpu-test-abort", "").begins_with("resume") 				and not test_resumed:
			# --bridge-cpu-test-resume-map=0: without the CPU slot map (an old save), the test adds CPUs like F9 on the
			# resume screen
			test_resumed = true
			if _arg("cpu-test-resume-map", "1") == "0" and _cpu_slots_path() != "":
				var _r = Directory.new().remove(_cpu_slots_path())
			printerr("BRIDGE cpu test continue saved=", ProgressData.saved_run_state.get("has_run_state", false))
			cs._main_menu._on_ContinueButton_pressed()
		elif cpu_test and cpu_frames == 10:
			RunData.play_mode = RunData.PlayMode.COOP
			var _e = get_tree().change_scene(MenuData.character_selection_scene)
	elif fn.ends_with("character_selection.tscn"):
		if RunData.is_coop_run:
			if cpu_frames == 0:
				join_grace_until = 0
				seen_devs = []
				for p in CoopService.connected_players:
					seen_devs.append(p[0])
			_cpu_seen_players(cs)
			_cpu_human_first(cs)
			_cpu_join_grace(cs)
			_cpu_slot_ui(cs)
		if cpu_test:
			_test_char_selection(cs)
	elif fn.ends_with("weapon_selection.tscn"):
		if cpu_test and cpu_frames == 15:
			for h in _humans():
				for el in cs._get_all_possible_elements(h):
					if el is WeaponData:
						_set_start_weapon(cs, h, [el])
						break
				cs._set_selected_element(h)
	elif fn.ends_with("difficulty_selection.tscn"):
		if cpu_test and cpu_frames == 10:
			# the difficulty screen has one FocusEmulator1 on player 0's device; when player 0 is a CPU the human has no
			# input (the test picks the difficulty by a call, so only the device is logged)
			var fe0 = cs.get_node_or_null("FocusEmulator1")
			var d0 = fe0._device if fe0 != null and "_device" in fe0 else -1
			printerr("BRIDGE cpu test difficulty focus device=", d0, " cpu=", _bot_of_dev(d0) >= 0, " players=", CoopService.connected_players)
			# the requested difficulty if the profile has it unlocked
			var want := int(_arg("danger", "0"))
			var els := []
			for el in cs._get_inventories()[0].get_children():
				if not el.is_special:
					els.append(el)
			printerr("BRIDGE cpu test difficulties ", els.size(), " ", PoolStringArray([] if els.empty() else [str(els[0].item.value)]))
			var pick = null
			for el in els:
				if el.item.value == want:
					pick = el
			if pick != null:
				cs._on_element_pressed(pick, 0)


# Menu step of the current CPU. false: the CPU is to be removed (Brobot.exe did not come up at character selection).
func _bot_menu(cs, new_scene: bool) -> bool:
	if new_scene:
		cpu_weapon_done = false
	var keep := true
	if cpu_connecting:
		keep = _cpu_poll_connect()
	if cs == null:
		return keep
	var fn: String = cs.filename
	if phase == "ended" and not fn.ends_with("end_run.tscn"):
		phase = "menu"
	if phase == "menu":
		# the player index shifts when someone ahead of the CPU leaves
		B = _cpu_index()
	# the in-run start counter counts only consecutive failed attempts (a restart from pause reconnects from scratch in every run)
	if _cpu_active() or fn.ends_with("character_selection.tscn"):
		run_starts = 0
	# run after a restart from pause or after losing the harness: a new Brobot.exe in main or the shop, an attempt every 1 s (the CPU stands still
	# until connected, meta at the start of the next wave)
	if (fn.ends_with("main.tscn") or fn.ends_with("shop.tscn")) and B >= 0 and not meta_sent and not _cpu_active() \
			and not cpu_connecting and phase != "ended" and OS.get_ticks_msec() >= cpu_retry_at:
		# no attempt limit: after CPU_RUN_STARTS consecutive failures an interval of CPU_RETRY_SLOW_MS (with a persistent exe failure, e.g.
		# antivirus, one attempt takes up to CPU_PROC_WAIT_MS); the former limit of 3 attempts left the CPU standing until the end of the run
		cpu_retry_at = OS.get_ticks_msec() + (1000 if run_starts < CPU_RUN_STARTS else CPU_RETRY_SLOW_MS)
		run_starts += 1
		print("BRIDGE cpu dev=", dev, " run start ", run_starts)
		if not _cpu_connect_start():
			_cpu_say_retry("no %s (%s)" % [_cpu_exe(), _cpu_exe_path()])
	if fn.ends_with("character_selection.tscn"):
		_ensure_actions(dev)
		# Back from weapon selection (weapon_selection.gd _go_back): the players stay in CoopService, but the game removes the characters
		# and the new scene has an empty selection, so the CPU confirms its character again (otherwise the menu stands still; report )
		if new_scene and B >= 0:
			_cpu_select_char(cs, B)
			print("BRIDGE cpu dev=", dev, " char reselected slot=", B)
		# the CPU from the previous run returns to the team behind the first human and connects at once to a new Brobot.exe
		if B < 0 and RunData.is_coop_run and not _humans().empty() \
				and CoopService.connected_players.size() < CoopService.get_max_players():
			_cpu_seat(cs)
			if not _cpu_active() and not cpu_connecting:
				var _ok := _cpu_connect_start()
		# in the test the harness in the container starts after the previous one: the next attempt every 1 s
		if (cpu_frames == 5 or (cpu_test and cpu_frames % 60 == 5)) and B >= 0 and not _cpu_active() \
				and not cpu_connecting:
			var _ok2 := _cpu_connect_start()
	elif fn.ends_with("weapon_selection.tscn"):
		# weapon from the policy after connecting; without a harness (Brobot.exe did not come up) the first weapon, so the menu does not stand still
		if B >= 0 and not cpu_weapon_done and OS.get_ticks_msec() - cpu_scene_ms >= 83 and not cpu_connecting:
			cpu_weapon_done = true
			_cpu_pick_weapon(cs)
	return keep


# --bridge-cpu-test: humans (keyboard 7, with --bridge-cpu-test-humans=2 also debug 8) join in frames 10–12, CPUs
# from --bridge-cpu-test-cpus (comma-separated variants, Brobot by default) every 4 frames from 20; with --bridge-cpu-test-remove=1
# the second CPU then leaves and after 3 s rejoins with the same variant (index shift, new harness on the
# port); human characters in frame 60 (with --bridge-cpu-test-remove=1 in frame 300).
func _test_char_selection(cs) -> void:
	if not RunData.is_coop_run:
		return
	if cpu_frames == 25 and _arg("cpu-test-zone", "") != "":
		# --bridge-cpu-test-zone=N: a zone as chosen in ZoneSelectionButton (position by zone id); lost in 093c7a7
		var zb = cs._zone_selection_button
		for k in zb.get_item_count():
			if zb.get_item_id(k) == int(_arg("cpu-test-zone", "0")):
				zb.selected = k
				cs._on_ZoneSelectionButton_item_selected(k)
		printerr("BRIDGE cpu test zone=", RunData.current_zone, " zones=", ProgressData.zones_unlocked,
			" dlcs=", ProgressData.available_dlc_ids)
	# --bridge-cpu-test-pad=1: the first human on pad 0 (GAMEPAD_REMAPPED_DEVICE_ID in the game), CPUs join via View
	# of this pad (_test_pad_steps)
	var pad := _arg("cpu-test-pad", "0") == "1"
	var humans := [CoopService.GAMEPAD_REMAPPED_DEVICE_ID if pad else CoopService.KEYBOARD_REMAPPED_DEVICE_ID]
	if _arg("cpu-test-humans", "1") == "2":
		humans.append(CoopService.FIRST_DEBUG_DEVICE_ID)
	# --bridge-cpu-test-late-human=1: the second human joins behind the CPU (2 frames before removal with --bridge-cpu-test-remove)
	var ncpu := Array(_arg("cpu-test-cpus", "helper").split(",")).size()
	var late := _arg("cpu-test-late-human", "0") == "1"
	for j in humans.size():
		var jf := 20 + 4 * ncpu - 2 if late and j == 1 else 10 + 2 * j
		# --bridge-cpu-test-join-after=1: the CPUs join after the humans confirmed (frame 90, like F9), a late human in
		# frame 120, that is inside the join window
		if late and j == 1 and _arg("cpu-test-join-after", "0") == "1":
			jf = 120
		if cpu_frames == jf and not CoopService.is_device_assigned(humans[j]):
			_ensure_actions(humans[j])
			CoopService._add_player(humans[j], CoopService.PlayerType.GAMEPAD_XBOX if pad and j == 0
				else CoopService.PlayerType.KEYBOARD_AND_MOUSE)
	var remove := _arg("cpu-test-remove", "0") == "1"
	if cpu_frames == (300 if remove else 60):
		# --bridge-cpu-test-human-chars=id1,id2: human characters in order (CPU_CHAR by default), e.g. a comparison with a CPU
		var hc := Array(_arg("cpu-test-human-chars", "").split(",", false))
		var hs := _humans()
		for hk in hs.size():
			var h: int = hs[hk]
			var want: String = hc[hk] if hk < hc.size() else CPU_CHAR
			for c in ItemService.characters:
				if c.my_id == want:
					cs._player_characters[h] = c
			cs._set_selected_element(h)
		# each player's character (slot index), so the smoke test checks the --bridge-cpu-test-human-chars setting
		var chs := []
		for pc in cs._player_characters:
			chs.append(pc.my_id if pc != null else "")
		printerr("BRIDGE cpu test players=", CoopService.connected_players, " bots=", bots.size(), " chars=", chs)
	# --bridge-cpu-test-human-leave=1: in frame 75 the second human (debug 8) leaves as with a disconnected pad
	# (coop_service._on_Input_joy_connection_changed: remove and connected_players_updated), the CPUs behind it change index
	# --bridge-cpu-test-human-leave=first: in frame 50 the first human (slot 0) leaves, e.g. with [H, CPU, H] and
	# --bridge-cpu-test-late-human=1 a CPU becomes player 0
	if _arg("cpu-test-human-leave", "0") == "first" and cpu_frames == 50 and not CoopService.connected_players.empty() 			and _bot_of_dev(CoopService.connected_players[0][0]) < 0:
		CoopService.connected_players.remove(0)
		CoopService.emit_signal("connected_players_updated", CoopService.connected_players)
		printerr("BRIDGE cpu test first human left players=", CoopService.connected_players)
	if _arg("cpu-test-human-leave", "0") == "1" and cpu_frames == 75:
		for pi in CoopService.connected_players.size():
			if CoopService.connected_players[pi][0] == CoopService.FIRST_DEBUG_DEVICE_ID:
				CoopService.connected_players.remove(pi)
				CoopService.emit_signal("connected_players_updated", CoopService.connected_players)
				printerr("BRIDGE cpu test human left slot=", pi, " players=", CoopService.connected_players)
				break
	if _arg("cpu-test-human-leave", "0") == "1" and cpu_frames == 90:
		var chs := []
		for pc in cs._player_characters:
			chs.append(pc.my_id if pc != null else "")
		printerr("BRIDGE cpu test after leave players=", CoopService.connected_players, " selected=",
			cs._has_player_selected, " chars=", chs)
	# CPUs only at the first character selection; in later runs they stay in the team
	if cpu_test_runs > 0:
		return
	var cpus := Array(_arg("cpu-test-cpus", "helper").split(","))
	if pad:
		_test_pad_steps(cpus.size())
		return
	var f := 90 if _arg("cpu-test-join-after", "0") == "1" else 20
	# humans without a pick after the join window (a late human) pick in frame 330
	if _arg("cpu-test-join-after", "0") == "1" and cpu_frames == 330:
		for h in _humans():
			if not cs._has_player_selected[h]:
				for c in ItemService.characters:
					if c.my_id == CPU_CHAR:
						cs._player_characters[h] = c
				cs._set_selected_element(h)
				printerr("BRIDGE cpu test late select player=", h)
	for v in cpus:
		if cpu_frames == f:
			_cpu_join(v)
		f += 4
	if remove and cpus.size() >= 2:
		var d2: int = CPU_DEVS[1]
		if cpu_frames == f and _bot_of_dev(d2) >= 0:
			_test_sel(cs, "before-remove")
			printerr("BRIDGE cpu test remove dev=", d2, " players=", CoopService.connected_players)
			_cpu_remove(_bot_of_dev(d2))
			_test_sel(cs, "after-remove")
			_test_cpu_labels(cs, "after-remove")
		elif cpu_frames == f + 180:
			_cpu_join(cpus[1])
			printerr("BRIDGE cpu test rejoin players=", CoopService.connected_players)
			_test_sel(cs, "after-rejoin")
			_test_cpu_labels(cs, "after-rejoin")


# CPU weapons from the shop policy (choose_start, like --bridge-ask-weapon): as many "start" queries as the game requires picks
# (weapon_selection.gd _get_required_pick_count = 1 + extra_starting_weapon_choices, Survivor 2); outside the list:
# the character's first weapon.
func _cpu_pick_weapon(cs) -> void:
	var ws := []
	var opts := []
	for el in cs._get_all_possible_elements(B):
		if el is WeaponData:
			ws.append(el)
			opts.append(_item(el))
	if ws.empty():
		cs._set_selected_element(B)
		return
	var n: int = cs._get_required_pick_count(B) if cs.has_method("_get_required_pick_count") else 1
	var picks := []
	var ids := []
	for i in max(n, 1):
		var want := _ask_start(_cpu_char(), opts, ids, i, n)
		var pick = ws[0]
		for w in ws:
			if w.my_id == want or w.weapon_id == want:
				pick = w
		picks.append(pick)
		ids.append(pick.my_id)
	_set_start_weapon(cs, B, picks)
	weapon_id = picks[0].my_id
	cs._set_selected_element(B)


# A "start" query for pick i (from 0) of n. With n > 1 the message also has pick (i), picks (n) and picked (my_id of the weapons
# chosen earlier); the game allows the same weapon twice, the choice is up to the policy. Result: a "weapon" reply.
func _ask_start(cid: String, opts: Array, picked: Array, i: int, n: int) -> String:
	var m := {"type": "start", "char": cid, "starting_weapons": opts}
	if n > 1:
		m["pick"] = i
		m["picks"] = n
		m["picked"] = picked.duplicate()
	return str(_ask(m).get("weapon", ""))


# Choosing a player's starting weapon on the bridge's behalf. Since 1.2.0.1 (build 26406319) _player_weapons[i] is an array of picks
# (_on_selections_completed iterates over it, the number of picks from _get_required_pick_count); the game skipped a single WeaponData
# in that place and the player started the run without a weapon. Build 23429717 holds one element. A picks list
# shorter than the number of picks gets repeats of the last weapon.
func _set_start_weapon(cs, i: int, picks: Array) -> void:
	if cs._player_weapons[i] is Array:
		var n: int = cs._get_required_pick_count(i) if cs.has_method("_get_required_pick_count") else 1
		var a := picks.duplicate()
		while a.size() < max(n, 1):
			a.append(picks[-1])
		cs._player_weapons[i] = a
	else:
		cs._player_weapons[i] = picks[0]
	_cpu_show_panel(cs, i, picks[0])


# The player's slot panel on the selection screen (character or weapon) with the data of the chosen element. The game fills the panel only
# on element focus (base_selection.gd _on_element_focused → _display_element_panel_data); a CPU focuses nothing,
# so without this the CPU slot showed "CHARACTER N", a faceless silhouette and a "?" icon (report 8.11).
func _cpu_show_panel(cs, i: int, item) -> void:
	if item == null or not cs.has_method("_find_inventory_element_by_id"):
		return
	var panel = cs._get_panels()[i]
	panel.visible = true
	var el = cs._find_inventory_element_by_id(item.my_id_hash, i)
	if el != null:
		cs._display_element_panel_data(el, i)
	else:
		panel.set_data(item, i)


# Audio lock released on exit (main_loop->finish before AudioServer::finish in Main::cleanup): without it the mixer
# thread waits for the lock, exit hangs and the harness kills the process after 30 s (godot_exit -9).
func _exit_tree() -> void:
	if audio_lock:
		audio_lock = false
		AudioServer.unlock()


func _enter_tree() -> void:
	if hui_on and not get_tree().is_connected("node_added", self, "_hui_added"):
		var _e = get_tree().connect("node_added", self, "_hui_added")
	# guard of the native focus in the CPU columns of the co-op shop (_on_gui_focus_changed); the viewport exists only in the tree
	if coop and not series and _arg("cpu-focus-guard", "1") != "0" \
			and not get_viewport().is_connected("gui_focus_changed", self, "_on_gui_focus_changed"):
		var _e = get_viewport().connect("gui_focus_changed", self, "_on_gui_focus_changed")
	_guard_axolotl()
	wave_seed = _arg("wave-seed", "0") == "1"
	var al := _arg("audio-lock", "")
	audio_lock = al == "1" or (al == "" and (wave_seed or _arg("resume", "") != ""))
	if audio_lock:
		AudioServer.lock()
	print("BRIDGE audio-lock=", audio_lock)
	if wave_seed and not get_tree().is_connected("node_added", self, "_wave_seed_added"):
		var _e = get_tree().connect("node_added", self, "_wave_seed_added")
	if _arg("fast-base", "") != "":
		fast_base = _arg("fast-base", "").split(",", false)
		print("BRIDGE fast-base ", fast_base)
		_fast_base_apply()
		if "aud" in fast_base and not get_tree().is_connected("node_added", self, "_aud_added"):
			var _e = get_tree().connect("node_added", self, "_aud_added")


# Fast-base package, --bridge-fast-base=bvh,fx,shake,snd,dmg,aud; off
# by default. It shifts the global RNG and collision order, so series with it need new references. Audit of the game code
# bvh (run.py, override.cfg physics//use_bvh): a different broadphase, a different order of pairs and hits in a frame
# fx game option visual_effects = false: hit effects (effects_manager: randf, rand_range), blood, the gold pickup
# effect, explosion smoke (player_explosion.emit_smoke), the ShiftTimeVisualEffect flash; effects only
# shake game option screenshake = false: the screenshaker without randf() every frame; camera offset 0 (the bridge does not read the frame)
# snd SoundManager and SoundManager2D without _process: the queue (MAX_SOUNDS 16) does not play, no rand_range for pitch;
# gameplay does not wait for the sounds of these managers (only the player pool). Their players finish
# the sound in the audio thread (AudioDriverDummy, wall-clock time), so without snd the number of draws depends on CPU load
# dmg game option damage_display = false: no damage numbers (FloatingText, one draw per number)
# aud dig_site and brachiosaurus_foot draw a pitch every frame when their player is not playing (playing
# from the audio thread); stream = null gives a constant draw every frame, independent of wall-clock time
# Outside the package: particles (dig_site reads emitting of one_shot particles, hidden ones do not finish emission; BurningParticles
# carries the burning over), Engine.time_scale at the end of a wave and optimize_end_waves (they change collection in the 2 s EndWaveTimer).
var fast_base := []


func _fast_base_apply() -> void:
	if "fx" in fast_base and ProgressData.settings.visual_effects:
		ProgressData.settings.visual_effects = false
	if "shake" in fast_base and ProgressData.settings.screenshake:
		ProgressData.settings.screenshake = false
	if "dmg" in fast_base and ProgressData.settings.damage_display:
		ProgressData.settings.damage_display = false
	if "snd" in fast_base:
		for sm in [SoundManager, SoundManager2D]:
			if sm.is_processing():
				sm.set_process(false)
				sm.clear_queue()


func _aud_added(n: Node) -> void:
	var sc = n.get_script()
	if sc == null:
		return
	var f: String = sc.resource_path.get_file()
	if f == "dig_site.gd" or f == "brachiosaurus_foot.gd":
		var _e = n.connect("ready", self, "_aud_fix", [n], CONNECT_ONESHOT)


func _aud_fix(n: Node) -> void:
	if "dig_sounds" in n:
		n.dig_sounds = [null]
	else:
		n._audiostream.stream = null
	aud_n += 1


var aud_n := 0


# Crash −11 (s253 hz0geo/hz0pv, 5.11 01:27; WSL dumps): item_service.gd when rolling an Axolotl offer clears
# effects[0].stats_swapped = [] on a shared resource from the pool, and has_been_applied stays true after the purchase. The description
# (swap_max_min_stat_effect.gd get_args) then takes stats_swapped[1] from outside the array; in the release build that is null,
# Keys.hash_to_string[null] is also null and null.to_upper() ends the process with a segfault. A null key with an empty string gives a description
# with an empty stat name; apply(), stats and RNG unchanged. Keys is a game autoload, loaded before the bridge.
func _guard_axolotl() -> void:
	if not Keys.hash_to_string.has(null):
		Keys.hash_to_string[null] = ""


func _hui_script_ok(sc) -> bool:
	if hui_match.has(sc):
		return hui_match[sc]
	var ok := false
	var s = sc
	while s != null:
		if s.resource_path.get_file().get_basename() in HUI_SCRIPTS:
			ok = true
			break
		s = s.get_base_script()
	hui_match[sc] = ok
	return ok


func _hui_added(n: Node) -> void:
	# the node's _ready (set_process from the _process in the script) has not run yet; the bridge looks at it in the nearest _process
	if n is Control:
		var sc = n.get_script()
		if sc != null and _hui_script_ok(sc):
			hui_new.append(n)


func _hui_update() -> void:
	for n in hui_new:
		if is_instance_valid(n):
			hui_nodes.append(n)
			hui_off.append(false)
	hui_new.clear()
	var i := 0
	var calls := []
	while i < hui_nodes.size():
		var n = hui_nodes[i]
		if not is_instance_valid(n):
			hui_nodes.remove(i)
			hui_off.remove(i)
			continue
		if n.is_inside_tree():
			var vis: bool = n.is_visible_in_tree()
			if hui_off[i]:
				if vis:
					n.set_process(true)
					hui_off[i] = false
				else:
					calls.append(n)
			elif not vis and n.is_processing():
				n.set_process(false)
				hui_off[i] = true
				calls.append(n)
		i += 1
	if check_hui and not calls.empty():
		_hui_check(calls)


# Control mode: the bridge calls _process of the disabled nodes; the game state (_hui_state) and the global RNG must stay unchanged.
# RNG: seed(x) with a random x, after randi() calls compared with a RandomNumberGenerator with the same seed.
func _hui_check(calls: Array) -> void:
	var s0 := _hui_state()
	var x := randi()
	seed(x)
	var dt := get_process_delta_time()
	for n in calls:
		n._process(dt)
	var y := randi()
	var r := RandomNumberGenerator.new()
	r.seed = x
	hui_chk["frames"] += 1
	hui_chk["calls"] += calls.size()
	if y != int(r.randi()):
		hui_chk["rng_bad"] += 1
	if _hui_state() != s0:
		hui_chk["state_bad"] += 1
		if hui_chk["state_bad"] <= 3:
			print("BRIDGE check-hui MISMATCH frame=", frame)


func _hui_state() -> String:
	var parts := [Utils._rng.state]
	for a in InputMap.get_actions():
		parts.append(Input.get_action_strength(a))
	for p in RunData.players_data:
		parts.append(var2str(p.serialize()))
	var cs = get_tree().current_scene
	if cs != null and "_players" in cs:
		for pl in cs._players:
			if is_instance_valid(pl):
				parts.append(pl.global_position)
				parts.append(pl.current_stats.health)
	if cs != null and "_entity_spawner" in cs and is_instance_valid(cs._entity_spawner):
		for e in cs._entity_spawner.enemies:
			if is_instance_valid(e):
				parts.append(e.global_position)
				parts.append(e.current_stats.health)
	return var2str(parts)


func _process(_delta: float) -> void:
	_jt_flush()
	# fps test: the game sets target_fps from its options when it reads the settings (progress_data.gd), so the test
	# limit is restored every frame
	if test_fps >= 0 and (Engine.target_fps != test_fps or OS.vsync_enabled):
		OS.vsync_enabled = false
		Engine.target_fps = test_fps
	if hui_on:
		_hui_update()
	if not fast_base.empty():
		# game settings may come back from the profile file when saving/loading progress; checking every frame is cheap
		_fast_base_apply()
	if coop:
		_cpu_auto_aim()
		# the game hides the cursor on every event (also mouse movement) in co-op with 2 or more players; _process after events, before
		# drawing: the cursor is visible at character selection as long as the player uses the mouse
		if mouse_shown and _in_char_selection() and Input.get_mouse_mode() == Input.MOUSE_MODE_HIDDEN:
			Input.set_mouse_mode(Input.MOUSE_MODE_VISIBLE)
			if not mouse_logged:
				mouse_logged = true
				print("BRIDGE mouse cursor shown on character selection")
		elif not mouse_shown and mouse_logged:
			mouse_logged = false
			print("BRIDGE mouse cursor left to the game (pad or keyboard)")
	if series:
		_series_process()
		return
	if coop:
		_cpu_menu()
		return
	if phase != "boot":
		return
	var cs = get_tree().current_scene
	if cs and cs.filename.ends_with("title_screen.tscn"):
		menu_frames += 1
		if menu_frames == 10:
			_start_run()


func _start_run() -> void:
	# The seed before RunData.reset, init_elites_spawn, init_events_nightmare and init_bosses_spawn: without it
	# the elite waves, Nightmare events (bullet hell, fog) and bosses took the global RNG from randomize() in progress_data.gd,
	# so at danger 6 the event schedule differed in every run of the same seed (probe ).
	seed(int(_arg("seed", "1")))
	Utils.set_rng_seed(int(_arg("seed", "1")))
	var char_id := _arg("char", "character_well_rounded")
	if not _save_allows([char_id], int(_arg("zone", "0")), int(_arg("danger", "0"))):
		get_tree().quit(7)
		return
	RunData.reset()
	RunData.set_player_count(1)
	RunData.current_zone = int(_arg("zone", "0"))
	var ch = null
	for c in ItemService.characters:
		if c.my_id == char_id:
			ch = c
	RunData.add_character(ch, 0)
	# A character's starting weapons (character_data starting_weapons) with data as in the shop: in meta and in the "start" query.
	var start_ws := []
	for sw in ch.starting_weapons:
		start_ws.append(_item(sw))
	# --bridge-weapon: from the character's starting_weapons, by my_id (weapon_pistol_1) or weapon_id (weapon_pistol), with
	# several picks (Survivor) the next ones after "+"; by default the first on the list (Well Rounded's knife). Outside the list: exit
	# with code 6. --bridge-ask-weapon=1 (without --bridge-weapon): the choice comes from the harness, a "start" message, the reply {"weapon": id}.
	if RunData.some_player_has_weapon_slots() and ch.starting_weapons.size() > 0:
		var picks := _series_start_weapons(ch, char_id, 0, Array(_arg("weapon", "").split("+")), true, true)
		if picks.empty():
			get_tree().quit(6)
			return
		weapon_id = picks[0].my_id
		for p in picks:
			RunData.add_weapon(p, 0, true)
	RunData.add_starting_items_and_weapons()
	_apply_danger()
	RunData.players_data[0].uses_ban = RunData.is_ban_mode_active
	RunData.players_data[0].remaining_ban_token = RunData.BAN_MAX_TOKEN
	RunData.init_bosses_spawn()
	# Wave 20 takes its boss from RunData.bosses_spawn (wave_manager.gd: current_wave == nb_of_waves).
	if _arg("boss", "") != "":
		RunData.bosses_spawn = [_arg("boss", "")]
	# main.gd takes the wave data from RunData.current_wave; the character keeps its starting stats.
	var start_wave := int(_arg("start-wave", "1"))
	if start_wave > 1:
		RunData.current_wave = start_wave
	_apply_enemy_scaling()
	var resume := _arg("resume", "")
	if resume != "" and not _resume(resume):
		get_tree().quit(5)
		return
	ProgressData.load_status = LoadStatus.SAVE_OK
	_mute()
	if MusicManager.player.is_connected("finished", MusicManager, "on_track_finished"):
		MusicManager.player.disconnect("finished", MusicManager, "on_track_finished")
	MusicManager.player.stop()
	var s := int(_arg("seed", "1"))
	seed(s)
	Utils.set_rng_seed(s)
	var r := _ask({"type": "meta", "seed": s, "char": char_id, "weapon": weapon_id, "weapons": _weapon_ids(0), "zone": RunData.current_zone,
		"dlcs": RunData.enabled_dlcs, "danger": RunData.current_difficulty, "physics_fps": Engine.iterations_per_second,
		"step": step, "version": ProgressData.VERSION, "start_wave": RunData.current_wave, "boss": _arg("boss", ""),
		"resume": resume, "pool": "save", "starting_weapons": start_ws, "events": _events()})
	print("BRIDGE start run seed=", s, " char=", char_id, " weapon=", weapon_id, " dlcs=", RunData.enabled_dlcs, " ack=", r)
	phase = "run"
	if resume != "" and wave_seed:
		# The shop changes the scene so that the wave enters the tree at the physics-step message queue; from _process it would enter
		# at the idle queue and the physics and idle timers would be shifted by a frame relative to the full game.
		var _c = get_tree().connect("physics_frame", self, "_resume_change_scene", [], CONNECT_ONESHOT)
		return
	var _e = get_tree().change_scene(MenuData.game_scene)


func _resume_change_scene() -> void:
	var _e = get_tree().change_scene(MenuData.game_scene)


# Co-op series (--bridge-coop-series=1), every frame: the run starts on the title screen like _start_run, game exit after
# all CPUs' runs finish (coop_end_run screen, _finish in _coop_physics).
func _series_process() -> void:
	var cs = get_tree().current_scene
	if cs == null:
		return
	if not series_started:
		if cs.filename.ends_with("title_screen.tscn"):
			menu_frames += 1
			if menu_frames == 10:
				_start_coop_run()
		return
	var done := not bots.empty()
	for b in bots:
		if b["phase"] != "ended":
			done = false
	if done:
		series_frames += 1
		if series_frames == 30:
			if trace_on:
				trace.close()
			if hit_log_on:
				hit_log.close()
			get_tree().quit()

# Starting weapons of player k in a run without the menu: n = 1 + extra_starting_weapon_choices after add_character (like
# weapon_selection.gd _get_required_pick_count, Survivor 2); the game adds every pick, also the same weapon twice.
# wants: the picks from the argument in order. A missing pick: a "start" query with --bridge-ask-weapon=1; without a query the first
# is the character's first weapon, the following repeat the first. A pick outside starting_weapons: with strict_arg (from the argument)
# or strict_ask (from the reply) a message and the result [], otherwise the character's first weapon.
func _series_start_weapons(ck, cid: String, k: int, wants: Array, strict_arg: bool, strict_ask: bool) -> Array:
	var n: int = 1 + int(RunData.get_player_effect(Keys.extra_starting_weapon_choices_hash, k))
	var opts := []
	for sw in ck.starting_weapons:
		opts.append(_item(sw))
	var ask := _arg("ask-weapon", "0") == "1"
	var picks := []
	var ids := []
	for i in n:
		var want: String = str(wants[i]) if i < wants.size() else ""
		var strict := strict_arg and want != ""
		if want == "" and ask:
			want = _ask_start(cid, opts, ids, i, n)
			strict = strict_ask and want != ""
		var pick = null
		if want == "":
			pick = picks[0] if i > 0 else ck.starting_weapons[0]
		else:
			for sw in ck.starting_weapons:
				if sw.my_id == want or sw.weapon_id == want:
					pick = sw
		if pick == null:
			if strict:
				printerr("BRIDGE weapon ", want, " is not a starting weapon of ", cid)
				return []
			pick = ck.starting_weapons[0]
		picks.append(pick)
		ids.append(pick.my_id)
	return picks


# Player characters from --bridge-coop-chars (a per-player list, length n); an empty list: the argument not given or of the wrong length
# (then a message, and _start_coop_run ends the game with code 6).
func _coop_chars(n: int) -> Array:
	var a := _arg("coop-chars", "")
	if a == "":
		return []
	var r := Array(a.split(","))
	if r.size() != n:
		printerr("BRIDGE coop-chars: ", r.size(), " characters for ", n, " players")
		return []
	return r


# The character of player k of a co-op series (meta): from --bridge-coop-chars, without the list --bridge-char.
func _coop_char(k: int) -> String:
	var a := _arg("coop-chars", "")
	if a != "":
		var r := a.split(",")
		if k >= 0 and k < r.size():
			return r[k]
	return _arg("char", "character_well_rounded")


# A co-op run without the menu: N CPU players (devices CPU_DEVS[0..N-1], policies from --bridge-coop-policies, player k's harness
# on port --bridge-port + k), each with the --bridge-char character and a weapon as in _start_run (--bridge-weapon or a "start"
# query with --bridge-ask-weapon=1); difficulty, pool, events and seed as in _start_run. Settings as in the menu
# (character_selection _on_selections_completed, weapon_selection, difficulty_selection _on_element_pressed).
func _start_coop_run() -> void:
	series_started = true
	coop_humans = []
	for x in _arg("coop-humans", "").split(",", false):
		coop_humans.append(int(x))
	var pols := Array(_arg("coop-policies", "helper,helper").split(","))
	var n: int = int(min(pols.size(), CPU_DEVS.size()))
	var s := int(_arg("seed", "1"))
	seed(s)
	Utils.set_rng_seed(s)
	var char_id := _arg("char", "character_well_rounded")
	# --bridge-resume=FILE in co-op (task E): players with weapons and items, event schedule, difficulty and zone
	# from the wave state (start_wave_state has players_data of all players and is_coop_run); harnesses and CPU devices as
	# in a new run. The number of players from --coop-policies must match the state.
	var resume := _arg("resume", "")
	var rstate := {}
	if resume != "":
		rstate = _read_state(resume)
		if rstate.empty() or rstate.players_data.size() != n:
			printerr("BRIDGE coop resume: bad state or player count ", resume)
			get_tree().quit(5)
			return
	var check_ids := _coop_chars(n)
	if check_ids.empty():
		check_ids = [char_id]
	if not _save_allows(check_ids, int(_arg("zone", "0")), int(_arg("danger", "0"))):
		get_tree().quit(7)
		return
	RunData.reset()
	CoopService.clear_coop_players()
	RunData.play_mode = RunData.PlayMode.COOP
	RunData.set_coop_run(true)
	RunData.set_player_count(n)
	RunData.current_zone = int(_arg("zone", "0"))
	var ch = null
	for c in ItemService.characters:
		if c.my_id == char_id:
			ch = c
	# --bridge-coop-chars=a,b[,...] (run.py --coop-chars): player k's character; --bridge-coop-weapons=x,,y: player k's starting
	# weapon (an empty field or no list: the first of the character's starting_weapons, with --bridge-ask-weapon=1 a "start"
	# query). Without --bridge-coop-chars everyone uses --bridge-char and --bridge-weapon as before.
	var cchars := _coop_chars(n)
	var cweaps := Array(_arg("coop-weapons", "").split(","))
	if cchars.empty() and _arg("coop-chars", "") != "":
		get_tree().quit(6)
		return
	for k in n:
		var d: int = CPU_DEVS[k]
		var ck = ch
		var cid := char_id
		if not cchars.empty():
			cid = cchars[k]
			ck = null
			for c in ItemService.characters:
				if c.my_id == cid:
					ck = c
			if ck == null:
				printerr("BRIDGE coop-chars: no character ", cid)
				get_tree().quit(6)
				return
		bots.append(_bot_new(d, pols[k]))
		_bot_load(k)
		_ensure_actions(d)
		CoopService._add_player(d, CoopService.PlayerType.GAMEPAD_XBOX)
		B = k
		if not _connect(20000):
			_bot_store()
			printerr("BRIDGE coop series: no harness for player ", k, " on port ", port)
			get_tree().quit(3)
			return
		if resume != "":
			_bot_store()
			continue
		RunData.add_character(ck, k)
		if RunData.some_player_has_weapon_slots() and ck.starting_weapons.size() > 0:
			var wants := Array(_arg("weapon", "").split("+")) if cchars.empty() else []
			var strict := false
			if not cchars.empty() and k < cweaps.size() and cweaps[k] != "":
				wants = Array(cweaps[k].split("+"))
				strict = true
			var picks := _series_start_weapons(ck, cid, k, wants, strict, false)
			if picks.empty():
				get_tree().quit(6)
				return
			weapon_id = picks[0].my_id
			for p in picks:
				RunData.add_weapon(p, k, true)
		_bot_store()
	if resume != "":
		_coop_resume_run(rstate, s, pols)
		return
	RunData.add_starting_items_and_weapons()
	_apply_danger()
	for k in n:
		RunData.players_data[k].uses_ban = RunData.is_ban_mode_active
		RunData.players_data[k].remaining_ban_token = RunData.BAN_MAX_TOKEN
	RunData.init_bosses_spawn()
	if _arg("boss", "") != "":
		RunData.bosses_spawn = [_arg("boss", "")]
	# --bridge-start-wave=N in co-op as in _start_run (run.py passed the flag, but co-op ignored it and played from
	# wave 1): main.gd takes the wave data from RunData.current_wave, characters with their starting stats
	var start_wave := int(_arg("start-wave", "1"))
	if start_wave > 1:
		RunData.current_wave = start_wave
	_apply_enemy_scaling()
	ProgressData.load_status = LoadStatus.SAVE_OK
	_mute()
	if MusicManager.player.is_connected("finished", MusicManager, "on_track_finished"):
		MusicManager.player.disconnect("finished", MusicManager, "on_track_finished")
	MusicManager.player.stop()
	seed(s)
	Utils.set_rng_seed(s)
	print("BRIDGE start coop series seed=", s, " players=", n, " policies=", pols, " players=", CoopService.connected_players)
	var _e = get_tree().change_scene(MenuData.game_scene)


# Continuation of _start_coop_run with --bridge-resume: resume_from_state instead of characters, starting weapons, elites, events
# and difficulty effects (everything already in the state). Scene change from the physics step with --bridge-wave-seed as in _start_run.
func _coop_resume_run(state: Dictionary, s: int, pols: Array) -> void:
	RunData.resume_from_state(state)
	if _arg("enemy-scaling", "") != "":
		_apply_enemy_scaling()
	for k in bots.size():
		_bot_load(k)
		var ws = RunData.get_player_weapons(k)
		weapon_id = ws[0].my_id if ws.size() > 0 else "-"
		_bot_store()
	if _arg("boss", "") != "":
		RunData.bosses_spawn = [_arg("boss", "")]
	ProgressData.load_status = LoadStatus.SAVE_OK
	_mute()
	if MusicManager.player.is_connected("finished", MusicManager, "on_track_finished"):
		MusicManager.player.disconnect("finished", MusicManager, "on_track_finished")
	MusicManager.player.stop()
	seed(s)
	Utils.set_rng_seed(s)
	print("BRIDGE resume coop series wave=", RunData.current_wave, " seed=", s, " players=", bots.size(), " policies=", pols,
		" coop=", RunData.is_coop_run)
	if wave_seed:
		var _c = get_tree().connect("physics_frame", self, "_resume_change_scene", [], CONNECT_ONESHOT)
		return
	var _e = get_tree().change_scene(MenuData.game_scene)


# The run's event schedule (run_data.gd): bullet hell and fog waves, elites [wave, "elite"/"horde", id] and the wave 20 bosses.
# In meta the state after the start (events of waves 1-10, elites 11-20); in end after drawing the events 11-20 (main.gd:975).
func _events() -> Dictionary:
	var el := []
	for e in RunData.elites_spawn:
		var id: String = Keys.hash_to_string[e[2]] if e.size() > 2 and Keys.hash_to_string.has(e[2]) else ""
		el.append([e[0], "horde" if e[1] == EliteType.HORDE else "elite", id])
	return {"bullet_hell": RunData.events_bullet_hell.duplicate(), "fog": RunData.events_fog_of_war.duplicate(),
		"elites": el, "bosses": RunData.bosses_spawn.duplicate()}


# Headless games play only what the player's save allows: the zone unlocked, every character unlocked and the danger
# selectable for that character and zone (ProgressData, as on the menu screens). Otherwise the game ends with code 7.
func _save_allows(char_ids: Array, zone: int, danger: int) -> bool:
	if not ProgressData.zones_unlocked.has(zone):
		printerr("BRIDGE save: zone ", zone, " is not unlocked")
		return false
	for cid in char_ids:
		var ch = null
		for c in ItemService.characters:
			if c.my_id == cid:
				ch = c
		if ch == null or not ProgressData.characters_unlocked.has(ch.my_id_hash):
			printerr("BRIDGE save: character ", cid, " is not unlocked")
			return false
		var info = ProgressData.get_character_difficulty_info(ch.my_id_hash, zone)
		var top := 0 if info == null else int(info.max_selectable_difficulty)
		if danger > top:
			printerr("BRIDGE save: danger ", danger, " is not unlocked for ", cid, " (highest ", top, ")")
			return false
	return true


# Wave start state: RunData.start_wave_state, the same as with "Retry wave" in the game (run_data.gd on_wave_start,
# retry_wave.gd: resume_from_state + change_scene). Saved after the shop, before hp_start_next_wave is consumed
# (main.gd at character spawn). Format as the game save: serialize_run_state from ProgressDataLoaderV3, JSON.
func _loader():
	return ProgressDataLoaderV3.new(ProgressData.SAVE_DIR, ProgressData.current_profile_id)


func _save_wave_state() -> void:
	var st: Dictionary = RunData.start_wave_state
	if st.empty():
		return
	var d := st.duplicate()
	d["has_run_state"] = true
	d["shop_items"] = [[], [], [], []]
	for k in ["reroll_count", "paid_reroll_count", "initial_free_rerolls", "free_rerolls", "item_steals"]:
		d[k] = []
	var f := File.new()
	var path: String = _arg("save-states", "").plus_file("wave_%02d.json" % RunData.current_wave)
	if f.open(path, File.WRITE) == OK:
		f.store_string(JSON.print(_loader().serialize_run_state(d)))
		f.close()
	else:
		printerr("BRIDGE cannot write ", path)


# Wave seed (--bridge-wave-seed=1, task E): the global RNG and Utils._rng anew from (seed, wave) when the wave scene enters
# the tree, before main.gd's _ready (on_wave_start saves start_wave_state there). The full game and a resume
# from wave_NN.json then draw the same in the wave. Without it a resume starts with the run's seed, and the full game with the RNG
# state after the earlier waves and shops. change_scene sets current_scene before add_child.
func _wave_seed_added(n: Node) -> void:
	if n != get_tree().current_scene or n.filename != MenuData.game_scene:
		return
	# hash([seed, wave]) gave consecutive numbers for consecutive waves (193380331, …332, …333); splitmix64 scatters them
	var ws := _mix64(_mix64(int(_arg("seed", "1"))) + RunData.current_wave)
	seed(ws)
	Utils.set_rng_seed(ws)
	print("BRIDGE wave-seed wave=", RunData.current_wave, " seed=", ws)


# splitmix64 finalizer (constants 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB as signed int64).
# int in GDScript is 64-bit and multiplication wraps modulo 2^64; >> is arithmetic, so the mask gives a logical
# shift.
func _mix64(x: int) -> int:
	var z := x + -7046029254386353131
	z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * -4658895280553007687
	z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * -7723592293110705685
	return z ^ ((z >> 31) & 0x1FFFFFFFF)


# Resume from the _save_wave_state file. The game itself does not seed waves (the only seed() is in the bridge), so after a resume
# the seed from --bridge-seed is set by _start_run as in a new run.
func _read_state(path: String) -> Dictionary:
	var f := File.new()
	if f.open(path, File.READ) != OK:
		printerr("BRIDGE cannot read ", path)
		return {}
	var p := JSON.parse(f.get_as_text())
	f.close()
	if p.error != OK or not (p.result is Dictionary):
		printerr("BRIDGE bad state ", path)
		return {}
	var state: Dictionary = _loader().deserialize_run_state(p.result)
	if not state.get("has_run_state", false):
		printerr("BRIDGE state without run ", path)
		return {}
	return state


func _resume(path: String) -> bool:
	var state := _read_state(path)
	if state.empty():
		return false
	RunData.reset()
	RunData.set_player_count(1)
	RunData.resume_from_state(state)
	if _arg("enemy-scaling", "") != "":
		_apply_enemy_scaling()
	var ws = RunData.get_player_weapons(B)
	weapon_id = ws[0].my_id if ws.size() > 0 else "-"
	return true


# Following finding 7d: sound players return to the pool on the finished signal from the audio thread (real time),
# and the managers' _process then draws the pitch with the global RNG; music reshuffles tracks after finished.
# Without this, runs on the same seed diverge after a few hundred frames. In co-op a human plays, so the sound stays.
func _mute() -> void:
	if coop:
		return
	for m in [SoundManager, SoundManager2D]:
		m.set_process(false)
		m.clear_queue()


const AXIS := {"button_move_up": Vector2(0, -1), "button_move_down": Vector2(0, 1),
	"button_move_left": Vector2(-1, 0), "button_move_right": Vector2(1, 0)}


# The movement component that in this frame would take the character into an obstacle (map edge) is dropped. On contact
# with two walls at once (a corner) the push-out from the collision margin differs between runs on the same seed
# (seed 3, frame 2078: y 24.005262 vs 24.005255), then the divergence grows.
func _set_move(dir: int, player = null) -> void:
	var want: Array = (DIRS[dir] if DIRS.has(dir) else []).duplicate()
	if player != null and is_instance_valid(player):
		# one frame of movement plus a margin: the character stops before the wall and never touches it
		# Jungle holes (Hole) without axis cutting: the axis toward a hole within reach was dropped, so a direction along the edge
		# (e.g. right 4 px below the end of the capsule) zeroed the movement and the CPU stood still (release 10, Wine: 1.9–5.2 s); the game
		# itself stops and slides the character at a hole (unit.gd test_motion), and Brobot knows the holes from the state
		var reach: float = player.current_stats.speed / Engine.iterations_per_second + 4.0
		var tm := Physics2DTestMotionResult.new()
		for a in want.duplicate():
			if player.test_motion(AXIS[a] * reach, true, 0.08, tm) and not (tm.collider is Hole):
				want.erase(a)
	# co-op: player_movement_behavior.gd reads button_move_*_<device>
	if coop:
		for i in want.size():
			want[i] = "%s_%d" % [want[i], dev]
	for a in pressed:
		if not a in want:
			Input.action_release(a)
	for a in want:
		if not a in pressed:
			Input.action_press(a)
	pressed = want.duplicate()


func _physics_process(_delta: float) -> void:
	if prof_on:
		if RunData.current_wave != prof_wave:
			_prof_flush(prof_wave)
			prof_wave = RunData.current_wave
			prof_t = OS.get_ticks_msec()
		var t0 := OS.get_ticks_usec()
		_physics_real()
		_pa("phys", t0)
		prof["frames"] = prof.get("frames", 0) + 1
		return
	_physics_real()


func _physics_real() -> void:
	if coop:
		# The state from the previous tick's step goes out at the latest at the start of the next physics tick. Below
		# 60 screen fps the game runs several ticks in one frame, and sending only in _process would delay the state by
		# a tick; at 60 fps and more _process has already sent it, so nothing happens here. --bridge-phys-flush=0
		# disables it.
		# Only when the JSON thread is done: waiting for it in the tick (wait_to_finish) serialized the serialization with
		# the second tick of the frame and raised the frame p99 on wave 20 from about 39 to about 53 ms; a state that is not
		# ready goes out in _process or in the next tick.
		if phys_flush and (not has_meta("bp_jt") or jt_done):
			_jt_flush()
		_coop_physics()
		return
	if phase == "boot" or phase == "done" or phase == "ended":
		return
	var cs = get_tree().current_scene
	if cs == null:
		return
	var fn: String = cs.filename
	if fn.ends_with("main.tscn"):
		_in_main(cs)
	elif fn.ends_with("/shop.tscn"):
		_in_shop(cs)
	elif fn.ends_with("end_run.tscn"):
		_finish(cs, false)


# Co-op: each CPU's step in turn on its state (_bot_load). The run end screen (coop_end_run.tscn, also after the death of
# all characters) ends each CPU's run, also without a harness (closing Brobot.exe).
func _coop_physics() -> void:
	var cs = get_tree().current_scene
	if cs == null or bots.empty():
		return
	_human_watch(cs)
	_cpu_auto_aim()
	var fn: String = cs.filename
	var shop: bool = fn.ends_with("/coop_shop.tscn") or fn.ends_with("/shop.tscn")
	if cpu_test:
		# run ended by team death or a win (coop_end_run screen, c7 8.11): after 2 s (CPU already past _finish) the same
		# as the end after the waves, with the end reason in the log
		if fn.ends_with("coop_end_run.tscn"):
			test_end_frames += 1
			if test_end_frames == 2 * Engine.iterations_per_second:
				_cpu_test_end(cs, "won" if RunData.run_won else "dead")
				return
		else:
			test_end_frames = 0
		if shop and RunData.current_wave >= int(_arg("cpu-test-waves", "3")):
			_cpu_test_end(cs, "waves")
			return
		# --bridge-cpu-test-abort=quit|restart: at 10 s of wave 2 exit to the main menu like menu_confirm.gd or
		# a run restart like menu_restart.gd (once per test). restart-retries: the same with RunData.retries = 1 from wave 1
		# (a run after a wave replay; RunData.reset zeroes retries). restart-shop: a restart like menu_restart.gd from the shop pause
		# after wave 1, 2 s into the shop (humans without Go, CPUs already in the shop phase or after Go).
		var ab := _arg("cpu-test-abort", "")
		var hold_go := false
		if ab == "restart-shop" and not test_aborted and shop and RunData.current_wave == 1:
			hold_go = true
			test_main_frames += 1
			if test_main_frames == 120:
				test_aborted = true
				printerr("BRIDGE cpu test abort ", ab, " phases=", _test_phases())
				ProgressData.reset_and_save_new_run_state()
				RunData.reset(true)
				var _e = get_tree().change_scene(MenuData.game_scene)
				return
		# resume-shop: exit to the main menu from the shop pause after wave 1 (after 2 s), then Continue (_cpu_menu on the
		# title screen) and resuming in coop_resume.tscn; resume-wave the same at 10 s of wave 2 (run saved in the last shop)
		if ab == "resume-shop" and not test_aborted and shop and RunData.current_wave == 1:
			hold_go = true
			test_main_frames += 1
			if test_main_frames == 120:
				test_aborted = true
				printerr("BRIDGE cpu test abort ", ab, " phases=", _test_phases())
				ProgressData.reset_dlc_resources_to_active_dlcs()
				var _e = get_tree().change_scene(MenuData.title_screen_scene)
				return
		if ab == "restart-retries" and not test_aborted and fn.ends_with("main.tscn") and RunData.current_wave == 1 \
				and RunData.retries == 0:
			RunData.retries = 1
		if not hold_go:
			_test_humans(cs, fn, shop)
		if ab in ["quit", "restart", "restart-retries", "resume-wave"] and not test_aborted and fn.ends_with("main.tscn") \
				and RunData.current_wave == 2:
			test_main_frames += 1
			if test_main_frames == 600:
				test_aborted = true
				printerr("BRIDGE cpu test abort ", ab)
				if ab == "quit" or ab == "resume-wave":
					ProgressData.reset_dlc_resources_to_active_dlcs()
					var _e = get_tree().change_scene(MenuData.title_screen_scene)
				else:
					ProgressData.reset_and_save_new_run_state()
					RunData.reset(true)
					var _e = get_tree().change_scene(MenuData.game_scene)
				return
	for k in bots.size():
		var t0 := OS.get_ticks_usec() if prof_on else 0
		_bot_load(k)
		if prof_on:
			_pa("load", t0)
		if fn.ends_with("end_run.tscn"):
			if phase != "ended":
				_finish(cs, not RunData.run_won)
		elif phase != "ended" and _cpu_active():
			if prof_on:
				t0 = OS.get_ticks_usec()
			_ensure_actions(dev)
			if prof_on:
				_pa("ensure", t0)
			if fn.ends_with("main.tscn"):
				if prof_on:
					t0 = OS.get_ticks_usec()
				_in_main(cs)
				if prof_on:
					_pa("main", t0)
			elif shop:
				_in_shop(cs)
		elif not phase in ["ended", "menu", "done"] and B >= 0 and not cpu_connecting and meta_sent:
			# the harness closed the connection between frames: _ask then returns empty without "harness gone", and reconnecting
			# in the shop and a wave waits for not meta_sent, so without this the CPU stood to the end of the run with no message
			# (meta_sent: once per loss; _cpu_lost zeroes it, and the end-of-wave and upgrade phase stays)
			printerr("BRIDGE harness gone dev=", dev, " status=", tcp.get_status(), " phase=", phase)
			_cpu_lost("Harness Brobot disconnected: the CPU player stands still.")
		elif B >= 0 and not phase in ["ended", "done"] and (shop or fn.ends_with("main.tscn")):
			_cpu_offline_auto(cs, shop, k)
		if _cpu_active():
			bots[k]["off_ms"] = 0
		if prof_on:
			t0 = OS.get_ticks_usec()
		_bot_store()
		if prof_on:
			_pa("store", t0)
	# co-op series: the death of all players ends every CPU's run at once, like a death in a solo run (the game would show the
	# RetryWave replay screen and wait for a button); the death wave from dead_wave set earlier in _in_main
	if series and fn.ends_with("main.tscn") and "_players" in cs and not cs._players.empty():
		var all_dead := true
		for p in cs._players:
			if is_instance_valid(p) and not p.dead:
				all_dead = false
		if all_dead:
			for k in bots.size():
				_bot_load(k)
				if phase != "ended":
					_finish(cs, true)
				_bot_store()


# A CPU without Brobot in a run (start fails or takes long): after CPU_AUTO_MS without a connection in the shop Go, on the upgrade screen
# the first upgrade and taking the crate (_in_shop and _upgrades with an empty _ask reply), so humans do not wait; the CPU phase
# stays, reconnecting continues. Time without a connection in bots[k]["off_ms"], zeroed on connect.
func _cpu_offline_auto(cs, shop: bool, k: int) -> void:
	var now := OS.get_ticks_msec()
	if int(bots[k].get("off_ms", 0)) == 0:
		bots[k]["off_ms"] = now
		return
	if now - int(bots[k]["off_ms"]) < CPU_AUTO_MS:
		return
	var ph := phase
	if shop:
		if not cs._player_pressed_go_button[B]:
			print("BRIDGE cpu dev=", dev, " offline auto shop go")
			if cpu_test and cur == 0:
				printerr("BRIDGE cpu test cpu_fail auto shop dev=", dev)
			_in_shop(cs)
	else:
		var ui = cs._coop_upgrades_ui if RunData.is_coop_run else cs._upgrades_ui
		if ui.visible and not ui._get_player_container(B)._button_pressed:
			print("BRIDGE cpu dev=", dev, " offline auto upgrade")
			if cpu_test and cur == 0:
				printerr("BRIDGE cpu test cpu_fail auto upgrade dev=", dev)
			_upgrades(cs)
	phase = ph


# --bridge-cpu-test: after --bridge-cpu-test-waves waves (3 by default) the end of each CPU's test run (_ask times
# in _finish); with --bridge-cpu-test-runs=N > 1 a return to character selection like the "New run" button (coop_end_run:
# last_elt_selected, RunData.reset), the CPUs stay in the team and connect to new harnesses.
func _cpu_test_end(cs, end: String) -> void:
	for k in bots.size():
		_bot_load(k)
		if phase != "ended":
			_finish(cs, false)
		_bot_store()
	cpu_test_runs += 1
	printerr("BRIDGE cpu test run ", cpu_test_runs, " done end=", end, " wave=", RunData.current_wave)
	printerr("BRIDGE cpu test frames target_fps=", Engine.target_fps, " vsync=", OS.vsync_enabled, " idle=",
		Engine.get_idle_frames(), " physics=", Engine.get_physics_frames(), " ms=", OS.get_ticks_msec() - test_t0)
	if cpu_test_runs >= int(_arg("cpu-test-runs", "1")):
		get_tree().quit()
		return
	for i in RunData.get_player_count():
		Utils.last_elt_selected[i] = RunData.get_player_character(i)
	RunData.reset()
	var _e = get_tree().change_scene(MenuData.character_selection_scene)


# --bridge-cpu-test: CPU aiming in 2 s of a wave (game option, Utils.is_manual_aim, each weapon's _manual_aim) to the test log.
func _test_aim(player) -> void:
	var wm := []
	for w in player.current_weapons:
		wm.append(w._manual_aim)
	printerr("BRIDGE cpu test aim dev=", dev, " wave=", RunData.current_wave, " setting=",
		ProgressData.settings.manual_aim, " manual=", Utils.is_manual_aim(B), " weapons=", wm)


# --bridge-cpu-test: CPU phases (device: phase) to the test log.
func _test_phases() -> Dictionary:
	var r := {}
	for b in bots:
		r[b["dev"]] = b["phase"]
	return r


# --bridge-cpu-test: character selection state (number of players, devices, confirmations and characters of slots 0–3) to the test log.
func _test_sel(cs, tag: String) -> void:
	var sel := []
	var chars := []
	for i in 4:
		sel.append(cs._has_player_selected[i])
		chars.append(cs._player_characters[i].my_id if cs._player_characters[i] != null else "-")
	var devs := []
	for p in CoopService.connected_players:
		devs.append(p[0])
	printerr("BRIDGE cpu test sel ", tag, " count=", RunData.get_player_count(), " devs=", devs, " sel=", sel,
		" chars=", chars)


# --bridge-cpu-test: "CPU n" labels in the character selection panels with the slot's device (a stable number per
# device)
func _test_cpu_labels(cs, tag: String) -> void:
	_cpu_slot_ui(cs)
	var r := []
	var panels: Array = cs._get_panels()
	for i in CoopService.connected_players.size():
		var d: int = CoopService.connected_players[i][0]
		if _bot_of_dev(d) >= 0:
			var info = panels[i].get_node_or_null("BrobotCpu/Info")
			r.append([d, info.text if info != null else "?"])
	printerr("BRIDGE cpu test labels ", tag, " ", r)


# --bridge-cpu-test: humans take the first upgrade and every crate, in the shop Go right away (no purchases).
func _test_humans(cs, fn: String, shop: bool) -> void:
	if shop:
		# --bridge-cpu-test-endless=1: human 0 turns on Endless in the shop before wave 20
		# (coop_shop_player_container.gd: the switch only for player 0), like a player who keeps going after a win
		if _arg("cpu-test-endless", "0") == "1" and RunData.is_coop_run and 0 in _humans() and not RunData.is_endless_run:
			var pc = cs._get_coop_player_container(0) if cs.has_method("_get_coop_player_container") else null
			if pc != null and pc._endless_button.visible:
				pc._endless_button.pressed = true
				printerr("BRIDGE cpu test endless on wave=", RunData.current_wave, " endless=", RunData.is_endless_run)
		# --bridge-cpu-test-sa=ghost|late (shop allies test): every shop offers item_bait (RISKY, 55 gold at wave 8)
		# to everybody; ghost: human 0 gets a Weird Ghost in every shop (its effect lasts one wave, then back to 100),
		# so the CPU bans RISKY without waiting; humans press Go
		# after --bridge-cpu-test-sa-go-ms (default 0), so the CPU waits for readiness or up to WAIT_MAX
		var sa := _arg("cpu-test-sa", "")
		if sa != "":
			DebugService.force_item_in_shop = "item_bait"
			if not cs.has_meta("sa_t0"):
				cs.set_meta("sa_t0", OS.get_ticks_msec())
				if sa == "ghost" and 0 in _humans():
					RunData.add_item(ItemService.get_element(ItemService.get_items(), Keys.generate_hash("item_weird_ghost")), 0)
					printerr("BRIDGE cpu test sa ghost hp_start_next_wave=", RunData.get_player_effects(0)[Keys.hp_start_next_wave_hash])
			if OS.get_ticks_msec() - int(cs.get_meta("sa_t0")) < int(_arg("cpu-test-sa-go-ms", "0")):
				return
		# dimming test (shots 4r/4u): the stand-in human holds Go until shot 4u exists, at most 8 s of shop
		if _arg("cpu-test-shots", "") != "" and bots.size() > 0:
			if not cs.has_meta("dim_t0"):
				cs.set_meta("dim_t0", OS.get_ticks_msec())
			if not shot_done.has("ud_%d_%d" % [shot_run, RunData.current_wave]) and OS.get_ticks_msec() - int(cs.get_meta("dim_t0")) < 8000:
				return
		for h in _humans():
			if not cs._player_pressed_go_button[h]:
				cs._on_GoButton_pressed(h)
	elif fn.ends_with("main.tscn") and "_coop_upgrades_ui" in cs:
		# death of all players: the game waits in the wave replay window (retry_wave.gd) for a human's choice; the stand-in
		# humans end the run like "End run"/OK (without this the test stood at the death wave, bug hunt c7 8.11)
		if "_retry_wave" in cs and cs._retry_wave.visible and not cs._retry_wave.cancel_button_pressed \
				and not cs._retry_wave.confirm_button_pressed:
			# --bridge-cpu-test-retry=N: the first N replay windows are Retry (the wave again with the CPUs)
			if test_retries < int(_arg("cpu-test-retry", "0")):
				test_retries += 1
				printerr("BRIDGE cpu test retry window wave=", RunData.current_wave, ": retry ", test_retries)
				cs._retry_wave._on_ConfirmButton_pressed()
				return
			printerr("BRIDGE cpu test retry window wave=", RunData.current_wave, ": end run")
			cs._retry_wave._on_CancelButton_pressed()
			return
		var ui = cs._coop_upgrades_ui if RunData.is_coop_run else cs._upgrades_ui
		if ui.visible:
			for h in _humans():
				_test_human_upgrade(ui, h)


func _cpu_meta() -> void:
	meta_sent = true
	# co-op series: seed, character, pool and boss from arguments as in the solo run's meta
	var m := {"type": "meta", "seed": int(_arg("seed", "1")) if series else 0,
		"char": _coop_char(B) if series else _cpu_char(), "weapon": weapon_id, "weapons": _weapon_ids(B),
		"zone": RunData.current_zone, "dlcs": RunData.enabled_dlcs, "danger": RunData.current_difficulty,
		"physics_fps": Engine.iterations_per_second, "step": step, "version": ProgressData.VERSION,
		"start_wave": RunData.current_wave, "boss": _arg("boss", "") if series else "", "resume": "",
		"pool": "save", "starting_weapons": [],
		"events": _events(), "coop": true, "series": series, "players": RunData.get_player_count(),
		"cpu_index": B, "variant": variant, "device": dev}
	# native test run (--bridge-cpu-test): test runs were mixed with games in the analytics; the key only in a test,
	# so the meta of series and games is unchanged
	if cpu_test:
		m["test"] = true
	var r := _ask(m)
	bots[cur]["net_f"] = int(r.get("net_f", 0))
	print("BRIDGE cpu meta dev=", dev, " variant=", variant, " ack=", r)
	if r.get("notes") is Array:
		_cpu_net_notes(r["notes"])
	var wl := []
	for w in RunData.get_player_weapons(B):
		wl.append(w.my_id)
	print("BRIDGE cpu weapons dev=", dev, " player=", B, " wave=", RunData.current_wave, " weapons=", wl)


func _run_pd() -> int:
	return RunData.players_data[B].get_instance_id() if B >= 0 and B < RunData.players_data.size() else 0


# The CPU always uses automatic aiming. A CPU is a player with a pad (CoopService.PlayerType.GAMEPAD_XBOX), and with the manual_aim
# option the game gives the pad manual aiming (utils.gd is_manual_aim): the weapon rotates to gamepad_attack_vector
# (right by default) and shoots without a target (weapon.gd _physics_process, should_shoot). The game computes is_manual_aim once per
# frame into Utils._manual_aim_cache (cleared in Utils._process via set_deferred), so the bridge writes false
# in the physics and idle steps before the scene nodes (autoload). Without manual_aim the game gives null there, i.e. the same result.
func _cpu_auto_aim() -> void:
	var c: Array = Utils._manual_aim_cache
	for b in bots:
		var i: int = b["B"]
		if i >= 0 and i < c.size():
			c[i] = false


func _in_main(cs) -> void:
	if not ("_players" in cs) or cs._players.empty():
		return
	if B < 0 or cs._players.size() <= B:
		return
	var player = cs._players[B]
	if not is_instance_valid(player):
		return
	# A new main scene outside the usual shop -> wave transition: in the wave phase (no shop on the way) or in the shop with new
	# RunData.players_data[B] (restart from the shop pause, menu_restart.gd: RunData.reset(true) creates new player data).
	# A wave replay (retry_wave.gd: resume_from_state and RunData.retries + 1) counts the wave anew in the same run;
	# a restart ends the run as interrupted, and the new exe plays a new one. RunData.reset zeroes retries (run_data.gd), so
	# a restart after an earlier replay has retries 0, lower than run_retries.
	if coop and _in_run() and cs.get_instance_id() != main_id \
			and (phase in ["wave", "wave_end", "upgrades"] or _run_pd() != run_pd):
		if RunData.retries > run_retries:
			print("BRIDGE cpu dev=", dev, " retry wave=", RunData.current_wave)
			phase = "retry"
		else:
			print("BRIDGE cpu dev=", dev, " restart wave=", RunData.current_wave)
			_finish(cs, false, true)
			return
	if phase != "wave" and phase != "wave_end" and phase != "upgrades":
		if coop and not meta_sent:
			_cpu_meta()
		if coop:
			main_id = cs.get_instance_id()
			run_retries = RunData.retries
			run_pd = _run_pd()
		phase = "wave"
		wave_frame = 0
		if wave_seed and not cs._wave_timer.is_stopped():
			# After a resume (from the title screen) the bridge sees the wave a frame earlier than after the shop: the wave timer has not
			# ticked yet. A counter from the game clock gives the same decision grid as in the full game (there it comes out 0).
			var wt: Timer = cs._wave_timer
			wave_frame = int(round((wt.wait_time - wt.time_left) * Engine.iterations_per_second)) - 1
		var mid := false
		if coop and not wave_seed and not cs._wave_timer.is_stopped() \
				and cs._wave_timer.wait_time - cs._wave_timer.time_left > 1.0:
			# harness reconnect in the middle of a wave (_cpu_lost): the counter from the wave clock, the wave entry is
			# partial; at a normal wave start the clock is under 1 s and the counter stays 0
			var wt2: Timer = cs._wave_timer
			wave_frame = int(round((wt2.wait_time - wt2.time_left) * Engine.iterations_per_second))
			mid = true
		want_dir = 0
		if coop and bots.size() > 1 and not no_shared:
			# the dictionary may have been shared with another CPU (_store_pos): a new empty one instead of clear
			prev_pos = {}
			prev_gen = 0
		else:
			prev_pos.clear()
		_mute()
		last_hp = player.current_stats.health
		last_gold = RunData.get_player_gold(B)
		wave_stats = {"wave": RunData.current_wave, "damage_taken": 0, "healed": 0, "materials": 0, "frames": 0, "hp_start": last_hp,
			"dodged": 0}
		if mid:
			wave_stats["partial"] = true
		hits_by_source = {}
		wave_stats["damage_by_source"] = hits_by_source
		# --bridge-save-wave=N: only wave N; serializing the state changes allocations and the further course of the game, so
		# when saving one wave the waves before it stay as in a game without saving
		var sw := int(_arg("save-wave", "0"))
		if _arg("save-states", "") != "" and (sw == 0 or RunData.current_wave == sw):
			_save_wave_state()
		if coop:
			# CPU dead since the previous wave (the character did not return): a wave with no entry in waves, the death wave stays
			if player.dead:
				wave_stats["skip"] = true
			else:
				dead_wave = 0
			if not player.is_connected("took_damage", self, "_on_cpu_hit"):
				var _e = player.connect("took_damage", self, "_on_cpu_hit", [dev])
		elif not player.is_connected("took_damage", self, "_on_player_hit"):
			var _e = player.connect("took_damage", self, "_on_player_hit")
	var t0 := OS.get_ticks_usec() if prof_on else 0
	_track(cs, player)
	if prof_on:
		_pa("track", t0)
	if player.dead:
		_set_move(0)
		# co-op: the game goes on as long as a human is alive; the end comes via the coop_end_run screen
		if not coop:
			_finish(cs, true)
			return
		if dead_wave == 0 and not wave_stats.get("skip", false):
			dead_wave = RunData.current_wave
			wave_stats["death_wf"] = wave_frame
			print("BRIDGE cpu dev=", dev, " dead wave=", dead_wave, " last_hit=", last_hit)
	if phase == "wave":
		if wave_frame > 30 and cs._wave_timer.is_stopped():
			_set_move(0)
			# co-op: CPU death in this wave, death frame as at the end of a solo game (death_wave_frame in the summary)
			wave_stats["frames"] = wave_stats.get("death_wf", wave_frame)
			wave_stats["hp_end"] = player.current_stats.health
			wave_stats["tracked"] = _tracked()
			if not wave_stats.get("skip", false):
				waves.append(wave_stats.duplicate())
			phase = "wave_end"
			# --bridge-cpu-test-full-inv=1: after wave 1 the CPU gets copies of its first weapon up to full slots
			# (weapon_slot), so the shop, combining and level-ups from wave 2 run with a full inventory
			if cpu_test and _arg("cpu-test-full-inv", "0") == "1" and RunData.current_wave == 1:
				var ws: Array = RunData.get_player_weapons(B)
				var slots := int(RunData.get_player_effects(B)[Keys.weapon_slot_hash])
				while not ws.empty() and ws.size() < slots:
					var _nw = RunData.add_weapon(ws[0], B)
					ws = RunData.get_player_weapons(B)
				printerr("BRIDGE cpu test full inv dev=", dev, " weapons=", ws.size(), " slots=", slots)
		else:
			if wave_frame == 600 and RunData.current_wave == 1:
				var _k := _test_h2kill("wave")
			if cpu_test and wave_frame == 120:
				_test_aim(player)
			# --bridge-cpu-test-kill=<device>: death of this CPU at 5 s of wave 1 (test of the death wave in the summary)
			if cpu_test and dev == int(_arg("cpu-test-kill", "-1")) and RunData.current_wave == 1 \
					and wave_frame == 300 and not player.dead:
				printerr("BRIDGE cpu test kill dev=", dev)
				player.die()
			# a crate (item_box) under every CPU at 3 s of wave 1, so the test checks the crate decision at the end of the wave (in 3 waves
			# the crate goes to a CPU about once per 22 runs); --bridge-cpu-test-crate=0 disables it
			if cpu_test and RunData.current_wave > 1 and not test_crates.empty():
				test_crates = {}  # the next test run again has a crate in wave 1
			# (only when the other players are farther than 250 px, so that neither a human nor another CPU picks the crate up; up to 25 s of the wave)
			if cpu_test and _arg("cpu-test-crate", "1") == "1" and RunData.current_wave == 1 and wave_frame >= 180 \
					and wave_frame <= 1500 and wave_frame % 15 == 0 and not player.dead and not test_crates.has(dev):
				var near := false
				for q in cs._players:
					if q != player and is_instance_valid(q) and not q.dead \
							and q.global_position.distance_to(player.global_position) < 250:
						near = true
				if not near or wave_frame == 1500:
					test_crates[dev] = true
					var box = null
					for c in ItemService.consumables:
						if c.my_id_hash == Keys.consumable_item_box_hash:
							box = c
					# share_coop_loot (enabled by default, main.gd on_consumable_picked_up) gives the crate to the player with the fewest
					# items to process: the first CPU leaves one per player, so each gets one
					var n: int = RunData.get_player_count() if ProgressData.settings.share_coop_loot else 1
					if box != null and (cur == 0 or not ProgressData.settings.share_coop_loot):
						for _j in n:
							cs.spawn_consumable(box, player.global_position, player.global_position)
					printerr("BRIDGE cpu test crate dev=", dev, " spawned=", n if box != null and cur == 0 else 0,
						" share=", ProgressData.settings.share_coop_loot, " wf=", wave_frame, " alone=", not near)
			if _q_pending():
				# ASYNC_Q: the answer to this bot's state from the previous frame
				var rq := _q_recv()
				want_dir = int(rq.get("dir", 0))
			if player.dead:
				want_dir = 0
			elif _asks():
				var t_ask := OS.get_ticks_usec()
				var ms := _move_state(cs, player)
				if prof_on:
					_pa("state", t_ask)
					prof["asks"] = prof.get("asks", 0) + 1
				if coop and _arg("async-q", "0") == "1":
					if tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED and splice and _jt_on():
						# --bridge-json-thread: a state with markers waits for the shared part's JSON from the thread (_jt_flush)
						splice = false
						bots[cur]["q_out"] = to_json(ms)
						if check_shared:
							bots[cur]["q_ref"] = check_ref
						_q_set(true, OS.get_ticks_usec() - t_ask)
					elif tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED:
						_send(ms)
						_q_set(true, OS.get_ticks_usec() - t_ask)
					else:
						splice = false
				else:
					var r := _ask(ms)
					if coop:
						ask_us.append(OS.get_ticks_usec() - t_ask)
					want_dir = int(r.get("dir", 0))
			# every frame, because the character can reach a wall in the middle of a decision step
			if prof_on:
				t0 = OS.get_ticks_usec()
			_set_move(want_dir, player)
			if prof_on:
				_pa("setmove", t0)
			if cpu_test and want_dir > 0 and want_dir <= 8 and wave_frame % 30 == 0 and not player.dead:
				# standing diagnostics (test): motion like unit.gd (test_motion, margin 0.08); if the motion is blocked, the obstacle;
				# direction k as in kinematics.DIRS: angle (k - 1) · 45° clockwise from up
				var ang: float = (want_dir - 1) * PI / 4.0
				var dv: Vector2 = Vector2(sin(ang), -cos(ang)) * player.current_stats.speed / 60.0
				var tr := Physics2DTestMotionResult.new()
				if player.test_motion(dv, true, 0.08, tr) and tr.motion.length() < 0.3 * dv.length():
					var co = tr.collider
					printerr("BRIDGE cpu test blocked dev=", dev, " wave=", RunData.current_wave, " pos=", _r(player.global_position),
						" dir=", want_dir, " by=", co.name if co else null, " cls=", co.get_class() if co else null,
						" parent=", co.get_parent().name if co and co.get_parent() else null,
						" at=", _r(tr.collision_point), " n=", _r(tr.collision_normal), " cpos=", _r(co.global_position) if co is Node2D else null)
		wave_frame += 1
	if phase == "wave_end" or phase == "upgrades":
		if prof_on:
			t0 = OS.get_ticks_usec()
		_upgrades(cs)
		if prof_on:
			_pa("upg", t0)
	if prof_on:
		t0 = OS.get_ticks_usec()
	# the state takes velocities from the positions one frame back, so the frame before a decision is enough (wave_frame
	# already counts the next frame); the hit log needs the attacker's velocity in every frame
	if hit_log_on or phase == "wave" and _asks():
		_store_pos(cs)
	if prof_on:
		_pa("pos", t0)
	if trace_on:
		_trace(cs, player)
	frame += 1
	if quit_frame > 0 and frame >= quit_frame:
		_finish(cs, false)


# The current CPU asks for a direction in every step-th frame of the wave. --bridge-cpu-stagger=1 (native game): CPU k asks in
# frames where wave_frame ≡ k (mod step), so at most one CPU asks in a single physics frame (frame peak: shared part + 1 CPU
# instead of + N CPUs)
func _asks() -> bool:
	return (wave_frame - (cur % step if coop and _arg("cpu-stagger", "0") == "1" else 0)) % step == 0


# Trace for hunting reproducibility divergences: full precision, every frame, to a local file.
func _trace(cs, player) -> void:
	var en := []
	for e in cs._entity_spawner.enemies:
		if is_instance_valid(e):
			en.append([e.global_position.x, e.global_position.y, e.current_stats.health])
	en.sort_custom(self, "_lex_lt")
	var mats := []
	for m in cs._materials_container.get_children():
		mats.append([m.global_position.x, m.global_position.y, 1 if m.visible else 0])
	mats.sort_custom(self, "_lex_lt")
	var pr := []
	for n in cs._player_projectiles.get_children():
		if n.visible:
			pr.append([n.global_position.x, n.global_position.y])
	pr.sort_custom(self, "_lex_lt")
	var trc := {"f": frame, "p": [player.global_position.x, player.global_position.y],
		"hp": player.current_stats.health, "gold": RunData.get_player_gold(B), "urng": Utils._rng.state,
		"en": en, "mat": mats, "pp": pr, "keys": pressed}
	if coop:
		# co-op: all CPUs in one file, the player by device and index (solo unchanged)
		trc["dev"] = dev
		trc["pi"] = B
	trace.store_line(to_json(trc))


# Trace order: Array.sort() on arrays of arrays crashed Godot 3 with SIGSEGV about 15 s into a co-op game
# (Array < Array is not an ordering, the sort runs out of range); lexicographic by fields.
func _lex_lt(a: Array, b: Array) -> bool:
	for k in range(min(a.size(), b.size())):
		if a[k] != b[k]:
			return a[k] < b[k]
	return a.size() < b.size()


func _track(cs, player) -> void:
	var hp: int = player.current_stats.health
	if hp < last_hp:
		wave_stats["damage_taken"] += last_hp - hp
	elif hp > last_hp:
		wave_stats["healed"] += hp - last_hp
	last_hp = hp
	var g: int = RunData.get_player_gold(B)
	if phase == "wave" and g > last_gold:
		wave_stats["materials"] += g - last_gold
	last_gold = g


# Damage source: the enemy type (stats file name), with the "proj:" prefix for a projectile.
func _hit_src(args) -> String:
	var src := "other"
	var hb = args.hitbox if args else null
	if hb != null and is_instance_valid(hb):
		var owner_node = hb.get_parent()
		var from = hb.from if is_instance_valid(hb.from) else null
		var kind := ""
		if from != null and "stats" in from and from.stats:
			kind = from.stats.resource_path.get_file().get_basename()
		elif from != null:
			kind = from.name
		if owner_node is Projectile:
			src = "proj:" + (kind if kind != "" else owner_node.name)
		elif kind != "":
			src = kind
	elif args and args.is_burning:
		src = "burning"
	return src


# Humans in co-op with CPUs (review.py): at the start of each wave the humans' HP, then death (with the source of the last hit)
# and revival, one line each:
# BRIDGE human wave_start wave=<w> hp=<i>:<hp>/<max>,...
# BRIDGE human dead player=<i> dev=<d> wave=<w> frame=<wave frame> src=<source or ->
# BRIDGE human revived player=<i> wave=<w> frame=<wave frame>
func _human_watch(cs) -> void:
	if not cs.filename.ends_with("main.tscn") or not ("_players" in cs) or not ("_wave_timer" in cs):
		return
	var wt: Timer = cs._wave_timer
	if human_wave_id != cs.get_instance_id() or human_wave != RunData.current_wave:
		if wt.is_stopped():
			return
		human_wave_id = cs.get_instance_id()
		human_wave = RunData.current_wave
		human_dead = {}
		human_src = {}
		var hp := []
		for i in _humans():
			if i < cs._players.size() and is_instance_valid(cs._players[i]):
				var p = cs._players[i]
				hp.append("%d:%d/%d" % [i, p.current_stats.health, p.max_stats.health])
				human_dead[i] = p.dead
				if not p.is_connected("took_damage", self, "_on_human_hit"):
					var _e = p.connect("took_damage", self, "_on_human_hit", [i])
		print("BRIDGE human wave_start wave=", human_wave, " hp=", PoolStringArray(hp).join(","))
	var f := int(round((wt.wait_time - wt.time_left) * Engine.iterations_per_second))
	for i in _humans():
		if i >= cs._players.size() or not is_instance_valid(cs._players[i]):
			continue
		var d: bool = cs._players[i].dead
		if d and not human_dead.get(i, false):
			print("BRIDGE human dead player=", i, " dev=", CoopService.connected_players[i][0], " wave=", human_wave,
				" frame=", f, " src=", human_src.get(i, "-"))
		elif not d and human_dead.get(i, false):
			print("BRIDGE human revived player=", i, " wave=", human_wave, " frame=", f)
		human_dead[i] = d


func _on_human_hit(_unit, _value, _kb, _crit, is_dodge, _prot, _armor, args, _hit_type, _one_shot, i: int) -> void:
	if not is_dodge:
		human_src[i] = _hit_src(args)


func _on_player_hit(_unit, value, _kb, _crit, is_dodge, _prot, _armor, args, _hit_type, _one_shot) -> void:
	var src := "other"
	var hb = args.hitbox if args else null
	if hb != null and is_instance_valid(hb):
		var owner_node = hb.get_parent()
		var from = hb.from if is_instance_valid(hb.from) else null
		var kind := ""
		if from != null and "stats" in from and from.stats:
			kind = from.stats.resource_path.get_file().get_basename()
		elif from != null:
			kind = from.name
		if owner_node is Projectile:
			src = "proj:" + (kind if kind != "" else owner_node.name)
		elif kind != "":
			src = kind
	elif args and args.is_burning:
		src = "burning"
	# co-op: after the CPU run ends (_finish: B = -1) the game keeps running until exit; the log does not record those hits
	if hit_log_on and not (coop and B < 0):
		_log_hit(_unit, src, value, is_dodge, hb)
	if is_dodge:
		wave_stats["dodged"] = wave_stats.get("dodged", 0) + 1
		return
	hits_by_source[src] = hits_by_source.get(src, 0) + value
	# A hit during a charge in flight (charging_attack_behavior.gd shoot: _move_locked until the end of _unlock_move_timer).
	if hb != null and is_instance_valid(hb) and not (hb.get_parent() is Projectile):
		var fr = hb.from if is_instance_valid(hb.from) else null
		if fr != null and "_move_locked" in fr and fr._move_locked:
			wave_stats["charge_hits"] = wave_stats.get("charge_hits", 0) + 1
			wave_stats["charge_dmg"] = wave_stats.get("charge_dmg", 0) + value
	last_hit = {"src": src, "value": value, "wave": RunData.current_wave, "wf": wave_frame}


# Co-op: a CPU hit on device d is counted on its state (the signal comes from the game's physics, outside the CPU loop).
func _on_cpu_hit(u, value, kb, crit, is_dodge, prot, armor, a, hit_type, one_shot, d: int) -> void:
	var k := _bot_of_dev(d)
	if k < 0:
		return
	var prev := cur
	if prev == k:
		_on_player_hit(u, value, kb, crit, is_dodge, prot, armor, a, hit_type, one_shot)
		return
	_bot_store()
	_bot_load(k)
	_on_player_hit(u, value, kb, crit, is_dodge, prot, armor, a, hit_type, one_shot)
	_bot_store()
	if prev >= 0:
		_bot_load(prev)


# Hit log (--bridge-hit-log=path, run.py --hit-log): one hit (dodges too) per row, in the frame of the took_damage signal:
# the shape of the hitbox that hit (center, x axis, shape with radius or half-extents in global scale,
# disabled), its owner and the attacker (position, velocity from prev_pos, charge state), the character's hurtbox and its position.
func _shape_info(c) -> Dictionary:
	if c == null or not (c is CollisionShape2D) or c.shape == null:
		return {}
	var xf: Transform2D = c.global_transform
	var d := {"center": _r(xf.origin), "axis": [stepify(xf.x.normalized().x, 0.001), stepify(xf.x.normalized().y, 0.001)],
		"sx": stepify(xf.x.length(), 0.001), "sy": stepify(xf.y.length(), 0.001), "disabled": c.disabled}
	if c.shape is CircleShape2D:
		d["circle"] = stepify(c.shape.radius, 0.1)
	elif c.shape is RectangleShape2D:
		d["rect"] = [stepify(c.shape.extents.x, 0.1), stepify(c.shape.extents.y, 0.1)]
	elif c.shape is CapsuleShape2D:
		d["capsule"] = [stepify(c.shape.radius, 0.1), stepify(c.shape.height, 0.1)]
	else:
		d["shape"] = c.shape.get_class()
	return d


func _log_hit(player, src: String, value, is_dodge: bool, hb) -> void:
	var rec := {"f": frame, "wave": RunData.current_wave, "wf": wave_frame, "src": src, "value": value, "dodge": is_dodge,
		"player": _r(player.global_position) if player else null,
		"hurt": _shape_info(player.get_node_or_null("Hurtbox/Collision")) if player else {}}
	if coop:
		# co-op: hits of all CPUs in one file, the player by device and index (solo unchanged)
		rec["dev"] = dev
		rec["pi"] = B
	if hb != null and is_instance_valid(hb):
		var shapes := []
		for c in hb.get_children():
			if c is CollisionShape2D:
				shapes.append(_shape_info(c))
		rec["hitbox"] = shapes
		var own = hb.get_parent()
		rec["owner"] = {"name": own.name, "pos": _r(own.global_position), "rot": stepify(own.global_rotation, 0.001)}
		if own is Projectile:
			rec["owner"]["vel"] = _r(own.velocity)
			var ap = own.get_node_or_null("AnimationPlayer")
			if ap and ap.is_playing():
				rec["owner"]["anim"] = [ap.current_animation, stepify(ap.current_animation_position, 0.001)]
		var fr = hb.from if is_instance_valid(hb.from) else null
		if fr != null and fr is Node2D:
			var v := Vector2.ZERO
			if prev_pos.has(fr.get_instance_id()):
				v = (fr.global_position - prev_pos[fr.get_instance_id()]) * Engine.iterations_per_second
			rec["from"] = {"pos": _r(fr.global_position), "vel": _r(v),
				"type": fr.stats.resource_path.get_file().get_basename() if "stats" in fr and fr.stats else fr.name}
			if "_move_locked" in fr:
				rec["from"]["move_locked"] = fr._move_locked
			if "_is_meca" in fr and (fr._is_meca or fr._is_mutant):
				rec["from"]["evolved"] = "meca" if fr._is_meca else "mutant"
	# co-op: one team file (p0); index = the hit player in RunData (like self_index in the state), dev = their device
	if coop:
		rec["index"] = B
		rec["dev"] = dev
	hit_log.store_line(to_json(rec))


# Bosses and elites live in a separate spawner list (entity_spawner.gd: bosses), outside enemies.
func _units(cs) -> Array:
	return cs._entity_spawner.enemies + cs._entity_spawner.bosses


func _store_pos(cs) -> void:
	if coop and bots.size() > 1 and not no_shared:
		# second and later CPU in this frame: the same dict as the first (same positions, nobody changes it afterwards)
		var pf := Engine.get_physics_frames()
		if pf == pos_frame:
			prev_pos = pos_cache
			prev_gen = pos_gen
			return
		gen_next += 1
		prev_pos = {}
		prev_gen = gen_next
		pos_cache = prev_pos
		pos_gen = prev_gen
		pos_frame = pf
	else:
		prev_pos.clear()
	for e in _units(cs):
		if is_instance_valid(e):
			prev_pos[e.get_instance_id()] = e.global_position
	# bullet hell group bullets: velocity in the state from the position difference between frames (rotation and radius from the group's animation);
	# the projectile container disappears from main on the scene change after a wave
	if not is_instance_valid(cs._enemy_projectiles):
		return
	for g in cs._enemy_projectiles.get_children():
		if g is GroupOfBullet and g.visible:
			for b in g.list_of_bullets:
				if is_instance_valid(b):
					prev_pos[b.get_instance_id()] = b.global_position


func _r(v: Vector2) -> Array:
	return [stepify(v.x, 0.1), stepify(v.y, 0.1)]


func _radius(n: Node, path: String) -> float:
	return _radius_c(n.get_node_or_null(path))


# radius of collision shape c (node already found; null or another node: 0)
func _radius_c(c) -> float:
	if c == null or not (c is CollisionShape2D) or c.shape == null:
		return 0.0
	var sc: float = abs(c.global_scale.x)
	if c.shape is CircleShape2D:
		return stepify(c.shape.radius * sc, 0.1)
	if c.shape is RectangleShape2D:
		return stepify(max(c.shape.extents.x, c.shape.extents.y) * sc, 0.1)
	if c.shape is CapsuleShape2D:
		return stepify((c.shape.radius + c.shape.height / 2.0) * sc, 0.1)
	return 0.0


# Collision shape center: the player's hurtbox sits at (0,-12) from the position (player.tscn: Hurtbox (0,-25) + Collision (0,13)),
# enemy hitboxes a few to a dozen px (e.g. bruiser (-1,-10), colossus (0,-24)). Contact is counted between them.
func _center(n: Node, path: String):
	var c = n.get_node_or_null(path)
	return _r(c.global_position) if c != null and c is Node2D else null


func _enemy(e) -> Dictionary:
	if _arg("enemy-cache", "0") != "1":
		return _enemy_full(e)
	var d := _enemy_fast(e)
	if check_fast:
		_fc("enemy", to_json(d) == to_json(_enemy_full(e)))
	return d


func _enemy_full(e) -> Dictionary:
	var pos: Vector2 = e.global_position
	var iid: int = e.get_instance_id()
	var vel := Vector2.ZERO
	if prev_pos.has(iid):
		vel = (pos - prev_pos[iid]) * Engine.iterations_per_second
	var d := {"id": iid, "type": e.stats.resource_path.get_file().get_basename() if e.stats else e.name,
		"pos": _r(pos), "vel": _r(vel), "hp": e.current_stats.health, "r": _radius(e, "Hitbox/Collision"),
		"speed": e.current_stats.speed}
	# 1.2.0.1: evolved enemy (enemy.gd _is_meca/_is_mutant: more HP and damage, petrol/acid puddles)
	if "_is_meca" in e and e._is_meca:
		d["evolved"] = "meca"
	elif "_is_mutant" in e and e._is_mutant:
		d["evolved"] = "mutant"
	var hc = _center(e, "Hitbox/Collision")
	if hc != null:
		d["hit_pos"] = hc
	# Body radius (Collision, e.g. bruiser 16.3, charger 24.3): a wall stops the body, so an enemy at a wall
	# stands with its center that radius from the map edge and slides along it (a charging bruiser in 5 games most often
	# 12–16 px from the edge, charger 20–24 px).
	d["body_r"] = _radius(e, "Collision")
	# unit.gd get_move_speed: speed + bonus_speed + decaying_bonus_speed (charge, pursuer, after hitting the player
	# a slowdown by max(200, 0.8 × speed) decaying at 300/s, enemy.gd _on_hit_something).
	d["move_speed"] = stepify(e.get_move_speed(), 0.1)
	# Movement behavior (unit.gd _current_movement_behavior, for a boss from the phase): follow_target follows the target,
	# target_rand_pos goes to a random map point, follow_rand_pos_around_player to a fixed offset from the player,
	# target_rand_pos_around_player to a random point near the player, stay_in_range_from_player keeps its distance.
	# move_target is the current destination point (get_target_position); in a charge the movement follows charge_dir.
	var mb = e._current_movement_behavior
	if mb and "current_movement_behavior" in mb and "detection_range" in mb:
		# 1.2.0.1 detect_target_movement_behavior: movement from the child (before and after detecting the player in detection_range)
		d["detect"] = {"detected": mb._detected_player, "range": mb.detection_range}
		if mb.current_movement_behavior:
			mb = mb.current_movement_behavior
	if mb and "anticipation_time" in mb:
		# anticipate_target_movement_behavior: target = player position + their movement input × anticipation_time
		d["anticipate"] = mb.anticipation_time
	if mb and "warning_time" in mb and "movement_started" in mb:
		# go_towards_border_opposite (iguanodon, oviraptor): invisible and without collision for warning_time s from the
		# first move (Timer from _on_warning_finished), then a horizontal run to the opposite edge
		# (ZoneService.get_map_opposite_direction) and disappearing 150 px past the target; should_collide_with_borders false
		var br := {"started": mb.movement_started, "warning_time": mb.warning_time}
		if mb.movement_started and mb.vector_done:
			br["target"] = _r(mb.target_pos)
			var sv: Vector2 = mb.saved_vector.normalized()
			br["dir"] = [stepify(sv.x, 0.001), stepify(sv.y, 0.001)]
		elif mb.warning_spawned:
			for c in e.get_children():
				if c is Timer and c.is_connected("timeout", mb, "_on_warning_finished"):
					br["t_warn"] = stepify(c.time_left, 0.01)
		d["border_run"] = br
	if mb and mb.get_script():
		d["move_kind"] = mb.get_script().resource_path.get_file().get_basename().trim_suffix("_behavior").trim_suffix("_movement")
		# go_towards_border_opposite: get_target_position rolls y (ZoneService.get_map_opposite_direction,
		# rand_range on the game's global RNG), so reading it would change the game and give a different target on every query; the target
		# fixed at the start of the run is target_pos (border_run.target), before the start without move_target
		var tp = null
		if "vector_done" in mb and "target_pos" in mb and "max_Y_diff" in mb:
			if mb.vector_done:
				tp = mb.target_pos
		else:
			tp = mb.get_target_position()
		if tp is Vector2 and tp != Vector2.ZERO:
			d["move_target"] = _r(tp)
	# enemy.gd: hitbox disabled while the knockback is stronger than the movement; then touching does not hurt
	if e._hitbox.is_disabled():
		d["harmless"] = true
	# buffer/corrupted_buffer (BoostZone): +HP, +damage, +speed (enemy.gd boost)
	if e.is_boosted:
		d["boosted"] = true
	# spawner.gd: 3 enemies after death, bloated_spawner.gd: 5, at a random place within 200 px (get_rand_pos_in_area)
	var sp: String = e.get_script().resource_path if e.get_script() else ""
	var n_spawn := 5 if sp.ends_with("bloated_spawner.gd") else (3 if sp.ends_with("spawner/spawner.gd") else 0)
	if n_spawn > 0:
		d["on_death_spawn"] = n_spawn
		if "enemy_to_spawn" in e and e.enemy_to_spawn:
			d["spawn_type"] = e.enemy_to_spawn.resource_path.get_file().get_basename()
	# fly.gd (fly, horned_fly): after being hit by a ranged weapon, with chance proj_chance it shoots at once (shoot without animation,
	# random direction, attack cooldown 1e9, so shoot_cd says nothing)
	if "proj_chance" in e:
		d["shoot_on_hit"] = e.proj_chance
	# healer.gd: an enemy entering a BoostZone (circle 200.6 px) with missing HP gets heal + (wave − 1) × heal_increase
	if e is Healer:
		d["heal_r"] = _radius(e, "BoostZone/BoostCollision")
		d["heal"] = e.heal + (RunData.current_wave - 1) * e.heal_increase_each_wave
	if e is Boss:
		d["boss"] = true
		# boss.gd is_elite: an elite (run_data.gd init_elites_spawn, from danger 2) or the wave 20 boss (false)
		if e.is_elite:
			d["elite"] = true
		# boss.gd: the phase advances as HP drops or over time and swaps the movement and the attack (States/StateN)
		d["phase"] = e._current_state
		d["max_hp"] = e.max_stats.health
	var hb = e.get_node_or_null("Hitbox")
	if hb and "damage" in hb:
		d["dmg"] = hb.damage
	# Current attack (for a boss it changes with the phase); for ordinary enemies it is the same $AttackBehavior node.
	var ab = e._current_attack_behavior if "_current_attack_behavior" in e and e._current_attack_behavior else e.get_node_or_null("AttackBehavior")
	if ab != null and "landing_radius" in ab and "_target_position" in ab and "_is_jumping" in ab:
		# 1.2.0.1 jump (jump_attack_behavior.gd: dimetrodon, carnotaurus): after the cooldown, target = position of the chased player,
		# jump_delay s of preparation in place, flight for jump_duration s in a straight line to the target (no contact or hitbox),
		# landing at the target (contact and hitbox return, 8 projectiles of Land_shoot_behavior), then landing_cooldown s without moving.
		# land and t_land: the landing point and time to landing (from now), cd: time to the next jump. r (landing_radius) and dmg
		# (damage) are exports the script does not use: there is no area damage on landing.
		d["attack"] = "jump"
		var jp := {"r": ab.landing_radius, "dmg": ab.damage, "delay": ab.jump_delay, "duration": ab.jump_duration}
		if ab._is_jumping:
			jp["state"] = "prepare" if ab._jump_timer < ab.jump_delay else "air"
			jp["land"] = _r(ab._target_position)
			jp["t_land"] = stepify(max(ab.jump_delay + ab.jump_duration - ab._jump_timer, 0.0), 0.01)
		elif ab._has_landed:
			jp["state"] = "landed"
			jp["t_move"] = stepify(max(ab._landing_timer, 0.0), 0.01)
		else:
			jp["state"] = "ready"
			jp["cd"] = stepify(max(ab._timer, 0.0), 0.01)
		d["jump"] = jp
		if "_prevent_contact_damage" in e and e._prevent_contact_damage:
			d["no_contact"] = true
	if ab is SpawningAttackBehavior:
		# spawning_attack_behavior.gd (dino_egg, alamosaurus, diplodocus, silesaurus, brachiosaurus): every cooldown
		# frames (randomized up to max_cd_randomization) an attack animation and nb_to_spawn enemies of enemy_to_spawn;
		# spawn_cd: time to the next animation in s, spawn_left: how many more it can spawn (-1 means no limit)
		d["attack"] = "spawn"
		d["spawn_cd"] = stepify(ab._current_cd / 60.0, 0.01)
		d["spawn_n"] = ab.nb_to_spawn
		d["spawn_left"] = -1 if ab.max_nb_of_spawns == -1 else max(ab.max_nb_of_spawns - ab._current_nb_of_spawns, 0)
		if ab.enemy_to_spawn:
			d["spawn_type"] = ab.enemy_to_spawn.resource_path.get_file().get_basename()
	if ab is ChargingAttackBehavior:
		d["attack"] = "charge"
		d["charge_speed"] = ab.charge_speed
		d["charge_range"] = [ab.min_range, ab.max_range]
		# charging_attack_behavior.gd: start_shoot (key at t=0 of the preparation animation) locks movement and at
		# START_SHOOT sets _charge_direction; shoot (key at t=0.4 s ÷ attack_anim_speed) starts moving at speed
		# speed + charge_speed for charge_duration s (_unlock_move_timer), without stopping at the target point (unit.gd).
		d["charge_cd"] = stepify(ab._current_cd / 60.0, 0.01)
		d["charge_duration"] = ab._unlock_move_timer.wait_time
		var dir_known := false
		if e._move_locked:
			d["state"] = "charging"
			d["charge_left"] = stepify(ab._unlock_move_timer.time_left, 0.01)
			dir_known = true
		elif "_recovery_timer" in ab and ab._recovery_timer != null and ab._recovery_timer.time_left > 0:
			# 1.2.0.1: after a charge the enemy stands for recovery_duration s (on_unlock_move_timer_timeout, _can_move false);
			# without this field the state would look like preparation for the next charge
			d["state"] = "recovering"
			d["recover_left"] = stepify(ab._recovery_timer.time_left, 0.01)
		elif not e._can_move:
			d["state"] = "winding_up"
			var t := _time_to_method(e._animation_player, "shoot")
			if t >= 0.0:
				d["wind_left"] = stepify(t, 0.01)
			dir_known = ab.target_calculation_timing == ChargingAttackBehavior.Timing.START_SHOOT
		if dir_known and ab._charge_direction != Vector2.ZERO:
			var cdir: Vector2 = ab._charge_direction.normalized()
			d["charge_dir"] = [stepify(cdir.x, 0.001), stepify(cdir.y, 0.001)]
			# speed in a charge: speed + bonus_speed (charge_speed × game tempo) + decaying_bonus_speed
			var spd: float = RunData.current_run_accessibility_settings.speed
			var v: float = e.get_move_speed() if e._move_locked else e.current_stats.speed + ab.charge_speed * spd + e.decaying_bonus_speed
			d["charge_v"] = stepify(max(v, 0.0), 0.1)
	elif ab and ab.get_script() and ab.get_script().resource_path.ends_with("shooting_attack_behavior.gd"):
		d["attack"] = "shoot"
		# shooting_attack_behavior.gd: after initial_cooldown it counts down _current_cd (frames at 60/s); at cd 0 and the player
		# in [min_range, max_range] it plays the shoot animation (attack_behaviors/shoot.tres), the projectile leaves
		# on the shoot key (0.8 s ÷ attack_anim_speed).
		d["shoot_cd"] = stepify((ab._current_initial_cooldown + ab._current_cd) / 60.0, 0.01)
		d["shoot_range"] = [ab.min_range, ab.max_range]
		d["n_proj"] = ab.number_projectiles
		d["proj_speed"] = ab.projectile_speed
		# 1.2.0.1: projectile i of a series flies at projectile_speed + speed_change_after_each_projectile × i (brachiosaurus 400…1750,
		# dilophosaurus −20 per projectile; shooting_attack_behavior.gd shoot); the field only when the change is nonzero (DLC
		# enemies, the base zone is unchanged in the state)
		if "speed_change_after_each_projectile" in ab and ab.speed_change_after_each_projectile != 0:
			d["proj_speed_step"] = ab.speed_change_after_each_projectile
		# angle spread (rad): projectile_spread around the direction to the target (random, with constant_spread evenly over n_proj),
		# plus random base_direction_randomization
		if ab.projectile_spread > 0.0 or ab.base_direction_randomization > 0.0:
			d["proj_spread"] = stepify(ab.projectile_spread, 0.01)
			d["base_rand"] = stepify(ab.base_direction_randomization, 0.01)
			if ab.constant_spread:
				d["spread_const"] = true
		# slasher and co.: a slash at the target position (spawn_projectiles_on_target) in a random direction (random_direction)
		if ab.spawn_projectiles_on_target:
			d["on_target"] = true
		if ab.random_direction:
			d["random_dir"] = true
		if e.is_playing_shoot_animation():
			d["state"] = "aiming"
			var t := _time_to_method(e._animation_player, "shoot")
			if t >= 0.0:
				d["shot_in"] = stepify(t, 0.01)
	# co-op (--bridge-cpu): the chase target (enemy.gd current_target, update_target: the nearest living player or pet;
	# refreshed every UPDATE_TARGET_DELAY with more than one target, on the target's death and on charm): player index,
	# -1 for a pet and other targets
	if coop and "current_target" in e:
		var tg = e.current_target
		if tg != null and is_instance_valid(tg):
			d["target"] = tg.player_index if tg is Player else -1
	return d


func _enemy_fast(e) -> Dictionary:
	var en := _enodes(e)
	var pos: Vector2 = e.global_position
	var iid: int = e.get_instance_id()
	var vel := Vector2.ZERO
	if prev_pos.has(iid):
		vel = (pos - prev_pos[iid]) * Engine.iterations_per_second
	var d := {"id": iid, "type": _bn(e.stats) if e.stats else e.name,
		"pos": _r(pos), "vel": _r(vel), "hp": e.current_stats.health, "r": _radius_c(en[0]),
		"speed": e.current_stats.speed}
	# 1.2.0.1: evolved enemy (enemy.gd _is_meca/_is_mutant: more HP and damage, petrol/acid puddles)
	if "_is_meca" in e and e._is_meca:
		d["evolved"] = "meca"
	elif "_is_mutant" in e and e._is_mutant:
		d["evolved"] = "mutant"
	var hc = _r(en[0].global_position) if en[0] != null and en[0] is Node2D else null
	if hc != null:
		d["hit_pos"] = hc
	# Body radius (Collision, e.g. bruiser 16.3, charger 24.3): a wall stops the body, so an enemy at a wall
	# stands with its center that radius from the map edge and slides along it (a charging bruiser in 5 games most often
	# 12–16 px from the edge, charger 20–24 px).
	d["body_r"] = _radius_c(en[1])
	# unit.gd get_move_speed: speed + bonus_speed + decaying_bonus_speed (charge, pursuer, after hitting the player
	# a slowdown by max(200, 0.8 × speed) decaying at 300/s, enemy.gd _on_hit_something).
	d["move_speed"] = stepify(e.get_move_speed(), 0.1)
	# Movement behavior (unit.gd _current_movement_behavior, for a boss from the phase): follow_target follows the target,
	# target_rand_pos goes to a random map point, follow_rand_pos_around_player to a fixed offset from the player,
	# target_rand_pos_around_player to a random point near the player, stay_in_range_from_player keeps its distance.
	# move_target is the current destination point (get_target_position); in a charge the movement follows charge_dir.
	var mb = e._current_movement_behavior
	if mb and "current_movement_behavior" in mb and "detection_range" in mb:
		# 1.2.0.1 detect_target_movement_behavior: movement from the child (before and after detecting the player in detection_range)
		d["detect"] = {"detected": mb._detected_player, "range": mb.detection_range}
		if mb.current_movement_behavior:
			mb = mb.current_movement_behavior
	if mb and "anticipation_time" in mb:
		# anticipate_target_movement_behavior: target = player position + their movement input × anticipation_time
		d["anticipate"] = mb.anticipation_time
	if mb and "warning_time" in mb and "movement_started" in mb:
		# go_towards_border_opposite (iguanodon, oviraptor): invisible and without collision for warning_time s from the
		# first move (Timer from _on_warning_finished), then a horizontal run to the opposite edge
		# (ZoneService.get_map_opposite_direction) and disappearing 150 px past the target; should_collide_with_borders false
		var br := {"started": mb.movement_started, "warning_time": mb.warning_time}
		if mb.movement_started and mb.vector_done:
			br["target"] = _r(mb.target_pos)
			var sv: Vector2 = mb.saved_vector.normalized()
			br["dir"] = [stepify(sv.x, 0.001), stepify(sv.y, 0.001)]
		elif mb.warning_spawned:
			for c in e.get_children():
				if c is Timer and c.is_connected("timeout", mb, "_on_warning_finished"):
					br["t_warn"] = stepify(c.time_left, 0.01)
		d["border_run"] = br
	if mb and mb.get_script():
		d["move_kind"] = _mkind(mb.get_script())
		# go_towards_border_opposite: get_target_position rolls y (ZoneService.get_map_opposite_direction,
		# rand_range on the game's global RNG), so reading it would change the game and give a different target on every query; the target
		# fixed at the start of the run is target_pos (border_run.target), before the start without move_target
		var tp = null
		if "vector_done" in mb and "target_pos" in mb and "max_Y_diff" in mb:
			if mb.vector_done:
				tp = mb.target_pos
		else:
			tp = mb.get_target_position()
		if tp is Vector2 and tp != Vector2.ZERO:
			d["move_target"] = _r(tp)
	# enemy.gd: hitbox disabled while the knockback is stronger than the movement; then touching does not hurt
	if e._hitbox.is_disabled():
		d["harmless"] = true
	# buffer/corrupted_buffer (BoostZone): +HP, +damage, +speed (enemy.gd boost)
	if e.is_boosted:
		d["boosted"] = true
	# spawner.gd: 3 enemies after death, bloated_spawner.gd: 5, at a random place within 200 px (get_rand_pos_in_area)
	var n_spawn: int = _nspawn(e.get_script())
	if n_spawn > 0:
		d["on_death_spawn"] = n_spawn
		if "enemy_to_spawn" in e and e.enemy_to_spawn:
			d["spawn_type"] = _bn(e.enemy_to_spawn)
	# fly.gd (fly, horned_fly): after being hit by a ranged weapon, with chance proj_chance it shoots at once (shoot without animation,
	# random direction, attack cooldown 1e9, so shoot_cd says nothing)
	if "proj_chance" in e:
		d["shoot_on_hit"] = e.proj_chance
	# healer.gd: an enemy entering a BoostZone (circle 200.6 px) with missing HP gets heal + (wave − 1) × heal_increase
	if e is Healer:
		d["heal_r"] = _radius(e, "BoostZone/BoostCollision")
		d["heal"] = e.heal + (RunData.current_wave - 1) * e.heal_increase_each_wave
	if e is Boss:
		d["boss"] = true
		# boss.gd is_elite: an elite (run_data.gd init_elites_spawn, from danger 2) or the wave 20 boss (false)
		if e.is_elite:
			d["elite"] = true
		# boss.gd: the phase advances as HP drops or over time and swaps the movement and the attack (States/StateN)
		d["phase"] = e._current_state
		d["max_hp"] = e.max_stats.health
	var hb = en[2]
	if hb and "damage" in hb:
		d["dmg"] = hb.damage
	# Current attack (for a boss it changes with the phase); for ordinary enemies it is the same $AttackBehavior node.
	var ab = e._current_attack_behavior if "_current_attack_behavior" in e and e._current_attack_behavior else en[3]
	if ab != null and "landing_radius" in ab and "_target_position" in ab and "_is_jumping" in ab:
		# 1.2.0.1 jump (jump_attack_behavior.gd: dimetrodon, carnotaurus): after the cooldown, target = position of the chased player,
		# jump_delay s of preparation in place, flight for jump_duration s in a straight line to the target (no contact or hitbox),
		# landing at the target (contact and hitbox return, 8 projectiles of Land_shoot_behavior), then landing_cooldown s without moving.
		# land and t_land: the landing point and time to landing (from now), cd: time to the next jump. r (landing_radius) and dmg
		# (damage) are exports the script does not use: there is no area damage on landing.
		d["attack"] = "jump"
		var jp := {"r": ab.landing_radius, "dmg": ab.damage, "delay": ab.jump_delay, "duration": ab.jump_duration}
		if ab._is_jumping:
			jp["state"] = "prepare" if ab._jump_timer < ab.jump_delay else "air"
			jp["land"] = _r(ab._target_position)
			jp["t_land"] = stepify(max(ab.jump_delay + ab.jump_duration - ab._jump_timer, 0.0), 0.01)
		elif ab._has_landed:
			jp["state"] = "landed"
			jp["t_move"] = stepify(max(ab._landing_timer, 0.0), 0.01)
		else:
			jp["state"] = "ready"
			jp["cd"] = stepify(max(ab._timer, 0.0), 0.01)
		d["jump"] = jp
		if "_prevent_contact_damage" in e and e._prevent_contact_damage:
			d["no_contact"] = true
	if ab is SpawningAttackBehavior:
		# spawning_attack_behavior.gd (dino_egg, alamosaurus, diplodocus, silesaurus, brachiosaurus): every cooldown
		# frames (randomized up to max_cd_randomization) an attack animation and nb_to_spawn enemies of enemy_to_spawn;
		# spawn_cd: time to the next animation in s, spawn_left: how many more it can spawn (-1 means no limit)
		d["attack"] = "spawn"
		d["spawn_cd"] = stepify(ab._current_cd / 60.0, 0.01)
		d["spawn_n"] = ab.nb_to_spawn
		d["spawn_left"] = -1 if ab.max_nb_of_spawns == -1 else max(ab.max_nb_of_spawns - ab._current_nb_of_spawns, 0)
		if ab.enemy_to_spawn:
			d["spawn_type"] = _bn(ab.enemy_to_spawn)
	if ab is ChargingAttackBehavior:
		d["attack"] = "charge"
		d["charge_speed"] = ab.charge_speed
		d["charge_range"] = [ab.min_range, ab.max_range]
		# charging_attack_behavior.gd: start_shoot (key at t=0 of the preparation animation) locks movement and at
		# START_SHOOT sets _charge_direction; shoot (key at t=0.4 s ÷ attack_anim_speed) starts moving at speed
		# speed + charge_speed for charge_duration s (_unlock_move_timer), without stopping at the target point (unit.gd).
		d["charge_cd"] = stepify(ab._current_cd / 60.0, 0.01)
		d["charge_duration"] = ab._unlock_move_timer.wait_time
		var dir_known := false
		if e._move_locked:
			d["state"] = "charging"
			d["charge_left"] = stepify(ab._unlock_move_timer.time_left, 0.01)
			dir_known = true
		elif "_recovery_timer" in ab and ab._recovery_timer != null and ab._recovery_timer.time_left > 0:
			# 1.2.0.1: after a charge the enemy stands for recovery_duration s (on_unlock_move_timer_timeout, _can_move false);
			# without this field the state would look like preparation for the next charge
			d["state"] = "recovering"
			d["recover_left"] = stepify(ab._recovery_timer.time_left, 0.01)
		elif not e._can_move:
			d["state"] = "winding_up"
			var t := _time_to_method(e._animation_player, "shoot")
			if t >= 0.0:
				d["wind_left"] = stepify(t, 0.01)
			dir_known = ab.target_calculation_timing == ChargingAttackBehavior.Timing.START_SHOOT
		if dir_known and ab._charge_direction != Vector2.ZERO:
			var cdir: Vector2 = ab._charge_direction.normalized()
			d["charge_dir"] = [stepify(cdir.x, 0.001), stepify(cdir.y, 0.001)]
			# speed in a charge: speed + bonus_speed (charge_speed × game tempo) + decaying_bonus_speed
			var spd: float = RunData.current_run_accessibility_settings.speed
			var v: float = e.get_move_speed() if e._move_locked else e.current_stats.speed + ab.charge_speed * spd + e.decaying_bonus_speed
			d["charge_v"] = stepify(max(v, 0.0), 0.1)
	elif ab and ab.get_script() and _is_shoot(ab.get_script()):
		d["attack"] = "shoot"
		# shooting_attack_behavior.gd: after initial_cooldown it counts down _current_cd (frames at 60/s); at cd 0 and the player
		# in [min_range, max_range] it plays the shoot animation (attack_behaviors/shoot.tres), the projectile leaves
		# on the shoot key (0.8 s ÷ attack_anim_speed).
		d["shoot_cd"] = stepify((ab._current_initial_cooldown + ab._current_cd) / 60.0, 0.01)
		d["shoot_range"] = [ab.min_range, ab.max_range]
		d["n_proj"] = ab.number_projectiles
		d["proj_speed"] = ab.projectile_speed
		# 1.2.0.1: projectile i of a series flies at projectile_speed + speed_change_after_each_projectile × i (brachiosaurus 400…1750,
		# dilophosaurus −20 per projectile; shooting_attack_behavior.gd shoot); the field only when the change is nonzero (DLC
		# enemies, the base zone is unchanged in the state)
		if "speed_change_after_each_projectile" in ab and ab.speed_change_after_each_projectile != 0:
			d["proj_speed_step"] = ab.speed_change_after_each_projectile
		# angle spread (rad): projectile_spread around the direction to the target (random, with constant_spread evenly over n_proj),
		# plus random base_direction_randomization
		if ab.projectile_spread > 0.0 or ab.base_direction_randomization > 0.0:
			d["proj_spread"] = stepify(ab.projectile_spread, 0.01)
			d["base_rand"] = stepify(ab.base_direction_randomization, 0.01)
			if ab.constant_spread:
				d["spread_const"] = true
		# slasher and co.: a slash at the target position (spawn_projectiles_on_target) in a random direction (random_direction)
		if ab.spawn_projectiles_on_target:
			d["on_target"] = true
		if ab.random_direction:
			d["random_dir"] = true
		if e.is_playing_shoot_animation():
			d["state"] = "aiming"
			var t := _time_to_method(e._animation_player, "shoot")
			if t >= 0.0:
				d["shot_in"] = stepify(t, 0.01)
	# co-op (--bridge-cpu): the chase target (enemy.gd current_target, update_target: the nearest living player or pet;
	# refreshed every UPDATE_TARGET_DELAY with more than one target, on the target's death and on charm): player index,
	# -1 for a pet and other targets
	if coop and "current_target" in e:
		var tg = e.current_target
		if tg != null and is_instance_valid(tg):
			d["target"] = tg.player_index if tg is Player else -1
	return d


# --- short enemy description for the RL nets ---
# Fields of an enemy that the RL movement nets read (harness/encode.py, native/nn/nn_state.c); NET_EXT only for the widths in NET_F_EXT.
# The harness says in its answer to meta (net_f) that it plays a net and with which input; test: native/nn/test_nn_state.py.
const NET_KEYS := ["id", "type", "pos", "vel", "hp", "r", "speed", "move_speed", "border_run", "move_target", "harmless", "boosted",
	"boss", "elite", "dmg", "attack", "charge_speed", "charge_range", "charge_cd", "charge_duration", "state", "charge_left",
	"recover_left", "wind_left", "charge_dir", "charge_v", "shot_in", "target"]
const NET_EXT := ["hit_pos", "shoot_cd", "shoot_range"]
const NET_F_EXT := [48, 69]  # input widths with NET_EXT: the Abyss net and the layout with all columns
# RLMove.RF_R 300 px from the fruit moved by 24 px, plus a margin: closer than this Brobot asks the Helper, which needs all fields
const FRUIT_FULL_R := 340.0


# 0: full descriptions; otherwise the widest input of the nets. The shared part goes to all CPUs, so every one of them must play
# a net, and none may have a meca fruit near.
func _net_f(cs) -> int:
	if not coop:
		return 0
	var f := 0
	for b in bots:
		var n: int = b.get("net_f", 0)
		if n <= 0:
			return 0
		f = int(max(f, n))
	for c in cs._consumables:
		if is_instance_valid(c) and c.visible and c.consumable_data and c.consumable_data.my_id == "meca_consumable_fruit":
			for b in bots:
				var i: int = b["B"]
				if i >= 0 and i < cs._players.size() and is_instance_valid(cs._players[i]) \
						and cs._players[i].global_position.distance_to(c.global_position) <= FRUIT_FULL_R:
					return 0
	return f


# What the movement script of an enemy has, by script: 1 switches to a child after detecting a target, 2 the run from edge to
# edge, 4 a target fixed at the start of the run (the conditions of _enemy_full).
func _mflags(mb) -> int:
	var c := _ecache("mf")
	var s = mb.get_script()
	if s != null and c.has(s):
		return c[s]
	var f := 0
	if "current_movement_behavior" in mb and "detection_range" in mb:
		f |= 1
	if "warning_time" in mb and "movement_started" in mb:
		f |= 2
	if "vector_done" in mb and "target_pos" in mb and "max_Y_diff" in mb:
		f |= 4
	if s != null:
		c[s] = f
	return f


# _enemy_full cut to NET_KEYS (with NET_EXT for ext): the same values of the fields the nets read. Explanations of the fields
# are there. --bridge-check-fast=1 compares both.
func _enemy_net(e, ext: bool) -> Dictionary:
	var en := _enodes(e)
	var pos: Vector2 = e.global_position
	var st = e.current_stats
	var iid: int = e.get_instance_id()
	var vel := Vector2.ZERO
	if prev_pos.has(iid):
		vel = (pos - prev_pos[iid]) * Engine.iterations_per_second
	var d := {"id": iid, "type": _bn(e.stats) if e.stats else e.name, "pos": [stepify(pos.x, 0.1), stepify(pos.y, 0.1)],
		"vel": [stepify(vel.x, 0.1), stepify(vel.y, 0.1)], "hp": st.health, "r": _radius_c(en[0]), "speed": st.speed,
		"move_speed": stepify(e.get_move_speed(), 0.1)}
	if ext and en[0] != null and en[0] is Node2D:
		d["hit_pos"] = _r(en[0].global_position)
	var mb = e._current_movement_behavior
	if mb:
		var f := _mflags(mb)
		if f & 1 and mb.current_movement_behavior:
			mb = mb.current_movement_behavior
			f = _mflags(mb)
		if f & 2:
			d["border_run"] = {"target": _r(mb.target_pos)} if mb.movement_started and mb.vector_done else {}
		if mb.get_script():
			var tp = null
			if f & 4:
				if mb.vector_done:
					tp = mb.target_pos
			else:
				tp = mb.get_target_position()
			if tp is Vector2 and tp != Vector2.ZERO:
				d["move_target"] = [stepify(tp.x, 0.1), stepify(tp.y, 0.1)]
	if e._hitbox.is_disabled():
		d["harmless"] = true
	if e.is_boosted:
		d["boosted"] = true
	if e is Boss:
		d["boss"] = true
		if e.is_elite:
			d["elite"] = true
	var hb = en[2]
	if hb and "damage" in hb:
		d["dmg"] = hb.damage
	var ab = e._current_attack_behavior if "_current_attack_behavior" in e and e._current_attack_behavior else en[3]
	if ab is SpawningAttackBehavior:
		d["attack"] = "spawn"
	elif ab is ChargingAttackBehavior:
		d["attack"] = "charge"
		d["charge_speed"] = ab.charge_speed
		d["charge_range"] = [ab.min_range, ab.max_range]
		d["charge_cd"] = stepify(ab._current_cd / 60.0, 0.01)
		d["charge_duration"] = ab._unlock_move_timer.wait_time
		var dir_known := false
		if e._move_locked:
			d["state"] = "charging"
			d["charge_left"] = stepify(ab._unlock_move_timer.time_left, 0.01)
			dir_known = true
		elif "_recovery_timer" in ab and ab._recovery_timer != null and ab._recovery_timer.time_left > 0:
			d["state"] = "recovering"
			d["recover_left"] = stepify(ab._recovery_timer.time_left, 0.01)
		elif not e._can_move:
			d["state"] = "winding_up"
			var t := _time_to_method(e._animation_player, "shoot")
			if t >= 0.0:
				d["wind_left"] = stepify(t, 0.01)
			dir_known = ab.target_calculation_timing == ChargingAttackBehavior.Timing.START_SHOOT
		if dir_known and ab._charge_direction != Vector2.ZERO:
			var cdir: Vector2 = ab._charge_direction.normalized()
			d["charge_dir"] = [stepify(cdir.x, 0.001), stepify(cdir.y, 0.001)]
			var spd: float = RunData.current_run_accessibility_settings.speed
			var v: float = e.get_move_speed() if e._move_locked else st.speed + ab.charge_speed * spd + e.decaying_bonus_speed
			d["charge_v"] = stepify(max(v, 0.0), 0.1)
	elif ab and ab.get_script() and _is_shoot(ab.get_script()):
		d["attack"] = "shoot"
		if ext:
			d["shoot_cd"] = stepify((ab._current_initial_cooldown + ab._current_cd) / 60.0, 0.01)
			d["shoot_range"] = [ab.min_range, ab.max_range]
		if e.is_playing_shoot_animation():
			d["state"] = "aiming"
			var t := _time_to_method(e._animation_player, "shoot")
			if t >= 0.0:
				d["shot_in"] = stepify(t, 0.01)
	if "current_target" in e:
		var tg = e.current_target
		if tg != null and is_instance_valid(tg):
			d["target"] = tg.player_index if tg is Player else -1
	return d


func _net_same(e, d: Dictionary, ext: bool) -> bool:
	var a := _enemy_full(e)
	# not read by the nets: the attack kind "jump", the course of the edge run beyond its target
	if a.get("attack", "") == "jump":
		a.erase("attack")
	if a.has("border_run"):
		a["border_run"] = {"target": a["border_run"]["target"]} if a["border_run"].has("target") else {}
	var n := 0
	for k in NET_KEYS + (NET_EXT if ext else []):
		if a.has(k) != d.has(k) or a.has(k) and to_json(a[k]) != to_json(d[k]):
			printerr("BRIDGE check-fast enemy_net ", k, " full=", a.get(k), " net=", d.get(k), " type=", a.get("type"))
			return false
		n += int(a.has(k))
	return n == d.size()


# Whether an enemy can have orbiting projectiles (_pivot_projectiles): a Pivot child, kept in the metadata (a pooled node has the
# same children in every life). Bosses are always searched, they get their pivots during the fight.
func _has_pivots(e) -> bool:
	if e is Boss or "pivots" in e and e.pivots != null:
		return true
	if e.has_meta("bp_pv"):
		return e.get_meta("bp_pv")
	var r := false
	for x in e.get_children():
		if x is Pivot:
			r = true
	e.set_meta("bp_pv", r)
	return r


# --bridge-enemy-cache=1: _enemy_fast is _enemy with the constant fields from memory
# (resource and script names in the bridge metadata, Hitbox/Collision nodes, Collision, Hitbox, AttackBehavior in the enemy
# metadata, a pooled node has the same children in every life); variable values are read on every query, keys in the same
# order, so the JSON is the same. --bridge-check-fast: both versions and a byte comparison (enemy counter in the log).
func _ecache(k: String) -> Dictionary:
	if not has_meta("bp_c"):
		set_meta("bp_c", {"bn": {}, "mk": {}, "ns": {}, "sh": {}, "mf": {}})
	return get_meta("bp_c")[k]


func _bn(res) -> String:
	var c := _ecache("bn")
	if not c.has(res):
		c[res] = res.resource_path.get_file().get_basename()
	return c[res]


func _mkind(scr) -> String:
	var c := _ecache("mk")
	if not c.has(scr):
		c[scr] = scr.resource_path.get_file().get_basename().trim_suffix("_behavior").trim_suffix("_movement")
	return c[scr]


func _nspawn(scr) -> int:
	if scr == null:
		return 0
	var c := _ecache("ns")
	if not c.has(scr):
		var sp: String = scr.resource_path
		c[scr] = 5 if sp.ends_with("bloated_spawner.gd") else (3 if sp.ends_with("spawner/spawner.gd") else 0)
	return c[scr]


func _is_shoot(scr) -> bool:
	var c := _ecache("sh")
	if not c.has(scr):
		c[scr] = scr.resource_path.ends_with("shooting_attack_behavior.gd")
	return c[scr]


func _enodes(e) -> Array:
	var en = e.get_meta("bp_n") if e.has_meta("bp_n") else null
	if en == null or (en[0] != null and not is_instance_valid(en[0])):
		en = [e.get_node_or_null("Hitbox/Collision"), e.get_node_or_null("Collision"), e.get_node_or_null("Hitbox"),
			e.get_node_or_null("AttackBehavior")]
		e.set_meta("bp_n", en)
	return en


func _projectiles(root: Node, acc: Array) -> void:
	for n in root.get_children():
		if n is GroupOfBullet:
			if n.visible:
				_group_bullets(n, acc)
			continue
		if n is Projectile and "delayAfterShot" in n and "delay" in n:
			# 1.2.0.1 enemy lasers (EnemyLaser, EnemyLaserRotating, EnemyLaserFollow, jungle)
			if n.visible:
				_laser(n, acc)
			continue
		if n is Projectile or n is EnemyProjectileRotating:
			if n.visible:
				var hb = n.get_node_or_null("Hitbox")
				if hb and "active" in hb and not hb.active:
					continue
				# Hitbox disabled by collision (hitbox.gd disable) and enabled later in the animation: the Invoker's pillar
				# has 0.54 s of warning. Such a projectile was in the state before too, now it gets a time to activation.
				var arming := -1.0
				if hb and hb.has_method("is_disabled") and hb.is_disabled():
					arming = _time_to_enable(n)
				var slash = _slash(n)
				if slash is String:
					continue
				var v := Vector2.ZERO
				if "velocity" in n:
					v = n.velocity + (n.sinusoidal_offset if "sinusoidal_offset" in n else Vector2.ZERO)
				var p := {"pos": _r(n.global_position), "vel": _r(v), "r": _radius(n, "Hitbox/Collision")}
				if n is EnemyProjectileRotating:
					p["rotating"] = true
				if hb and "damage" in hb:
					p["dmg"] = hb.damage
				if "sinusoidal_motion" in n and n.sinusoidal_motion != Vector2.ZERO:
					p["sinus"] = true
					# wavy movement (projectile.gd): t += delta * w, offset = sin(t) * m * 0.5, position += (v + offset) * delta;
					# v without the offset, m, w and the phase t for predicting the path (lag_predict)
					if "sinusoidal_time" in n:
						p["sin"] = {"v": _r(n.velocity), "m": _r(n.sinusoidal_motion), "w": _r(n.sinusoidal_motion_speed), "t": [stepify(n.sinusoidal_time.x, 0.001), stepify(n.sinusoidal_time.y, 0.001)]}
				if arming >= 0.0:
					p["arming"] = true
					p["t_active"] = stepify(arming, 0.01)
				if slash is Dictionary:
					p["slash"] = slash
				acc.append(p)
		if n.get_child_count() > 0 and not (n is Projectile or n is EnemyProjectileRotating):
			_projectiles(n, acc)


# Enemy laser (projectiles/laser_enemy, 1.2.0.1): a Hitbox/Collision rectangle (extents 2000×15 before scale) along the projectile's x
# axis; shoot disables the hitbox for delay (0.75 s), then the hitbox is active for delayAfterShot (0.4 s) and disappears. Goes into the state
# as a projectile with a "slash" field like a slash: seg (axis endpoints), half_w, t_on and t_off from now, active. EnemyLaserFollow
# rotates after the target (tracking_speed), EnemyLaserRotating extends to actual_target_distance: the segment from the current
# frame. After it expires (both counters ≤ 0, hitbox disabled) the laser does not go into the state.
func _laser(n, acc: Array) -> void:
	var hbn = n.get_node_or_null("Hitbox")
	var col = n.get_node_or_null("Hitbox/Collision")
	if hbn == null or col == null or col.shape == null or not ("extents" in col.shape):
		return
	var off: bool = hbn.has_method("is_disabled") and hbn.is_disabled()
	var dl: float = max(float(n.delay), 0.0)
	var da: float = max(float(n.delayAfterShot), 0.0)
	if off and dl <= 0.0:
		return
	var xf: Transform2D = col.global_transform
	var dir: Vector2 = xf.x.normalized()
	var hl: float = col.shape.extents.x * xf.x.length()
	var hw: float = col.shape.extents.y * xf.y.length()
	var c: Vector2 = xf.origin
	var t_on: float = dl if off else 0.0
	var t_off: float = (dl + da) if off else da
	var p := {"pos": _r(c), "vel": [0, 0], "r": stepify(hw, 0.1), "laser": n.get_script().resource_path.get_file().get_basename(),
		"slash": {"dir": [stepify(dir.x, 0.001), stepify(dir.y, 0.001)], "t_on": stepify(t_on, 0.01),
			"t_off": stepify(t_off, 0.01), "seg": [_r(c - dir * hl), _r(c + dir * hl)], "half_w": stepify(hw, 0.1),
			"keys": [], "active": not off}}
	var hb = hbn
	if "damage" in hb:
		p["dmg"] = hb.damage
	if off:
		p["arming"] = true
		p["t_active"] = stepify(t_on, 0.01)
	acc.append(p)


# A bullet hell group (GroupOfBullets.gd: circle_of_bullets_0, snake_of_bullets_0) is a Projectile node without a collision
# shape (Hitbox/Collision shape = null) that moves by velocity + sinusoidal_offset; its bullets
# (BulletHellProjectile, circle r 17) are children rotated and spread by the group's animation. Each bullet goes into the state
# separately; vel from the position difference from the previous frame (_store_pos), in the bullet's first frame the group's movement.
func _group_bullets(g, acc: Array) -> void:
	var gv: Vector2 = g.velocity + g.sinusoidal_offset
	var gid: int = g.get_instance_id()
	for b in g.list_of_bullets:
		if not is_instance_valid(b) or not b.is_visible_in_tree():
			continue
		var hb = b.get_node_or_null("Hitbox")
		if hb and "active" in hb and not hb.active:
			continue
		var bid: int = b.get_instance_id()
		var v: Vector2 = (b.global_position - prev_pos[bid]) * Engine.iterations_per_second if prev_pos.has(bid) else gv
		var p := {"pos": _r(b.global_position), "vel": _r(v), "r": _radius(b, "Hitbox/Collision"), "group": gid,
			"center": _r(g.global_position), "center_vel": _r(gv), "orbit_r": stepify((b.global_position - g.global_position).length(), 0.1)}
		if hb and "damage" in hb:
			p["dmg"] = hb.damage
		acc.append(p)


# Slash (slash_projectile.tscn, slash_projectile_2.tscn: slasher, mad_slasher, butcher, mantis, tentacle, croc, mom):
# the 0.7 s shoot animation moves the collision rectangle along the projectile's x axis (Hitbox/Collision:position from x −122 to +143,
# half-extents up to 136.5×14), the hitbox is enabled between enable_hitbox (0.48 s) and disable_hitbox (0.60 s), then stop.
# Returns the "slash" field dict for a projectile with such a track, "skip" after disable_hitbox without a further enable (the slash
# no longer hurts, before it went into the state as a live projectile), null for other projectiles. Times in game seconds.
func _slash(n):
	var ap = n.get_node_or_null("AnimationPlayer")
	var hbn = n.get_node_or_null("Hitbox")
	if ap == null or hbn == null or not ap.is_playing() or ap.current_animation == "":
		return null
	var anim = ap.get_animation(ap.current_animation)
	var tp: int = anim.find_track(NodePath("Hitbox/Collision:position"))
	var te: int = anim.find_track(NodePath("Hitbox/Collision:shape:extents"))
	if tp < 0 or te < 0 or anim.track_get_key_count(tp) < 2:
		return null
	var pos: float = ap.current_animation_position
	var spd: float = max(abs(ap.get_playing_speed()), 0.001)
	var t_en := -1.0
	var t_dis := -1.0
	for t in anim.get_track_count():
		if anim.track_get_type(t) != Animation.TYPE_METHOD:
			continue
		for k in anim.track_get_key_count(t):
			var kt: float = anim.track_get_key_time(t, k)
			var m: String = anim.method_track_get_name(t, k)
			if m == "enable_hitbox" and t_en < 0.0:
				t_en = kt
			elif m == "disable_hitbox" and t_en >= 0.0 and kt > t_en and t_dis < 0.0:
				t_dis = kt
	if t_en < 0.0 or t_dis < 0.0:
		return null
	if pos > t_dis:
		return "skip"
	var xf: Transform2D = hbn.global_transform
	var dir: Vector2 = xf.x.normalized()
	var sx: float = xf.x.length()
	var sy: float = xf.y.length()
	# The tentacle slash flies (projectile_speed 300, velocity along the slash axis), the slasher's stands still (0): key centers
	# shifted by velocity × time to the key (projectile.gd: position += velocity × delta).
	var vel: Vector2 = n.velocity if "velocity" in n else Vector2.ZERO
	var keys := []
	var half_w := 0.0
	for k in anim.track_get_key_count(tp):
		var kt: float = anim.track_get_key_time(tp, k)
		if kt < t_en or kt > t_dis:
			continue
		var c: Vector2 = xf.xform(anim.track_get_key_value(tp, k)) + vel * ((kt - pos) / spd)
		var ex: Vector2 = anim.value_track_interpolate(te, kt)
		keys.append([stepify((kt - pos) / spd, 0.01), stepify(c.x, 0.1), stepify(c.y, 0.1), stepify(ex.x * sx, 0.1), stepify(ex.y * sy, 0.1)])
		half_w = max(half_w, ex.y * sy)
	if keys.empty():
		return null
	var k0: Array = keys[0]
	var k1: Array = keys[keys.size() - 1]
	var a: Vector2 = Vector2(k0[1], k0[2]) - dir * k0[3]
	var b: Vector2 = Vector2(k1[1], k1[2]) + dir * k1[3]
	return {"dir": [stepify(dir.x, 0.001), stepify(dir.y, 0.001)], "t_on": stepify(max(t_en - pos, 0.0) / spd, 0.01),
		"t_off": stepify((t_dis - pos) / spd, 0.01), "seg": [_r(a), _r(b)], "half_w": stepify(half_w, 0.1), "keys": keys,
		"active": pos >= t_en}


# Time to the nearest enable_hitbox key in the projectile's current animation; -1 if there is none.
func _time_to_enable(n) -> float:
	return _time_to_method(n.get_node_or_null("AnimationPlayer"), "enable_hitbox")


# Time to the nearest key of method `method` in the current animation; -1 if there is none.
func _time_to_method(ap, method: String) -> float:
	if ap == null or not ap.is_playing() or ap.current_animation == "":
		return -1.0
	var anim = ap.get_animation(ap.current_animation)
	var pos: float = ap.current_animation_position
	var best := -1.0
	for t in anim.get_track_count():
		if anim.track_get_type(t) != Animation.TYPE_METHOD:
			continue
		for k in anim.track_get_key_count(t):
			var kt: float = anim.track_get_key_time(t, k)
			if kt >= pos and anim.method_track_get_name(t, k) == method and (best < 0.0 or kt < best):
				best = kt
	if best < 0.0:
		return -1.0
	# get_playing_speed() = playback_speed × the speed from play()
	return (best - pos) / max(abs(ap.get_playing_speed()), 0.001)


# Orbiting projectiles attached to an enemy (Predator: a Pivot node in the boss, 9 projectiles on one spoke up to 1050 px),
# outside _enemy_projectiles. The Pivot rotates by direction × rotation_speed rad/s (pivot.gd), the projectile extends
# along the pivot's x axis at speed up to actual_target_distance (enemy_projectile_rotating.gd) and does not vanish
# on hit. vel = enemy movement + rotation (ω × radius, y down) + extension; center and omega for the circular path.
# Eel (DLC abyss) in phase 2 adds a pivots node (eel_pivots.gd: Node2D) with the groups BulletsFar and BulletsClose,
# and only inside them 16 Pivots; after the eel dies the groups are freed, the pivots node stays.
func _pivot_projectiles(e, acc: Array) -> void:
	var evel := Vector2.ZERO
	var iid: int = e.get_instance_id()
	if prev_pos.has(iid):
		evel = (e.global_position - prev_pos[iid]) * Engine.iterations_per_second
	var spd: float = RunData.current_run_accessibility_settings.speed
	var pivots: Array = e.get_children()
	if "pivots" in e and e.pivots != null and is_instance_valid(e.pivots):
		for grp in e.pivots.get_children():
			if is_instance_valid(grp) and not grp.is_queued_for_deletion():
				pivots.append_array(grp.get_children())
	for pv in pivots:
		if not (pv is Pivot) or not is_instance_valid(pv):
			continue
		var omega: float = pv.direction * pv.rotation_speed * spd
		var c: Vector2 = pv.global_position
		for n in pv.get_children():
			if not (n is EnemyProjectileRotating) or not n.visible:
				continue
			var hb = n.get_node_or_null("Hitbox")
			if hb and "active" in hb and not hb.active:
				continue
			var rel: Vector2 = n.global_position - c
			var v: Vector2 = evel + Vector2(-rel.y, rel.x) * omega
			var grow := 0.0
			if n.position.x < n.actual_target_distance:
				grow = n.speed * spd
				v += Vector2(cos(pv.global_rotation), sin(pv.global_rotation)) * grow
			var p := {"pos": _r(n.global_position), "vel": _r(v), "r": _radius(n, "Hitbox/Collision"), "rotating": true,
				"center": _r(c), "center_vel": _r(evel), "omega": stepify(omega, 0.001), "angle": stepify(pv.global_rotation, 0.001), "orbit_r": stepify(rel.length(), 0.1),
				"orbit_max": n.actual_target_distance, "grow": grow, "owner": iid}
			if hb and "damage" in hb:
				p["dmg"] = hb.damage
			acc.append(p)


func _block_evolution(cs) -> void:
	if not "_effect_behaviors" in cs or _arg("no-evolution", "0") != "1":
		return
	for c in cs._effect_behaviors.get_children():
		if c.get_script() and c.get_script().resource_path.ends_with("evolution_scene_effect_behavior.gd") and c != evo_blocked:
			if c._entity_spawner_ref.is_connected("enemy_respawned", c, "_on_EntitySpawner_enemy_respawned"):
				c._entity_spawner_ref.disconnect("enemy_respawned", c, "_on_EntitySpawner_enemy_respawned")
				print("BRIDGE evolution blocked")
			evo_blocked = c


func _move_state(cs, player) -> Dictionary:
	_block_evolution(cs)
	if coop and bots.size() > 1 and not no_shared:
		var st := _move_state_build(cs, player, _shared_ph(cs))
		if check_shared:
			var t0 := OS.get_ticks_usec()
			check_ref = to_json(_move_state_build(cs, player, _shared_parts(cs)))
			if prof_on:
				_pa("check", t0)
		splice = true
		return st
	return _move_state_build(cs, player, _shared_parts(cs))


# Shared-part placeholders; the part's JSON is computed once per (physics frame, prev_gen).
func _shared_ph(cs) -> Dictionary:
	var pf := Engine.get_physics_frames()
	if pf != sh_frame or prev_gen != sh_gen:
		var t0 := OS.get_ticks_usec() if prof_on else 0
		# --bridge-json-thread: the state of the previous build must go out before the new shared part is created
		_jt_flush()
		var parts := _shared_parts(cs)
		var tj := OS.get_ticks_usec() if prof_on else 0
		sh_json = {}
		sh_ph = {}
		for k in parts:
			sh_ph[k] = "@@BPS_%s@@" % k
		if _jt_on():
			var th := Thread.new()
			jt_done = false
			th.start(self, "_jt_ser", parts)
			set_meta("bp_jt", th)
		else:
			for k in parts:
				sh_json["\"@@BPS_%s@@\"" % k] = to_json(parts[k])
		if prof_on:
			_pa("sh_json", tj)
		sh_frame = pf
		sh_gen = prev_gen
		if prof_on:
			_pa("shared", t0)
			prof["shared_n"] = prof.get("shared_n", 0) + 1
	return sh_ph


# The player-independent part of the state: keys in state order; structures and puddles only when they are in the state.
func _shared_parts(cs) -> Dictionary:
	var tp := OS.get_ticks_usec() if prof_on else 0
	var enemies := []
	var cache := _arg("enemy-cache", "0") == "1"
	var nf := _net_f(cs) if cache else 0
	for e in _units(cs):
		if is_instance_valid(e) and not e.dead:
			if nf > 0:
				var ed := _enemy_net(e, nf in NET_F_EXT)
				if check_fast:
					_fc("enemy_net", _net_same(e, ed, nf in NET_F_EXT))
				enemies.append(ed)
			else:
				enemies.append(_enemy(e))
	if prof_on:
		_pa("sh_en", tp)
		tp = OS.get_ticks_usec()
	var eproj := []
	_projectiles(cs._enemy_projectiles, eproj)
	for e in _units(cs):
		if is_instance_valid(e) and not e.dead:
			if not cache or _has_pivots(e):
				_pivot_projectiles(e, eproj)
			elif check_fast:
				var missed := []
				_pivot_projectiles(e, missed)
				_fc("no_pivots", missed.empty())
	if prof_on:
		_pa("sh_pr", tp)
		tp = OS.get_ticks_usec()
	var mats := []
	for m in cs._materials_container.get_children():
		if m.visible:
			mats.append([stepify(m.global_position.x, 0.1), stepify(m.global_position.y, 0.1), m.value if "value" in m else 1])
	if prof_on:
		_pa("sh_mat", tp)
		prof["sh_mat_n"] = prof.get("sh_mat_n", 0) + mats.size()
		tp = OS.get_ticks_usec()
	var cons := []
	for c in cs._consumables:
		if is_instance_valid(c) and c.visible:
			cons.append({"pos": _r(c.global_position), "type": c.consumable_data.my_id if c.consumable_data else ""})
	var births := []
	# births stays a list of positions (the heuristic counts them as threats); births_info adds the kind and time.
	# entity_birth.gd: a 60-frame countdown; an ordinary enemy (EntityType.ENEMY) that would be born on the player
	# moves to a random place and counts down again. Trees (neutral), structures and pets are born the same way.
	var births_info := []
	var kinds := {EntityType.ENEMY: "enemy", EntityType.BOSS: "boss", EntityType.NEUTRAL: "tree",
		EntityType.STRUCTURE: "structure", EntityType.PET: "pet"}
	for b in cs._births_container.get_children():
		if b.visible:
			births.append(_r(b.global_position))
			var bi := {"pos": _r(b.global_position), "kind": kinds.get(b.type, str(b.type)),
				"t_left": stepify(max(b._current_time_before_spawn, 0.0) / 60.0, 0.01)}
			# 1.2.0.1: scene and charm in SpawnRequest (entity_birth.gd request)
			if b.request != null and b.request.scene:
				bi["unit"] = b.request.scene.resource_path.get_file().get_basename()
			if b.request != null and b.request.charmed_by != -1:
				bi["charmed"] = true
			births_info.append(bi)
	# trees (neutral.gd): do not block movement and do not hurt; die after number_of_hits_before_dying hits from the player's
	# weapons, leave materials and always a fruit or a crate (tree_stats.tres, ItemService.get_consumable_to_drop)
	var neutrals := []
	for n in cs._entity_spawner.neutrals:
		if is_instance_valid(n) and not n.dead:
			neutrals.append({"pos": _r(n.global_position), "hp": n.current_stats.health,
				"hits_left": n.number_of_hits_before_dying - n.current_number_of_hits})
	var sh := {"enemies": enemies, "projectiles": eproj, "materials": mats, "consumables": cons, "births": births,
		"births_info": births_info, "neutrals": neutrals}
	# --bridge-structures=1: player structures (entity_spawner.structures, read only). A turret (turret.gd) shoots at the
	# nearest target in [min_range, max_range] (Range = max_range), cd in frames to the shot; a mine (landmine.gd)
	# explodes on body_exited after being stepped on. Without the flag the state is unchanged.
	if _arg("structures", "") == "1":
		var structs := []
		for s in cs._entity_spawner.structures:
			if not is_instance_valid(s) or s.dead:
				continue
			var d := {"id": s.get_instance_id(), "scene": s.filename.get_file().get_basename(),
				"pos": _r(s.global_position), "is_pet": s.is_pet}
			d["kind"] = "landmine" if "pressed_sprite" in s else ("turret" if "_targets_in_range" in s else d["scene"])
			if s.stats != null and "damage" in s.stats:
				d["dmg"] = s.stats.damage
				d["min_range"] = s.stats.min_range
				d["max_range"] = s.stats.max_range
			if "_cooldown" in s:
				d["cd"] = stepify(s._cooldown, 0.1)
				d["cd_max"] = s._get_max_cooldown()
			if d["kind"] == "landmine":
				d["pressed"] = s._sprite.texture == s.pressed_sprite
			structs.append(d)
		sh["structures"] = structs
	# 1.2.0.1 puddles (main._gpe_container, GPESpawner): acid (AcidPuddle, r 40 × scale, damage every tick_interval
	# and dot_duration_after_exit s after leaving), petrol (PetrolPuddle, r 30 × scale, speed_malus), player fire
	# (fire_puddle, hurts enemies). t_left: time to disappearance (LifetimeTimer), -1 for no limit.
	if "_gpe_container" in cs and cs._gpe_container != null:
		var puddles := []
		for g in cs._gpe_container.get_children():
			var kind := ""
			if g is AcidPuddle:
				kind = "acid"
			elif g is PetrolPuddle:
				kind = "petrol"
			elif g is FirePuddle:
				kind = "fire"
			if kind == "" or not g.is_inside_tree() or not g.visible or ("_is_dying" in g and g._is_dying):
				continue
			var cshape = g.get_node_or_null("CollisionShape2D")
			var r := 0.0
			if cshape and cshape.shape is CircleShape2D:
				r = cshape.shape.radius * cshape.global_transform.x.length()
			var pd := {"kind": kind, "pos": _r(g.global_position), "r": stepify(r, 0.1)}
			var lt = null
			if "_lifetime_timer" in g and g._lifetime_timer != null:
				lt = g._lifetime_timer
			pd["t_left"] = stepify(lt.time_left, 0.01) if lt != null and not lt.is_stopped() else -1.0
			if kind == "acid":
				pd["dmg"] = g.get_tick_damage()
				pd["tick"] = g.tick_interval
				pd["dot_after"] = g.dot_duration_after_exit
			elif kind == "petrol":
				pd["speed_malus"] = g.speed_malus
			puddles.append(pd)
		sh["puddles"] = puddles
		# Jungle (wave_data spawn_holes, waves 4/10/16): holes from holes_scene_* (gpe_spawner.gd spawn_holes_full_scene)
		# are a StaticBody2D on layer 128, which the character has in its mask, so they block movement. Capsule: segment a–b and radius r
		# (Godot 3: height without the hemispheres). The key only when there are holes, the state of other waves is unchanged.
		var holes := []
		for g in cs._gpe_container.get_children():
			var hs: Array = [g] if g is Hole else g.get_children()
			for h in hs:
				if not (h is Hole) or not h.is_inside_tree():
					continue
				var hc = h.get_node_or_null("CollisionShape2D")
				if hc == null or not (hc.shape is CapsuleShape2D):
					continue
				var tr: Transform2D = hc.global_transform
				var ax: Vector2 = tr.y * (hc.shape.height * 0.5)
				holes.append({"a": _r(tr.origin - ax), "b": _r(tr.origin + ax),
					"r": stepify(hc.shape.radius * tr.x.length(), 0.1)})
		if not holes.empty():
			sh["holes"] = holes
		if holes.size() != holes_n:
			holes_n = holes.size()
			print("BRIDGE holes wave=", RunData.current_wave, " n=", holes_n, " ", holes)
	return sh


# The player's movement state B; sh: the shared part (_shared_parts or placeholders from _shared_ph).
func _move_state_build(cs, player, sh: Dictionary) -> Dictionary:
	var pdata = RunData.players_data[B]
	# The character's weapons with range after stats (weapon.gd current_stats from WeaponService, with the character's Range).
	# A weapon shoots at the nearest target in [min_range, max_range + 50] from its own position (weapon.gd should_shoot),
	# and weapons orbit the character, so the weapon's pos differs from the character's pos.
	var pweapons := []
	for w in player.current_weapons:
		if is_instance_valid(w):
			pweapons.append({"id": w.weapon_id, "type": "ranged" if w.stats is RangedWeaponStats else "melee",
				"min_range": w.current_stats.min_range, "max_range": w.current_stats.max_range,
				"pos": _r(w.global_position)})
	var vel := Vector2.ZERO
	if "_current_movement" in player:
		vel = player._current_movement.normalized() * player.current_stats.speed
	var st := {"type": "move", "f": frame, "wave": RunData.current_wave, "wf": wave_frame,
		"t_left": stepify(cs._wave_timer.time_left, 0.01),
		"map": [ZoneService.current_zone_min_position.x, ZoneService.current_zone_min_position.y,
			ZoneService.current_zone_max_position.x, ZoneService.current_zone_max_position.y] if "current_zone_min_position" in ZoneService else [],
		"player": {"pos": _r(player.global_position), "vel": _r(vel), "hp": player.current_stats.health,
			"max_hp": player.max_stats.health, "speed": player.current_stats.speed, "armor": player.current_stats.armor,
			"dodge": player.current_stats.dodge, "r": _radius(player, "Hurtbox/Collision"),
			"hurt_pos": _center(player, "Hurtbox/Collision"),
			# player.gd take_damage: after a hit the hurtbox is disabled for get_iframes (0.2–0.4 s); _hit_protection
			# is the number of consecutive hits without damage (an item effect)
			"iframes": 0.0 if player._invincibility_timer.is_stopped() else stepify(player._invincibility_timer.time_left, 0.01),
			"hit_prot": player._hit_protection,
			"pickup_r": _radius(player, "ItemAttractArea/CollisionShape2D"),
			"level": pdata.current_level, "xp": pdata.current_xp, "gold": RunData.get_player_gold(B),
			"weapons": pweapons, "evo": _evo(B)},
		"enemies": sh["enemies"], "projectiles": sh["projectiles"], "materials": sh["materials"],
		"consumables": sh["consumables"], "births": sh["births"], "births_info": sh["births_info"],
		"neutrals": sh["neutrals"]}
	# Wave events (main.gd _ready): elite, horde (run_data.gd elites_spawn, from danger 2), fog (danger 6, one of waves 5–7
	# and two of 11–19, in endless two every 10 waves; run_data.gd init_events_nightmare, fog_viewport). The key only when true,
	# the state on danger 0 is unchanged. fog_vis: the fog_visibility stat (candle, campfire, greek_fire) enlarges the character's light.
	if "_is_elite_wave" in cs and cs._is_elite_wave:
		st["elite_wave"] = true
	if "_is_horde_wave" in cs and cs._is_horde_wave:
		st["horde_wave"] = true
	if "_is_fog_wave" in cs and cs._is_fog_wave:
		st["fog_wave"] = true
		st["fog_vis"] = RunData.get_player_effect(Keys.stat_fog_visibility_hash, B)
	if sh.has("structures"):
		st["structures"] = sh["structures"]
	if sh.has("puddles"):
		st["puddles"] = sh["puddles"]
	if sh.has("holes"):
		# the character's body (Collision, circle 24 shifted by -12 in y) collides with holes
		st["holes"] = sh["holes"]
		st["player"]["body"] = [_center(player, "Collision"), _radius(player, "Collision")]
	# co-op (--bridge-cpu): the other players (humans and other CPUs), index in RunData like the enemies' target; vel like the player's
	# (movement direction × speed, 0 for a dead one). Without the flag the state is unchanged.
	if coop:
		var allies := []
		for i in cs._players.size():
			var p = cs._players[i]
			if i == B or not is_instance_valid(p):
				continue
			var pv := Vector2.ZERO
			if "_current_movement" in p and not p.dead:
				pv = p._current_movement.normalized() * p.current_stats.speed
			var pd: int = CoopService.connected_players[i][0] if i < CoopService.connected_players.size() else -1
			allies.append({"index": i, "pos": _r(p.global_position), "vel": _r(pv), "hp": p.current_stats.health,
				"max_hp": p.max_stats.health, "alive": not p.dead, "is_cpu": pd in CPU_DEVS and not (CPU_DEVS.find(pd) in coop_humans), "evo": _evo(i)})
		st["allies"] = allies
		st["self_index"] = B
	return st


# 1.2.0.1 Primal Dread: player evolution (run_data.gd, team_evolution.gd). v = stat_evolution: > 0 meca side, < 0
# mutant; a meca fruit raises it, a mutant lowers it. side: meca, mutant, dual (dual_evolution: both sides with |v|) or ""
# at v = 0. meca_only / mutant_only lock a side. can_pick_up_consumable: a meca fruit can be eaten at
# v >= -2, a mutant at v <= 2 (EVOLUTION_CAMP_LOCK_THRESHOLD), with dual any.
func _evo(i: int) -> Dictionary:
	var v: float = RunData.get_player_effect(Keys.stat_evolution_hash, i)
	var dual: bool = RunData.is_dual_evolution(i)
	var mo: bool = RunData.is_meca_only(i)
	var uo: bool = RunData.is_mutant_only(i)
	var side := ""
	if dual:
		side = "dual"
	elif mo or (not uo and v > 0):
		side = "meca"
	elif uo or v < 0:
		side = "mutant"
	return {"v": v, "side": side, "meca_only": mo, "mutant_only": uo}


# Inventory for the harness query; in co-op remembered at the end of an interrupted run (last_inv).
func _inv_now() -> Dictionary:
	var d := _inventory()
	if coop:
		last_inv = d
	return d


func _item(it) -> Dictionary:
	var d := {"id": it.my_id, "tier": it.tier, "value": it.value, "category": "weapon" if it is WeaponData else "item",
		"effects": []}
	for ef in it.effects:
		if ef is Effect:
			d["effects"].append([ef.key, ef.value, ef.text_key])
	# item_data.gd: max_nb = limit of copies in the inventory (-1 for no limit), tags = the item's categories
	if it is ItemData:
		d["max_nb"] = it.max_nb
		d["tags"] = it.tags
	if it is WeaponData:
		d["weapon_id"] = it.weapon_id
		d["type"] = "melee" if it.type == 0 else "ranged"
		var sets := []
		# Class bonuses: element i applies to i + 2 weapons of that class, a count beyond the list takes the last one (run_data.gd).
		var bonus := {}
		for s in it.sets:
			sets.append(s.my_id)
			var lv := []
			for b in s.set_bonuses:
				var efs := []
				for ef in b:
					efs.append([ef.key, ef.value])
				lv.append(efs)
			bonus[s.my_id] = lv
		d["sets"] = sets
		d["set_bonuses"] = bonus
		if it.stats:
			d["stats"] = {"damage": it.stats.damage, "cooldown": it.stats.cooldown, "max_range": it.stats.max_range,
				"crit_chance": it.stats.crit_chance, "lifesteal": it.stats.lifesteal}
			d["base"] = _wstats(it.stats)
		# A higher-tier weapon after combining two identical ones (weapon_data.gd:12); the recursion ends at tier IV.
		if is_instance_valid(it.upgrades_into):
			d["next"] = _item(it.upgrades_into)
	# Effects with fields outside [key, value, text_key]: burning, explosion, turrets and mines (StructureEffect), projectiles
	# on hit. "effects" stays in the old format, item_score computes from it.
	var det := []
	for ef in it.effects:
		if ef is Effect:
			det.append(_effect_detail(ef))
	if not det.empty():
		d["effects_detail"] = det
	return d


func _effect_detail(ef) -> Dictionary:
	var e := {"key": ef.key, "value": ef.value, "class": ef.get_script().resource_path.get_file().get_basename()}
	# Effect text from the game (effect.gd get_text, the same as in the item description in the shop), without colors;
	# empty when the game does not describe the effect. ItemExplodingEffect without stats breaks the game's get_args
	# (item_exploding_effect.gd:39, stats.damage on null), so such an effect stays without text.
	if not (ef is ItemExplodingEffect and ef.stats == null):
		var txt = ef.get_text(0, false)
		if typeof(txt) == TYPE_STRING and txt != "":
			e["text"] = txt
	if ef is BurningEffect and ef.burning_data:
		e["burning"] = _burning(ef.burning_data)
	elif ef is ExplodingEffect:
		e["chance"] = ef.chance
		e["scale"] = ef.scale
	elif ef is StructureEffect:
		e["spawn_cooldown"] = ef.spawn_cooldown
		if ef.stats:
			e["stats"] = _wstats(ef.stats)
		# The flamethrower turret's burning sits in the structure's effects (TurretEffect.is_burning).
		var sub := []
		for s in ef.effects:
			if s is Effect:
				sub.append(_effect_detail(s))
		if not sub.empty():
			e["effects"] = sub
	elif ef is ProjectilesOnHitEffect and ef.weapon_stats:
		e["stats"] = _wstats(ef.weapon_stats)
	return e


# scaling_stats in resources are names ("stat_melee_damage"), after WeaponService hashes; in the state always names.
func _scaling(arr) -> Array:
	var out := []
	for s in arr:
		var k = s[0]
		if typeof(k) == TYPE_INT:
			k = Keys.hash_to_string.get(k, str(k))
		out.append([k, s[1]])
	return out


func _burning(b) -> Dictionary:
	return {"chance": b.chance, "damage": b.damage, "duration": b.duration, "spread": b.spread,
		"scaling_stats": _scaling(b.scaling_stats)}


# Base stats of a weapon or structure (WeaponStats), before scaling by character stats.
func _wstats(s) -> Dictionary:
	var w := {"damage": s.damage, "cooldown": s.cooldown, "accuracy": s.accuracy, "crit_chance": s.crit_chance,
		"crit_damage": s.crit_damage, "min_range": s.min_range, "max_range": s.max_range, "knockback": s.knockback,
		"lifesteal": s.lifesteal, "scaling_stats": _scaling(s.scaling_stats),
		"additional_cooldown_every_x_shots": s.additional_cooldown_every_x_shots,
		"additional_cooldown_multiplier": s.additional_cooldown_multiplier,
		# weapon_stats.gd: weapon recoil after a shot (px) and its duration (s)
		"recoil": s.recoil, "recoil_duration": s.recoil_duration}
	if s is RangedWeaponStats:
		w["nb_projectiles"] = s.nb_projectiles
		w["piercing"] = s.piercing
		w["bounce"] = s.bounce
		# ranged_weapon_stats.gd: the fraction of damage lost on each pierce and bounce; can_bounce = whether it bounces
		w["piercing_dmg_reduction"] = s.piercing_dmg_reduction
		w["bounce_dmg_reduction"] = s.bounce_dmg_reduction
		w["can_bounce"] = s.can_bounce
	if s.burning_data and (s.burning_data.chance > 0 or s.burning_data.damage > 0):
		w["burning"] = _burning(s.burning_data)
	return w


func _inventory() -> Dictionary:
	var ws := []
	for w in RunData.get_player_weapons(B):
		var wd := _item(w)
		# weapon_data.gd: damage dealt by this weapon in the last wave (the game's counter from end-of-wave stats)
		wd["dmg_last_wave"] = w.dmg_dealt_last_wave
		wd["sell"] = _sell_value(w)
		if "meca_rank" in w:
			# 1.2.0.1 Primal Dread: a meca upgrade in the shop (item_popup.gd can_meca_upgrade) costs meca_rank + 1
			# parts (dlc_2_data.gd get_meca_upgrade_cost); meca_ok: the weapon can be mechanized (no curse and not a mutant)
			wd["is_meca"] = w.is_meca
			wd["meca_rank"] = w.meca_rank
			wd["meca_cost"] = w.meca_rank + 1
			wd["meca_ok"] = _meca_on() and ItemService.can_weapon_be_mechanized(w)
		ws.append(wd)
	var its := []
	for i in RunData.get_player_items(B):
		its.append(i.my_id)
	var st := {}
	for k in ["stat_max_hp", "stat_hp_regeneration", "stat_lifesteal", "stat_percent_damage", "stat_melee_damage",
			"stat_ranged_damage", "stat_elemental_damage", "stat_attack_speed", "stat_crit_chance", "stat_engineering",
			"stat_range", "stat_armor", "stat_dodge", "stat_speed", "stat_luck", "stat_harvesting"]:
		st[k] = Utils.get_stat(Keys.generate_hash(k), B)
	# hp_start_next_wave: % of max HP at the start of the next wave (main.gd); 100 = no effect, ≤ 0 = start at 1 HP (one Weird Ghost gives 0).
	# lose_hp_per_second: HP lost every second of the wave (player.gd); 0 = no effect.
	# hp_regen_bonus: list of [multiplier, threshold % of max HP], regeneration × (1 + sum of multipliers below the threshold);
	# torture > 0: a regeneration tick every 1 s, heals by that value (player.gd on_health_regen).
	var fx = RunData.get_player_effects(B)
	var mp := 0
	if RunData.has_method("get_player_meca_parts"):
		mp = RunData.get_player_meca_parts(B)
	return {"gold": RunData.get_player_gold(B), "meca_parts": mp, "weapons": ws, "items": its, "stats": st,
		"level": RunData.players_data[B].current_level, "wave": RunData.current_wave,
		"effects": {"hp_start_next_wave": fx[Keys.hp_start_next_wave_hash],
			"lose_hp_per_second": fx[Keys.lose_hp_per_second_hash],
			"hp_regen_bonus": fx[Keys.hp_regen_bonus_hash], "torture": fx[Keys.torture_hash],
			"explosion_size": fx[Keys.explosion_size_hash], "explosion_damage": fx[Keys.explosion_damage_hash],
			"lock_current_weapons": RunData.get_player_effect_bool(Keys.lock_current_weapons_hash, B)},
		# 1.2.0.1: stat_evolution (meca/mutant fruits, Primal Dread items) raises the enemy evolution chance at
		# on respawn (evolution_scene_effect_behavior), stat_curse (Abyssal Terrors) the order of item modifications
		"evolution": {"stat_evolution": RunData.get_player_effect(Keys.stat_evolution_hash, B),
			"stat_curse": RunData.get_player_effect(Keys.stat_curse_hash, B)}}


# Meca upgrade available in this run: the primal_dread DLC is active (item_popup.gd can_meca_upgrade).
func _meca_on() -> bool:
	return "active_update_data" in ProgressData and "primal_dread" in ProgressData.active_update_data and ItemService.get_dlc_data_by_id("primal_dread") != null


# Gold for selling a weapon in the shop, like the button label (item_popup.gd): the weapon's value with the
# specific_items_price multiplier for its id, then ItemService.get_recycling_value with is_weapon.
func _sell_value(w) -> int:
	var base = w.value
	for sp in RunData.get_player_effect(Keys.specific_items_price_hash, B):
		if Keys.hash_to_string[sp[0]] in w.my_id:
			base *= sp[1]
			break
	return ItemService.get_recycling_value(RunData.current_wave, base, 0, true)


func _upgrades(cs) -> void:
	var ui = cs._coop_upgrades_ui if RunData.is_coop_run else cs._upgrades_ui
	if not ui.visible:
		return
	phase = "upgrades"
	var pc = ui._get_player_container(B)
	if pc._button_pressed:
		return
	if pc._upgrades_container.visible:
		var opts := []
		var datas := []
		for u in pc._get_upgrade_uis():
			if u.visible and u.upgrade_data:
				opts.append(_item(u.upgrade_data))
				datas.append(u.upgrade_data)
		if datas.empty():
			return
		if _test_h2kill("upgrade"):
			return
		# Reroll (upgrades_ui_player_container.gd _on_RerollButton_pressed): _reroll_price from
		# ItemService.get_reroll_price (reroll_price_hash discount already in the price), grows with each reroll on this
		# screen after the wave; new options without the previous ones (_old_upgrades). upgrades_left: level-ups of
		# player B waiting after the current one.
		var price: int = pc._reroll_price
		var r := _ask({"type": "upgrade", "options": opts, "reroll_price": price, "level": pc._level,
				"upgrades_left": ui._upgrades_to_process[B].size(), "inv": _inv_now()})
		if r.get("action", "pick") == "reroll":
			if pc._reroll_button.visible and RunData.get_player_gold(B) >= price:
				# the game sets _button_pressed until ButtonDelayTimer ends, then the bridge asks again with the new options
				pc._on_RerollButton_pressed()
				return
			# without gold or with one option (button hidden) the game does not reroll; the bridge takes pick
			print("BRIDGE upgrade reroll refused gold=", RunData.get_player_gold(B), " price=", price,
					" visible=", pc._reroll_button.visible)
		var i := int(clamp(int(r.get("pick", 0)), 0, datas.size() - 1))
		pc._on_choose_button_pressed(datas[i])
	elif pc._items_container.visible and pc._item_data:
		var it = pc._item_data
		var rec: int = ItemService.get_recycling_value(RunData.current_wave, it.value, B, it is WeaponData)
		var r := _ask({"type": "item_box", "item": _item(it), "recycle": rec, "inv": _inv_now()})
		var take: bool = r.get("take", true)
		if take and it is WeaponData and RunData.has_method("can_take_weapon") and not RunData.can_take_weapon(it, B):
			# _on_TakeButton_pressed does nothing for a weapon the player cannot take: the screen would wait forever
			print("BRIDGE item_box weapon cannot be taken: recycle ", it.my_id)
			take = false
		if take:
			if "_meca_effect_choice_selected" in pc and pc.has_method("_needs_meca_effect_choice") \
					and pc._needs_meca_effect_choice() and pc._meca_effect_choice_selected < 0:
				# 1.2.0.1 meca in a crate: without an effect choice _on_TakeButton_pressed sets _button_pressed and returns,
				# and the screen stays blocked; the harness may pass "effect" 0/1, default 0
				pc._meca_effect_choice_selected = int(clamp(int(r.get("effect", 0)), 0, 1))
			pc._on_TakeButton_pressed()
		else:
			pc._on_DiscardButton_pressed()


# --bridge-cpu-test: human h takes the first upgrade and every crate.
func _test_human_upgrade(ui, h: int) -> void:
	var pc = ui._get_player_container(h)
	if pc._button_pressed:
		return
	if pc._upgrades_container.visible:
		for u in pc._get_upgrade_uis():
			if u.visible and u.upgrade_data:
				pc._on_choose_button_pressed(u.upgrade_data)
				return
	elif pc._items_container.visible and pc._item_data:
		pc._on_TakeButton_pressed()


func _in_shop(cs) -> void:
	if cpu_native and coop and not meta_sent:
		# without meta Brobot would price the shop with the default danger and zone (a resumed run, a new Brobot in the shop)
		_cpu_meta()
	if phase != "shop":
		phase = "shop"
		shop_wave = RunData.current_wave
		shop_fail = 0
		if _sa_on():
			bots[cur]["sa_snap"] = _sa_snap()
			bots[cur].erase("sa_w0")
			bots[cur].erase("sa_next")
	# co-op: CPU readiness reported, the shop waits for the human (a second Go would withdraw the readiness)
	if coop and cs._player_pressed_go_button[B]:
		return
	# shop allies: after a "wait" reply the next shop question comes only after SA_WAIT_MS (the key exists only then)
	if coop and bots[cur].get("sa_next", 0) > OS.get_ticks_msec():
		return
	var sic = cs._get_shop_items_container(B)
	if sic._is_delay_active or get_tree().paused:
		return
	if RunData.current_wave == 1 and _test_h2kill("shop"):
		return
	var items := []
	var nodes := []
	for si in sic._shop_items:
		if si != null and si.item_data != null:
			var d := _item(si.item_data)
			d["price"] = si.value
			d["active"] = si.active
			d["locked"] = si.locked
			if si.active and si.item_data is WeaponData:
				d["can_buy"] = sic._can_weapon_be_bought(si)
			if "is_meca" in si.item_data and si.item_data.is_meca:
				# 1.2.0.1 Primal Dread: meca weapon (effect choice on purchase, dismantling for get_dismantle_price)
				d["meca"] = true
				# two stats to choose from on purchase (EffectOption in the offer's effects, shop_item.gd); the buy action's "effect"
				# picks index 0/1 (base_shop.gd change_effect_option_to_modular_effect)
				var opts := []
				for ef in si.item_data.effects:
					if ef.get_script() != null and ef.get_script().resource_path.get_file() == "effect_option.gd":
						opts.append([ef.key, ef.value])
				if opts.size() == 2:
					d["options"] = opts
				if si.has_method("get_dismantle_price"):
					d["dismantle_price"] = si.get_dismantle_price()
			if "is_mutant" in si.item_data and si.item_data.is_mutant:
				d["mutant"] = true
			items.append(d)
			nodes.append(si)
	var sm := {"type": "shop", "items": items, "reroll_price": cs._reroll_price[B], "inv": _inv_now()}
	var mpd = meca_pending.get(B)
	if mpd != null and not is_instance_valid(mpd[0]):
		meca_pending.erase(B)
		mpd = null
	if mpd != null:
		# the second half of the meca action: a preview of the upgraded weapon with two random stats (EffectOption), the harness
		# picks "effect" 0/1 (default 0); like the button in item_popup.gd, then base_shop._on_item_meca_upgrade_selected
		var opts := []
		for ef in mpd[1].effects:
			if ef.get_script() != null and ef.get_script().resource_path.get_file() == "effect_option.gd":
				opts.append([ef.key, ef.value])
		sm["meca_offer"] = {"weapon": mpd[2], "options": opts}
		var rm := _ask(sm)
		var pv = mpd[1]
		var w0 = mpd[0]
		meca_pending.erase(B)
		# DLC2Data.change_effect_option_to_modular_effect (static) through an instance: without the class name from 1.2.0.1
		var up = ItemService.get_dlc_data_by_id("primal_dread").change_effect_option_to_modular_effect(pv, int(clamp(int(rm.get("effect", 0)), 0, 1)))
		var mp0: int = RunData.get_player_meca_parts(B)
		var fix := _arg("meca-focus-fix", "1") != "0"
		var mm := Input.get_mouse_mode()
		var hf := _cpu_shop_call(cs, "_on_item_meca_upgrade_selected", [w0, up, B], "meca")
		print("BRIDGE meca weapon=", w0.my_id, " rank=", up.meca_rank, " parts ", mp0, "->", RunData.get_player_meca_parts(B))
		if cpu_test and _arg("cpu-test-meca-focus", "0") == "1":
			call_deferred("_meca_focus_check", hf, mm, fix)
		return
	if RunData.get_player_effect_bool(Keys.hp_shop_hash, B):
		# Demon: prices in max HP (price like the button label), currency = max HP (run_data.gd get_player_currency), reroll with gold
		sm["hp_shop"] = true
		sm["currency"] = RunData.get_player_currency(B)
	if _sa_on():
		sm["allies"] = _sa_allies(cs)
	var r := _ask(sm)
	var act: String = r.get("action", "go")
	if act == "wait" and _sa_on():
		# the CPU postpones a RISKY purchase until the humans are ready (the policy counts WAIT_MAX); Go stays unpressed
		var now := OS.get_ticks_msec()
		bots[cur]["sa_next"] = now + SA_WAIT_MS
		if not bots[cur].has("sa_w0"):
			bots[cur]["sa_w0"] = now
		return
	if coop and bots[cur].has("sa_w0"):
		_sa_wait_end(cs)
	var slot := int(r.get("slot", -1))
	if shop_fail >= SHOP_FAIL_MAX and act == "buy":
		# the game rejects this purchase (a condition outside the shop state) and the harness picks it again: still no purchase
		print("BRIDGE shop buy refused ", shop_fail, "x slot=", slot, ": go")
		act = "go"
	if act == "buy" and slot >= 0 and slot < nodes.size() and nodes[slot].active:
		var si = nodes[slot]
		if "is_meca" in si.item_data and si.item_data.is_meca and "effect_choice_selected" in si \
				and si.effect_choice_selected < 0:
			# 1.2.0.1 meca weapon: a purchase requires choosing one of two effects (shop_item.gd _on_EffectButtonN_pressed);
			# the harness may pass "effect" 0/1, default 0
			si.effect_choice_selected = int(clamp(int(r.get("effect", 0)), 0, 1))
		sic.on_shop_item_buy_button_pressed(si)
		if si.active and not sic._is_delay_active:
			shop_fail += 1
		else:
			shop_fail = 0
	elif act == "reroll":
		cs._on_RerollButton_pressed(B)
	elif act == "lock" and slot >= 0 and slot < nodes.size():
		nodes[slot].change_lock_status(not nodes[slot].locked)
	elif act == "combine":
		# Combine button in the shop (base_shop.gd _on_item_combine_button_pressed): two copies of the same weapon
		# and tier give a tier +1 weapon and free a slot. "weapon" = index in inv.weapons (RunData order).
		# Without a pair (can_combine false) or with lock_current_weapons the action does nothing and the shop asks again.
		var ws: Array = RunData.get_player_weapons(B)
		var k := int(r.get("weapon", -1))
		if k >= 0 and k < ws.size() and RunData.can_combine(ws[k], B) \
				and not RunData.get_player_effect_bool(Keys.lock_current_weapons_hash, B):
			var _hf := _cpu_shop_call(cs, "_combine_weapon", [ws[k], B, false], "combine")
		else:
			print("BRIDGE combine odrzucone weapon=", k)
	elif act == "meca":
		# Meca upgrade of weapon inv.weapons[k] for meca_cost parts (item_popup.gd _on_UpgradeButton_pressed:
		# dlc_data.meca_item). The preview rolls two stats; the choice goes in the next shop query (meca_offer).
		var ws: Array = RunData.get_player_weapons(B)
		var k := int(r.get("weapon", -1))
		var dd = ItemService.get_dlc_data_by_id("primal_dread") if _meca_on() else null
		if dd != null and k >= 0 and k < ws.size() and ItemService.can_weapon_be_mechanized(ws[k]) and RunData.get_player_meca_parts(B) >= dd.get_meca_upgrade_cost(ws[k]):
			meca_pending[B] = [ws[k], dd.meca_item(ws[k], B), k]
		else:
			print("BRIDGE meca odrzucone weapon=", k)
	elif act == "discard":
		# Selling a weapon in the shop (recycle button, shop.gd/base_shop.gd _on_item_discard_button_pressed): removes
		# the weapon, adds the gold inv.weapons[k].sell and frees the slot. With lock_current_weapons the game hides the button
		# and the bridge rejects the action; the shop asks again.
		var ws: Array = RunData.get_player_weapons(B)
		var k := int(r.get("weapon", -1))
		if k >= 0 and k < ws.size() and not RunData.get_player_effect_bool(Keys.lock_current_weapons_hash, B):
			cs._on_item_discard_button_pressed(ws[k], B)
		else:
			print("BRIDGE discard odrzucone weapon=", k)
	elif _arg("endless", "") == "1" and RunData.should_show_endless_button() and coop:
		# co-op shop: the endless toggle on player 0 (coop_shop_player_container.gd _on_EndlessButton_toggled), then Go
		RunData.is_endless_run = true
		print("BRIDGE endless coop wave=", RunData.current_wave)
		phase = "leaving_shop"
		cs._on_GoButton_pressed(B)
	elif _arg("endless", "") == "1" and RunData.should_show_endless_button():
		# --bridge-endless=1: the endless button in the shop after wave 19 (shop.gd), then waves without the cap of 20
		phase = "leaving_shop"
		print("BRIDGE endless wave=", RunData.current_wave)
		cs._on_EndlessButton_pressed()
	else:
		phase = "leaving_shop"
		cs._on_GoButton_pressed(B)


# --bridge-shop-allies=1|0 (co-op in the shop): the CPU shop message gets "allies" (the other players: readiness, HP
# at the start of the next wave, Weird Ghost and Blood Donation effects, purchases in this shop), and the policy may
# answer "wait". On by default in the native game (the CPU player started by the bridge, without
# --bridge-coop-series), off in series: message and run unchanged.
const SA_WAIT_MS := 500


func _sa_on() -> bool:
	return coop and _arg("shop-allies", "1" if cpu_native and not series else "0") == "1"


# Item and weapon ids of every player (snapshot when the CPU enters the shop; the difference gives "bought").
func _sa_snap() -> Dictionary:
	var s := {}
	for i in RunData.get_player_count():
		var ids := []
		for it in RunData.get_player_items(i):
			ids.append(it.my_id)
		for w in RunData.get_player_weapons(i):
			ids.append(w.my_id)
		s[i] = ids
	return s


# hp: the player's HP at the start of the next wave (main.gd: hp_start_next_wave % of max HP, ≤ 0 gives 1 HP); max_hp
# from the stat (the shop has no player node). ready: the player pressed Go. bought: ids bought (or taken from crates)
# since entering the shop.
func _sa_allies(cs) -> Array:
	var snap: Dictionary = bots[cur].get("sa_snap", {})
	var now := _sa_snap()
	var out := []
	for i in RunData.get_player_count():
		if i == B:
			continue
		var fx = RunData.get_player_effects(i)
		var mx := int(max(1, Utils.get_stat(Keys.generate_hash("stat_max_hp"), i)))
		var hs = fx[Keys.hp_start_next_wave_hash]
		var left: Array = snap.get(i, []).duplicate()
		var bought := []
		for x in now[i]:
			var j := left.find(x)
			if j >= 0:
				left.remove(j)
			else:
				bought.append(x)
		out.append({"index": i, "cpu": not i in _humans(), "ready": bool(cs._player_pressed_go_button[i]),
			"hp": 1 if hs <= 0 else int(max(1, mx * hs / 100)), "max_hp": mx, "hp_start_next_wave": hs,
			"lose_hp_per_second": fx[Keys.lose_hp_per_second_hash], "bought": bought})
	return out


# End of the CPU wait (first action other than wait): the time goes to the log.
func _sa_wait_end(cs) -> void:
	var sec := (OS.get_ticks_msec() - int(bots[cur]["sa_w0"])) / 1000.0
	bots[cur].erase("sa_w0")
	var ready := true
	for i in _humans():
		if i != B and not cs._player_pressed_go_button[i]:
			ready = false
	var end := "ready" if ready else "timeout"
	print("BRIDGE shop wait dev=", dev, " wave=", RunData.current_wave, " s=", sec, " end=", end)


# aborted (co-op): the run interrupted by exiting to the menu, restarting from pause or closing the game; the wave in progress goes to
# waves with "partial" and hp_end from the last frame.
func _finish(cs, died: bool, aborted: bool = false) -> void:
	if phase == "done":
		return
	if prof_on:
		_prof_flush(RunData.current_wave)
	if check_shared:
		print("BRIDGE check-shared dev=", dev, " n=", check_n, " bad=", check_bad)
	if check_fast:
		print("BRIDGE check-fast dev=", dev, " ", fast_chk)
	if check_hui:
		print("BRIDGE check-hui dev=", dev, " nodes=", hui_nodes.size(), " ", hui_chk)
	if "aud" in fast_base:
		print("BRIDGE fast-base aud=", aud_n)
	# interrupted run: the player's data from RunData is not read (after leaving the pause to the title screen there is a segfault in test
	# 1.11, after a restart RunData is already zeroed); inventory from the harness's last query
	var live: bool = not aborted
	var end_wave: int = RunData.current_wave
	if aborted:
		# CPU deaths stay in waves (death_wf); an interrupted run is not a death
		died = false
		if phase == "wave" and not wave_stats.empty() and not wave_stats.get("skip", false):
			wave_stats["frames"] = wave_frame
			wave_stats["hp_end"] = last_hp
			wave_stats["tracked"] = _tracked() if live else {}
			wave_stats["partial"] = true
			waves.append(wave_stats.duplicate())
		# RunData after a restart from pause already has wave 1: the interruption wave from waves
		if not waves.empty():
			end_wave = waves.back()["wave"]
	elif coop:
		# co-op: a CPU is dead if it died and did not come back (dead_wave); its run ends at the death wave, also when
		# the humans kept playing (then the death wave already has an entry in waves, and later waves have no entries)
		died = dead_wave > 0
		if died:
			end_wave = dead_wave
	if died and phase == "wave" and not wave_stats.get("skip", false):
		wave_stats["frames"] = wave_stats.get("death_wf", wave_frame)
		wave_stats["hp_end"] = 0
		wave_stats["tracked"] = _tracked()
		waves.append(wave_stats.duplicate())
	var msg := {"type": "end", "f": frame, "dead": died, "won": RunData.run_won, "wave": end_wave,
		"waves": waves, "weapon": weapon_id, "inv": _inventory() if live else last_inv, "last_hit": last_hit,
		"events": _events() if live else {}}
	if aborted:
		msg["aborted"] = true
		msg["won"] = false
	if _q_pending():
		var _q := _q_recv()
	_send(msg)
	print("BRIDGE done dev=", dev, " frame=", frame, " dead=", died, " wave=", end_wave, " won=", msg["won"],
		" aborted=", aborted)
	if coop:
		dead_wave = 0
		wave_stats = {}
		# the game stays on; the CPU player leaves, and for the next run it is joined anew (new harness)
		print("BRIDGE cpu ask_us ", to_json(_pctl(ask_us)))
		_set_move(0)
		tcp.disconnect_from_host()
		# the CPU stays in bots (removing it at the end screen left RunData with 2 players and the character selection lost
		# the focus emulator); at character selection the bridge puts it back and connects it to a new Brobot.exe.
		_cpu_proc_release()
		B = -1
		phase = "ended"
		waves = []
		frame = 0
		meta_sent = false
		ask_us = []
		return
	phase = "done"
	if trace_on:
		trace.close()
	if hit_log_on:
		hit_log.close()
	_set_move(0)
	get_tree().quit()


# Time of the movement _ask in CPU mode (µs): median, p90, p99, maximum.
func _pctl(a: Array) -> Dictionary:
	if a.empty():
		return {"n": 0}
	var s := a.duplicate()
	s.sort()
	return {"n": s.size(), "p50": s[s.size() / 2], "p90": s[int(s.size() * 0.9)], "p99": s[int(s.size() * 0.99)], "max": s[-1]}


# Game counters from RunData.tracked_item_effects[0] (cumulative from the start of the run, nonzero): damage dealt by
# pets and items (bonk_dog, ratzilla, alien_eyes, turrets, mines...) and other effects tracked by the game
# (add_tracked_value). Read only, written to wave_stats at the end of the wave.
func _tracked() -> Dictionary:
	var out := {}
	var te: Dictionary = RunData.tracked_item_effects[B]
	for k in te:
		var v = te[k]
		var name = Keys.hash_to_string.get(k, str(k)) if k is int else str(k)
		if v is Array:
			var nz := false
			for x in v:
				if x != 0:
					nz = true
			if nz:
				out[name] = v.duplicate()
		elif v != 0:
			out[name] = v
	return out


# my_id of player k's weapon (the weapons field in meta: starting weapons when there are several choices).
func _weapon_ids(k: int) -> Array:
	var wl := []
	for w in RunData.get_player_weapons(k):
		wl.append(w.my_id)
	return wl


# Helper appearance (user 8.11, fix 10.11): a normal character, with a small terminal in the game's pixel style over the eyes
# (outline like in the game, light casing, dark screen, green prompt sign ">" with a blinking cursor, an LED in the CPU color),
# drawn in _draw (without game assets). Position and width from the character's eyes overlay (ItemAppearanceData EYES, a 150×150
# texture with its center in Animation): in a wave the node is on the CPU player's Animation, on a flip (player.gd update_animation
# flips the sprites' scale.x around the Animation center) the terminal's center moves x → −x, while the drawing itself stays
# unflipped (a readable ">_"). Character selection: the CPU slot panel (%Character, the same scale). Shop, upgrades, results: the
# character icon (96×96, the portrait in a different scale): the eyes moved from the body to the icon via the head rectangle (the potato.png body
# and head overlays) and the rectangle of the icon's opaque pixels. The "CPU n" label in the slot has the same color.
const CPU_COLORS := [Color(0.25, 0.9, 1.0), Color(1.0, 0.6, 0.15), Color(0.7, 1.0, 0.25)]
const EYES_DEFAULT := Rect2(-18, -10, 36, 16)
const HEAD_POS := [2, 3, 4, 5, 6, 7, 8, 14]  # TOP_LEFT, TOP_RIGHT, HAT, FOREHEAD, EYES, NOSE, MOUTH, SKIN
var _used_cache := {}
var _eye_cache := {}


class CpuMark extends Node2D:
	var col := Color.white
	var eye := Rect2(-18, -10, 36, 16)  # eyes in the parent's coordinates (parent unit), without a flip
	var base := Vector2.ZERO
	var body = null  # Body sprite: the sign of scale.x tells whether the character is flipped
	var t := 0.0
	var blink := true
	var dk := 1.0  # scale of the drawing itself (the portrait in the shop), the center stays on the eyes
	var dbg_head = null  # smoke test (screenshots): head center in wave-sprite pixels, red cross; sign center pink cross
	var fx_last := 1.0
	var unit = null  # player in a wave: after death (player.gd die frees the overlays, the body stays) the sign disappears
	var bs := 1.0  # sign scale relative to the body sprite (with body: scale = bs × sprite scale)
	# RL look: look "term" = the Helper's terminal; to choose from "eyes" (two red glowing eyes with a glow, lighting up at
	# the wave start and pulsing), "cyborg" (eyes as in eyes, a metal plate around one eye and an antenna), "skull"
	# (chrome robot skull on the face with eyes as in eyes) and "skull_lo" (skull with a trimmed glow, the default for RL).
	# head_dy: top of the head rectangle relative to the eye center (wave-sprite pixels, negative).
	var look := "term"
	var head_dy := -34.0
	var blobs := []  # the character's eye blobs (Rect2 in wave-sprite pixels relative to the sign center, without the flip)
	var axis_dx := 0.0  # the body's symmetry axis (center of the potato.png outline) relative to the sign center, without the flip
	var body_hw := 0.0  # half the width of the visible body (potato.png outline without the 8 px outline and shadow); 0: no limit
	var fit := "cover"  # skull width: cover (covers the character's eyes) or body (inside the body outline)
	var sk := 1.0  # RL skull scale around the skull centre (--bridge-rl-skull-scale)

	func _process(d: float) -> void:
		t += d
		if unit != null:
			var gone: bool = not is_instance_valid(unit) or unit.dead
			if visible == gone:
				visible = not gone
			if gone:
				return
		var fx := 1.0
		var c := eye.position + eye.size / 2.0
		if body != null and is_instance_valid(body):
			# player animations (player.tscn landing, landing_swim at the wave start, won after a win, dance) move
			# Animation/Sprite: position (fall from (-265, -725), fly-off to y -823), scale, rotation, modulate; the sign sits on
			# Animation, so it takes these values from the body sprite (without the flip sign in scale.x)
			fx = -1.0 if body.scale.x < 0 else 1.0
			var ss := Vector2(abs(body.scale.x), body.scale.y) * bs
			scale = ss
			rotation = body.rotation
			if visible != body.visible:
				visible = body.visible
			modulate.a = body.modulate.a * body.self_modulate.a
			position = base + body.position + (Vector2(c.x * fx, c.y) * ss).rotated(body.rotation)
		else:
			position = base + Vector2(c.x * fx, c.y) * scale.y
		var b := fmod(t, 1.0) < 0.6
		if b != blink or fx != fx_last or look in ["eyes", "cyborg", "skull", "skull_lo"]:
			blink = b
			fx_last = fx
			update()

	func _draw() -> void:
		if look == "eyes":
			_draw_eyes()
		elif look == "cyborg":
			_draw_cyborg()
		elif look == "skull" or look == "skull_lo":
			_draw_skull(0.4 if look == "skull_lo" else 1.0)
		else:
			_draw_term()
		if dbg_head != null:
			var c := eye.position + eye.size / 2.0
			var hl := Vector2((dbg_head.x - c.x) * fx_last, dbg_head.y - c.y)
			draw_rect(Rect2(hl - Vector2(8, 0.5), Vector2(16, 1)), Color(1, 0.1, 0.1))
			draw_rect(Rect2(hl - Vector2(0.5, 8), Vector2(1, 16)), Color(1, 0.1, 0.1))
			draw_rect(Rect2(Vector2(-6, -0.5), Vector2(12, 1)), Color(1, 0.3, 1))
			draw_rect(Rect2(Vector2(-0.5, -6), Vector2(1, 12)), Color(1, 0.3, 1))

	# disc of p pixels (the game's style): the p-grid squares whose center lies within r of c; top: upper half only
	func _pdisc(c: Vector2, r: float, p: float, color: Color, top := false) -> void:
		var n := int(ceil(r / p))
		for iy in range(-n, 1 if top else n):
			for ix in range(-n, n):
				var q := Vector2(ix + 0.5, iy + 0.5) * p
				if q.length() <= r:
					draw_rect(Rect2(c + Vector2(ix, iy) * p, Vector2(p, p)), color)

	# RL eye brightness: lights up at the wave start (the node is created with the wave; 0.35–1.2 s flicker and brighten),
	# then pulses 0.75–1.0 (about 0.8 Hz), a short scan flash every 5 s (glow 1.6x)
	func _eye_k() -> Array:
		if t < 0.35:
			return [0.0, 1.0]
		if t < 1.2:
			var on: bool = (t < 0.5 or t > 0.62) and (t < 0.75 or t > 0.85)
			return [(t - 0.35) / 0.85 if on else 0.08, 1.0]
		return [0.75 + 0.25 * sin(t * 5.0), 1.6 if fmod(t, 5.0) < 0.3 else 1.0]

	# eye of radius r (socket; pupil 0.65 r): two round glow layers (translucent red), dark socket, red pupil,
	# hot highlight
	func _draw_eye(ec: Vector2, r: float, p: float, k: float, g: float, gl := 1.0) -> void:
		if gl >= 1.0:
			_pdisc(ec, r + p * 3.5, p, Color(1.0, 0.05, 0.02, 0.18 * k * g))
			_pdisc(ec, r + p * 1.5, p, Color(1.0, 0.08, 0.03, 0.35 * k * g))
		else:
			_pdisc(ec, r + p, p, Color(1.0, 0.08, 0.03, 0.35 * gl * k * g))
		_pdisc(ec, r, p, Color(0.07, 0.06, 0.08))
		_pdisc(ec, max(p * 1.5, r * 0.65), p, Color(0.3, 0.02, 0.02).linear_interpolate(Color(1.0, 0.12, 0.05), k))
		if k > 0.7:
			draw_rect(Rect2(ec - Vector2(p, p), Vector2(p, p)), Color(1.0, 0.75, 0.55))

	# RL eyes: [center, radius] for every eye blob of the character (blobs: eye pixel rectangles relative to the sign
	# center, without the flip; the character's eyes are fully covered, also when flipped), radius = half the longer
	# side of the blob + 1 pixel; without blobs (character without an eyes overlay) two eyes at ±10 px
	func _eye_list(p: float) -> Array:
		var out := []
		for b in blobs:
			var bc: Vector2 = b.position + b.size / 2.0
			var r: float = clamp(max(b.size.x, b.size.y) / 2.0 + p, p * 3, p * 7) * dk
			out.append([Vector2(round(bc.x * fx_last * dk / p) * p, round(bc.y * dk / p) * p), r])
		if out.empty():
			for s in [-1.0, 1.0]:
				out.append([Vector2(s * round(10.0 * dk / p) * p, 0), p * 3.2])
		return out

	# 1: red glowing eyes only, over the character's eyes
	func _draw_eyes() -> void:
		var p: float = 2.0 * dk
		var kg := _eye_k()
		for e in _eye_list(p):
			_draw_eye(e[0], e[1], p, kg[0], kg[1])

	# 2: eyes as in 1, a metal plate around the eye on the flip side (exposed frame: rivets, ragged inner edge), an
	# antenna with a red ball pulsing with the eyes on the other side of the head
	func _draw_cyborg() -> void:
		var ink := Color(0.07, 0.06, 0.08)
		var p: float = 2.0 * dk
		var s: float = fx_last
		var kg := _eye_k()
		var el := _eye_list(p)
		# plate eye: the one furthest towards the flip side
		var pe = el[0]
		for e in el:
			if e[0].x * s > pe[0].x * s:
				pe = e
		var hr: float = pe[1] + p * 2
		var x0: float = pe[0].x - hr if s > 0 else pe[0].x - hr - p * 2
		var pr := Rect2(Vector2(x0, pe[0].y - hr), Vector2(hr * 2 + p * 2, hr * 2))
		draw_rect(pr.grow(p), ink)
		draw_rect(pr, Color(0.62, 0.64, 0.7))
		draw_rect(Rect2(pr.position, Vector2(pr.size.x, p)), Color(0.84, 0.86, 0.9))
		draw_rect(Rect2(Vector2(pr.position.x, pr.end.y - p), Vector2(pr.size.x, p)), Color(0.42, 0.44, 0.5))
		var xin: float = pr.position.x if s > 0 else pr.end.x - p
		var xout: float = pr.end.x - p * 2 if s > 0 else pr.position.x + p
		for j in int(pr.size.y / (p * 2)):
			draw_rect(Rect2(Vector2(xin + (p if j % 2 == 0 else 0.0) * s, pr.position.y + j * 2 * p), Vector2(p, p * 2)), ink)
		for y in [pr.position.y + p * 1.5, pr.end.y - p * 2.5]:
			draw_rect(Rect2(Vector2(xout, y), Vector2(p, p)), Color(0.3, 0.31, 0.35))
		for e in el:
			_draw_eye(e[0], e[1], p, kg[0], kg[1])
		var ax: float = -round(10.0 * dk / p) * p * s
		var top: float = head_dy + 4.0 * dk
		var bc := Vector2(ax, top - 18.0 * dk)
		draw_rect(Rect2(Vector2(ax - p * 1.5, bc.y), Vector2(p * 3, top - bc.y)), ink)
		draw_rect(Rect2(Vector2(ax - p * 0.5, bc.y), Vector2(p, top - bc.y - p)), Color(0.6, 0.62, 0.66))
		_pdisc(bc, p * 3.75, p, ink)
		_pdisc(bc, p * 2.75, p, Color(0.3, 0.02, 0.02).linear_interpolate(Color(1.0, 0.12, 0.05), kg[0]))
		if kg[0] > 0.7:
			draw_rect(Rect2(bc - Vector2(p, p), Vector2(p, p)), Color(1.0, 0.75, 0.55))

	# 3: chrome robot skull on the face (a mask from above the eyes to the jaw): chrome bands from light at the top to
	# dark at the bottom, cheekbone shadows, nasal hole, a row of teeth; sockets and red eyes as in 1 over the
	# character's eyes; a chrome glint sweeps across diagonally every 3 s
	func _draw_skull(gl := 1.0) -> void:
		var ink := Color(0.07, 0.06, 0.08)
		var p: float = 2.0 * dk
		var kg := _eye_k()
		# skull center horizontally on the body's symmetry axis (axis_dx: center of the potato.png outline relative to the
		# sign center; computed from the eye blobs it sat off to the side), flipped with the character; eyes symmetric at
		# the mean distance of the eye blobs from the axis; width such that the character's eye blobs are covered
		var s: float = fx_last
		var cx: float = round(axis_dx * s * dk / p) * p
		var ext := 18.0
		var d := 10.0
		var ey := 0.0
		var yt := -8.0
		var yb := 8.0
		if not blobs.empty():
			ext = 0.0
			d = 0.0
			ey = 0.0
			yt = 1e9
			yb = -1e9
			for b in blobs:
				d += abs(b.position.x + b.size.x / 2.0 - axis_dx)
				ey += b.position.y + b.size.y / 2.0
				ext = max(ext, max(abs(b.position.x - axis_dx), abs(b.end.x - axis_dx)))
				yt = min(yt, b.position.y)
				yb = max(yb, b.end.y)
			d /= blobs.size()
			ey /= blobs.size()
		var dd: float = round(max(d, 9.0) * dk / p) * p
		var eyc: float = round(ey * dk / p) * p
		var hw: float = ceil(max(max(ext * dk + p * 2, 15.0 * dk), dd + p * 6) / p) * p
		# fit body (the default): skull with its outline (1.5 pixels) inside the body outline, the character's eyes may stick out
		if fit == "body" and body_hw > 0:
			hw = min(hw, max(dd + p * 4, floor((body_hw * dk - p * 1.5 - 1.0) / p) * p))
		# fit face: about 40 px with the outline in the middle of the face, eyes closer to the axis, smaller sockets and a
		# lower jaw; the character's eyes then stick out at the sides
		var ring: float = p * 4.2
		var er: float = p * 3.0
		var mo: float = 18.0
		if fit == "face":
			hw = 17.0 * dk
			dd = min(dd, max(p * 3, floor((hw - p * 3.8) / p) * p))
			ring = p * 3.6
			er = p * 2.6
			mo = 15.0
		var el := [[Vector2(cx - dd, eyc), ring], [Vector2(cx + dd, eyc), ring]]
		var top: float = round((min(yt * dk, eyc - p * 5) - p * 3) / p) * p
		var y1: float = max(yb * dk, eyc + p * 5)
		var bot: float = round((y1 + mo * dk) / p) * p
		# scale sk: the whole drawing around the skull centre (body axis, half height), so the skull stays in the same
		# place on the potato; one drawing pixel is then p × sk
		if sk != 1.0:
			var sc := Vector2(cx, (top + bot) / 2.0)
			draw_set_transform(sc * (1.0 - sk), 0.0, Vector2(sk, sk))
		var rows := int((bot - top) / p)
		# outline and chrome by rows: rounded corners (2 rows at the top, 3 narrower at the bottom), jaw narrower than the skull
		for pass_i in 2:
			for j in rows:
				var inset := 0.0
				if j == 0:
					inset = p * 3
				elif j == 1:
					inset = p
				elif j >= rows - 6:
					inset = p * (2 + (j - (rows - 6)) / 2)
				var y: float = top + j * p
				var f: float = float(j) / max(rows - 1, 1)
				var c := Color(0.9, 0.92, 0.96).linear_interpolate(Color(0.62, 0.66, 0.74), clamp(f * 1.6, 0.0, 1.0))
				if f > 0.62:
					c = Color(0.55, 0.58, 0.66).linear_interpolate(Color(0.4, 0.43, 0.5), (f - 0.62) / 0.38)
				if pass_i == 0:
					draw_rect(Rect2(Vector2(cx - hw + inset - p * 1.5, y - (p * 1.5 if j == 0 else 0.0)), Vector2((hw - inset) * 2 + p * 3, p * (2.5 if j == 0 or j == rows - 1 else 1))), ink)
				else:
					draw_rect(Rect2(Vector2(cx - hw + inset, y), Vector2((hw - inset) * 2, p)), c)
		# cheekbones: a dark band under each eye
		for e in el:
			draw_rect(Rect2(Vector2(e[0].x - e[1], e[0].y + e[1] + p), Vector2(e[1] * 2, p)), Color(0.36, 0.38, 0.45))
		# nasal hole (inverted triangle) between the eyes below the eye line
		var ny: float = round((y1 + p * 2) / p) * p
		for j in 3:
			draw_rect(Rect2(Vector2(cx - p * (1.5 - j * 0.5), ny + j * p), Vector2(p * (3 - j), p)), ink)
		# teeth: a dark slot with light teeth every 2 pixels
		var ty: float = bot - p * 5
		var tw: float = hw - p * 4
		draw_rect(Rect2(Vector2(cx - tw - p, ty - p), Vector2(tw * 2 + p * 2, p * 4)), ink)
		var xx: float = cx - tw
		while xx < cx + tw - p * 0.5:
			draw_rect(Rect2(Vector2(xx, ty), Vector2(p, p * 2)), Color(0.86, 0.88, 0.92))
			xx += p * 2
		# glint: a light diagonal stripe at the top left (fixed) and a sweep every 3 s
		draw_rect(Rect2(Vector2(cx - hw + p * 3, top + p * 2), Vector2(p * 3, p)), Color(1, 1, 1))
		draw_rect(Rect2(Vector2(cx - hw + p * 2, top + p * 3), Vector2(p * 2, p)), Color(1, 1, 1, 0.8))
		var ph: float = fmod(t, 3.0)
		if ph < 0.6:
			var gx: float = cx - hw + (ph / 0.6) * (hw * 2 + p * 8) - p * 4
			for j in rows - 6:
				var x: float = round((gx - j * p * 0.5) / p) * p
				if x > cx - hw + p and x < cx + hw - p * 2:
					draw_rect(Rect2(Vector2(x, top + j * p), Vector2(p * 2, p)), Color(1, 1, 1, 0.55))
		for e in el:
			# eyes in the skull's sockets (the skull covers the character's eyes, the eyes are smaller): dark socket ring
			# 4 pixels, eye 3 pixels
			_pdisc(e[0], ring, p, Color(0.3, 0.32, 0.38))
			_draw_eye(e[0], er, p, kg[0], kg[1], gl)
		if sk != 1.0:
			draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)


	func _draw_term() -> void:
		var w: float = clamp(round((eye.size.x + 12.0) / 4.0) * 4.0, 32.0, 44.0) * dk  # with the outline (3 px) at most about 50 = the visible head width (control screenshot 10.11: 53)
		var px: float = max(2.0, round(w / 22.0))
		var h: float = round(w * 0.6 / px) * px
		var ink := Color(0.07, 0.06, 0.08)
		var r := Rect2(-w / 2.0, -h / 2.0, w, h)
		draw_rect(r.grow(px * 1.5), ink)
		draw_rect(r, Color(0.8, 0.82, 0.85))
		draw_rect(Rect2(r.position.x, r.end.y - px, w, px), Color(0.6, 0.62, 0.66))
		var sc := Rect2(r.position + Vector2(px * 2, px * 2), r.size - Vector2(px * 4, px * 5))
		draw_rect(sc.grow(px * 0.5), ink)
		draw_rect(sc, Color(0.04, 0.1, 0.07))
		var g := Color(0.3, 1.0, 0.45)
		var o := sc.position + Vector2(px * 1.5, round((sc.size.y - 5 * px) / 2.0))
		for q in [Vector2(0, 0), Vector2(1, 1), Vector2(2, 2), Vector2(1, 3), Vector2(0, 4)]:
			draw_rect(Rect2(o + q * px, Vector2(px, px)), g)
		if blink:
			draw_rect(Rect2(o + Vector2(4, 4) * px, Vector2(3 * px, px)), g)
		draw_rect(Rect2(Vector2(r.end.x - px * 3, r.end.y - px * 2), Vector2(px * 1.5, px)), col)


# CPU player's Matrix animation (user's proposal 11.11, --bridge-cpu-matrix=1): at the start of wave 1 the silhouette emerges
# from falling green binary code, after a win it dissolves into it. A node on the player (outside Animation, so it stays
# in place with the body); the game's animations (landing, won from run_won_screen) keep playing, the bridge only drives the modulate of the body and weapons.
class MatrixFx extends Node2D:
	const GLYPH := {"0": [7, 5, 5, 5, 7], "1": [2, 6, 2, 2, 7]}  # 3×5 pixels, bits from the left
	const COLS := 9
	const PX := 2.0  # glyph pixel (game px)
	const W := 96.0
	const TOP := -120.0
	const BOT := 34.0
	var mode := "in"  # in: emerging (start), out: dissolving (win)
	var t := 0.0
	var parts := []  # [Node2D body and weapon], modulate driven
	var cols := []  # [x, head y, speed, trail length, seed]
	var rng := RandomNumberGenerator.new()
	var done := false

	func setup(m: String, nodes: Array, seed_: int) -> void:
		mode = m
		parts = nodes
		rng.seed = seed_
		for c in COLS:
			var x: float = -W / 2.0 + (c + 0.5) * W / COLS
			cols.append([x, TOP - rng.randf_range(0, 90), rng.randf_range(150, 260), rng.randi_range(5, 9), rng.randi()])
		_apply()

	# body brightness 0..1 and rain strength 0..1 at time t
	func _body() -> float:
		if mode == "in":
			return clamp((t - 1.0) / 0.6, 0.0, 1.0)
		return 1.0 - clamp((t - 0.15) / 0.9, 0.0, 1.0)

	func _rain() -> float:
		if mode == "in":
			return clamp(t / 0.15, 0.0, 1.0) * (1.0 - clamp((t - 1.4) / 0.5, 0.0, 1.0))
		return clamp(t / 0.3, 0.0, 1.0) * (1.0 - clamp((t - 1.6) / 0.6, 0.0, 1.0))

	func _apply() -> void:
		var b := _body()
		var g := Color(0.3, 1.0, 0.45).linear_interpolate(Color.white, b)
		for n in parts:
			if is_instance_valid(n):
				n.modulate = Color(g.r, g.g, g.b, b)

	func _process(d: float) -> void:
		t += d
		for c in cols:
			c[1] += c[2] * d
			if c[1] - c[3] * 6 * PX > BOT:
				c[1] = TOP - rng.randf_range(0, 40)
				c[4] = rng.randi()
		if mode == "out":
			# the ship beam from player.gd won() (CPUParticles2D on the player) stays for humans; the CPU leaves in code
			for ch in (get_parent().get_children() if get_parent() != null else []):
				if ch is CPUParticles2D and ch.visible:
					ch.visible = false
		_apply()
		update()
		if not done and ((mode == "in" and t > 1.9) or (mode == "out" and t > 2.2)):
			done = true
			if mode == "in":
				for n in parts:
					if is_instance_valid(n):
						n.modulate = Color.white
				queue_free()

	func _draw() -> void:
		var r := _rain()
		if r <= 0.0:
			return
		for c in cols:
			var h: int = int(c[3])
			for j in h:
				var y: float = float(c[1]) - j * 6 * PX
				if y < TOP or y > BOT:
					continue
				# the glyph changes about every 0.1 s, from the column seed and the position in the trail
				var bit: String = "1" if (int(c[4]) + j * 7 + int(t * 10.0)) % 3 == 0 else "0"
				var a: float = r * (1.0 - float(j) / h)
				var col: Color = Color(0.85, 1.0, 0.9, a) if j == 0 else Color(0.25, 0.95, 0.4, a * 0.85)
				var rows: Array = GLYPH[bit]
				for ry in 5:
					for rx in 3:
						if int(rows[ry]) & (4 >> rx):
							draw_rect(Rect2(c[0] - 1.5 * PX + rx * PX, y + ry * PX, PX, PX), col)


# CPU number (from 0) from the device (CPU_DEVS), stable when another CPU is removed; the "CPU n" label and the marker
# color follow the device (after removing a CPU from the middle the later CPUs changed number and color). k: index in bots.
func _cpu_no(k: int) -> int:
	var i := CPU_DEVS.find(bots[k]["dev"]) if k >= 0 and k < bots.size() else -1
	return i if i >= 0 else k


func _cpu_color(k: int) -> Color:
	return CPU_COLORS[_cpu_no(k) % CPU_COLORS.size()]


# Rectangle of the texture's opaque pixels relative to its center (cached by resource path).
func _tex_used(tex) -> Rect2:
	if tex == null:
		return Rect2()
	var key = tex.resource_path if tex.resource_path != "" else tex.get_instance_id()
	if _used_cache.has(key):
		return _used_cache[key]
	var u := Rect2()
	var img = tex.get_data()
	if img != null:
		if img.is_compressed():
			img.decompress()
		var ur: Rect2 = img.get_used_rect()
		if ur.size.x > 0:
			u = Rect2(ur.position - img.get_size() / 2.0, ur.size)
	_used_cache[key] = u
	return u


# Terminal width in wave-sprite pixels (like CpuMark._draw at dk 1).
func _term_w(eye: Rect2) -> float:
	return clamp(round((eye.size.x + 12.0) / 4.0) * 4.0, 32.0, 44.0)


# Eye blobs in the EYES overlay texture (pixels relative to the texture center): the rectangle of used pixels split at
# half its width, in each half the rectangle of pixels with alpha > 0.4 (two eyes; one eye in the middle gives two
# adjacent blobs that cover it together). Cached by resource path.
func _tex_blobs(tex) -> Array:
	if tex == null:
		return []
	var key = "b:" + (tex.resource_path if tex.resource_path != "" else str(tex.get_instance_id()))
	if _used_cache.has(key):
		return _used_cache[key]
	var out := []
	var img = tex.get_data()
	if img != null:
		if img.is_compressed():
			img.decompress()
		var ur: Rect2 = img.get_used_rect()
		var mid := int(ur.position.x + ur.size.x / 2.0)
		img.lock()
		for half in [[int(ur.position.x), mid], [mid, int(ur.end.x)]]:
			var mn := Vector2(1e9, 1e9)
			var mx := Vector2(-1e9, -1e9)
			for y in range(int(ur.position.y), int(ur.end.y)):
				for x in range(half[0], half[1]):
					if img.get_pixel(x, y).a > 0.4:
						mn = Vector2(min(mn.x, x), min(mn.y, y))
						mx = Vector2(max(mx.x, x + 1), max(mx.y, y + 1))
			if mx.x > mn.x:
				out.append(Rect2(mn - img.get_size() / 2.0, mx - mn))
		img.unlock()
	_used_cache[key] = out
	return out


# Character eyes in wave-sprite pixels (body center = 0,0), the head rectangle (body + head overlays) and the eye blobs
# (_tex_blobs) relative to the eye center after holding it in the head (the CPU sign center), for the RL eyes.
func _char_eyes(ch) -> Array:
	if ch == null or not "item_appearances" in ch:
		return [EYES_DEFAULT, Rect2(), [], 0.0, 0.0]
	if _eye_cache.has(ch.my_id):
		return _eye_cache[ch.my_id]
	var eye := EYES_DEFAULT
	var bl := []
	var head := _tex_used(load("res://entities/units/player/potato.png"))
	for ap in ch.item_appearances:
		if ap == null or not (ap.position in HEAD_POS):
			continue
		var u := _tex_used(ap.get_sprite())
		if u.size.x <= 0:
			continue
		if ap.position == 6:
			eye = u
			bl = _tex_blobs(ap.get_sprite())
		head = u if head.size.x <= 0 else head.merge(u)
	# the terminal's horizontal center held within the head outline (potato.png): some characters' eyes parts sit a few px off the center
	# (Well Rounded +7.5), so on a flip the terminal went outside the head; the width is at most the head width - 10 anyway
	var pu := _tex_used(load("res://entities/units/player/potato.png"))
	var lim: float = max(0.0, (pu.size.x - 8.0 - (_term_w(eye) + 6.0)) / 2.0)  # 8: potato.png outline and shadow, 6: terminal outline
	var pcx: float = pu.position.x + pu.size.x / 2.0
	var ecx: float = clamp(eye.position.x + eye.size.x / 2.0, pcx - lim, pcx + lim)
	eye = Rect2(ecx - eye.size.x / 2.0, eye.position.y, eye.size.x, eye.size.y)
	var rel := []
	for b in bl:
		rel.append(Rect2(b.position - (eye.position + eye.size / 2.0), b.size))
	_eye_cache[ch.my_id] = [eye, head, rel, pcx - ecx, max(0.0, (pu.size.x - 8.0) / 2.0)]
	return _eye_cache[ch.my_id]


# CPU k sign on node par: o = reference point (body center), s = scale relative to the wave sprite, eye = eyes in wave
# sprite pixels, body = body Sprite (flip) or null.
func _cpu_mark_on(par, o: Vector2, s: float, k: int, eye: Rect2 = EYES_DEFAULT, body = null, head: Rect2 = Rect2(), bl: Array = [], ax: float = 0.0, bw: float = 0.0) -> void:
	if par == null or not is_instance_valid(par):
		return
	var m = par.get_node_or_null("CpuMark")
	if m == null:
		m = CpuMark.new()
		m.name = "CpuMark"
		# z_index 1 only on the body in a wave; 0 on UI portraits (shop, upgrades, character selection), so the game's dimming
		# after "ready" (CheckmarkDimScreen in the co-op shop column, drawn after the icon) covers the mark like the rest of the column
		m.z_index = 1 if body != null else 0
		par.add_child(m)
		_marks.append(m)
	# drawing and eyes in wave-sprite units, node at scale s; the position is computed by _process (flip)
	if m.col != _cpu_color(k) or m.eye != eye:
		m.col = _cpu_color(k)
		m.eye = eye
		m.update()
		if _arg("cpu-test-shots", "") != "":
			# smoke test: numbers in the log; control crosses (potato.png head center, sign center) only with --bridge-cpu-test-cross
			var pu := _tex_used(load("res://entities/units/player/potato.png"))
			if _arg("cpu-test-cross", "") != "":
				m.dbg_head = pu.position + pu.size / 2.0
			printerr("BRIDGE cpu mark par=", par.name, " o=", o, " s=", s, " eye=", eye, " potato=", pu, " head_c=", pu.position + pu.size / 2.0,
				" rect=", par.rect_size if par is Control else Vector2.ZERO,
				" body_sx=", body.scale.x if body != null and is_instance_valid(body) else 0)
	# RL look (since v1.2.13): chrome skull with a trimmed glow (skull_lo); other designs through --bridge-rl-look (term,
	# eyes, cyborg, skull); the antenna and the skull are placed from the top of the head rectangle (head) and the eye blobs
	var lk := _rl_look() if k >= 0 and k < bots.size() and bots[k]["variant"] == "rl" else "term"
	var hd: float = head.position.y - (eye.position.y + eye.size.y / 2.0) if head.size.y > 0 else -34.0
	var ft := _rl_skull_fit()
	var sk := _rl_skull_scale()
	if m.look != lk or m.head_dy != hd or m.blobs != bl or m.axis_dx != ax or m.body_hw != bw or m.fit != ft or m.sk != sk:
		m.sk = sk
		m.body_hw = bw
		m.fit = ft
		m.axis_dx = ax
		m.blobs = bl
		m.look = lk
		m.head_dy = hd
		m.update()
		if cpu_test:
			printerr("BRIDGE cpu look k=", k, " variant=", bots[k]["variant"], " look=", lk, " head_dy=", hd, " blobs=", bl, " axis=", ax, " body_hw=", bw, " fit=", ft, " par=", par.name)
	m.base = o
	m.body = body
	m.bs = s
	m.scale = Vector2(s, s)
	m._process(0.0)


# RL skull width (--bridge-rl-skull-fit): cover = covers the character's eyes (widened symmetrically), body = inside the
# body outline (the default), face = about 40 px in the middle of the face
func _rl_skull_fit() -> String:
	var v := _arg("rl-skull-fit", "body")
	return v if v in ["cover", "body", "face"] else "body"


# RL skull scale (--bridge-rl-skull-scale, 0.5–1.5, default 1)
func _rl_skull_scale() -> float:
	return clamp(float(_arg("rl-skull-scale", "1.0")), 0.5, 1.5)


func _rl_look() -> String:
	var v := _arg("rl-look", "skull_lo")
	return v if v in ["term", "eyes", "cyborg", "skull", "skull_lo"] else "skull_lo"


# Character icon (InventoryElement %Icon, a 96×96 TextureRect stretched to rect_size): eyes moved from the body via
# the head rectangle and the rectangle of the icon's opaque pixels, scale from their ratio.
func _cpu_mark_icon(el, k: int) -> void:
	if el == null or not is_instance_valid(el) or not el is Control:
		return
	var icon = el.get_node_or_null("%Icon") if el.has_node("%Icon") else el
	if icon == null or not icon is Control or icon.rect_size.x <= 0:
		return
	var ch = el.item if "item" in el else null
	var tex = icon.texture if "texture" in icon else null
	var eh := _char_eyes(ch)
	var iu := _tex_used(tex)
	var head: Rect2 = eh[1]
	if tex == null or iu.size.x <= 0 or head.size.x <= 0:
		_cpu_mark_on(icon, icon.rect_size * 0.5, icon.rect_size.x / 110.0, k)
		return
	var ts: Vector2 = tex.get_size()
	var fit := Vector2(icon.rect_size.x / ts.x, icon.rect_size.y / ts.y)
	# body pixel → icon pixel: scale from the height (the icon width is sometimes cut off by ears/a hat)
	var kk: float = iu.size.y / head.size.y
	# body center (0,0) in the icon: fitting the top edge and the horizontal center
	var o := Vector2(iu.position.x + iu.size.x / 2.0 - (head.position.x + head.size.x / 2.0) * kk,
		iu.position.y - head.position.y * kk) + ts / 2.0
	if _arg("cpu-test-shots", "") != "" and not icon.has_node("CpuMark"):
		printerr("BRIDGE cpu mark icon node=", icon.name, " cls=", icon.get_class(), " rect=", icon.rect_size,
			" stretch=", icon.stretch_mode if "stretch_mode" in icon else -1, " expand=", icon.expand if "expand" in icon else -1,
			" ts=", ts, " iu=", iu, " head=", head, " kk=", kk, " o=", o, " eye=", eh[0])
	# the face on the icon is drawn separately (Well Rounded's eyes on the body are +7.5 px from the center, on the icon about +2): horizontally
	# the character's center from the icon, vertically the eye line moved from the body
	var e0: Rect2 = eh[0]
	var hcx: float = head.position.x + head.size.x / 2.0
	# RL eye blobs on the icon: centered horizontally like the terminal (the icon face is drawn separately)
	var ib := []
	var mxs := 0.0
	for b in eh[2]:
		mxs += b.position.x + b.size.x / 2.0
	mxs /= max(1, eh[2].size())
	for b in eh[2]:
		ib.append(Rect2(b.position - Vector2(mxs, 0), b.size))
	# axis 0 (the icon face in the middle) and the body half-width as in the wave: a fit=body skull keeps the same ratio
	# to the body on the portrait as in the wave (without the body limit it took the wider cover size)
	_cpu_mark_on(icon, o * fit, kk * fit.y, k, Rect2(hcx - e0.size.x / 2.0, e0.position.y, e0.size.x, e0.size.y), null, head, ib, 0.0, eh[4])
	# portrait: the terminal at most about 70% of the icon width (at full scale it stuck out of the frame for Demon, Droid, Brawler)
	var mk = icon.get_node_or_null("CpuMark")
	if mk != null:
		var wd: float = clamp(round((eh[0].size.x + 12.0) / 4.0) * 4.0, 32.0, 44.0) * kk * fit.y
		var dk: float = min(1.0, 0.7 * icon.rect_size.x / max(wd, 1.0))
		if mk.dk != dk:
			mk.dk = dk
			mk.update()


# Matrix animation (MatrixFx): emerging on landing at the start (landing, landing_swim), dissolving on won;
# once per animation (meta on the player).
func _cpu_matrix(pl, k: int) -> void:
	var ap = pl._animation_player
	var an: String = ap.current_animation if ap != null else ""
	var m := ""
	if an.begins_with("landing") and not pl.has_meta("bp_mx_in"):
		m = "in"
	elif an == "won" and not pl.has_meta("bp_mx_out"):
		m = "out"
	if m == "":
		return
	pl.set_meta("bp_mx_" + m, true)
	var old = pl.get_node_or_null("B6Matrix")
	if old != null:
		pl.remove_child(old)
		old.queue_free()
	var fx = MatrixFx.new()
	fx.name = "B6Matrix"
	fx.z_index = 2
	pl.add_child(fx)
	var nodes := []
	for nn in ["Animation", "Weapons"]:
		if pl.has_node(nn):
			nodes.append(pl.get_node(nn))
	fx.setup(m, nodes, k * 7919 + OS.get_ticks_msec())
	if cpu_test:
		printerr("BRIDGE cpu matrix ", m, " player=", pl.player_index, " anim=", an)


func _cpu_marks(cs, fn: String) -> void:
	# character selection: a slot freed by a CPU (removal, index shift) gets a different player, so the CPU sign
	# stays only on the CPU slot panels
	if fn.ends_with("character_selection.tscn") and cs.has_method("_get_panels"):
		var mine := []
		for b in bots:
			mine.append(_dev_index(b["dev"]))
		var ps: Array = cs._get_panels()
		for j in ps.size():
			if ps[j] != null and not (j in mine):
				var ch = ps[j].get_node_or_null("%Character")
				if ch != null and ch.has_node("CpuMark"):
					var m = ch.get_node("CpuMark")
					ch.remove_child(m)
					m.queue_free()
	for k in bots.size():
		var b: Dictionary = bots[k]
		var j := _dev_index(b["dev"])
		if fn.ends_with("main.tscn"):
			var i: int = b["B"]
			if not series and "_players" in cs and i >= 0 and i < cs._players.size() and is_instance_valid(cs._players[i]):
				var an = cs._players[i].get_node_or_null("Animation")
				if an != null:
					_cpu_mark_on(an, Vector2.ZERO, 1.0, k, _char_eyes(RunData.get_player_character(i))[0], an.get_node_or_null("Sprite"), _char_eyes(RunData.get_player_character(i))[1], _char_eyes(RunData.get_player_character(i))[2], _char_eyes(RunData.get_player_character(i))[3], _char_eyes(RunData.get_player_character(i))[4])
					var mk = an.get_node_or_null("CpuMark")
					if mk != null:
						mk.unit = cs._players[i]
				if _arg("cpu-matrix", "") != "":
					_cpu_matrix(cs._players[i], k)
		elif fn.ends_with("character_selection.tscn") and cs.has_method("_get_panels"):
			var ps: Array = cs._get_panels()
			# slot panel (character_panel_ui.tscn): the character is drawn by Node2D %Character, sprites as in a wave (scale 1)
			if j >= 0 and j < ps.size() and ps[j] != null and ps[j].visible:
				var pch = cs._player_characters[j] if "_player_characters" in cs and j < cs._player_characters.size() else null
				_cpu_mark_on(ps[j].get_node_or_null("%Character"), Vector2.ZERO, 1.0, k, _char_eyes(pch)[0], null, _char_eyes(pch)[1], _char_eyes(pch)[2], _char_eyes(pch)[3], _char_eyes(pch)[4])
		elif cs.has_method("_get_gear_container"):
			var i: int = b["B"]
			if i < 0:
				continue
			var g = cs._get_gear_container(i)
			if g == null or not "items_container" in g or g.items_container == null:
				continue
			for el in g.items_container._elements.get_children():
				if "item" in el and el.item != null and str(el.item.my_id).begins_with("character_"):
					_cpu_mark_icon(el, k)
					break


# CPU player's panel in the co-op shop and in upgrades (UX review): without the pad hint (TogglePopupHint "Press …"),
# description popups opened by the CPU closed, in upgrades the "CPU n" label in the CPU color instead of "Player n".
func _cpu_side_panels(cs, fn: String) -> void:
	if series:
		return
	for k in bots.size():
		# B = -1 after _finish (phase ended, results screen): the slot index from CoopService, the CPU stays in connected_players
		var i: int = bots[k]["B"] if bots[k]["B"] >= 0 else _dev_index(bots[k]["dev"])
		if i < 0:
			continue
		var c = null
		if cs.has_method("_get_coop_player_container"):
			c = cs._get_coop_player_container(i)
		elif fn.ends_with("main.tscn") and "_coop_upgrades_ui" in cs and RunData.is_coop_run:
			var ui = cs._coop_upgrades_ui
			if ui != null and ui.visible and ui.has_method("_get_player_container"):
				c = ui._get_player_container(i)
				if c != null and "player_gear_container" in c and c.player_gear_container != null:
					for el in c.player_gear_container.items_container._elements.get_children():
						if "item" in el and el.item != null and str(el.item.my_id).begins_with("character_"):
							_cpu_mark_icon(el, k)
							break
		elif fn.ends_with("coop_end_run.tscn") and "player_containers" in cs and i < cs.player_containers.size():
			# co-op results screen: the CPU column without "Press … to hide tooltip", the popup closed, the sign on the character icon
			c = cs.player_containers[i]
			if c != null and "toggle_popup_hint" in c and c.toggle_popup_hint != null:
				# transparent (without visible = false), so the container keeps its place for the "CPU n" label
				c.toggle_popup_hint.modulate.a = 0.0
				_cpu_end_tag(c, c.toggle_popup_hint, k)
			if "item_popups" in cs and i < cs.item_popups.size() and cs.item_popups[i] != null and cs.item_popups[i].visible:
				cs.item_popups[i].hide()
			if c != null and "items_container" in c and c.items_container != null:
				for el in c.items_container._elements.get_children():
					if "item" in el and el.item != null and str(el.item.my_id).begins_with("character_"):
						_cpu_mark_icon(el, k)
						break
		if c == null or not is_instance_valid(c):
			continue
		if "carousel" in c and c.carousel != null:
			for a in ["MarginContainer/HBoxContainer/ArrowLeft", "MarginContainer/HBoxContainer/ArrowRight"]:
				var an = c.carousel.get_node_or_null(a)
				if an != null:
					an.modulate.a = 0.0
		if "_toggle_popup_hint" in c and c._toggle_popup_hint != null:
			c._toggle_popup_hint.visible = false
		if "item_popup" in c and c.item_popup != null and c.item_popup.visible:
			c.item_popup.hide()
		if "_coop_player_label" in c and c._coop_player_label != null:
			c._coop_player_label.text = "CPU %d" % (_cpu_no(k) + 1)
			c._coop_player_label.add_color_override("font_color", _cpu_color(k))


# Smoke test screenshots (c7, only in cpu-test mode): --bridge-cpu-test-shots=DIRECTORY (absolute path).
# Points (with the prefix r<run>_, e.g. r1_1_char): 1_char (frame 62, after setting the humans' character at frame 60 of character selection; at frame 70 the game was sometimes already in weapon selection when the CPUs connected within 1 s), 2_weapon (frame 18 of weapon selection), 3_wave1 (8 s after entering the run's first wave, with --bridge-cpu-test-wave=N wave N, with crops of the
# players <point>_p<i>.png ×4), 4_shop_w<wave> (the first shop frame with visible offers; shop closed earlier: log "… skip"), 5_upgrade_w<wave> (frame 8 of visible upgrades).
# Each point: <point>.png (screen) and <point>.json: {point, wave, players: [{slot, dev, cpu, char, weapons, panel_item,
# mark, label, appearance, sprites}]}; log "BRIDGE cpu test shot <point> err=<code>" (0 = saved).
var shot_up_wave := -1
var shot_up_n := 0
var shot_run := 0  # run number in this process (entries to character selection), prefix r<n>_
var shot_scene_ms := 0  # entering the current scene: the wave 1 screenshot after a delay (the game under Wine runs at about 27 frames/s, c7)
var shot_done := {}
var _marks := []  # CpuMark nodes (screenshot crops of the test: <point>_m<n>.png)
var shot_shop := ""  # shop screenshot not yet taken in the current shop (key with the run prefix)


# The co-op shop shows offers: the first player has a visible offer element with an item, and the shop after the entry delay.
func _shop_offers_shown(cs) -> bool:
	if not cs.has_method("_get_shop_items_container"):
		return false
	var sic = cs._get_shop_items_container(0)
	if sic == null or sic._is_delay_active:
		return false
	for si in sic._shop_items:
		if si != null and si.item_data != null and si.is_visible_in_tree():
			return true
	return false


func _cpu_test_shots(cs, fn: String) -> void:
	var dir := _arg("cpu-test-shots", "")
	if dir == "" or cs == null:
		return
	if cpu_frames == 0:
		shot_scene_ms = OS.get_ticks_msec()
	# --bridge-cpu-test-seq=1: frames of the first CPU's landing and win animations (every 2 frames, a 360×300 crop around the
	# player) for a GIF: seq_<animation>_<n>.png
	if _arg("cpu-test-seq", "") != "" and fn.ends_with("main.tscn") and bots.size() > 0 and "_players" in cs and cpu_frames % 2 == 0:
		var bq: int = bots[0]["B"]
		if bq >= 0 and bq < cs._players.size() and is_instance_valid(cs._players[bq]):
			var apq = cs._players[bq]._animation_player
			var anq: String = apq.current_animation if apq != null else ""
			var kq: String = "land" if anq.begins_with("landing") else ("won" if anq == "won" else "")
			if kq == "" and shot_done.has("seq_tail") and int(shot_done["seq_tail"]) > 0:
				kq = str(shot_done["seq_kind"])
				shot_done["seq_tail"] = int(shot_done["seq_tail"]) - 1
			if kq != "":
				if shot_done.get("seq_kind", "") != kq:
					shot_done["seq_kind"] = kq
					shot_done["seq_n"] = 0
				if anq.begins_with("landing") or anq == "won":
					shot_done["seq_tail"] = 25  # after the animation ends about 50 more frames (the emerging takes longer)
				var nq: int = shot_done["seq_n"]
				shot_done["seq_n"] = nq + 1
				if nq < 120:
					var imq = get_viewport().get_texture().get_data()
					imq.flip_y()
					var oq: Vector2 = cs._players[bq].get_global_transform_with_canvas().origin * (imq.get_size() / get_viewport().get_visible_rect().size)
					var rq := Rect2(oq - Vector2(180, 220), Vector2(360, 300)).clip(Rect2(Vector2.ZERO, imq.get_size()))
					if rq.size.x > 0 and rq.size.y > 0:
						var _eq = imq.get_rect(rq).save_png(dir + "/seq_%s_%03d.png" % [kq, nq])
	# shop closed before it showed offers (everyone's Go in the first frames): no screenshot, the evaluation does not count the run (c7)
	if shot_shop != "" and not fn.ends_with("shop.tscn"):
		printerr("BRIDGE cpu test shot ", shot_shop, " skip")
		shot_shop = ""
	if fn.ends_with("shop.tscn") and cpu_frames == 0:
		shot_shop = "r%d_4_shop_w%d" % [max(shot_run, 1), RunData.current_wave]
	if fn.ends_with("character_selection.tscn") and cpu_frames == 0:
		shot_run += 1
	var key := ""
	if fn.ends_with("character_selection.tscn") and cpu_frames == 62:
		key = "1_char"
	elif fn.ends_with("weapon_selection.tscn") and cpu_frames == 18:
		key = "2_weapon"
	elif fn.ends_with("main.tscn") and RunData.current_wave == DebugService.starting_wave and OS.get_ticks_msec() - shot_scene_ms >= 8000 \
			and not shot_done.has("w1_%d" % shot_run):
		shot_done["w1_%d" % shot_run] = true
		key = "3_wave1"
	elif fn.ends_with("shop.tscn") and shot_shop != "" and _shop_offers_shown(cs):
		shot_shop = ""
		key = "4_shop_w%d" % RunData.current_wave
	elif fn.ends_with("main.tscn") and "_coop_upgrades_ui" in cs and cs._coop_upgrades_ui != null and cs._coop_upgrades_ui.visible:
		if shot_up_wave != RunData.current_wave:
			shot_up_wave = RunData.current_wave
			shot_up_n = 0
		shot_up_n += 1
		if shot_up_n == 8:
			key = "5_upgrade_w%d" % RunData.current_wave
	# resilience test: the screen 0.5 s after losing Brobot.exe (the CPU message bar as seen by a human)
	# shop: the first frame with the CPU sign visible on the character portrait (icon in the CPU column's inventory)
	if key == "" and fn.ends_with("shop.tscn") and _icon_mark_shown() \
			and not shot_done.has("s25_%d_%d" % [shot_run, RunData.current_wave]):
		shot_done["s25_%d_%d" % [shot_run, RunData.current_wave]] = true
		key = "4s_shop_w%d" % RunData.current_wave
	# shop, dimming test: CPUs in the test confirm in one frame, so after shot 4s the bridge shows the game's CheckmarkGroup
	# (the same node as after Go) on the first CPU's column: shot 4r dimmed, then it hides it again and takes shot 4u
	if fn.ends_with("shop.tscn") and cs.has_method("_get_checkmark") and bots.size() > 0 and bots[0]["B"] >= 0:
		var rk := "%d_%d" % [shot_run, RunData.current_wave]
		var ckm = cs._get_checkmark(bots[0]["B"])
		if ckm != null and shot_done.has("s25_" + rk):
			var st: int = shot_done.get("sr_" + rk, 0)
			if st < 3:
				shot_done["sr_" + rk] = st + 1
			if st == 0 and not ckm.visible:
				ckm.show()
			elif st == 2 and key == "":
				key = "4r_shop_w%d" % RunData.current_wave
			elif st == 3 and not shot_done.has("su_" + rk):
				ckm.hide()
				shot_done["su_" + rk] = 0
			elif shot_done.has("su_" + rk) and key == "":
				shot_done["su_" + rk] += 1
				if shot_done["su_" + rk] == 2:
					key = "4u_shop_w%d" % RunData.current_wave
					shot_done["ud_" + rk] = true
	# CPU death test (--bridge-cpu-test-cpu-die=W, option die=W): the first CPU takes lethal damage 9 s after entering
	# wave W; screenshot 7_dead 2 s after the death (the terminal should vanish from the body), 8_alive 6 s after entering wave W+1 (back on the eyes)
	var dw := int(_arg("cpu-test-cpu-die", "0"))
	if dw > 0 and fn.ends_with("main.tscn") and bots.size() > 0 and "_players" in cs:
		var bi: int = bots[0]["B"]
		var dt: int = OS.get_ticks_msec() - shot_scene_ms
		if RunData.current_wave == dw and bi >= 0 and bi < cs._players.size() and is_instance_valid(cs._players[bi]):
			if dt >= 9000 and (dw != DebugService.starting_wave or shot_done.has("w1_%d" % shot_run)) and not shot_done.has("die_hit"):
				shot_done["die_hit"] = true
				var ta = TakeDamageArgs.new(-1)
				ta.dodgeable = false
				ta.armor_applied = false
				ta.bypass_invincibility = true
				var _r = cs._players[bi].take_damage(999999, ta)
				printerr("BRIDGE cpu test die player=", bi, " dead=", cs._players[bi].dead)
			if key == "" and dt >= 11000 and shot_done.has("die_hit") and not shot_done.has("die_shot"):
				shot_done["die_shot"] = true
				key = "7_dead_w%d" % dw
		elif RunData.current_wave == dw + 1 and key == "" and dt >= 6000 and not shot_done.has("alive_shot"):
			shot_done["alive_shot"] = true
			key = "8_alive_w%d" % (dw + 1)
	# animation test (--bridge-cpu-test-anim=1, option anim; report from release 22: the CPU terminal stood still when
	# player.tscn animations moved the sprite): screenshots in the landing at the start of wave 1 (landing, in abyss landing_swim; player.gd
	# land() only at current_wave 1) and in the fly-off after a win (won); in the last wave the bridge shortens WaveTimer to 1 s after 9 s (after the 3_wave1 screenshot)
	if key == "" and _arg("cpu-test-anim", "") != "" and fn.ends_with("main.tscn") and bots.size() > 0 and "_players" in cs:
		var bi2: int = bots[0]["B"]
		if bi2 >= 0 and bi2 < cs._players.size() and is_instance_valid(cs._players[bi2]):
			var ap = cs._players[bi2]._animation_player
			var an_: String = ap.current_animation if ap != null else ""
			var at_: float = ap.current_animation_position if an_ != "" else 0.0
			if RunData.current_wave == RunData.nb_of_waves and OS.get_ticks_msec() - shot_scene_ms >= 9000 and not shot_done.has("won_fast"):
				shot_done["won_fast"] = true
				cs._wave_timer.start(1.0)
				printerr("BRIDGE cpu test anim wave timer 1 s wave=", RunData.current_wave)
			for q in [["landing", 0.2, "9_land_a"], ["landing", 0.8, "9_land_b"], ["won", 0.4, "10_won_a"], ["won", 2.0, "10_won_b"]]:
				if an_.begins_with(q[0]) and at_ >= q[1] and not shot_done.has("%s_%d" % [q[2], shot_run]):
					shot_done["%s_%d" % [q[2], shot_run]] = true
					key = "%s_w%d" % [q[2], RunData.current_wave]
					printerr("BRIDGE cpu test anim ", an_, " t=", at_, " shot ", key)
					break
	if key == "" and test_lost_ms > 0 and OS.get_ticks_msec() - test_lost_ms >= 500 and not shot_done.has("kill"):
		shot_done["kill"] = true
		key = "6_kill_" + _arg("cpu-test-cpu_kill", "")
	if key == "":
		return
	key = "r%d_%s" % [max(shot_run, 1), key]
	var img = get_viewport().get_texture().get_data()
	img.flip_y()
	var e = img.save_png(dir + "/" + key + ".png")
	# crops ×4 around each visible CPU sign (to judge the terminal overlay on the eyes)
	var mi := 0
	for m in _marks:
		if not is_instance_valid(m) or not m.is_visible_in_tree():
			continue
		var mo: Vector2 = m.get_global_transform_with_canvas().origin * (img.get_size() / get_viewport().get_visible_rect().size)
		var mr := Rect2(mo - Vector2(48, 48), Vector2(96, 96)).clip(Rect2(Vector2.ZERO, img.get_size()))
		if mr.size.x > 0 and mr.size.y > 0:
			var ms = img.get_rect(mr)
			ms.resize(int(mr.size.x) * 4, int(mr.size.y) * 4, Image.INTERPOLATE_NEAREST)
			var lf := "_L" if m.body != null and is_instance_valid(m.body) and m.body.scale.x < 0 else ""  # character flipped (to the left)
			var _e3 = ms.save_png(dir + "/" + key + "_m%d%s.png" % [mi, lf])
		mi += 1
	var pls := []
	for i in CoopService.connected_players.size():
		pls.append(_shot_player(cs, fn, i))
		if key.ends_with("_3_wave1") and "_players" in cs and i < cs._players.size() and is_instance_valid(cs._players[i]):
			var o: Vector2 = cs._players[i].get_global_transform_with_canvas().origin * (img.get_size() / get_viewport().get_visible_rect().size)
			var r := Rect2(o - Vector2(50, 70), Vector2(100, 100)).clip(Rect2(Vector2.ZERO, img.get_size()))
			if r.size.x > 0 and r.size.y > 0:
				var sub = img.get_rect(r)
				sub.resize(int(r.size.x) * 4, int(r.size.y) * 4, Image.INTERPOLATE_NEAREST)
				var _e2 = sub.save_png(dir + "/" + key + "_p%d.png" % i)
	var f := File.new()
	if f.open(dir + "/" + key + ".json", File.WRITE) == OK:
		var jd := {"point": key, "wave": RunData.current_wave, "players": pls}
		if key.ends_with("_1_char"):
			jd["layout"] = _shot_layout(cs)
		f.store_string(to_json(jd))
		f.close()
	printerr("BRIDGE cpu test shot ", key, " err=", e)


# Character selection layout in the 1_char screenshot (user report): window and game view size, right edge of
# RunOptionsPanel, widths of the join and character panels (visible ones), in CPU panels the name width in the current
# font against the room in ScrollContainer_name, the font size and whether the ready checkmark is shown.
func _shot_layout(cs) -> Dictionary:
	var vr: Rect2 = get_viewport().get_visible_rect()
	var lay := {"window": [OS.window_size.x, OS.window_size.y], "view": [vr.size.x, vr.size.y], "run_options_right": -1.0,
		"joins": [], "panels": []}
	var ro = cs.get_node_or_null("MarginContainer/VBoxContainer/DescriptionContainer/RunOptionsPanel")
	if ro != null and ro.is_visible_in_tree():
		lay["run_options_right"] = ro.get_global_rect().end.x
	if cs.has_method("_get_coop_join_panels"):
		for jp in cs._get_coop_join_panels():
			if jp.is_visible_in_tree():
				lay["joins"].append(jp.rect_size.x)
	if cs.has_method("_get_panels"):
		var ps: Array = cs._get_panels()
		for i in ps.size():
			var p = ps[i]
			if not p.is_visible_in_tree():
				continue
			var e := {"slot": i, "w": p.rect_size.x, "right": p.get_global_rect().end.x, "cpu": false}
			if i < CoopService.connected_players.size() and _bot_of_dev(CoopService.connected_players[i][0]) >= 0:
				e["cpu"] = true
			var lb = p.get_node_or_null("vboxContainer/ScrollContainer_name/CharacterName")
			if lb != null:
				var fo = lb.get_font("font")
				e["name"] = tr(lb.text)
				e["name_w"] = fo.get_string_size(tr(lb.text)).x
				e["name_avail"] = lb.get_parent().rect_size.x
				e["font"] = fo.size if fo is DynamicFont else -1
			var cm = p.get_node_or_null("Checkmark")
			if cm != null:
				e["check_shown"] = cm.visible and cm.self_modulate.a > 0.01
			lay["panels"].append(e)
	return lay


func _shot_player(cs, fn: String, i: int) -> Dictionary:
	var d: int = CoopService.connected_players[i][0]
	var k := _bot_of_dev(d)
	var p := {"slot": i, "dev": d, "cpu": k >= 0, "char": "", "weapons": [], "panel_item": "", "mark": false,
		"label": "", "appearance": [], "sprites": 0}
	var sel: bool = fn.ends_with("character_selection.tscn") or fn.ends_with("weapon_selection.tscn")
	if fn.ends_with("character_selection.tscn"):
		var c = cs._player_characters[i] if i < cs._player_characters.size() else null
		p["char"] = c.my_id if c != null else ""
	elif i < RunData.players_data.size():
		var c = RunData.get_player_character(i)
		p["char"] = c.my_id if c != null else ""
	if fn.ends_with("weapon_selection.tscn") and "_player_weapons" in cs and i < cs._player_weapons.size():
		var pw = cs._player_weapons[i]
		for w in (pw if pw is Array else [pw]):
			if w != null:
				p["weapons"].append(w.my_id)
	elif not sel and i < RunData.players_data.size():
		for w in RunData.get_player_weapons(i):
			p["weapons"].append(w.my_id)
	if sel and cs.has_method("_get_panels") and i < cs._get_panels().size():
		var panel = cs._get_panels()[i]
		if panel != null and "item_data" in panel and panel.item_data != null and panel.visible:
			p["panel_item"] = panel.item_data.my_id
		var ch = panel.get_node_or_null("%Character") if panel != null else null
		p["mark"] = ch != null and ch.has_node("CpuMark")
		var box = panel.get_node_or_null("BrobotCpu") if panel != null else null
		if box != null and box.visible and box.has_node("Info"):
			p["label"] = box.get_node("Info").text
	if fn.ends_with("main.tscn") and "_players" in cs and i < cs._players.size() and is_instance_valid(cs._players[i]):
		var an = cs._players[i].get_node_or_null("Animation")
		if an != null:
			p["mark"] = an.has_node("CpuMark")
			# sign visibility and death (test die=: after a CPU's death the terminal does not stay on the body)
			p["mark_vis"] = an.has_node("CpuMark") and an.get_node("CpuMark").is_visible_in_tree()
			p["dead"] = cs._players[i].dead
			# sign relative to the body sprite (test anim): mark_err = distance (canvas px) of the sign center from the eyes center
			# moved by the sprite's transform; sprite_off = the sprite's offset in Animation (animation in progress)
			var mk = an.get_node_or_null("CpuMark")
			var sp = an.get_node_or_null("Sprite")
			if mk != null and sp != null:
				var ec: Vector2 = mk.eye.position + mk.eye.size / 2.0
				var want: Vector2 = sp.get_global_transform_with_canvas().xform(ec)
				p["mark_err"] = stepify(mk.get_global_transform_with_canvas().origin.distance_to(want), 0.01)
				p["sprite_vis"] = sp.is_visible_in_tree()
				p["sprite_off"] = [stepify(sp.position.x, 0.1), stepify(sp.position.y, 0.1), stepify(sp.scale.x, 0.001), stepify(sp.scale.y, 0.001)]
				p["mark_scale"] = [stepify(mk.scale.x, 0.001), stepify(mk.scale.y, 0.001)]
			var ap2 = cs._players[i]._animation_player
			p["anim"] = ap2.current_animation if ap2 != null else ""
			for ch in an.get_children():
				if ch is Sprite:
					p["sprites"] += 1
		if "_coop_upgrades_ui" in cs and cs._coop_upgrades_ui != null and cs._coop_upgrades_ui.visible:
			var pc = cs._coop_upgrades_ui._get_player_container(i)
			if pc != null and "_coop_player_label" in pc and pc._coop_player_label != null:
				p["label"] = pc._coop_player_label.text
	if cs.has_method("_get_gear_container"):
		var g = cs._get_gear_container(i)
		if g != null and "items_container" in g and g.items_container != null:
			for el in g.items_container._elements.get_children():
				if "item" in el and el.item != null and str(el.item.my_id).begins_with("character_"):
					p["mark"] = el.has_node("CpuMark") or (el.has_node("%Icon") and el.get_node("%Icon").has_node("CpuMark"))  # sign on the portrait's %Icon
	if not sel and i < RunData.players_data.size():
		var ids := []
		var its: Array = RunData.get_player_items(i)
		var c = RunData.get_player_character(i)
		if c != null and not (c in its):
			its.append(c)
		for it in its:
			if it != null and "item_appearances" in it and not it.item_appearances.empty() and not (it.my_id in ids):
				ids.append(it.my_id)
		ids.sort()
		p["appearance"] = ids
	return p


# A player removed by the game at character selection (a disconnected pad: coop_service._on_Input_joy_connection_changed): the game
# shifts the indices while the selection arrays stay, so the CPU behind it would get someone else's character or an unconfirmed slot and the menu would
# hang. Like in _cpu_remove: the selection from the freed slot cleared, the CPUs behind it confirmed anew on the new indices.
func _cpu_seen_players(cs) -> void:
	var now := []
	for p in CoopService.connected_players:
		now.append(p[0])
	if now.size() < seen_devs.size():
		var idx := 0
		while idx < now.size() and now[idx] == seen_devs[idx]:
			idx += 1
		# up to the player count before leaving: the former last slot too (the selection arrays have UI_MAX_PLAYER_COUNT
		# fields, the game clears them only at 0 players), otherwise a new player in that slot gets another's confirmed pick
		for i in range(idx, seen_devs.size()):
			cs._clear_selected_element(i)
		for b in bots:
			var j := _dev_index(b["dev"])
			b["B"] = j
			if j >= idx:
				_cpu_select_char(cs, j)
		_cpu_slot_ui(cs)
		print("BRIDGE cpu player left via game slot=", idx, " players=", CoopService.connected_players)
	seen_devs = now


# End of the join window after a CPU (_cpu_join): start as in the game (listening off, 0.8 s timer) when all players
# are still confirmed and there is more than 1; a new human or an undone pick leaves the start to the game (their confirm).
func _cpu_join_grace(cs) -> void:
	if join_grace_until == 0 or OS.get_ticks_msec() < join_grace_until:
		return
	join_grace_until = 0
	var n := RunData.get_player_count()
	for i in n:
		if not cs._has_player_selected[i]:
			print("BRIDGE cpu join grace end: player ", i, " without a pick")
			if cpu_test:
				printerr("BRIDGE cpu test join grace end frame=", cpu_frames, " wait player=", i)
			return
	if n > 1 and cs._selections_completed_timer.is_stopped():
		CoopService.listening_for_inputs = false
		cs._selections_completed_timer.start()
		if cpu_test:
			printerr("BRIDGE cpu test join grace end frame=", cpu_frames, " start players=", n)


# A human is always player 0: screens with one focus emulator (difficulty, end of run) listen only to player 0's
# device, and in co-op the mouse and ui_cancel do not work there, so with a CPU in slot 0 (e.g. [H, CPU, H] and the
# first human leaves) the human was stuck on the difficulty screen. The bridge takes out the CPUs in front of the
# first human and adds them again at the end (same variants, like removing and re-adding them with the button).
func _cpu_human_first(cs) -> void:
	var cp: Array = CoopService.connected_players
	var hs := _humans()
	# --bridge-cpu-human-first=0: no reordering (negative control of the test)
	if cp.empty() or hs.empty() or _bot_of_dev(cp[0][0]) < 0 or _arg("cpu-human-first", "1") == "0":
		return
	var devs := []
	for i in hs[0]:
		devs.append(cp[i][0])
	var vs := []
	for d in devs:
		var k := _bot_of_dev(d)
		if k >= 0:
			vs.append(bots[k]["variant"])
			_cpu_remove(k)
	for v in vs:
		_cpu_join(v)
	seen_devs = []
	for p in CoopService.connected_players:
		seen_devs.append(p[0])
	print("BRIDGE cpu human first: CPU ", vs, " to the end, players=", CoopService.connected_players)
	if cpu_test:
		printerr("BRIDGE cpu test human first players=", CoopService.connected_players)


# Old _MEI* directories left by Brobot.exe in %TEMP% (a PyInstaller onefile killed by OS.kill or on a crash does not clean up,
# about 16 MB each). Once at game start with a CPU, Windows only. A Brobot directory is recognized by the file
# brobot_commit.txt in the root (build_brobot.sh --add-data), other PyInstaller programs are left untouched. Before
# deleting, a rename to _MEIdel_*: Windows refuses it when any file in the directory is open (a live Brobot.exe),
# so the running process's directory stays.
func _mei_cleanup() -> void:
	if OS.get_name() != "Windows":
		return
	var tmp := OS.get_environment("TEMP").replace("\\", "/")
	var d := Directory.new()
	if tmp == "" or d.open(tmp) != OK:
		return
	var cands := []
	var _e = d.list_dir_begin(true, true)
	var n := d.get_next()
	while n != "":
		if d.current_is_dir() and n.begins_with("_MEIdel_"):
			cands.append(n)
		elif d.current_is_dir() and n.begins_with("_MEI") and d.file_exists(tmp.plus_file(n).plus_file("brobot_commit.txt")):
			cands.append(n)
		n = d.get_next()
	d.list_dir_end()
	var gone := 0
	for c in cands:
		var src := tmp.plus_file(c)
		var dst := src if c.begins_with("_MEIdel_") else tmp.plus_file("_MEIdel_" + c.substr(4))
		if src != dst and d.rename(src, dst) != OK:
			continue
		if _rm_tree(dst):
			gone += 1
	print("BRIDGE mei cleanup dir=", tmp, " found=", cands.size(), " removed=", gone)


func _rm_tree(p: String) -> bool:
	var d := Directory.new()
	if d.open(p) != OK:
		return false
	var _e = d.list_dir_begin(true, false)
	var n := d.get_next()
	var ok := true
	while n != "":
		var q := p.plus_file(n)
		if d.current_is_dir():
			ok = _rm_tree(q) and ok
		elif d.remove(q) != OK:
			ok = false
		n = d.get_next()
	d.list_dir_end()
	return d.remove(p) == OK and ok


# Co-op results screen: the "CPU n" label in the CPU color in place of the hidden pad hint of the CPU column. The node
# is outside the container layout (set_as_toplevel), position and width from the hint rectangle, font from the first hint
# Label (like the game's captions next to it).
func _cpu_end_tag(c, hint, k: int) -> void:
	var tag = c.get_node_or_null("CpuTag")
	if tag == null:
		tag = Label.new()
		tag.name = "CpuTag"
		tag.align = Label.ALIGN_CENTER
		tag.valign = Label.VALIGN_CENTER
		c.add_child(tag)
		tag.set_as_toplevel(true)
		var ref = _first_label(hint)
		if ref != null:
			tag.add_font_override("font", ref.get_font("font"))
	tag.text = "CPU %d" % (_cpu_no(k) + 1)
	tag.add_color_override("font_color", _cpu_color(k))
	tag.rect_global_position = hint.rect_global_position
	tag.rect_size = hint.rect_size


func _first_label(n):
	if n is Label:
		return n
	for ch in n.get_children():
		var r = _first_label(ch)
		if r != null:
			return r
	return null


# Meca upgrade and weapon combine of a CPU in the shop (base_shop._on_item_meca_upgrade_selected, _combine_weapon): with
# the mouse hidden (pad, keyboard) the game calls focus_element on the new weapon, i.e. a native grab_focus
# (call_deferred) in the CPU column next to the co-op players' focus emulators: the game reports "Focus emulator signal
# not triggered" and the native focus in the CPU column catches the human's UI input. During the call the mouse is
# visible (no frame in between, so nothing changes on screen), then the humans' focus emulators are restored as before
# the call. --bridge-meca-focus-fix=0: game behaviour (comparison test). In a Wine test the native focus still landed in
# the CPU column after almost every upgrade, and the error stayed in a user's game despite this patch;
# _on_gui_focus_changed catches it. Returns the humans' focus from before the call.
func _cpu_shop_call(cs: Node, method: String, args: Array, _tag: String) -> Dictionary:
	var fix := _arg("meca-focus-fix", "1") != "0"
	var mm := Input.get_mouse_mode()
	var hf := _human_focus()
	if fix and mm == Input.MOUSE_MODE_HIDDEN:
		Input.set_mouse_mode(Input.MOUSE_MODE_VISIBLE)
	cs.callv(method, args)
	if fix and mm == Input.MOUSE_MODE_HIDDEN:
		Input.set_mouse_mode(mm)
	if fix:
		_human_focus_restore(hf)
	return hf


# Native focus in a CPU column of the co-op shop (e.g. grab_focus from popup_manager._on_element_hovered or focus_element
# after a meca upgrade): shop controls ask FocusEmulatorSignal for the player, and with a focus from outside the
# emulators the game reports "Focus emulator signal not triggered" and takes player 0 (the CPU element's popup at human
# 0). The viewport sends gui_focus_changed before focus_entered, so the bridge gives the CPU player here
# (set_expected_control), and right after focus_entered (one-shot connection, after the game's handlers) it releases the
# native focus with the same player for focus_exited. The native focus does not stay in the CPU column until the shop
# closes or the element is removed (a second upgrade of that weapon), and does not catch the humans' UI input. The line
# "BRIDGE cpu native focus" is a diagnostic in the user's log. --bridge-cpu-focus-guard=0: game behaviour.
func _on_gui_focus_changed(control: Control) -> void:
	var pi := _cpu_column_player(control)
	if cpu_test and _arg("cpu-test-focus-log", "0") == "1":
		printerr("BRIDGE cpu test gui focus ", control.get_path(), " cpu=", pi, " frame=", cpu_frames)
	if pi < 0:
		return
	var fes = get_node_or_null("/root/FocusEmulatorSignal")
	if fes == null:
		return
	fes.set_expected_control(control, pi)
	print("BRIDGE cpu native focus player=", pi, " ", control.name, " wave=", RunData.current_wave)
	if not control.is_connected("focus_entered", self, "_cpu_native_focus_release"):
		var _e = control.connect("focus_entered", self, "_cpu_native_focus_release", [control, pi], CONNECT_ONESHOT)


func _cpu_native_focus_release(control: Control, pi: int) -> void:
	if not is_instance_valid(control) or not control.has_focus():
		return
	var fes = get_node_or_null("/root/FocusEmulatorSignal")
	if fes != null:
		fes.set_expected_control(control, pi)
	control.release_focus()


# The CPU player whose co-op shop column holds the control, or -1.
func _cpu_column_player(control: Control) -> int:
	var cs = get_tree().current_scene
	if control == null or cs == null or not cs.has_method("_get_coop_player_container"):
		return -1
	for b in bots:
		var pi: int = b["B"]
		if pi < 0 or pi >= RunData.get_player_count():
			continue
		var pc = cs._get_coop_player_container(pi)
		if pc != null and pc.is_a_parent_of(control):
			return pi
	return -1


# Focus emulators of the humans in co-op ({player: control}); Utils.get_focus_emulator as in the game code.
func _human_focus() -> Dictionary:
	var r := {}
	if not RunData.is_coop_run:
		return r
	for i in _humans():
		var fe = Utils.get_focus_emulator(i)
		if fe != null:
			r[i] = fe.focused_control
	return r


func _human_focus_restore(hf: Dictionary) -> void:
	for i in hf:
		var fe = Utils.get_focus_emulator(i)
		var c = hf[i]
		if fe != null and c != null and is_instance_valid(c) and c.is_visible_in_tree() and fe.focused_control != c:
			fe.set_deferred("focused_control", c)
			printerr("BRIDGE meca focus restore player=", i, " ", c.get_path())


# --bridge-cpu-test-meca-focus=1: after a CPU meca upgrade (call_deferred, after the game's deferred calls) the focus
# emulator of every human against the state before the upgrade, and the native focus owner (empty with emulators).
func _meca_focus_check(hf: Dictionary, mm: int, fix: bool) -> void:
	var now := _human_focus()
	var same := true
	for i in hf:
		same = same and now.get(i) == hf[i]
	var vp := get_viewport()
	var owner = vp.gui_get_focus_owner() if vp != null else null
	printerr("BRIDGE cpu test meca focus fix=", fix, " mouse_hidden=", mm == Input.MOUSE_MODE_HIDDEN, " same=", same,
		" before=", _focus_paths(hf), " after=", _focus_paths(now), " native=", owner.get_path() if owner != null else "-")


func _focus_paths(hf: Dictionary) -> Dictionary:
	var r := {}
	for i in hf:
		var c = hf[i]
		r[i] = str(c.get_path()) if c != null and is_instance_valid(c) else "-"
	return r


# --bridge-cpu-test-focus-log=1 (diagnosing "Focus emulator signal not triggered"): every focus_entered, focus_exited
# and mouse_entered of a scene control in the log, with whether the focus emulator set that control (FocusEmulatorSignal).
func _focus_log_connect(n: Node) -> void:
	if n is Control:
		for s in ["focus_entered", "focus_exited", "mouse_entered"]:
			if not n.is_connected(s, self, "_focus_log"):
				var _e = n.connect(s, self, "_focus_log", [n, s])
	for c in n.get_children():
		_focus_log_connect(c)


func _focus_log(n: Control, s: String) -> void:
	var fe = get_node_or_null("/root/FocusEmulatorSignal")
	var ok = fe != null and fe._control == n
	if not ok:
		printerr("BRIDGE focus log ", s, " ", n.get_path(), " emulator=", ok, " mouse=",
			get_viewport().get_mouse_position(), " frame=", cpu_frames, " fe=", fe._control if fe != null else null)


# --bridge-cpu-test-pad=1: pad events through Input.parse_input_event as from a
# real device, every 4 frames from 20. Human pad 0 adds n CPUs from --bridge-cpu-test-cpus: View (CPU_PAD_ADD) adds the
# _cpu_policy variant, R3 (CPU_PAD_ADD_ALT) the _cpu_alt variant; L3 (CPU_PAD_REMOVE) removes the last one, View from
# pad 3 (no player in the team) changes nothing, Shift+F9 adds _cpu_alt, L3 removes it, and the last step adds the
# removed CPU back. After each step the CPU count and the variant of the last CPU against the expected ones, at the end
# "BRIDGE cpu test pad ok=…" (smoke test).
func _test_pad_press(device: int, button: int) -> void:
	for pressed in [true, false]:
		var e := InputEventJoypadButton.new()
		e.device = device
		e.button_index = button
		e.pressed = pressed
		Input.parse_input_event(e)


func _test_pad_key_shift_f9() -> void:
	for pressed in [true, false]:
		var e := InputEventKey.new()
		e.scancode = KEY_F9
		e.physical_scancode = KEY_F9
		e.shift = true
		e.pressed = pressed
		Input.parse_input_event(e)


func _test_pad_steps(n: int) -> void:
	var vs: Array = Array(_arg("cpu-test-cpus", "helper").split(","))
	var steps := []
	for k in n:
		var v: String = vs[k] if k < vs.size() else _cpu_policy()
		steps.append(["r3" if v == _cpu_alt() else "view", 0, CPU_PAD_ADD_ALT if v == _cpu_alt() else CPU_PAD_ADD, v])
	var last: Array = steps[steps.size() - 1] if n > 0 else ["view", 0, CPU_PAD_ADD, _cpu_policy()]
	steps.append(["l3", 0, CPU_PAD_REMOVE, ""])
	steps.append(["view_unjoined", 3, CPU_PAD_ADD, ""])
	steps.append(["shift_f9", -1, -1, _cpu_alt()])
	steps.append(["l3", 0, CPU_PAD_REMOVE, ""])
	steps.append([last[0], 0, last[2], last[3]])
	var want := [0]
	for s in steps:
		var w: int = want[want.size() - 1]
		if s[0] in ["view", "r3", "shift_f9"]:
			w += 1
		elif s[0] == "l3":
			w -= 1
		want.append(w)
	var k := (cpu_frames - 20) / 4
	if cpu_frames < 20 or (cpu_frames - 20) % 4 != 0 or k > steps.size():
		return
	if k > 0:
		var st: Array = steps[k - 1]
		var ok: bool = bots.size() == want[k]
		var got := ""
		if ok and st[3] != "" and not bots.empty():
			got = bots[bots.size() - 1]["variant"]
			ok = got == st[3]
		test_pad_ok = test_pad_ok and ok
		printerr("BRIDGE cpu test pad step=", k, " ", st[0], " dev=", st[1], " bots=", bots.size(),
			" want=", want[k], " variant=", got, " want_variant=", st[3], " ok=", ok)
	if k < steps.size():
		if steps[k][0] == "shift_f9":
			_test_pad_key_shift_f9()
		else:
			_test_pad_press(steps[k][1], steps[k][2])
	else:
		printerr("BRIDGE cpu test pad ok=", test_pad_ok, " players=", CoopService.connected_players)


# The current CPU's port free of a Brobot.exe being closed (cpu_proc_reap) and of other CPUs. A CPU removed while its exe
# was still unpacking and immediately added again (View after L3, pad test 8.11) got the same port: the old exe
# occupied it later, the bridge connected to the old one, the closing control connection hit the new one, and OS.kill hit the old one's
# bootstrap process (_MEI was left behind). Then the first free port from --bridge-port upward.
func _cpu_free_port() -> void:
	var busy := []
	for r in cpu_proc_reap:
		busy.append(r[2])
	for b in bots:
		if b["dev"] != dev:
			busy.append(b["port"])
	if not port in busy:
		return
	var base := _port_base()
	for p in range(base, base + 32):
		if not p in busy:
			print("BRIDGE cpu dev=", dev, " port ", port, " busy (Brobot closing or other CPU), using ", p)
			port = p
			return


# Shop screenshot with the CPU portrait: the CPU sign visible on a UI control (character icon in the CPU column's inventory).
func _icon_mark_shown() -> bool:
	for m in _marks:
		if is_instance_valid(m) and m.get_parent() is Control and m.is_visible_in_tree():
			return true
	return false


# --- native game: own Brobot.exe, a free port, handshake, reads with a limit (report from the v1.2.1 zip) ---
# First CPU port: --bridge-port, without it 7777 (containers, tests) or 47770 in the native game (on a user's computer
# ASUS Armoury Crate listened on 7778; 7777 and up are common ports of games and tools).
func _port_base() -> int:
	return int(_arg("port", "47770" if cpu_native else "7777"))


func _cpu_native_start(next_port: bool) -> bool:
	if tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		_cpu_say("connected (port %d)" % port)
		_cpu_note_clear()
		return true
	var prog := _cpu_program()
	var exe: String = prog[0]
	if cpu_test and test_lost_ms > 0 and test_fail_left > 0 and cur == 0:
		test_fail_left -= 1
		printerr("BRIDGE cpu test cpu_fail start failed dev=", dev, " left=", test_fail_left)
		exe = ""
	if exe == "" or not File.new().file_exists(exe):
		_cpu_say("no %s (%s)" % [_cpu_exe(), exe],
			"nie wystartował, brak pliku %s obok gry" % _cpu_exe(), "did not start, %s is missing next to the game" % _cpu_exe())
		return false
	_cpu_proc_kill()
	_cpu_free_port()
	var p := _cpu_port_probe(port + 1 if next_port else port)
	if p < 0:
		_cpu_say("no free port from %d" % _port_base(),
			"nie wystartował, wszystkie porty zajęte", "did not start, no free local port")
		return false
	if p != port:
		print("BRIDGE cpu dev=", dev, " port ", port, " -> ", p)
	port = p
	# handshake token: Brobot.exe sends it back in its reply to hello (without the game RNG)
	var tok := "%d_%d_%d" % [OS.get_unix_time(), OS.get_ticks_usec() % 1000000007, dev]
	var cpu_args := ["--policy", variant, "--port", str(port), "--hello-token", tok, "--game-pid", str(OS.get_process_id())]
	# --bridge-cpu-log=1 (launcher -Log): every co-op CPU writes its run log, as in _cpu_connect_start
	if _arg("cpu-log", "0") == "1":
		cpu_args.append("--log")
	var pargs: Array = prog.duplicate()
	pargs.pop_front()
	cpu_proc_pid = OS.execute(exe, PoolStringArray(pargs + cpu_args), false)
	print("BRIDGE Brobot pid=", cpu_proc_pid, " dev=", dev, " policy=", variant, " port=", port)
	cpu_proc_t0 = OS.get_ticks_msec()
	cpu_retry_at = 0
	cpu_connecting = true
	bots[cur]["hs_at"] = 0
	bots[cur]["hs_token"] = tok
	_cpu_say("starting Brobot...")
	return true


# First port from p0 (cycling base..base+31) not held by another CPU or a closing Brobot and on which a listener on
# 127.0.0.1 can be opened (held by another program: skipped); -1 when there is none.
func _cpu_port_probe(p0: int) -> int:
	var busy := []
	for r in cpu_proc_reap:
		busy.append(r[2])
	for b in bots:
		if b["dev"] != dev:
			busy.append(b["port"])
	var base := _port_base()
	for k in 32:
		var p := base + posmod(p0 - base + k, 32)
		if p in busy:
			continue
		# smoke test (noprobe option): no listener check, Brobot.exe on a taken port, the handshake path works
		if cpu_test and _arg("cpu-test-noprobe", "0") == "1":
			return p
		var srv := TCP_Server.new()
		var ok := srv.listen(p, "127.0.0.1") == OK
		srv.stop()
		if ok:
			return p
		print("BRIDGE cpu dev=", dev, " port ", p, " used by another program, skipped")
	return -1


func _hs_close(b: Dictionary) -> void:
	if b.get("hs") != null:
		b["hs"].disconnect_from_host()
	b["hs"] = null
	b["hs_at"] = 0


# Every frame while connecting: the handshake socket connects to the Brobot port (an attempt every 250 ms), sends hello
# once connected and checks the reply without blocking (bytes already received). A good reply: the socket becomes the
# CPU's tcp. A wrong reply, none within HELLO_MS or Brobot.exe ended before connecting: the next port and a new Brobot.exe
# (up to CPU_TRIES).
func _cpu_native_poll() -> bool:
	var b: Dictionary = bots[cur]
	var now := OS.get_ticks_msec()
	var hs = b["hs"]
	if hs != null and b["hs_at"] > 0:
		# non-blocking read: get_partial_data into the bot buffer, the frame once complete
		var pr = hs.get_partial_data(4096)
		if pr[0] != OK:
			return _cpu_native_again("disconnected before the reply to hello")
		var buf: PoolByteArray = b["hs_buf"]
		buf.append_array(pr[1])
		b["hs_buf"] = buf
		var r := _hs_parse(buf)
		if not r.empty():
			if r.get("type", "") == "hello" and r.get("app", "") == "brotato-brobot" \
					and int(r.get("nonce", -1)) == b["hs_nonce"] \
					and str(r.get("token", "")) == b["hs_token"]:
				tcp = hs
				b["hs"] = null
				b["hs_at"] = 0
				b["cpu_tries"] = 0
				cpu_connecting = false
				print("BRIDGE connected Brobot dev=", dev, " after ms=", now - cpu_proc_t0, " hello ok")
				_cpu_say("connected (port %d)" % port)
				_cpu_note_clear()
				return true
			return _cpu_native_retry("wrong reply to hello: %s" % str(r).left(120))
		if buf.size() > 4100:
			return _cpu_native_retry("reply to hello too long")
		if now >= b["hs_at"]:
			return _cpu_native_again("no reply to hello within %d ms" % HELLO_MS)
		return true
	if hs != null:
		var st: int = hs.get_status()
		if st == StreamPeerTCP.STATUS_CONNECTED:
			hs.set_no_delay(true)
			# nonce without the game RNG (randi would change the run's random draws)
			b["hs_nonce"] = int(OS.get_ticks_usec() % 1000000007)
			var m := to_json({"type": "hello", "nonce": b["hs_nonce"]}).to_utf8()
			hs.put_32(m.size())
			var _e = hs.put_data(m)
			b["hs_buf"] = PoolByteArray()
			b["hs_at"] = now + HELLO_MS
			return true
		if st == StreamPeerTCP.STATUS_CONNECTING:
			return true
		_hs_close(b)
	if now - cpu_proc_t0 > CPU_PROC_WAIT_MS:
		b["cpu_tries"] = 0
		return _cpu_native_fail("%s is not responding on 127.0.0.1:%d" % [_cpu_exe(), port])
	if now >= cpu_retry_at:
		cpu_retry_at = now + 250
		if cpu_proc_pid > 0 and not OS.is_process_running(cpu_proc_pid):
			return _cpu_native_retry("%s ended before connecting" % _cpu_exe())
		var s := StreamPeerTCP.new()
		if s.connect_to_host("127.0.0.1", port) == OK:
			b["hs"] = s
	return true


# Reply frame (32-bit LE length + JSON) from the handshake buffer; {} while incomplete, {"type": "?"} for a bad length.
func _hs_parse(buf: PoolByteArray) -> Dictionary:
	if buf.size() < 4:
		return {}
	var n: int = buf[0] | (buf[1] << 8) | (buf[2] << 16) | (buf[3] << 24)
	if n <= 0 or n > 4096:
		return {"type": "?", "len": n}
	if buf.size() < 4 + n:
		return {}
	var p = parse_json(buf.subarray(4, 3 + n).get_string_from_utf8())
	return p if p is Dictionary and not p.empty() else {"type": "?"}


# Handshake without a reply (see HS_SAME_MS): with --bridge-cpu-hs-same=1, no reply bytes, the started Brobot running
# and less than HS_SAME_MS since its start, the next connect goes to the same port in 250 ms; otherwise
# _cpu_native_retry (the next port and a new Brobot).
func _cpu_native_again(why: String) -> bool:
	var b: Dictionary = bots[cur]
	var buf: PoolByteArray = b["hs_buf"]
	if _arg("cpu-hs-same", "1" if OS.get_name() == "OSX" else "0") == "1" and buf.size() == 0 and cpu_proc_pid > 0 \
			and OS.is_process_running(cpu_proc_pid) and OS.get_ticks_msec() - cpu_proc_t0 < HS_SAME_MS:
		_hs_close(b)
		cpu_retry_at = OS.get_ticks_msec() + 250
		print("BRIDGE cpu dev=", dev, " port ", port, ": ", why, ", Brobot running: connecting again on the same port")
		return true
	return _cpu_native_retry(why)


func _cpu_native_retry(why: String) -> bool:
	var b: Dictionary = bots[cur]
	_hs_close(b)
	cpu_connecting = false
	b["cpu_tries"] += 1
	print("BRIDGE cpu dev=", dev, " port ", port, ": ", why)
	if b["cpu_tries"] > CPU_TRIES:
		b["cpu_tries"] = 0
		return _cpu_native_fail("%s did not connect (%s)" % [_cpu_exe(), why])
	if not _cpu_native_start(true):
		return not _in_char_selection()
	return true


# Like the end of the limit in _cpu_poll_connect: on character selection the CPU is removed, in a run a later retry.
func _cpu_native_fail(text: String) -> bool:
	cpu_connecting = false
	_cpu_proc_kill()
	if _in_char_selection() or B < 0:
		_cpu_say(text + " (log in the BrotatoBrobot/runs folder)",
			"nie wystartował w %d s, spróbuj dodać go jeszcze raz" % (CPU_PROC_WAIT_MS / 1000),
			"did not start within %d s, try adding it again" % (CPU_PROC_WAIT_MS / 1000))
	else:
		_cpu_say_retry(text)
	return not _in_char_selection()


# nbytes bytes of the reply by the deadline t (ms) through get_partial_data (no blocking get_data); null: disconnected
# or past the limit.
func _read_exact(nbytes: int, t: int):
	var out := PoolByteArray()
	while out.size() < nbytes:
		var r = tcp.get_partial_data(nbytes - out.size())
		if r[0] != OK:
			return null
		if r[1].size() > 0:
			out.append_array(r[1])
		elif OS.get_ticks_msec() >= t:
			return null
		else:
			OS.delay_usec(200)
	return out


# _recv of the native game: the Brobot reply within RECV_MS; longer counts as a lost connection (the game goes on,
# the CPU stands).
func _recv_native(msg: Dictionary) -> Dictionary:
	var t0 := OS.get_ticks_usec() if prof_on else 0
	var t := OS.get_ticks_msec() + RECV_MS
	var data = null
	var h = _read_exact(4, t)
	if h != null:
		var n: int = h[0] | (h[1] << 8) | (h[2] << 16) | (h[3] << 24)
		data = _read_exact(n, t) if n >= 0 else null
	if prof_on:
		_pa("wait", t0)
	if data == null:
		printerr("BRIDGE harness gone", " (no reply in %d ms)" % RECV_MS if OS.get_ticks_msec() >= t else "")
		_cpu_lost("Harness Brobot disconnected: the CPU player stands still.")
		return {}
	var p = parse_json(data.get_string_from_utf8())
	if cpu_test and test_lost_ms > 0 and not test_kill_resumed and cur == 0 and str(msg.get("type", "")) != "meta":
		test_kill_resumed = true
		printerr("BRIDGE cpu test cpu_kill resumed dev=", dev, " type=", msg.get("type", ""), " ms=", OS.get_ticks_msec() - test_lost_ms)
	return p if p is Dictionary else {}


# --bridge-enemy-scaling=H,D,S (evaluating variants at a higher difficulty): the "Enemy scaling" sliders from the game
# options (ProgressData.settings.enemy_scaling: health, damage, speed; in the menu 0.25–2.0 / 0.25–2.0 / 0.25–1.5), which
# RunData.reset copies to current_run_accessibility_settings (run_data.gd:779). Speed also scales charges and
# projectiles. Without the argument the game's settings stay (1.0 in a container); the native game from the menu does
# not use this path.
# A bad value (not 3 values, a non-number or <= 0) ends the game with code 7 instead of a silent run on the game's
# settings. With --bridge-resume it is also called after resume_from_state, which overwrites the scaling from the state.
func _apply_enemy_scaling() -> void:
	var es := _arg("enemy-scaling", "")
	if es != "":
		var v := es.split(",")
		var ok := v.size() == 3
		for x in v:
			ok = ok and x.is_valid_float() and float(x) > 0.0
		if not ok:
			printerr("BRIDGE enemy_scaling: bad argument ", es, " (H,D,S, three numbers > 0)")
			get_tree().quit(7)
			return
		ProgressData.settings.enemy_scaling = {"health": float(v[0]), "damage": float(v[1]), "speed": float(v[2])}
		printerr("BRIDGE enemy_scaling=", ProgressData.settings.enemy_scaling)
	RunData.current_run_accessibility_settings = ProgressData.settings.enemy_scaling.duplicate()
