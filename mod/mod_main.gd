extends Node

# Brotato-Brobot mod for Godot Mod Loader (6.3.0 in game 1.2.0.1): adds the bridge (bridge.gd) as the node /root/Bridge,
# like an autoload in override.cfg. The bot_player_mod meta enables in the bridge the native co-op settings with CPU
# (the game from Steam starts without --bridge-* options). Platform and DLC ownership stay with the game (Steam).
#
# Workshop zip (mod/build_mod.sh with BIN=...): the CPU player program and its weights ride in bin/ inside the zip, since
# the Workshop item holds the zip alone. A file inside a resource pack cannot be executed, so at start the mod copies
# bin/ to user://brobot/<version>/ (only the files whose sha256 differs or that are missing; on Windows the Linux
# binary is skipped and the other way round; bin/Brobot-linux becomes Brobot) and tells the bridge the directory through
# the brobot_exe_dir meta. Copies of other versions are removed. Without bin/ (zip from the GitHub release) nothing
# is copied and the bridge looks next to the game.

const BIN_EXE_WIN := "Brobot.exe"
const BIN_EXE_LINUX := "Brobot-linux"  # unpacked as Brobot (the name the bridge starts on Linux)


func _init() -> void:
	Engine.set_meta("bot_player_mod", true)
	_unpack_bin()


func _ready() -> void:
	# after the game autoloads (ProgressData, RunData, CoopService), before the first menu scene
	call_deferred("_add_bridge")


func _add_bridge() -> void:
	if get_node_or_null("/root/Bridge") != null:
		return
	var b = load(_mod_dir().plus_file("bridge.gd")).new()
	b.name = "Bridge"
	get_tree().root.add_child(b)


func _mod_dir() -> String:
	return get_script().resource_path.get_base_dir()


func _unpack_bin() -> void:
	var src := _mod_dir().plus_file("bin")
	var vf := File.new()
	if vf.open(src.plus_file("VERSION"), File.READ) != OK:
		return
	var ver := vf.get_line().strip_edges()
	vf.close()
	if ver == "" or not ver.is_valid_filename():
		push_warning("Brobot: bad bin/VERSION")
		return
	var skip := BIN_EXE_LINUX if OS.get_name() == "Windows" else BIN_EXE_WIN
	var names := []
	var d := Directory.new()
	if d.open(src) != OK:
		return
	d.list_dir_begin(true, true)
	var n := d.get_next()
	while n != "":
		if not d.current_is_dir() and n != skip:
			names.append(n)
		n = d.get_next()
	d.list_dir_end()
	var dst := "user://brobot".plus_file(ver)
	if d.make_dir_recursive(dst) != OK:
		push_warning("Brobot: cannot create " + dst)
		return
	var f := File.new()
	var ok := true
	for nm in names:
		var s: String = src.plus_file(nm)
		var t: String = dst.plus_file("Brobot" if nm == BIN_EXE_LINUX else nm)
		if f.file_exists(t) and f.get_sha256(t) == f.get_sha256(s):
			continue
		if not _copy(s, t):
			ok = false
			push_warning("Brobot: cannot copy %s to %s" % [nm, t])
	if ok:
		Engine.set_meta("brobot_exe_dir", ProjectSettings.globalize_path(dst))
		_remove_other_versions(ver)


func _copy(s: String, t: String) -> bool:
	var a := File.new()
	if a.open(s, File.READ) != OK:
		return false
	var buf := a.get_buffer(a.get_len())
	a.close()
	# written under a temporary name and renamed, so an interrupted copy never leaves a truncated program
	var tmp := t + ".part"
	var b := File.new()
	if b.open(tmp, File.WRITE) != OK:
		return false
	b.store_buffer(buf)
	b.close()
	var d := Directory.new()
	if d.file_exists(t) and d.remove(t) != OK:
		d.remove(tmp)
		return false
	return d.rename(tmp, t) == OK


# Copies of earlier versions: removed when possible (a file of a running Brobot.exe stays until the next start).
func _remove_other_versions(ver: String) -> void:
	var d := Directory.new()
	if d.open("user://brobot") != OK:
		return
	var olds := []
	d.list_dir_begin(true, true)
	var n := d.get_next()
	while n != "":
		if d.current_is_dir() and n != ver:
			olds.append(n)
		n = d.get_next()
	d.list_dir_end()
	for o in olds:
		var p: String = "user://brobot".plus_file(o)
		var e := Directory.new()
		if e.open(p) != OK:
			continue
		var files := []
		e.list_dir_begin(true, true)
		var m := e.get_next()
		while m != "":
			if not e.current_is_dir():
				files.append(m)
			m = e.get_next()
		e.list_dir_end()
		for fl in files:
			e.remove(p.plus_file(fl))
		d.remove(p)
