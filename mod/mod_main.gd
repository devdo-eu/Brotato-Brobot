extends Node

# Brotato-Brobot mod for Godot Mod Loader (6.3.0 in game 1.2.0.1, also loads in 1.2.0.7 and 1.2.0.8): adds the
# bridge (bridge.gd) as the node /root/Bridge, like an autoload in override.cfg. The bot_player_mod meta enables in the
# bridge the native co-op settings with CPU (the game from Steam starts without --bridge-* options). Platform and DLC
# ownership stay with the game (Steam).
#
# Workshop zip (mod/build_mod.sh with WIN=, LINUX=, COMMON=): the CPU player program rides in bin/ inside the zip, since
# the Workshop item holds the zip alone. A file inside a resource pack cannot be executed, so at start the mod copies
# the part for this system to user://brobot/<version>/ (only the files whose sha256 differs or that are missing) and
# tells the bridge the directory through the brobot_exe_dir meta. Copies of other versions are removed.
# After a complete copy the mod writes bin/STAMP (sha256 over all bin/ files, mod/build_mod.sh) into <copy>/.ok; while
# .ok matches STAMP and the program files are there, later starts skip the sha256 comparison of every file.
#   bin/VERSION         the package version (directory name)
#   bin/STAMP           identity of the bin/ contents (sha256 of the list of file hashes)
#   bin/windows/        python/ (the official Python embeddable package from python.org, signed by the PSF) and
#                       app/ (brobot_main.py and the harness modules, brobot_nn.dll); the bridge starts python/pythonw.exe
#                       with app/native/brobot_main.py, so the package has no executable of our own on Windows
#   bin/linux/Brobot    the Linux program
#   bin/common/         the RL weights: next to the harness modules on Windows (app/harness), next to Brobot on Linux
# Without bin/ (zip from the GitHub release) nothing is copied and the bridge looks next to the game.

const COMMON_TO := {"windows": "app/harness", "linux": ""}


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


func _os_part() -> String:
	match OS.get_name():
		"Windows":
			return "windows"
		"X11", "Server":
			return "linux"
	return ""


func _unpack_bin() -> void:
	var src := _mod_dir().plus_file("bin")
	var part := _os_part()
	var vf := File.new()
	if part == "" or vf.open(src.plus_file("VERSION"), File.READ) != OK:
		return
	var ver := vf.get_line().strip_edges()
	vf.close()
	if ver == "" or not ver.is_valid_filename():
		push_warning("Brobot: bad bin/VERSION")
		return
	var t0 := OS.get_ticks_msec()
	var dst := "user://brobot".plus_file(ver)
	var stamp := _read_line(src.plus_file("STAMP"))
	var entry: Array = ["python/pythonw.exe", "app/native/brobot_main.py"] if part == "windows" else ["Brobot"]
	# the bridge looks into this directory first and falls back to the game directory; with a failed copy its message
	# names the missing file here
	Engine.set_meta("brobot_exe_dir", ProjectSettings.globalize_path(dst))
	if stamp != "" and _read_line(dst.plus_file(".ok")) == stamp and _all_exist(dst, entry):
		print("Brobot: bin %s ready (stamp) in %d ms" % [ver, OS.get_ticks_msec() - t0])
		_remove_other_versions(ver)
		return
	# [source file, target file]: the system's part as it is, the weights into the system's place for them
	var pairs := []
	for rel in _list_files(src.plus_file(part)):
		pairs.append([src.plus_file(part).plus_file(rel), dst.plus_file(rel)])
	var common_dst: String = dst.plus_file(COMMON_TO[part]) if COMMON_TO[part] != "" else dst
	for rel in _list_files(src.plus_file("common")):
		pairs.append([src.plus_file("common").plus_file(rel), common_dst.plus_file(rel)])
	if pairs.empty():
		return
	var d := Directory.new()
	var f := File.new()
	var ok := true
	var copied := 0
	d.remove(dst.plus_file(".ok"))
	for p in pairs:
		var s: String = p[0]
		var t: String = p[1]
		if f.file_exists(t) and f.get_sha256(t) == f.get_sha256(s):
			continue
		if d.make_dir_recursive(t.get_base_dir()) != OK or not _copy(s, t):
			ok = false
			push_warning("Brobot: cannot copy %s to %s" % [s, t])
		else:
			copied += 1
	print("Brobot: bin %s checked in %d ms, %d of %d files copied%s" % [ver, OS.get_ticks_msec() - t0, copied, pairs.size(),
		"" if ok else ", copy failed"])
	if ok:
		if stamp != "" and f.open(dst.plus_file(".ok"), File.WRITE) == OK:
			f.store_line(stamp)
			f.close()
		_remove_other_versions(ver)


func _read_line(path: String) -> String:
	var f := File.new()
	if f.open(path, File.READ) != OK:
		return ""
	var s := f.get_line().strip_edges()
	f.close()
	return s


func _all_exist(root: String, rels: Array) -> bool:
	var f := File.new()
	for r in rels:
		if not f.file_exists(root.plus_file(r)):
			return false
	return true


# Files under directory root (paths relative to it, with subdirectories), empty when it does not exist.
func _list_files(root: String) -> Array:
	var out := []
	var todo := [""]
	while not todo.empty():
		var rel: String = todo.pop_back()
		var d := Directory.new()
		if d.open(root.plus_file(rel) if rel != "" else root) != OK:
			continue
		d.list_dir_begin(true, true)
		var n := d.get_next()
		while n != "":
			var r: String = rel.plus_file(n) if rel != "" else n
			if d.current_is_dir():
				todo.append(r)
			else:
				out.append(r)
			n = d.get_next()
		d.list_dir_end()
	return out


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


# Copies of earlier versions: removed when possible (a file of a running CPU program stays until the next start).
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
		_remove_tree("user://brobot".plus_file(o))


func _remove_tree(p: String) -> void:
	var files := _list_files(p)
	var e := Directory.new()
	var dirs := {}
	for r in files:
		e.remove(p.plus_file(r))
		var b: String = r.get_base_dir()
		while b != "" and b != ".":
			dirs[b] = true
			b = b.get_base_dir()
	# deepest directories first
	var ds := dirs.keys()
	ds.sort_custom(self, "_longer_first")
	for r in ds:
		e.remove(p.plus_file(r))
	e.remove(p)


func _longer_first(a: String, b: String) -> bool:
	return a.length() > b.length()
