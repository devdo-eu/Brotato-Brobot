extends Node

# Brotato-BotPlayer mod for Godot Mod Loader (6.3.0 in game 1.2.0.1): adds the bridge (bridge.gd) as the node /root/Bridge,
# like an autoload in override.cfg. The bot_player_mod meta enables in the bridge the native co-op settings with CPU
# (the game from Steam starts without --bridge-* options). Platform and DLC ownership stay with the game (Steam).


func _init() -> void:
	Engine.set_meta("bot_player_mod", true)


func _ready() -> void:
	# after the game autoloads (ProgressData, RunData, CoopService), before the first menu scene
	call_deferred("_add_bridge")


func _add_bridge() -> void:
	if get_node_or_null("/root/Bridge") != null:
		return
	var b = load(get_script().resource_path.get_base_dir().plus_file("bridge.gd")).new()
	b.name = "Bridge"
	get_tree().root.add_child(b)
