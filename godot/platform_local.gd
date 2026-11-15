extends "res://singletons/platforms/local.gd"

# Autoload Platform for headless games in Docker (run.py), without Steam: the game sees the LOCAL platform.
# No DLC is ever owned here; DLC content is available only through Steam.


func get_type_as_string() -> String:
	return PlatformType.get_type_as_string(get_type())


func is_dlc_owned(_dlc_my_id: String) -> bool:
	return false
