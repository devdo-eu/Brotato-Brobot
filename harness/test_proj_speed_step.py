"""Test of lag_predict._shots with proj_speed_step (bridge, field 1.2.0.1 speed_change_after_each_projectile):
projectile i of a series flies with proj_speed + step x i; without the field all use proj_speed as before.
Run: python3 test_proj_speed_step.py (in the brotato-botplayer/harness container, harness directory)."""
import math
import lag_predict


def speeds(e):
    old = {"enemies": [e]}
    out = lag_predict._shots(old, 0.3, lambda t: (300.0, 0.0), 0.0, 0.0)
    return [round(math.hypot(*p["vel"])) for p in out]


base = {"attack": "shoot", "state": "aiming", "shot_in": 0.1, "pos": [0.0, 0.0], "n_proj": 4, "proj_speed": 400}
assert speeds(dict(base)) == [400, 400, 400, 400], speeds(dict(base))
assert speeds(dict(base, proj_speed_step=150)) == [400, 550, 700, 850], speeds(dict(base, proj_speed_step=150))
# a negative step (dilophosaurus -20) and a drop to zero do not give a negative speed
assert speeds(dict(base, proj_speed=30, proj_speed_step=-20)) == [30, 10, 0, 0]
# constant spread: consecutive angles get consecutive i
sp = speeds(dict(base, proj_spread=0.5, spread_const=True, proj_speed_step=100))
assert sp == [400, 500, 600, 700], sp
print("ok")
