"""Test of the solo SHOT_PRED switch: predicted shooter shots during the shot animation.
Without the switch state and decision are as before; with the switch the projectile exists from t_from, the series speed comes from
proj_speed_step, and solo reacts to the fast projectile of the series (shooter 600 px, series 400/550/700 does not arrive within HORIZON, with step 650 the fastest 1700 px/s arrives). Run: python3 test_shot_pred.py (harness directory)."""
import math
import kinematics
import policies


def state(enemies):
    return {"player": {"pos": [1000.0, 700.0], "speed": 450.0, "r": 21, "vel": [0.0, 0.0], "hp": 20, "max_hp": 20},
            "enemies": enemies, "projectiles": [], "materials": [], "consumables": [], "map": [0, 0, 2000, 1400],
            "wave": 5}


shooter = {"id": 1, "type": "brachiosaurus_stats", "pos": [1600.0, 700.0], "vel": [0.0, 0.0], "r": 20, "attack": "shoot",
           "state": "aiming", "shot_in": 0.1, "n_proj": 3, "proj_speed": 400, "proj_speed_step": 150}

# 1. predicted projectiles: series speeds, t_from, position moved back by vel x t_from
m = policies.SoloMoveCharge(1)
pr = m._pred_shots(state([dict(shooter)]))
assert [round(math.hypot(*p["vel"])) for p in pr] == [400, 550, 700], pr
assert all(p["t_from"] == 0.1 for p in pr)
assert abs(pr[0]["pos"][0] - (1600.0 + 400 * 0.1)) < 1e-6, pr[0]
# shooter outside the animation or with a distant shot: no prediction
assert m._pred_shots(state([dict(shooter, state="moving")])) == []
assert m._pred_shots(state([dict(shooter, shot_in=0.9)])) == []

# 2. kinematics: t_from in the threat; time_to_contact does not report contact before t_from
th = kinematics.threats(dict(state([]), projectiles=pr))
assert all(t["t_from"] == 0.1 for t in th)
assert "t_from" not in kinematics.threats(dict(state([]), projectiles=[{"pos": [0, 0], "vel": [1, 0], "r": 8}]))[0]
tt = kinematics.time_to_contact(dict(state([]), projectiles=pr), th)
assert tt and min(t["ttc"] for t in tt) >= 0.1, tt

# 3. decision: without the switch solo does not see the shot (state without projectiles), with the switch it leaves the line of fire
off = policies.SoloMoveCharge(1)
on = policies.SoloMoveCharge(1)
on.SHOT_PRED = 1
d_off = off.decide(state([dict(shooter, proj_speed_step=650)]))["dir"]
d_on = on.decide(state([dict(shooter, proj_speed_step=650)]))["dir"]
d_on0 = policies.SoloMoveCharge(1)
d_on0.SHOT_PRED = 1
d_slow = d_on0.decide(state([dict(shooter)]))["dir"]
assert d_off == 0 and d_slow == 0, (d_off, d_slow)
print("direction without prediction", d_off, "with prediction", d_on, policies.DIRS[d_on])
assert d_on != 0, d_on  # reacts to the fastest projectile of the series (escape or dodge)
print("ok")
