# Brotato-Brobot: details

The main [README](../README.md) covers installing and playing. These pages are for players who want to know how it
works, and for developers.

## How it works

The launcher copies the game's executable and `.pck` into the mod folder and starts that copy with a small script,
the bridge (`godot/bridge.gd`), loaded through `override.cfg`. Your game folder and save files are only read. When you
add a CPU player, the bridge joins it to the co-op team like a gamepad and starts one CPU player process for it (on
Windows the official Python in the package runs `app\native\brobot_main.py`, on Linux the `Brobot` binary). The
Workshop mod loads the same bridge through Godot Mod Loader, without the launcher. The two talk over a local TCP
port: many times per second during a wave the bridge sends the state of the wave and gets back a direction to move; in
the shop and on level-ups it sends the offer and gets back a choice. The weapon aiming is the game's own.

What a CPU player knows during a wave: of the enemies and projectiles it dodges only those inside the screen frame and,
in a fog wave, inside the light radius. Spawn warnings, materials, consumables, trees and teammates it knows on the whole
map, also off screen. Helper also picks the enemy to walk to from the whole map; the RL nets get only enemies in view.

- Helper: hand-written rules for movement (`helper`) and the shop (`helper_shop`).
- RL: a small transformer for movement, first copied from Helper's choices and then trained further with
  reinforcement learning (PPO) in headless co-op games, and a learned shop model; both run on the CPU through a small C
  kernel (`brobot_nn`, AVX-VNNI, AVX2 or a plain fallback), about 2 ms per decision with AVX2.

## Pages

- [PLAYING.md](PLAYING.md): every launcher option (Windows and Linux), the Mod Loader zip, the update check, logs and
  troubleshooting
- [LINUX.md](LINUX.md): the Linux and Steam Deck build: requirements, what was tested and how
- [MACOS.md](MACOS.md): running from a git clone on macOS (experimental): requirements, launcher options, what was
  tested
- [RESULTS.md](RESULTS.md): all test series, statistics and weight checksums
- [COOP_SCALING.md](COOP_SCALING.md): how the game scales with 1–4 players and what the CPUs do about it
- [HARNESS.md](HARNESS.md): headless games in Docker, policies, training
- [BUILDING.md](BUILDING.md): building the Windows part, the Linux binary and the release packages from source,
  repository layout, tests

## Results in short

Paired series at danger 6 with both DLC, endless mode, RL against Helper (both sides with the same code):

| Team | RL side | Seeds | Pairs | Last wave, RL − Helper | Wins RL / Helper |
| --- | --- | --- | --- | --- | --- |
| 2 CPU | v2 movement, `helper_shop` | 6001–6200 | 200 | +0.84 uncapped (p < 0.001) | 194 / 186 |
| 3 CPU | RL CPU of v1.2 (v2, S3 shop) | 1101–1220 | 120 | +0.03 capped at wave 20 (p 0.73), −0.04 uncapped (p 0.89) | 117 / 115 |
| 4 CPU | v2 movement, `helper_shop` | 1101–1220 | 120 | +0.32 uncapped (p 0.44) | 110 / 106 |

With 2 and 4 CPU together (320 pairs) v2 against Helper: Δ +0.65 (p 0.001). v2 against u430 (both with the
`helper_shop`): 2 CPU Δ +0.12 (p 0.64), wins 194 / 193; 3 CPU Δ +0.44 (p 0.082), wins 117 / 113; 4 CPU Δ +0.15
(p 0.67), wins 110 / 109; over all 440 pairs Δ +0.22 (p 0.18).

These series were played before v1.2.5. Two Helper shop changes came in v1.2.5 (until v1.2.6 level-ups of the RL
CPU used the same code):
- from wave 5 the shop sticks to the weapon family it holds most of: in co-op test series of 2 and 4 players, 400
  pairs against the Helper shop without it, last wave +0.81 ± 0.32 uncapped, +0.35 ± 0.17 capped at wave 20, wins
  188 / 166;
- from wave 5 it rerolls a level-up offer when the expected gain of the new offer is worth the gold: 800 pairs with 2,
  3 and 4 players against the Helper without it, last wave +0.57 uncapped (p 0.04), +0.32 capped at wave 20, wins
  177 / 129 (p 0.008).

Since v1.2.6 the RL CPU picks shop offers, level-ups (including the level-up reroll) and crates with the shop model
S4d; see [RESULTS.md](RESULTS.md#shop-model-s4d).

Since v1.2.13 RL moves with RL movement model v3: v2 fine-tuned with PPO for 40 updates with far enemies taken only from
the player's view (screen frame and fog), up to 48 of them. Against the previous RL CPU (v2) in teams of a human
stand-in and the RL CPU, 400 pairs each: 2 players wins 286 / 284 and last wave capped at 20 +0.05; 4 players wins 257 /
257 and −0.07. It met the "not worse" criterion; there is no significant gain. See
[RESULTS.md](RESULTS.md#rl-movement-model-v3).

Since v1.2.15 the RL CPU moves in the jungle (Primal Dread zone) with a separate net, v3 trained further with PPO in
that zone on Brotato 1.2.0.5 (`move_rl_z2.nn`). Against v3 in the jungle, 100 pairs each in teams of a human stand-in
and the RL CPU: 2 players last wave capped at 20 +4.42 and wins 19 / 2; 4 players +4.49 and wins 4 / 2. In the other
zones RL played v3 then. Since v1.2.17 the jungle net also sees the tyrannosaurus laser of wave 20 along its beam;
against the v1.2.15 net (100 pairs) it won 57 against 19 games with 2 players and 49 against 4 with 4 players; the human
stand-in died about as often (differences not significant). Since v1.2.18 a later snapshot of that net wins 123 against
89 games with 4 players over the v1.2.17 net and is level with it with 2 players (102 / 110). Helper no longer targets
silesaurus in the jungle (200 pairs in teams of a human stand-in and Helper: wins 88 / 81 with 2 players and 75 / 63
with 4 players). On Brotato 1.2.0.8 the jungle net, not retrained, won 106 of 200 games with 2 players (102 of 200 on
1.2.0.5), although the brachiosaurus foot projectiles of wave 20 now deal full damage. See
[RESULTS.md](RESULTS.md#rl-jungle-net-zone-2).

Since v1.3.0 all three RL movement nets are small: every weight of their layer matrices is -1, 0 or 1, and a file has
0.8 to 1.0 MB against 4.3 MB before. On Brotato 1.2.0.8 (danger 6, teams of 2, 3 and 4 players together, wave 20
survived):

| Zone | Net of v1.3.0 | Wins | Compared with |
| --- | --- | --- | --- |
| base map | `move_rl.nn`, copies v3 | 234 of 300 | v3 227 of 300, the same seeds |
| abyss | `move_rl_z1.nn`, its first own net, also sees where and when slashes and pillars hit | 657 of 750 (87.6%) | Helper 620 of 750 (82.7%), v3 519 of 750 (69.2%) |
| jungle | `move_rl_z2.nn`, also sees the holes in the floor | 431 of 600 (71.8%) | jungle net of v1.2.22 455 of 705 (64.5%) |

Details: [base map](RESULTS.md#small-base-map-net-with-weights--101), [abyss](RESULTS.md#rl-abyss-net-zone-1),
[jungle](RESULTS.md#v130-the-jungle-net-with-holes-and-weights--101).

Since v1.3.1 the jungle net also sees where and when slashes and pillars hit, like the abyss net, and where large enemies
hurt. See [RESULTS.md](RESULTS.md#since-v131-the-jungle-net-that-sees-slashes-and-pillars).
The abyss net is also new in v1.3.1: a move takes about 45% less time, see
[RESULTS.md](RESULTS.md#since-v131-the-abyss-net-with-one-full-layer). Both nets were accepted after real games against
the nets of v1.3.0; the result tables will be added to this repository later.

Full tables, tests and weight checksums: [RESULTS.md](RESULTS.md).
