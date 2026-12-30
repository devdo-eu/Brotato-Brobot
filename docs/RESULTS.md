# Results

All series here were played headless in Docker at danger 6 (Nightmare), base zone, endless mode, with the full
shop pool and both DLC (Abyssal Terrors, Primal Dread), game build 26406319 (1.2.0.1), unless a section names another
zone or build. Each game is a whole co-op
team of the same policy. The Docker harness of this repository owns no DLC (see [HARNESS.md](HARNESS.md)), so these
numbers cannot be reproduced with it; they are kept here as the record of how the shipped policies were chosen.

Series are compared in pairs: the same seeds on the same machine. The last wave without the wave-20 ceiling
(endless) is compared with a paired permutation test (20 000 draws on the paired differences) unless a t-test is
named; wins (wave 20 survived) with an exact McNemar test.
In the tables `ml` is the learned-model policy (movement or shop), called `nn` in the current code; `mlc` was the same
model through the C kernel, now used by the `rl` policy.
The RL movement model replaces `helper` when the uncapped difference has p < 0.1 and wins do not drop. A change
to `helper` itself needs wins at p < 0.05, a capped difference (waves cut at 20) of at least 0 in that team size
and no loss in the other team sizes.

## Helper reference

| Team | Seeds | Games | Last wave, uncapped | Wins |
| --- | --- | --- | --- | --- |
| 2 CPU | 101–200 | 100 | 26.60 | 95/100 |
| 3 CPU | 1101–1200 | 100 | 26.04 | 94/100 |
| 4 CPU | 1101–1200 | 100 | 25.29 | 90/100 |

## RL jungle net (zone 2)

Shipped since v1.2.15 as `move_rl_z2.nn`. In the jungle (Primal Dread zone, zone 2) the RL CPU loads this net in
place of the base map net (`policies.RLMove.ZONE_W`, set by the CPU player program). On the base map (zone 0) it plays
RL movement model v3, since v1.3.0 the small net trained from it (see [below](#small-base-map-net-with-weights--101));
the abyss (zone 1) has its own net since v1.3.0 (see [below](#rl-abyss-net-zone-1)) and played v3 before.
The first jungle net was v3 fine-tuned with PPO in zone 2 on game build 27087826 (1.2.0.5), with the same far view
(`FAR_FROM_VIEW=1 FAR_MAX=48`). Series in zone 2 on build 27087826, seeds 101–200, RL CPUs with the jungle net against
the same teams with v3:

| Team | Pairs | Last wave, capped at 20 | Last wave, uncapped | Wins |
| --- | --- | --- | --- | --- |
| 2 players | 100 | 16.59 vs 12.17 (+4.42, p < 0.001) | 18.26 vs 12.33 (+5.93, p < 0.001) | 19 vs 2 (McNemar p < 0.001) |
| 4 players | 100 | 16.39 vs 11.90 (+4.49, p < 0.001) | 16.64 vs 12.07 (+4.57, p < 0.001) | 4 vs 2 (p 0.69) |

Since v1.2.17 the jungle net is a newer PPO snapshot trained in zone 2 on 1.2.0.5 with the laser encoding: the
tyrannosaurus laser of wave 20 is a token at the point of the beam closest to the player, with its direction, half width
and phase (active, time to switch on and off). Up to v1.2.16 the net saw this laser as a single point in the middle of
the beam, which is about 4000 px long, so the point lay off the arena, and the net got no direction or phase. Zone 2
series on build 27087826, wins in teams with 2 and 4 players:

| Comparison | Pairs | 2 players | 4 players |
| --- | --- | --- | --- |
| first laser-trained net (not released here) vs the v1.2.15 net | 100 (seeds 101–200) | 38 vs 19 | 34 vs 4 |
| v1.2.17 net vs that first laser-trained net | 200 (seeds 101–300) | 110 vs 83 (McNemar p 0.011), last wave capped at 20 +0.40 | 89 vs 70 (p 0.061), +0.71 |
| v1.2.17 net vs the v1.2.15 net, directly | 100 (seeds 101–200) | 57 vs 19 (p < 0.001), last wave capped at 20 +0.88 | 49 vs 4 (p < 0.001), +0.03 |

Deaths of the human stand-in in the same team: against the first laser-trained net 0.011 more per wave on the waves
both teams reached (p 0.14); against the v1.2.15 net 0.019 fewer per wave (p 0.087). Neither difference is significant.

Since v1.2.18 the jungle net is a later PPO snapshot on the same laser encoding. Against the v1.2.17 net, zone 2 on
build 27087826, seeds 101–300, 200 pairs per team size:

| Team | Wins | Last wave, capped at 20 |
| --- | --- | --- |
| 2 players | 102 vs 110 (McNemar p 0.49) | −0.15 |
| 4 players | 123 vs 89 (p 0.001) | +1.58 |

With 2 players the two nets are level; with 4 players the new net wins clearly more often. Deaths of the human
stand-in in the same team: 0.004 more per wave on the waves both teams reached (p 0.60, not significant).

### The jungle net on Brotato 1.2.0.8

Brotato 1.2.0.8 (game build 27597900) changed one thing the jungle net sees: the projectiles of the brachiosaurus foot
(wave 20 boss) now deal full damage that grows with the wave. Before, they took 1 HP per hit, and the net was trained on
that. The jungle net of v1.2.18 to v1.2.22 was not retrained. Zone 2, teams of the human stand-in and the RL CPU (2
players), seeds 101–300:

| Game version | Games | Wins |
| --- | --- | --- |
| 1.2.0.5 (build 27087826) | 200 | 102 (51.0%) |
| 1.2.0.8 (build 27597900) | 200 | 106 (53.0%) |

1.2.0.8 also changed the jungle backgrounds and the draw of evolved elites, which can change the game a seed gives; the
two series are compared as wholes, not in pairs. The wins did not drop on 1.2.0.8.

### v1.3.0: the jungle net with holes and weights -1/0/1

Shipped in v1.3.0 as `move_rl_z2.nn`. The net has the size of the net of v1.2.18 (4 layers, d 256), but every weight
of its layer matrices is -1, 0 or 1 with one scale per output, and its activations have 8 bits. Its input is wider (51
numbers per token against 32): the player token also carries the holes in the jungle floor within 300 px, that is which
directions they block, how far their edge is in each direction and which way the nearest one lies. It was trained to
copy the moves of an int8 net on recorded game states of zone 2 (KL loss), without playing games of its own. That int8
net is the jungle net of v1.2.22 extended with these inputs and trained further with PPO on 1.2.0.8.

Series in zone 2 on 1.2.0.8 (build 27597900), wins (wave 20 survived), teams of the human stand-in with RL CPUs (2
players: one human stand-in and one CPU; 3 players: one and two; 4 players: two and two):

| Team | v1.3.0 jungle net | Jungle net of v1.2.22 |
| --- | --- | --- |
| 2 players | 121/200 | 129/235 |
| 3 players | 186/200 | 195/235 |
| 4 players | 124/200 | 131/235 |
| all | 431/600 (71.8%) | 455/705 (64.5%) |

The difference is +7.3 percentage points (95% interval +2.5 to +12.1). The new net played seeds 101-300,
the old one 101-335, and the wins are compared without pairing. The rule for shipping it was written before its first
game: at most 5 percentage points fewer wins than the old net, with a margin for chance. It is the better of two
candidates tested this way, so its number may be slightly too high. Deaths of the human stand-in per wave against the
old net: +0.008 (95% interval -0.004 to +0.019). This counts waves 1 to 20 that both teams reached.

The human stand-in dies more often with the new net on wave 20 and later. Deaths per human stand-in on the 600 games
both nets played on the same seeds (counted after the decision to ship):

| Deaths | v1.3.0 jungle net | Jungle net of v1.2.22 | Difference (95% interval) |
| --- | --- | --- | --- |
| per wave, waves 1-19 | 0.182 | 0.176 | +0.006 (-0.005 to +0.017) |
| on wave 20 | 0.82 | 0.75 | +0.07 (+0.02 to +0.12) |
| per wave, waves 21 and later | 0.49 | 0.44 | +0.05 (+0.02 to +0.08) |
| per game | 6.9 | 6.1 | +0.8 (+0.4 to +1.2) |

Part of the difference per game comes from longer games: the last wave is 24.7 on average against 23.7.

The file is packed like the base map net and has 799 018 bytes against 4 302 912; sha256
`82a2acea843fafe6bf40194de68ce4c1329dbf44152534618ddb2b1e04dd13e5`.

### Since v1.3.1: the jungle net that sees slashes and pillars

Shipped since v1.3.1 as `move_rl_z2.nn`. Size, weights and activations are those of the v1.3.0 net. The input is wider
(69 numbers per token against 51). On top of the holes the net now gets:

- for each slash its direction, width and the times it starts and stops hurting, for each pillar the time it hits
  (these two are the inputs of the abyss net),
- the place where a large enemy hurts, when it differs from the position of its body,
- dodge at its true scale and the number of next hits that cost no HP,
- the type of every enemy without mix-ups: before, some pairs of enemy names shared one entry of the type table,
- no move targets far outside the map, which carnivorous plants and the brachiosaurus report, and up to 8 puddles
  (4 before).

It started from the v1.3.0 net and was trained to copy the moves of a teacher net on recorded game states of zone 2, without
playing games of its own. The teacher is the teacher of the v1.3.0 net with these inputs added: first trained on recorded
states away from directions that end in a slash or a pillar within 0.3 s, then with PPO on 1.2.0.8.

It was accepted after real games in zone 2 against the v1.3.0 net. The result table will be added here later.

The file has 823 168 bytes; sha256 `971b79752651b520e9de949ab64995260da16590b3ba7f4b71731eabbca71746`.

## RL abyss net (zone 1)

Shipped in v1.3.0 as `move_rl_z1.nn`; since v1.3.1 there is a [newer one](#since-v131-the-abyss-net-with-one-full-layer).
In the abyss (Abyssal Terrors zone, zone 1) the RL CPU loads this net in place of the base map net. Up to v1.2.22 it
played RL movement model v3 there, which was trained on the base map and had not met most enemies of the abyss.

The net has the size of v3 (4 layers, d 256) and a wider input (`encode.encode(ext=True)`, 48 numbers per token against
32): the path, width and timing of slashes, the time until a pillar strikes, the centre and turn of orbiting projectiles,
the offset of an enemy's hitbox and the timing and range of its shots. Projectiles on screen that will pass the player
within 150 px in the next 0.6 s stay in the input at any distance.

It was made in two steps on Brotato 1.2.0.8 in zone 1. A net with int8 weights first imitated Helper on 750 recorded
games and was then trained further with PPO; the snapshot after 40 PPO updates was the best of five on 300 games each.
The shipped net was trained to copy the moves of that snapshot on recorded game states (KL loss). Every weight of its
layer matrices is -1, 0 or 1 with one scale per output, and its activations have 8 bits.

Series of the shipped net in zone 1 on 1.2.0.8 (build 27597900), wins (wave 20 survived). Each team is the human
stand-in with RL CPUs or with Helper CPUs (2 players: one human stand-in and one CPU; 3 players: one and two; 4 players:
two and two):

| Team | RL with the abyss net | Helper | RL of v1.2.22 (v3) |
| --- | --- | --- | --- |
| 2 players | 205/250 | 197/250 (p 0.367) | 147/250 |
| 3 players | 242/250 | 236/250 (p 0.190) | 212/250 |
| 4 players | 210/250 | 187/250 (p 0.010) | 160/250 |
| all | 657/750 (87.6%) | 620/750 (82.7%) | 519/750 (69.2%) |

Against Helper the difference is +4.9 percentage points (95% interval +1.4 to +8.4; at the 98.4% level set before the
series +0.6 to +9.2). Most of it comes from teams of 4; with 2 and 3 players alone the difference is not significant.
Against the RL CPU of v1.2.22 it is +18.4 (95% interval +14.4 to +22.4). The criteria were written before the first game
of the net. The RL series played seeds 101-350, Helper other seeds, and the wins are compared without pairing. Deaths of
the human stand-in per wave against the RL CPU of v1.2.22: -0.038 (95% interval -0.047 to -0.030).

The file is packed like the base map net and has 797 482 bytes; sha256
`23b3c31793325de17dd6a6114b87ba740589156a4d165427f99537520baa9e00`.

### Since v1.3.1: the abyss net with one full layer

Shipped since v1.3.1 as `move_rl_z1.nn`. Input (48 numbers per token), width, weights -1, 0 or 1 and 8-bit activations
are those of the v1.3.0 net. A token is one thing the net sees: a player, an enemy, a projectile, a pickup. In the
v1.3.0 net three of the four layers update every token. In the new one only the first layer does. The other three update
the token of the CPU player alone and read all the others as the first layer left them.

One move takes 0.41 ms with AVX-VNNI (0.73 ms with the v1.3.0 net) and 0.47 ms with AVX2 (0.86 ms). This is the net alone,
without encoding the state and the connection to the game: mean over 1166 states of recorded zone 1 games, one thread of a
Core i9-13900K, both nets on the kernel of v1.3.1, median of 12 alternating rounds.

It started from the v1.3.0 net and learned from the same teacher, the snapshot after 40 PPO updates described above. The
training copied the move probabilities of the teacher on 3.3 million recorded states of 1086 zone 1 games with 2, 3 and 4
players, without playing games of its own. The step with the smallest KL divergence on 74 other games was kept.

It was accepted after real games in zone 1 against the v1.3.0 net. The result table will be added here later.

The file has 985 106 bytes; sha256 `587e538a106264f1d27efbffd048be60ada674198ecf1e6def9e0ee10e80a3e2`. It is packed in
format version 4, which the kernel of v1.3.0 and older releases does not read.

## Helper in the jungle: silesaurus skip

Since v1.2.15 Helper does not pick a silesaurus as its target in zone 2 (`policies.HelperMove.SIL_SKIP`, on by zone). In
400 zone 2 test games silesaurus projectiles killed a Helper 120 times, and in 112 of those deaths the silesaurus was
its target. Zone 2 series on build 26406319, teams of the `human` stand-in and `helper` (2 players: one of each; 4
players: two of each), 200 pairs per team size: 2 players wins 88 against 81, last wave capped at 20 +0.26 (p 0.016); 4
players wins 75 against 63 (McNemar p 0.023), +0.45. Deaths of the human stand-in rose by 1.2% with 4 players (p 0.022),
because a silesaurus that is no longer chased shoots at the humans. Zones 0 and 1 have no silesaurus and are unchanged.

## Small base map net with weights -1/0/1

Shipped since v1.3.0 as `move_rl.nn`; it plays the base map (zone 0). The net has the size and the inputs of RL
movement model v3 (4 layers, d 256), but every weight of its layer matrices is -1, 0 or 1 with one scale per output; the
activations keep 15 bits. It was trained on the 9 move logits of v3 on recorded game states of zones 0 and 1 (KL loss,
the quantization faded in over the first part of the training), without playing games of its own.

Series in zone 0, teams of the human stand-in with RL CPUs, wins of the small net against v3 (the net of v1.2.22), the
same seeds for both nets. The first series is the full comparison, the second one checks that Brotato 1.2.0.8 did not
make the net worse:

| Team | 1.2.0.1 (build 26406319), seeds 101-300 | 1.2.0.8 (build 27597900), seeds 101-200 |
| --- | --- | --- |
| 2 players | 149 vs 147 of 200 | 71 vs 77 of 100 |
| 3 players | 190 vs 185 of 200 | 93 vs 89 of 100 |
| 4 players | 139 vs 127 of 200 | 70 vs 61 of 100 |
| all | 478 vs 459 of 600 | 234 vs 227 of 300 |

The small net won 3.2 percentage points more on 1.2.0.1 (98.3% interval -2.2 to +8.5, the level set before the series)
and 2.3 more on 1.2.0.8 (95% interval -4.2 to +8.8). Neither difference is significant: the two nets are level. Deaths
of the human stand-in on 1.2.0.8 were level too (+0.002 per wave, 95% interval -0.016 to +0.020).

The file is packed: five weights per byte, the embeddings in int8 with one scale per row, expanded in memory by the
`brobot_nn` kernel when it loads. It has 755 492 bytes against 4 302 912 for v3 (739 248 against 3 939 952 in a zip); sha256
`4518152fc9eaafbe095a67559c9598258fcb59c194de6acfb0475d9c331b4764`.

## Speed of the movement kernel

Since v1.3.0 the C kernel `brobot_nn` runs the RL movement nets 1.5 to 1.75 times as fast as in v1.2.22. Measured on one
x86-64 PC core with other work running next to it, the v1.2.22 nets of the base map and the jungle, 991 recorded game
states, old and new kernel in turn, median of the ratio over 8 rounds: 1.50 and 1.70 with AVX-VNNI, 1.74 and 1.75 with
AVX2. The Linux library gives bit for bit the same logits as in v1.2.22. In the Windows library up to 0.62% of the
logits differ, by at most 0.002, because the exponential function is now the same on both systems; the chosen direction
was the same in every compared state.

## RL movement model v3

Shipped since v1.2.13. RL movement model v3 is v2 fine-tuned with PPO for 40 updates (rewards as for v2) with an honest
far view: the `enemy_far` tokens come only from the enemies the player sees (screen frame and fog, `enemies_seen`), at
most 48 of them (`encode.encode(far_from_view=True, far_max=48)`, `--move-set FAR_FROM_VIEW=1 FAR_MAX=48`; v2 took them
from the whole map). These weights need those settings; the CPU player program sets them with `--policy rl`.

RL movement model v3 against v2, both as the RL CPU of v1.2.12 (S4d shop, meca fruit, next-wave ban, ball_and_chain
ban), in teams of the `human` stand-in and the RL CPU (2 players: one of each; 4 players: two of each), seeds 101–500,
paired:

| Team | Pairs | Last wave capped at 20, Δ | Wins RL movement model v3 / v2 |
| --- | --- | --- | --- |
| 2 players | 400 | +0.05 | 286 / 284 |
| 4 players | 400 | −0.07 | 257 / 257 (p 1.00) |

Over all 800 pairs the capped difference is −0.01 (the mean of the two team sizes). The decision was taken at 200
pairs per team size (seeds 101–300: 2 players +0.17, wins 147 / 140; 4 players +0.07, wins 127 / 134). The criterion
for replacing the RL model was "not worse": capped Δ ≥ −0.1 and no significant drop in wins (p ≥ 0.1) in both
team sizes. RL movement model v3 meets it; it shows no significant gain.

The RL movement model v3 weights (`move_rl.npz`, 12 737 312 bytes, sha256
`cd314f74f54e650f5a47de5a210cea9abc570cfa41ea2853e4a1635fd0cc8d9b`) are attached to the GitHub release;
its int8 export (4 302 912 bytes, sha256 `211960e9ab016676052f1bef40e0116ea35b819a57b217dbec2fe7c2c4d37974`) was
`move_rl.nn` in the packages from v1.2.13 to v1.2.22.

## RL movement model v2

v2 (`ml`) against `helper`, both with `helper_shop`, paired:

| Team | Seeds | Pairs | Last wave, uncapped, `ml` vs `helper` | Wins `ml` / `helper` | Losses before wave 20 (on wave 18) |
| --- | --- | --- | --- | --- | --- |
| 2 CPU | 6001–6200 | 200 | 27.10 vs 26.25, Δ +0.84 (p < 0.001) | 194 / 186 (McNemar p 0.10) | 6 / 14 (5 / 8) |
| 4 CPU | 1101–1220 | 120 | 25.52 vs 25.20, Δ +0.32 (p 0.44) | 110 / 106 (McNemar p 0.54) | 10 / 14 (5 / 7) |

With 2 CPU v2 meets the criterion. With 4 CPU it is level with `helper`. Over 2 and 4 CPU together (320 pairs)
Δ is +0.65 (p 0.001). There is no paired `helper` series for v2 with `helper_shop` and 3 CPU (the RL CPU of
release v1.2 has one, see [below](#the-rl-cpu-of-release-v12)). v2 against u430, both with `helper_shop`,
paired:

| Team | Seeds | Pairs | Last wave, uncapped, v2 vs u430 | Wins v2 / u430 | Losses before wave 20 (on wave 18) |
| --- | --- | --- | --- | --- | --- |
| 2 CPU | 6001–6200 | 200 | 27.10 vs 26.98, Δ +0.12 (p 0.64) | 194 / 193 (McNemar p 1.0) | 6 / 7 (5 / 4) |
| 3 CPU | 101–220 | 120 | 26.77 vs 26.32, Δ +0.44 (p 0.082) | 117 / 113 (McNemar p 0.29) | 3 / 7 (3 / 7) |
| 4 CPU | 1101–1220 | 120 | 25.52 vs 25.37, Δ +0.15 (p 0.67) | 110 / 109 (McNemar p 1.0) | 10 / 11 (5 / 8) |

Over all 440 pairs Δ is +0.22 (p 0.18).

### Earlier model u430

u430 was the movement model of release v1.1. u430 (`ml`) against `helper`, both with `helper_shop`, paired:

| Team | Seeds | Pairs | Last wave, uncapped, `ml` vs `helper` | Wins `ml` / `helper` | Losses before wave 20 (on wave 18) |
| --- | --- | --- | --- | --- | --- |
| 2 CPU | 6001–6200 | 200 | 26.98 vs 26.25, Δ +0.72 (p 0.008) | 193 / 186 (McNemar p 0.19) | 7 / 14 (4 / 8) |
| 3 CPU | 101–220 | 120 | no paired `helper` series; against u390 below | | |
| 4 CPU | 1101–1220 | 120 | 25.37 vs 25.20, Δ +0.17 (p 0.69) | 109 / 106 (McNemar p 0.69) | 11 / 14 (8 / 7) |

With 2 CPU u430 met the criterion. With 4 CPU it was level with `helper`. With 3 CPU there is no paired `helper`
series for u430 with `helper_shop` (the RL CPU of release v1.1 has one, see
[below](#the-rl-cpu-of-release-v11)); the previous candidate u390 played 3 CPU (seeds 1101–1220, 120 pairs) against
`helper`: 26.56 vs 26.12, Δ +0.43 (p 0.20), wins 115 / 113 (McNemar p 0.77). u430 was chosen over u390, paired:

| Team | Seeds | Pairs | Last wave, uncapped, u430 vs u390 | Wins u430 / u390 | Losses before wave 20 (on wave 18) |
| --- | --- | --- | --- | --- | --- |
| 2 CPU | 6001–6200 | 200 | 26.98 vs 26.80, Δ +0.17 (p 0.56) | 193 / 187 (McNemar p 0.24) | 7 / 13 (4 / 9) |
| 3 CPU | 101–220 | 120 | 26.32 vs 26.28, Δ +0.04 (p 0.92) | 113 / 114 (McNemar p 1.0) | 7 / 6 (7 / 5) |
| 4 CPU | 1101–1220 | 120 | 25.37 vs 25.43, Δ −0.07 (p 0.86) | 109 / 108 (McNemar p 1.0) | 11 / 12 (8 / 5) |

Over all 440 pairs Δ is +0.07 (p 0.69).

The v2 weights (`move_rl.npz`, 12 737 649 bytes, sha256
`76e76de61e25c8fcf7beefb2d193377009f4e90936b7c7e483581e5c5d3bfc35`) are not in the repository; they are attached
to the GitHub release. The Docker harness plays them with `--move-policy ml --model <path>` (`Dockerfile.ml`).
`Brobot.exe --policy rl` plays them after `harness/nn_move.py export` as `move_rl.nn` (4 302 912 bytes, sha256
`229a262be7319b3078db14cf3f6ef25b59fd333ead903d5691ed0b7441141ac0`, int8). On the 14 703 states of one recorded game
the exe chose the same direction as the Python kernel in every state; the int8 kernel differs from the fp32 numpy
model in 77 states (0.52%).

## Shop model S3

The default shop is `helper_shop`. `--shop-policy ml --model shop_rl_v1_int8.npz` lets a small set-transformer (2
layers, d 64, `harness/shop_model.py`, numpy, `Dockerfile.ml`) make the shop-loop decisions (buy, lock, reroll, go,
discard); level-ups, crates and the starting weapon stay with `helper_shop`. It was trained by behaviour cloning on
`helper_shop` with a DAgger relabel (`ml/shop_prep.py`, `ml/shop_train.py`, `ml/shop_dag.py`). Up to v1.2.5 the RL CPU
bought with it through the C kernel (`harness/nn_shop.py`, `native/nn/nn_shop.c`, weights `shop_rl.npz`); the Helper CPU
keeps `helper_shop`. On 1116 shop, level-up and crate messages from 64 native games the C kernel gave the same answers
as the numpy model (largest logit difference 1.1e-5, about 3.6 ms per decision; `native/test_shop_s3.py`).

All CPUs play `helper` movement; paired series against the same team with `helper_shop`:

| Players | Seeds | Pairs | Wins `ml` / `helper_shop` | Team DPS after shop 15, `ml` / `helper_shop` |
| --- | --- | --- | --- | --- |
| 2 CPU | 101–200 | 100 | 94 / 89 | 1.061 (median 1906.9 vs 1797.0) |
| 4 CPU | 1101–1200 | 100 | 85 / 85 | 0.999 (median 1608.6 vs 1609.5) |

The uncapped last wave differed by +0.22 with 2 CPU (p 0.56) and −0.33 with 4 CPU (p 0.49). The model matches
`helper_shop` within these thresholds (wins and DPS at least 0.95 of `helper_shop`); it does not beat it. These series
use `helper` movement; the v2 results above use `helper_shop`.

The RL CPU type with the earlier movement model v1 and the S3 shop (`Brobot.exe --policy rl` with those weights)
was measured with 2 CPU, seeds 6001–6200, 200 pairs:

| Against | Last wave, uncapped, RL vs the other | Wins RL / the other | Losses before wave 20 |
| --- | --- | --- | --- |
| `helper` (`helper_shop`) | 26.68 vs 26.25, Δ +0.42 (p 0.085) | 192 / 186 (McNemar p 0.26) | 8 / 14 |
| v1 movement with `helper_shop` | Δ −0.22 (p 0.30) | 192 / 194 (McNemar p 0.77) | 8 / 6 |

With v1 movement the S3 shop gave no measurable difference from `helper_shop`.

The weights (`shop_rl_v1_int8.npz`, 152 366 bytes, sha256
`94f35dda82e5ee52ad2c7001f5827400df1c4d8efa9c6f75ddae132c5dc9f24f`, int8 matrices with per-row scales) are not in the
repository; they are attached to the GitHub release (`ml/shop_rl_v1.txt`); up to v1.2.5 the release zip carried them as
`shop_rl.npz`.

## Shop model S4d

Since v1.2.6 the RL CPU uses the shop model S4d (`shop_rl.npz`) for the shop loop, level-ups
(the pick and whether to reroll the offer, at most once per level-up) and crates (take or recycle). The network,
tokens and 16 actions are those of S3; encoder version 4 (`harness/shop_encode.py`: `encode_up`, `encode_box`) marks a
level-up or crate state in the player token and puts the options in the offer slots. `NNShop` and `RLShop` use the
model for level-ups and crates only with weights of encoder version 4 or later; with S3 weights they keep `helper_shop`
there. The Helper CPU keeps `helper_shop` everywhere.

S4 was trained from S3 by behaviour cloning on `helper_shop`, level-up and crate decisions, with a higher weight on
level-ups whose offer could be rerolled. S4d continued S4 with a DAgger step on the RL CPU's own games (437 player
recordings, 50 206 shop and 10 057 level-up states, 4 epochs). On held-out level-ups S4d matched the teacher's pick in
85.7% (S4 82.0%) and its rerolls in 61% (S4 41%); shop decisions did not change.

Paired co-op series, standard settings, seeds 101–300: the RL CPU (Well Rounded) in a team with Helper and the human
stand-in, one side with the new shop model, the other with the previous one:

| Comparison | Players | Pairs | Wins new / old | Last wave uncapped, Δ |
| --- | --- | --- | --- | --- |
| S4 against S3 | 2 | 161 | 84 / 71 | +0.82 ± 0.64 |
| S4 against S3 | 3 | 97 | 74 / 77 | no difference |
| S4 against S3 | 4 | 149 | 55 / 43 | +1.24 ± 0.62 (p 0.045) |
| S4d against S4 | 2 | 600 in all | 91 / 101 | −0.42 ± 0.53 |
| S4d against S4 | 3 | (same series) | 166 / 156 | +0.47 ± 0.36 |
| S4d against S4 | 4 | (same series) | 88 / 78 | +0.46 ± 0.52 |

S4 against S3 with 2 and 4 players together: discordant wins 80 / 55 (p about 0.03). S4d against S4 over all 600
pairs: discordant wins 123 / 113 (p 0.56), last wave +0.25 ± 0.26 uncapped, so S4d is not worse than S4; the
difference is within noise. S4d was chosen because it rerolls level-ups closer to the teacher.

On the shop, level-up and crate states of 10 recorded games (1488 shops, 251 level-ups, 94 crates) the C kernel gave
the same answers as the numpy model (largest logit difference 2.3e-5; `native/test_shop_s4.py`). Without the weights,
or with a broken file, the RL CPU shops, levels up and opens crates like `helper_shop`.

The weights (`shop_rl_v2_int8.npz`, 157 334 bytes, sha256
`1742fcc6d86e1fd2e9b64e8e2c5272f7b9e7765c732f4701705b3720e9594443`, int8 matrices with per-row scales) are not in the
repository; they are attached to the GitHub release (`ml/shop_rl_v2.txt`), and the release zip carries them as
`shop_rl.npz` (pinned in `native/move_rl.txt`).

## Primal Dread item pricing in `helper_shop` (PD_VAL)

`helper_shop` priced these Primal Dread items at 0 or only with their penalty, because their effects have no entry in
the shop's tables (smelly_rafflesia, raptor_eye, mosquitor, hungry_hungry_dinosaur, dart_trap, the fossils,
cybernetic_arm, bleeding_turret, dino_egg, eldritch_figurine, jamming_backpack, virus, exothermic_reaction, mud_lover,
pocket_watch, failsafe_core, pyromaniac). `PD_VAL` in `HelperShop` (`harness/policies.py`) prices them from the game
code; the sources and the guessed shares are in the comment above `_pd_val`. It is on by default; `--move-set PD_VAL=0`
turns it off, and then the shop makes the same decisions as before. It changes the item prices of `helper_shop` and
crates, so up to v1.2.5 it also changed the crate choices of the RL CPU (S3 left crates to `helper_shop`).

Teams of the `human` stand-in and `helper` (2 players: one of each; 4 players: two of each), all with the `helper_shop`
shop, with `PD_VAL` against without it, paired:

| Team | Seeds | Pairs | Last wave capped at 20, Δ | Last wave uncapped, with vs without | Wins with / without |
| --- | --- | --- | --- | --- | --- |
| 2 players | 101–300 | 200 | +0.52 (p 0.17) | 20.29 vs 18.94, Δ +1.35 (p 0.043) | 89 / 74 (McNemar p 0.12) |
| 2 players | 1101–1300 | 200 | +0.49 (p 0.19) | 20.10 vs 19.24, Δ +0.86 (p 0.18) | 87 / 85 (McNemar p 0.91) |
| 4 players | 1101–1300 | 200 | +0.85 (p 0.028) | 19.89 vs 18.03, Δ +1.86 (p 0.002) | 93 / 66 (McNemar p 0.008) |

The criterion for a change of the shop (no drop in wins, capped Δ at least −0.1) holds in all three series.

### Since v1.3.1: item numbers of game 1.2.0.8

Some prices in `helper_shop` still used numbers from older game builds. `FIX_1208` in `HelperShop` (on by default) takes
them from the data of game 1.2.0.8:

- smelly_rafflesia marks an enemy with a 10% chance (was 25%), dart_trap spawns every 6 s (was 12 s),
- bleeding_turret scales with 80% of engineering (was 100%), jamming_backpack slows by the value of its effect (was 50%),
- engineering is worth the damage it adds to the weapons that scale with it (it was worth nothing for them), and the dart
  traps of the awl count as damage.

Do not expect more wins from it: in 1600 pairs of whole games per team size in a combat simulator of the abyss, wins changed
by −0.4 ± 0.4 percentage points. Only `helper_shop` changes; the `human` stand-in and the shop net decide as before, and
`--move-set FIX_1208=0` brings back the old prices. `ITEM_DMG`, prices for turrets, mines and pets, is in the code but off,
because it won no more games in the same test.

## The RL CPU of release v1.2

The RL CPU type of release v1.2 (v2 movement and the S3 shop) against `helper` with `helper_shop`, the same
code on both sides, paired:

| Team | Seeds | Pairs | Last wave capped at 20, RL − `helper` | Last wave uncapped, RL vs `helper` | Wins RL / `helper` | CPU deaths before wave 20 |
| --- | --- | --- | --- | --- | --- | --- |
| 3 CPU | 1101–1220 | 120 | +0.03 (p 0.73) | 26.50 vs 26.54, Δ −0.04 (p 0.89) | 117 / 115 (McNemar p 0.73) | 30 / 46 |

With 3 CPU the RL CPU of release v1.2 is level with `helper`.

## The RL CPU of release v1.1

The RL CPU type of release v1.1 (u430 movement and the S3 shop) against `helper` with `helper_shop`, the same
code on both sides, seeds 101–220, 120 pairs per team:

| Team | Seeds | Pairs | Last wave capped at 20, RL − `helper` | Last wave uncapped, RL − `helper` | Wins RL / `helper` |
| --- | --- | --- | --- | --- | --- |
| 3 CPU | 101–220 | 120 | +0.04 (p 0.65) | −0.13 | 112 / 111 |
| 4 CPU | 101–220 | 120 | +0.15 (p 0.55) | −0.13 | 103 / 106 (McNemar p 0.70) |

With 3 and 4 CPU the RL CPU of release v1.1 is level with `helper`.
