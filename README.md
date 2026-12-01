# Brotato-BotPlayer

CPU teammates for Brotato co-op on Windows: add up to three bot players on the co-op character screen and play
with them. A Helper CPU wears a small animated terminal over its eyes, an RL CPU a chrome robot skull with red
glowing eyes.

![Co-op wave with two CPU teammates: Helper with the terminal (left), RL with the chrome skull (right)](docs/screenshot.png)

## Download and run

Requires Brotato 1.2.x (tested with 1.2.0.1). The bridge does not load in older versions such as 1.1.13.2;
the launcher stops with a message then. On Steam update the game and leave any beta (Properties > Betas: None).

1. Download `Brotato-BotPlayer-1.2.13.zip` from
   [release v1.2.13](https://github.com/devdo-eu/Brotato-BotPlayer/releases/tag/v1.2.13) and unpack it into a folder of
   your choice. No Docker or Python is needed.
2. Double-click `Start Brotato BotPlayer.bat` in that folder (you must own the game; Steam recommended (uses your
   Steam profile and its saves); the mod also starts without Steam). Windows may ask once before it runs a file from
   the internet. Options such as `-Port`, `-NoUpdateCheck`, or for GOG and Epic
   `-GameDir "<directory with Brotato.exe and Brotato.pck>" -NoSteam`, go after the file name in a command prompt or
   after `powershell -ExecutionPolicy Bypass -File start_botplayer.ps1` ([docs/PLAYING.md](docs/PLAYING.md)).

The launcher works on a copy of the game files and never writes to the game directory or the save files. The game
plays on your normal profile and unlocks nothing. Before the start the launcher asks GitHub whether a newer release
exists (one anonymous request, nothing downloaded; `-NoUpdateCheck` turns it off). More in
[docs/PLAYING.md](docs/PLAYING.md).

## CPU players in the game

- **Add**: "+ CPU Helper" or "+ CPU RL" on the co-op character screen, or View / F9 (adds Helper) and R3 / Shift+F9 (adds RL).
  A team has at most 4 players.
- **Remove**: L3 removes the last added CPU; "Remove (L3)" in the CPU panel removes the selected one.
- **Helper** plays hand-written heuristics; **RL** moves with a model trained with PPO (farh u40 since v1.2.13, u440 before) and buys
  with a learned shop model.
- A CPU picks its own weapon, shops and levels up by itself, and rejoins after "New run".

## Results

Paired series at danger 6 with both DLC, endless mode, RL against Helper (both sides with the same code):

| Team | RL side | Seeds | Pairs | Last wave, RL − Helper | Wins RL / Helper |
| --- | --- | --- | --- | --- | --- |
| 2 CPU | u440 movement, `heur2` shop | 6001–6200 | 200 | +0.84 uncapped (p < 0.001) | 194 / 186 |
| 3 CPU | RL CPU of v1.2 (u440, S3 shop) | 1101–1220 | 120 | +0.03 capped at wave 20 (p 0.73), −0.04 uncapped (p 0.89) | 117 / 115 |
| 4 CPU | u440 movement, `heur2` shop | 1101–1220 | 120 | +0.32 uncapped (p 0.44) | 110 / 106 |

With 2 and 4 CPU together (320 pairs) u440 against Helper: Δ +0.65 (p 0.001). u440 against u430 (both with the
`heur2` shop): 2 CPU Δ +0.12 (p 0.64), wins 194 / 193; 3 CPU Δ +0.44 (p 0.082), wins 117 / 113; 4 CPU Δ +0.15
(p 0.67), wins 110 / 109; over all 440 pairs Δ +0.22 (p 0.18).

These series were played before v1.2.5. Two Helper shop changes came in v1.2.5 (until v1.2.6 level-ups of the RL
CPU used the same code):
- from wave 5 the shop sticks to the weapon family it holds most of: in co-op test series of 2 and 4 players, 400
  pairs against the Helper shop without it, last wave +0.81 ± 0.32 uncapped, +0.35 ± 0.17 capped at wave 20, wins
  188 / 166;
- from wave 5 it rerolls a level-up offer when the expected gain of the new offer is worth the gold: 800 pairs with 2,
  3 and 4 players against the Helper without it, last wave +0.57 uncapped, +0.32 capped at wave 20 (p 0.041), wins
  177 / 129 (p 0.008).

Since v1.2.6 the RL CPU picks shop offers, level-ups (including the level-up reroll) and crates with the shop model
S4d; see [docs/RESULTS.md](docs/RESULTS.md#shop-model-s4d).

Since v1.2.13 RL moves with farh u40: u440 fine-tuned with PPO for 40 updates with far enemies taken only from the
player's view (screen frame and fog), up to 48 of them. Against the previous RL CPU (u440) in teams of a human
stand-in and the RL CPU, 400 pairs each: 2 players wins 286 / 284 and last wave capped at 20 +0.05; 4 players wins
257 / 257 and −0.07. It met the "not worse" criterion; there is no
significant gain. See [docs/RESULTS.md](docs/RESULTS.md#rl-movement-model-farh-u40).

Full tables, tests and weight checksums: [docs/RESULTS.md](docs/RESULTS.md).

## More

- [docs/PLAYING.md](docs/PLAYING.md): launcher options, the mod zip, logs for bug reports
- [docs/BUILDING.md](docs/BUILDING.md): building `BotPlayer.exe` (`heur2.exe` up to v1.2.7) and the release zip from source (needs Docker),
  repository layout, tests
- [docs/HARNESS.md](docs/HARNESS.md): headless games in Docker, policies, training
- [docs/COOP_SCALING.md](docs/COOP_SCALING.md): how the game scales with 1–4 players

## License

MIT, see `LICENSE`. Brotato is a game by Blobfish; this project is not affiliated with or endorsed by its
developers and ships none of its files. You need your own copy of the game.
