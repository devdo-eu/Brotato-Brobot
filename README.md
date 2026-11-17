# Brotato-BotPlayer

CPU teammates for Brotato co-op on Windows: add up to three bot players on the co-op character screen and play
with them. A CPU wears a small animated terminal over its eyes.

![Co-op wave with two CPU teammates](docs/screenshot.png)

## Download and run

1. Download `Brotato-BotPlayer-1.1.zip` from
   [release v1.1](https://github.com/devdo-eu/Brotato-BotPlayer/releases/tag/v1.1) and unpack it into a folder of
   your choice. No Docker or Python is needed.
2. Start the game from that folder (Steam must be running and you must own the game):
   ```
   powershell -ExecutionPolicy Bypass -File start_botplayer.ps1
   ```
   For GOG or Epic add `-GameDir "<directory with Brotato.exe and Brotato.pck>" -NoSteam`.

The launcher works on a copy of the game files and never writes to the game directory or the save files. The game
plays on your normal profile and unlocks nothing. Tested with game version 1.2.0.1. More in
[docs/PLAYING.md](docs/PLAYING.md).

## CPU players in the game

- **Add**: "+ CPU Helper" or "+ CPU RL" on the co-op character screen, or F9 / View on the gamepad (adds Helper).
  A team has at most 4 players.
- **Remove**: L3 removes the last added CPU; "Remove (L3)" in the CPU panel removes the selected one.
- **Helper** plays hand-written heuristics; **RL** moves with a model trained with PPO (u430) and buys with a
  learned shop model.
- A CPU picks its own weapon, shops and levels up by itself, and rejoins after "New run".

## Results

The RL CPU against Helper, paired series at danger 6 with both DLC, endless mode. With 2 CPU the RL side is the
u430 movement with the `heur2` shop; with 3 and 4 CPU it is the RL CPU as shipped (u430 movement and the S3 shop):

| Team | Pairs | Last wave, RL − Helper | Wins RL / Helper |
| --- | --- | --- | --- |
| 2 CPU | 200 | +0.72 uncapped (p 0.008) | 193 / 186 |
| 3 CPU | 120 | +0.04 capped at wave 20 (p 0.65), −0.13 uncapped | 112 / 111 |
| 4 CPU | 120 | +0.15 capped at wave 20 (p 0.55), −0.13 uncapped | 103 / 106 |

Full tables, tests and weight checksums: [docs/RESULTS.md](docs/RESULTS.md).

## More

- [docs/PLAYING.md](docs/PLAYING.md): launcher options, the mod zip, logs for bug reports
- [docs/BUILDING.md](docs/BUILDING.md): building `heur2.exe` and the release zip from source (needs Docker),
  repository layout, tests
- [docs/HARNESS.md](docs/HARNESS.md): headless games in Docker, policies, training
- [docs/COOP_SCALING.md](docs/COOP_SCALING.md): how the game scales with 1–4 players

## License

MIT, see `LICENSE`. Brotato is a game by Blobfish; this project is not affiliated with or endorsed by its
developers and ships none of its files. You need your own copy of the game.
