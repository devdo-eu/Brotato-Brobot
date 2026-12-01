# Playing with CPU teammates (Windows)

## Install

1. Download `Brotato-BotPlayer-1.2.12.zip` from
   [release v1.2.12](https://github.com/devdo-eu/Brotato-BotPlayer/releases/tag/v1.2.12) and unpack it into a folder for
   the modded game (for example `C:\Games\BrotatoBotPlayer`). It has `BotPlayer.exe` (the CPU player process;
   `heur2.exe` up to v1.2.7), the RL weights `move_rl.mlk2` and
   `shop_rl.npz` (next to `BotPlayer.exe`), `godot/bridge.gd`, `start_botplayer.ps1` with its shortcut
   `Start Brotato BotPlayer.bat`, the mod zip and `README_INSTALL.txt`. The release asset `SHA256SUMS.txt` has the sha256 of the zip, `BotPlayer.exe` and the weight
   files (`Get-FileHash` in PowerShell).
2. Start the game: double-click `Start Brotato BotPlayer.bat` (Steam version: you must own the game; Steam
   recommended (uses your Steam profile and its saves); the mod also starts without Steam, see below). Windows may ask
   once before it runs a file from the internet. The `.bat` runs `start_botplayer.ps1` with PowerShell and keeps its
   window open after a start error. The same from a command prompt or PowerShell, where options can be added:
   ```
   powershell -ExecutionPolicy Bypass -File start_botplayer.ps1
   ```
   Without `-GameDir` the launcher finds Brotato in your Steam libraries (registry and `libraryfolders.vdf`, read
   only). For a copy from another store (GOG, Epic) pass the game directory and leave out Steam:
   ```
   powershell -ExecutionPolicy Bypass -File start_botplayer.ps1 -GameDir "<directory with Brotato.exe and Brotato.pck>" -NoSteam
   ```
   The options also work after the `.bat` in a command prompt (`"Start Brotato BotPlayer.bat" -NoUpdateCheck`).
   Other options: `-Port` (first CPU port, 47770), `-NoUpdateCheck`, `-Log`, `-CpuPolicy rl`.

The launcher copies the game executable, its `.pck`, the `.dll` files and `steam_data.json` (when present) from the
game directory into its own folder (nothing is written to the game directory) and copies them again when they change.
On every start it writes an `override.cfg` with only the bridge autoload (by its absolute path) and, unless
`-NoSteam`, a `steam_appid.txt` so that the Steam build starts from the copy. Then it starts the game with the
`--bridge-*` options and runs `BotPlayer.exe` once in the background so the first CPU joins quickly. From v1.2.2 the
launcher window stays open while the game runs; when the game closes (Quit, the window's X, or the process ended in
Task Manager) it stops the `BotPlayer.exe` processes the game started, prints "Game closed." and exits. The zip also has
the bridge as a Godot Mod Loader mod (`mod/Brotato-BotPlayer.zip`, see `README_INSTALL.txt`).

The modded game plays on your normal profile. It unlocks nothing, the launcher never touches save files, and games
with CPU teammates count toward your progress like any other game. DLC content is available only if you own it in your
store. The modded Steam build also starts when Steam is not running, but then the game saves to a different profile
(`user://user` instead of `user://<steam_id>`): a run saved with Steam running does not show under Continue without
Steam, and the other way round.

The game must be version 1.2.x: in older versions such as 1.1.13.2 the bridge does not load, and the launcher stops
with a message when it finds an older version in the game's `.pck`. The bridge was tested with game version 1.2.0.1
(Steam); 1.2.0.3 checked by code review, live test pending. A live test of `start_botplayer.ps1` is pending too. Other
stores (GOG, Epic) should work, since the bridge does not depend on the platform, but they have not been tested.

## CPU players

- add: the "+ CPU Helper" or "+ CPU RL" button on the co-op character screen, or View / F9 on the gamepad of a
  player in the team; View and F9 add Helper, or RL when the launcher is started with `-CpuPolicy rl`; R3 and
  Shift+F9 (since v1.2.12) add the other variant; a team has at most 4 players;
- Helper: heuristic movement and shop (since v1.2.5 from wave 5 it sticks to the weapon family it holds most of and
  rerolls a level-up offer when the expected gain is worth the gold);
  RL: movement from the farh u40 model (u440 up to v1.2.12); shop, level-ups (including the level-up reroll) and crates from the S4d shop
  model (since v1.2.6; before that the S3 shop model with level-ups and crates as Helper); an RL CPU plays the model
  with any number of players;
- without `move_rl.mlk2` next to `BotPlayer.exe`, or with a broken file or an exe built without `ML=...`, an RL CPU
  moves like Helper for the whole run; without `shop_rl.npz` (or with a broken file, or without `ML=...`) it buys,
  levels up and opens crates like Helper for the whole run;
- a Helper CPU wears a small animated terminal over its eyes, an RL CPU (since v1.2.13) a chrome robot skull with
  red glowing eyes, so you can tell a CPU from human players in the wave, the shop and the character screen;
- remove: L3 removes the last added CPU; the "Remove (L3)" button in the CPU panel removes the selected one;
- a CPU always plays Well-Rounded and picks its own starting weapon; after "New run" it rejoins by itself;
- if `BotPlayer.exe` stops, the CPU stands still with a message on screen and the bridge restarts the process;
  in the shop and on the level-up screen a CPU without its process confirms by itself after about 5 s.

The CPU players write no files by default. For a bug report start the launcher with `-Log`: each CPU then writes
its run log and game record to `%LOCALAPPDATA%\BrotatoBotPlayer\runs` (`BotPlayer.exe --log`). The game keeps its own
log in its usual place.

## Update check

Before the game starts, the launcher (from v1.2.2) asks GitHub once for the latest release of this project: an
anonymous `GET https://api.github.com/repos/devdo-eu/Brotato-BotPlayer/releases/latest` with the fixed User-Agent
`Brotato-BotPlayer-update-check` and no other data about you or your computer (GitHub sees your IP address, as with
any web request). It waits at most about 3 s. When the release tag is newer than the `VERSION` file of the package,
a dialog shows the release page: Yes plays with the current version, No quits and opens the page in the browser.
Nothing is downloaded or installed. With no answer, a network error or a private repository (GitHub then answers
404) the game starts as usual. `-NoUpdateCheck` turns the check off.

## Troubleshooting

**"The package is incomplete or mixed with another version" (from v1.2.8).** Before the start the launcher checks the
package files against `MANIFEST.sha256` and the version stamp in `godotridge.gd`. The message lists the files that
differ; usually a new zip was unpacked over an older folder and the unpack stopped halfway. Unpack the zip again into an
empty folder. The check also stops a package whose files you edited by hand, including `start_botplayer.ps1`.

**The game hangs in wave 1 and a CPU keeps reconnecting (v1.2.1 and earlier).** Each CPU talks to its own
`heur2.exe` over a local TCP port: `-Port` (7777 by default) for the first CPU, 7778, 7779 and 7780 for the next ones,
plus 7799 for the warm-up at start. When another program already listens on one of these ports, `heur2.exe` cannot
take it and the bridge connects to that program instead. One case reported by a user: ASUS Armoury Crate
(`ArmouryCrateControlInterface`) listens on 7778, so the second CPU hung. `netstat -ano | findstr :7778` in a command
prompt shows the process id of the program that holds the port. In v1.2.1 start the launcher with another base port,
for example `-Port 7800` (the CPUs then use 7800–7803).

From v1.2.2 the CPU ports start at 47770 (`-Port` changes that). Before starting `BotPlayer.exe` the bridge checks that it
can listen on the port and skips ports another program holds, and it uses a connection only after `BotPlayer.exe` answers
a handshake with the token the bridge gave it. A reply from a game message must come within 10 s; after that the CPU
stands still and the bridge starts a new `BotPlayer.exe`, while the game goes on.
