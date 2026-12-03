Brotato-Brobot: CPU teammates for Brotato co-op (Windows; Linux and Steam Deck experimental)
Until v1.2.15 this project was called Brotato-BotPlayer (BotPlayer.exe). After an update from that version unpack
this package into a new folder; the old folder can be deleted.

You need your own copy of Brotato, version 1.2.x (tested with 1.2.0.1 and 1.2.0.5). The bridge does not load in older versions
such as 1.1.13.2; on Steam update the game and leave any beta (Properties > Betas: None). This package contains no
game files.

Contents
  Brobot.exe                    the CPU player process (one per CPU, started by the game)
  move_rl.nn                    movement weights of the RL CPU (must stay next to Brobot.exe)
  move_rl_z2.nn                 movement weights of the RL CPU in the jungle, zone 2 (next to Brobot.exe)
  shop_rl.npz                   shop weights of the RL CPU (must stay next to Brobot.exe)
  Start Brotato Brobot.bat      double-click to start (runs start_brobot.ps1)
  start_brobot.ps1              the launcher
  godot\bridge.gd               the bridge (loaded by the game started from the launcher)
  mod\Brotato-Brobot.zip        the same bridge as a Godot Mod Loader mod (see "Mod" below)
  VERSION                       the package version (for the update check of the launcher)
  MANIFEST.sha256               sha256 of every file; the launcher checks them before the start and asks you to unpack
                                the package again when files of two versions are mixed (e.g. an interrupted unpack
                                over an older version)
  LICENSE                       MIT

Install
  1. Unpack this archive into a folder of your choice, for example C:\Games\BrotatoBrobot.
  2. Double-click "Start Brotato Brobot.bat" in that folder. Windows may ask once before it runs a file from the
     internet. After a start error the window stays open with the message.
     Steam version: you must own the game. Steam recommended (uses your Steam profile and its saves); the mod also
     starts without Steam, with a separate save profile. The launcher finds Brotato in your Steam libraries.
     Advanced: the launcher itself, with options (also after the .bat name in a command prompt):
       powershell -ExecutionPolicy Bypass -File start_brobot.ps1 [-Port 47770] [-NoUpdateCheck] [-Log]
     For a copy from another store:
       powershell -ExecutionPolicy Bypass -File start_brobot.ps1 -GameDir "<directory with Brotato.exe and Brotato.pck>" -NoSteam
  3. On the co-op character selection screen add a CPU with the "+ CPU Helper" or "+ CPU RL" button, or with F9 or
     View on a gamepad (these add Helper; start the launcher with -CpuPolicy rl to make them add RL). R3 or
     Shift+F9 add the other variant (since v1.2.12).
     L3 removes the last added CPU. A team has at most 4 players.

Linux and Steam Deck (experimental; the -linux.tar.gz package)
  The Linux package has Brobot and start_brobot.sh in place of Brobot.exe and the Windows launcher; the
  rest is the same. It needs the native Linux version of Brotato (in Steam: Properties > Compatibility, the forced
  compatibility tool switched off). On the Steam Deck use Desktop Mode, unpack the package, open a terminal in its
  folder and run ./start_brobot.sh. Options: --game-dir DIR, --no-steam, --port N, --cpu-policy rl, --log
  (logs in ~/BrotatoBrobot/runs), --no-update-check. Not yet tested on a real Steam Deck.

Update check
  Before the start the launcher asks GitHub once for the latest release (api.github.com, User-Agent
  Brotato-Brobot-update-check, no other data, at most about 3 s). If it is newer than VERSION, a dialog shows the
  release page; nothing is downloaded. Without an answer the game starts as usual. -NoUpdateCheck turns it off.

CPU types
  Helper  heuristic movement and shop; since v1.2.1 the shop also prices the Primal Dread items. Since v1.2.5
          from wave 5 it sticks to the weapon family it holds most of (+0.81 waves in co-op test series of
          400 pairs) and rerolls a level-up offer when the expected gain is worth the gold (+0.57 waves on
          800 pairs). Since v1.2.9 it goes for a Primal Dread meca fruit when it can eat it, to collect meca
          parts.
          Since v1.2.10 (Helper and RL) in co-op the CPU sees its teammates in the shop: it does not buy
          celery tea, scarf, peacock or bait when a teammate starts the next wave at 1 HP (Weird Ghost) or
          loses HP every second (Blood Donation), and before such a purchase it waits up to 20 s for the
          humans to press Go. Since v1.2.12 it waits up to 60 s and after that skips such items in that shop.
          Since v1.2.11 Helper prices items that strengthen the next wave higher (peacock per player, three
          times before an elite or horde wave), no longer buys celery tea and buys no bait or scarf before
          waves 1-9.
          Since v1.2.13 Helper prices ball_and_chain by the team DPS it costs (its weapon cooldown floor slows
          fast weapons) and usually skips it.
          Since v1.2.15 in the jungle (Primal Dread zone) Helper does not pick a silesaurus as its target
          (its projectiles were the main cause of Helper deaths there; more wins in test series of 200 pairs).
  RL     movement from a model trained with reinforcement learning; shop, level-ups and crates from a learned
          shop model (S4d since v1.2.6); since v1.2.8 it spends Primal Dread meca parts with the Helper rule
          (more wins in co-op test series: 42 against 17 differing pairs). Since v1.2.9 it walks to a meca
          fruit within 300 px when it can eat it (with the Helper vetoes on threats); otherwise the model
          moves. Since v1.2.11 its shop does not buy celery tea, peacock or scarf (items that strengthen
          enemies in the next wave). Since v1.2.13 it does not buy or take from a crate ball_and_chain when
          its cooldown floor lowers the team DPS, and it moves with RL movement model v3, which sees only the
          enemies on screen and outside the fog (level with v2 in test series of 800 pairs). It wears a
          chrome robot skull with red glowing eyes. In the test series the v2 movement beat Helper in teams of
          2 and was level with it in teams of 4; the RL CPU of release v1.2 was level with Helper in teams of 3
          (see docs/RESULTS.md on GitHub). Since v1.2.15 it moves in the jungle (Primal Dread zone) with a
          separate model trained there on Brotato 1.2.0.5 (move_rl_z2.nn); in the other zones as before.
          Without move_rl.nn it moves like Helper; without shop_rl.npz it buys, levels up
          and opens crates like Helper.
          Known issue: in a big crowd an RL CPU can get stuck for a few seconds in a map corner, pushing
          into the wall (movement model, unchanged since v1.2).

The launcher copies the game executable, its .pck, the .dll files and steam_data.json (when present) into this
folder and writes override.cfg and, unless -NoSteam, steam_appid.txt here. Nothing is written to the game
directory. The game plays on your normal profile: nothing is unlocked, save files are not touched, and games with
CPU teammates count toward your progress.

Logs
  Brobot.exe writes no files by default. For a bug report start the launcher with -Log; each CPU then writes its log
  to %LOCALAPPDATA%\BrotatoBrobot\runs (the oldest directories beyond 100 are removed,
  except those younger than 24 hours). Brobot.exe is a PyInstaller
  onefile program: while it runs, Windows holds its unpacked copy in %TEMP%\_MEI*, and it is removed when the CPU
  process exits.

Mod
  mod\Brotato-Brobot.zip goes to <game directory>\mods\ for games started through Godot Mod Loader; Brobot.exe,
  move_rl.nn, move_rl_z2.nn and shop_rl.npz go next to Brotato.exe. The launcher above does not need it.
  The mod id changed in v1.2.16 to Brotato-Brobot: remove an older mods\Brotato-BotPlayer.zip, or the game loads
  both bridges.

Source, results and issues: https://github.com/devdo-eu/Brotato-Brobot
