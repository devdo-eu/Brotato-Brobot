# Brotato-Brobot

Play Brotato co-op with computer teammates. This mod adds up to three CPU players to your team: they walk, fight,
shop and level up on their own, so you can play a co-op run alone.

Brobot 1.3.0 is for Brotato 1.2.x (tested with 1.2.0.8): 1.3.0 is the version of the mod, the game has its own numbers.

[![Watch the Brotato-Brobot trailer](docs/trailer.jpg)](https://youtu.be/_6a0aeXc6wo)

[Watch the trailer (52 s)](https://youtu.be/_6a0aeXc6wo)

![The shop with a human player (left) and two CPU teammates: RL with the robot skull (middle), Helper with the small screen (right)](docs/shop.png)

You can tell the CPU players apart from humans at a glance: a Helper CPU wears a small screen over its eyes, an RL CPU
a chrome robot skull with red eyes.

![A wave with two CPU teammates: Helper (left) and RL (right)](docs/screenshot.png)

## What you need

- Your own copy of Brotato, version 1.2 or newer (tested with 1.2.0.8, the current Steam version). The mod contains no
  game files.
- Windows 10 or 11 (tested on Windows 11), or Linux with the native Linux version of the game (tested on Ubuntu 26.04
  LTS). The Steam Deck is experimental. On macOS it runs from a copy of this repository from GitHub (experimental, see
  below).
- Windows and Linux: a 64-bit x86 PC (Intel or AMD). macOS: tested on Apple Silicon.

On Steam, keep the game up to date and do not use a beta branch (right-click Brotato > Properties > Betas: None).

## Install from the Steam Workshop (easiest)

1. Open [Brobot on the Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3860516524) and click
   Subscribe.
2. Start Brotato from Steam as usual. Steam downloads the mod and the game loads it; on the first start the mod copies
   its CPU program into the game's user data folder (`%APPDATA%\Brotato\brobot\<version>` on Windows).
3. Choose co-op and add CPU players (see below).

This works on Windows and on Linux with the native version of the game. To remove the mod, unsubscribe.

The Workshop subscription and the release zip can be installed together. A game started with the zip's launcher
loads the bridge from the zip's folder and does not load the Workshop item, so the bridge is never added twice.

The Workshop item is v1.2.20 for now; it works with Brotato 1.2.0.8.

## Install on Windows from GitHub

Without the Workshop, the release zip has its own launcher:

1. Download `Brotato-Brobot-1.3.0.zip` from the
   [latest release](https://github.com/devdo-eu/Brotato-Brobot/releases/latest).
2. Unpack it into a new, empty folder, for example `C:\Games\BrotatoBrobot`.
3. Double-click `Start Brotato Brobot.bat` in that folder. The first time, Windows may ask whether to run a file
   from the internet; allow it.
4. The game starts. Choose co-op and add CPU players (see below).

To update, unpack the new zip into a new, empty folder (or delete the old folder first); your saves are not in it.
To remove the mod, delete the folder. The game folder is never changed. Games played with the mod use the game's normal
saves, so progress made in them stays.

The Windows package and the Workshop mod have no .exe of their own: each CPU player runs our scripts on the official
Python from [python.org](https://www.python.org/), which comes inside. Its Python files are signed by the Python
Software Foundation, its `vcruntime140.dll` by Microsoft.

The mod never changes your game folder. It plays on your normal profile: saves and progress work as usual, runs with
CPU teammates count like any other run, and the mod itself unlocks nothing.

Where your game comes from decides how you start it:

| Store | What to do | Notes |
| --- | --- | --- |
| Steam | Double-click `Start Brotato Brobot.bat`. The mod finds the game by itself. | Recommended. Uses your Steam profile and saves. Tested. |
| GOG | Open a command prompt in the mod folder and type `"Start Brotato Brobot.bat" -GameDir "C:\path\to\Brotato" -NoSteam` (the folder that has `Brotato.exe`). | Separate saves. Not tested yet. |
| Epic | The same as GOG, with the folder where Epic installed Brotato. | Separate saves. Not tested yet. |
| Steam, but Steam is closed | Double-click as usual. | The game starts, but uses a separate save profile. |

## Install on Linux and Steam Deck from GitHub (experimental)

On 8 December 2026 we tested the mod on a PC with Ubuntu 26.04 LTS: the CPU players loaded and played correctly.
Nobody has tried it on a real Steam Deck yet. If you try it, please tell us how it went (see "Something went wrong"
below).

1. Install Brotato in Steam and start it once. Use the normal Linux version of the game: right-click Brotato >
   Properties > Compatibility, and leave "Force the use of a specific Steam Play compatibility tool" switched off.
   With that switch on, Steam installs the Windows version of the game (it then runs through Proton), and the mod
   cannot use it.
2. On the Steam Deck, switch to Desktop Mode (Steam button > Power > Switch to Desktop).
3. Download `Brotato-Brobot-1.3.0-linux.tar.gz` from the
   [latest release](https://github.com/devdo-eu/Brotato-Brobot/releases/latest).
4. Right-click the file > Extract > Extract archive here. You get a folder `Brotato-Brobot-1.3.0-linux`.
5. Open that folder, right-click an empty spot > Open Terminal Here, type `./start_brobot.sh` and press Enter.
6. To play from Game Mode later: in Steam (still in Desktop Mode) choose Games > Add a Non-Steam Game to My Library >
   Browse, switch the file type to "All files" and pick `start_brobot.sh`. From then on start it from your library.

The Windows zip does not work through Proton. On Linux and the Steam Deck use the Linux version.

## Install on macOS (experimental)

This version works in our tests on one Apple Silicon Mac with the Steam version of the game. RL CPU players need the
RL weights from the release page (see [docs/MACOS.md](docs/MACOS.md#rl-cpus)); without them they play like Helper. RL
CPUs were tested on the Mac in a headless test game only. If you try it, please tell us how it went (see "Something
went wrong" below).

1. Install Brotato in Steam and start it once.
2. Install Python 3.13 from python.org. For RL CPUs also Xcode or its command line tools (`xcode-select --install`).
3. In Terminal, run `git clone https://github.com/devdo-eu/Brotato-Brobot.git` and then `cd Brotato-Brobot`.
4. Type `native/start_brobot_mac.sh` and press Enter. The first start copies the game.

Details: [docs/MACOS.md](docs/MACOS.md).

## Mod zip

`Brotato-Brobot-mod-1.3.0.zip` from the release is the Workshop mod as a file for Godot Mod Loader. It carries the CPU
program for Windows and Linux and unpacks it by itself into the game's user data folder, so it needs no launcher. The
Steam version of the game loads mods from the Workshop only, so on Steam subscribe to the Workshop item instead. Game
builds that load mods from a folder take the zip in `<game directory>/mods/`.

## Adding and removing CPU players

- Start a co-op run. On the character selection screen press "+ CPU Helper" or "+ CPU RL".
- With a gamepad: View adds a Helper, R3 adds an RL CPU. On the keyboard: F9 adds a Helper, Shift+F9 adds an RL CPU.
- L3 removes the CPU player added last. To remove a particular one, select it in the CPU panel and press "Remove (L3)".
- A team has at most four players, so you can add up to three CPUs.
- CPU players choose their weapon, buy items and level up by themselves. After "New run" they join again on their own.

## Helper or RL?

Helper plays by rules we wrote by hand: keep away from danger, collect materials, buy what fits its weapons. RL
learned to play by itself, by practising over many games, and moves and shops in its own way. In the jungle (Primal
Dread) RL uses a model trained there on Brotato 1.2.0.5 and checked again on 1.2.0.8, where it wins as often as
before. The jungle is the zone of the Primal Dread DLC. In the abyss (Abyssal Terrors) RL has its own model since
v1.3.0; in our test games there on 1.2.0.8 teams with RL won 90% of the runs and teams with Helper 83%. Both play well;
pick the one you like, or mix both in one team.

## Something went wrong

- **"The package is incomplete or mixed with another version"**: a new version was unpacked over an old one, or
  unpacking stopped halfway. Delete the mod folder and unpack the download again into an empty folder.
- **The launcher says the game is too old**: update Brotato in Steam and make sure no beta is selected.
- **A CPU stands still and a message says it is restarting**: wait a few seconds, it usually comes back by itself. If
  it happens all the time, another program may be using the same connection numbers (ports). Start the mod with
  other numbers, for example `"Start Brotato Brobot.bat" -Port 48000` (Linux: `./start_brobot.sh --port 48000`).
- **Anything else**: start the mod with `-Log` (Linux: `--log`), play until the problem happens, then open an issue on
  [GitHub](https://github.com/devdo-eu/Brotato-Brobot/issues) and attach the newest folder from
  `%LOCALAPPDATA%\BrotatoBrobot\runs` (Linux: `~/BrotatoBrobot/runs`).

For the curious: how it works, test results, all launch options and building from source are in
[docs](docs/README.md).

## License

MIT, see `LICENSE`. Brotato is a game by Blobfish. This project is not made or endorsed by its developers and ships
none of the game's files; you need your own copy.

Trailer music: Boogie Party by Kevin MacLeod (incompetech.com), CC BY 4.0. Sound effects: Kenney (kenney.nl), CC0.
