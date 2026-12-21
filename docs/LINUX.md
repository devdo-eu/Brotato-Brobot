# Linux and Steam Deck build (experimental)

Since v1.2.14 each release also has `Brotato-Brobot-<version>-linux.tar.gz` for the native Linux version of
Brotato. It has the same bridge, mod zip and RL weights as the Windows zip, with the Linux `Brobot` binary and the
launcher `start_brobot.sh` in place of `Brobot.exe` and the PowerShell launcher. Installation:
[README](../README.md#install-on-linux-and-steam-deck-from-github-experimental); launcher options:
[PLAYING.md](PLAYING.md#install-on-linux-and-steam-deck-experimental).

On 8 December 2026 the mod was tested on a PC with Ubuntu 26.04 LTS: the CPU players loaded and played correctly.
Nobody has run it on a real Steam Deck yet. Reports are welcome in the issues.

## Requirements

- the native Linux version of Brotato 1.2.x (`Brotato.x86_64` and `Brotato.pck`); a Windows copy run through Proton
  does not work, because the Windows launcher is a PowerShell script;
- glibc 2.30 or newer (`Brobot` needs 2.30, `brobot_nn.so` 2.27); SteamOS 3 and current desktop distributions
  have it;
- an x86-64 CPU. The RL kernel picks AVX-VNNI, then AVX2, then a plain path; the Steam Deck's Zen 2 CPU uses AVX2.

`Brobot` is a PyInstaller onefile binary built in `python:3.12-slim-bullseye` (Debian 11, glibc 2.31) by
`native/build_brobot_linux.sh`; `brobot_nn.so` is inside it. The bridge picks `Brobot` instead of
`Brobot.exe` on any system other than Windows and sets its executable bit once with `chmod u+x`; the launcher does
the same. CPU logs (`--log`) and `cpu_slots.json` go to `~/BrotatoBrobot`.

## What was tested

All tests ran in Docker containers on an x86-64 machine with AVX-VNNI.

Decisions: `Brobot` replayed the recorded states of the Windows check set (21 715 movement decisions of co-op games)
with `--replay`, and the result was compared with `Brobot.exe` under Wine. Helper movement, RL movement with the
AVX-VNNI path and RL movement with the AVX2 path forced (`BROBOT_NN_FORCE_PATH=1`) all gave the same decisions bit
for bit as `Brobot.exe` of v1.2.13 (md5 of the decision files: Helper `6c215c8c`, RL `1c5ad4f7`). Shop decisions
(`--shop-replay`) matched `Brobot.exe` as well.

Speed: RL movement on the AVX2 path with 4 cores took 2.06 ms per decision; two RL CPUs together 2.08–2.09 ms, two RL
and one Helper 2.10–2.11 ms (Helper 0.45 ms). The Steam Deck CPU is slower; we have no measurement on it.

The launcher and a game: in Arch Linux (glibc 2.44) and Debian 11 (glibc 2.31) containers, with a stand-in Steam
library in `~/.local/share/Steam` holding the game's `.pck` and the Linux Godot 3.7 server build in place of
`Brotato.x86_64`, `start_brobot.sh` found the game, copied the files, set the executable bits and started it. The
bridge's test mode played 3 waves with a Helper CPU and an RL CPU next to a stand-in human, without script errors; on
exit the launcher closed the `Brobot` processes and returned 0.

Not tested: the real Steam build (GodotSteam, Steam Input, the Steam overlay), Desktop Mode dialogs, Game Mode through a
non-Steam shortcut, an SD-card library, and the speed on the Steam Deck.
