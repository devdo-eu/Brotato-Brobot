# Starts Brotato co-op with a CPU player from the release files in this script's directory: godot_brotato.exe,
# Brotato.pck, BotPlayer.exe (heur2.exe up to v1.2.7), godot\bridge.gd, override.cfg. Does not read the repo, so it works regardless of the worktree state.
# Startup errors go to a message window (a shortcut may hide the console window).
# -CpuPolicy helper|rl: type of the CPU added with F9 and the gamepad; the panel has both buttons
# -Port: first CPU port, 47770 (another program may listen on 7777 and up); the bridge takes the next free port
param([int]$Port = 47770, [ValidateSet("helper", "rl")][string]$CpuPolicy = "helper")
$ErrorActionPreference = "Stop"
$Dir = $PSScriptRoot
# Messages in Polish when the system language is Polish, otherwise in English.
$PL = (Get-UICulture).Name -like "pl*"
function T([string]$pl, [string]$en) { if ($PL) { $pl } else { $en } }
function Fail([string]$msg) {
    Add-Type -AssemblyName System.Windows.Forms
    [void][System.Windows.Forms.MessageBox]::Show($msg, "Brotato co-op", "OK", "Error")
    exit 1
}
try {
    $exe = Join-Path $Dir "godot_brotato.exe"
    $h2 = Join-Path $Dir "BotPlayer.exe"
    if (-not (Test-Path $h2)) { $h2 = Join-Path $Dir "heur2.exe" }
    $h2n = Split-Path $h2 -Leaf
    foreach ($f in @($exe, (Join-Path $Dir "Brotato.pck"), $h2, (Join-Path $Dir "override.cfg"), (Join-Path $Dir "godot\bridge.gd"))) {
        if (-not (Test-Path $f)) { Fail (T "Brak pliku: $f`nZainstaluj grę ponownie." "Missing file: $f`nReinstall the game.") }
    }
    # The game starts immediately.
    Start-Process -FilePath $exe -WorkingDirectory $Dir -ArgumentList @("--main-pack", "Brotato.pck", "--bridge-cpu=1", "--bridge-port=$Port", "--bridge-async-q=1", "--bridge-enemy-cache=1", "--bridge-json-thread=1", "--bridge-cpu-matrix=1", "--bridge-cpu-policy=$CpuPolicy")
    # CPU exe (onefile) warm-up in the background while the player is in the menu: the first start on the host took 26.9 s (Defender,
    # unpacking), later ones about 1.2 s. The exe listens for 1 s on another port (7799) and exits without a game; when a CPU is added the bridge
    # waits for the CPU exe at most 60 s, also when the warm-up is still running.
    $warm = Join-Path $env:TEMP "heur2_warmup"
    $p = Start-Process -FilePath $h2 -ArgumentList @("--port", "7799", "--accept-s", "1", "--out", "`"$warm`"") -WindowStyle Hidden -Wait -PassThru
    if ($p.ExitCode -ne 0) { Fail (T "Gracz CPU może nie wystartować: rozgrzewka $h2n skończyła się kodem $($p.ExitCode).`nLog: $warm\heur2.log" "The CPU player may not start: the $h2n warm-up exited with code $($p.ExitCode).`nLog: $warm\heur2.log") }
} catch {
    Fail (T "Start nie powiódł się: $($_.Exception.Message)" "Start failed: $($_.Exception.Message)")
}
