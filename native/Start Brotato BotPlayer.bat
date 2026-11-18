@echo off
rem Starts Brotato with CPU players: double-click this file. When it is started from a command prompt, options of
rem start_botplayer.ps1 can follow its name, for example -Port 47800 or -NoUpdateCheck.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_botplayer.ps1" %*
rem a start error (exit code 1): keep the window open so the message stays readable
if errorlevel 1 pause
