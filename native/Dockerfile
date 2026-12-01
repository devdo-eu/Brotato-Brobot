# Image that builds BotPlayer.exe: Wine + Windows Python 3.12.3 (the same version as python3 in brotato-botplayer/harness)
# + PyInstaller. Build: native/build_botplayer.sh.
FROM ubuntu:24.04
RUN dpkg --add-architecture i386 && apt-get update \
 && apt-get install -y --no-install-recommends wine wine64 wine32:i386 xvfb xauth curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ENV WINEPREFIX=/wine WINEARCH=win64 WINEDEBUG=-all
RUN curl -fsSLo /tmp/py.exe https://www.python.org/ftp/python/3.12.3/python-3.12.3-amd64.exe \
 && xvfb-run -a sh -c "wineboot -i && wine /tmp/py.exe /quiet InstallAllUsers=1 TargetDir=C:\\Python312 \
    Include_test=0 Include_doc=0 Include_tcltk=0 Include_launcher=0 Shortcuts=0 && wineserver -w" \
 && rm /tmp/py.exe && wine C:/Python312/python.exe --version
RUN wine C:/Python312/python.exe -m pip install --no-cache-dir pyinstaller==6.11.1 && wineserver -w
WORKDIR /build
