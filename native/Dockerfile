# Image that builds Brobot.exe: Wine + Windows Python 3.12.3 (the same version as python3 in brotato-brobot/harness)
# + PyInstaller. Build: native/build_brobot.sh.
#
# The PyInstaller bootloader (the stub every onefile/onedir exe starts with) is compiled here from the PyInstaller
# 6.11.1 sources with mingw-w64, replacing the prebuilt one from the wheel. The prebuilt stub is shared by a great many
# programs, some of them malware, so antivirus heuristics often flag any exe that carries it; our own build gives
# Brobot.exe a stub with its own bytes.
# An optional build secret "ca" (a PEM bundle) is added to the trusted CAs for the downloads, for networks with a
# TLS-intercepting proxy: docker build --secret id=ca,src=<file> ...

FROM ubuntu:24.04 AS bootloader
ARG PYI_VERSION=6.11.1
ARG PYI_SHA256=491dfb4d9d5d1d9650d9507daec1ff6829527a254d8e396badd60a0affcb72ef
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 gcc-mingw-w64-x86-64 binutils-mingw-w64-x86-64 curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN --mount=type=secret,id=ca,required=false \
    if [ -s /run/secrets/ca ]; then cat /run/secrets/ca >> /etc/ssl/certs/ca-certificates.crt; fi \
 && curl -fsSLo /tmp/pyi.tar.gz https://files.pythonhosted.org/packages/source/p/pyinstaller/pyinstaller-$PYI_VERSION.tar.gz \
 && echo "$PYI_SHA256  /tmp/pyi.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/pyi.tar.gz -C /tmp \
 && cd /tmp/pyinstaller-$PYI_VERSION/bootloader \
 && CC=x86_64-w64-mingw32-gcc AR=x86_64-w64-mingw32-ar WINRC=x86_64-w64-mingw32-windres STRIP=x86_64-w64-mingw32-strip \
    python3 ./waf all --target-arch=64bit \
 && mkdir /bl && cp ../PyInstaller/bootloader/Windows-64bit-intel/*.exe /bl/ && sha256sum /bl/*.exe

FROM ubuntu:24.04
RUN dpkg --add-architecture i386 && apt-get update \
 && apt-get install -y --no-install-recommends wine wine64 wine32:i386 xvfb xauth curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ENV WINEPREFIX=/wine WINEARCH=win64 WINEDEBUG=-all
RUN --mount=type=secret,id=ca,required=false \
    if [ -s /run/secrets/ca ]; then cat /run/secrets/ca >> /etc/ssl/certs/ca-certificates.crt; fi \
 && curl -fsSLo /tmp/py.exe https://www.python.org/ftp/python/3.12.3/python-3.12.3-amd64.exe \
 && xvfb-run -a sh -c "wineboot -i && wine /tmp/py.exe /quiet InstallAllUsers=1 TargetDir=C:\\Python312 \
    Include_test=0 Include_doc=0 Include_tcltk=0 Include_launcher=0 Shortcuts=0 && wineserver -w" \
 && rm /tmp/py.exe && wine C:/Python312/python.exe --version
RUN --mount=type=secret,id=ca,required=false \
    CERT=; if [ -s /run/secrets/ca ]; then cp /run/secrets/ca /tmp/ca.pem; CERT="--cert Z:/tmp/ca.pem"; fi \
 && wine C:/Python312/python.exe -m pip install --no-cache-dir $CERT pyinstaller==6.11.1 \
 && wineserver -w && rm -f /tmp/ca.pem
# our bootloader replaces the prebuilt one
COPY --from=bootloader /bl/ /wine/drive_c/Python312/Lib/site-packages/PyInstaller/bootloader/Windows-64bit-intel/
RUN sha256sum /wine/drive_c/Python312/Lib/site-packages/PyInstaller/bootloader/Windows-64bit-intel/*.exe
WORKDIR /build
