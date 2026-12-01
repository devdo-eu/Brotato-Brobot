# Image that builds the botplayer_nn kernel: gcc for Linux (.so for measurements in brotato-botplayer/ml) and mingw-w64 for
# Windows (.dll for BotPlayer.exe). Build: native/nn/build_nn.sh.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev gcc-mingw-w64-x86-64 binutils-mingw-w64-x86-64 file \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
