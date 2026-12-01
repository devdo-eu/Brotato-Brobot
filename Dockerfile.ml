# Game image with numpy for the ml policies (movement, shop); base brotato-botplayer/harness unchanged.
# libopenblas0-pthread instead of the reference BLAS (10.11: d256 L4 60 ms -> a few ms per decision); threads are set by NNMoveNumpy.
FROM brotato-botplayer/harness:latest
RUN apt-get update && apt-get install -y --no-install-recommends python3-numpy libopenblas0-pthread && rm -rf /var/lib/apt/lists/*
