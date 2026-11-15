# Brotato harness: Python plus a slot for Godot. The game files and the Godot binary are mounted read-only
# (/game, /godot) and are not baked into the image. Build context: the repo root.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*
COPY godot /app/godot
COPY harness /app/harness
WORKDIR /app
ENTRYPOINT ["python3", "-u", "/app/harness/run.py"]
