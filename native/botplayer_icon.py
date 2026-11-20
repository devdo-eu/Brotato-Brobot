"""Icon of BotPlayer.exe (native/botplayer.ico): a simple robot head, no Brotato artwork.
Plain Python (zlib, struct): vector drawing with 4x supersampling for each size, a PNG of each size and an ICO
with the PNGs inside (16, 24, 32, 48, 64, 128, 256), plus a preview on a light and a dark background.
Usage: python3 botplayer_icon.py OUTPUT_DIR (copy botplayer.ico from that directory to native/ by hand)"""
import os
import struct
import sys
import zlib

BG = None
HEAD = (70, 130, 180)      # steel blue
EDGE = (120, 140, 165)    # outline, ears and antenna stem: visible on light and dark backgrounds
FACE = (225, 235, 245)
EYE = (0, 200, 120)
MOUTH = (25, 40, 60)
ANT = (240, 170, 30)


def shapes():
    """Shapes in 0..1 units (x, y), drawn in order: (kind, parameters, colour)."""
    return [
        ("rect", (0.47, 0.05, 0.53, 0.22), EDGE),          # antenna
        ("circ", (0.50, 0.08, 0.075), ANT),                # antenna ball
        ("rrect", (0.08, 0.38, 0.16, 0.66, 0.03), EDGE),   # left ear
        ("rrect", (0.84, 0.38, 0.92, 0.66, 0.03), EDGE),   # right ear
        ("rrect", (0.13, 0.20, 0.87, 0.92, 0.14), EDGE),   # head outline
        ("rrect", (0.17, 0.24, 0.83, 0.88, 0.11), HEAD),   # head
        ("rrect", (0.25, 0.34, 0.75, 0.78, 0.07), FACE),   # face
        ("circ", (0.375, 0.50, 0.075), EYE),               # left eye
        ("circ", (0.625, 0.50, 0.075), EYE),               # right eye
        ("rrect", (0.36, 0.64, 0.64, 0.70, 0.02), MOUTH),  # mouth
    ]


def inside(kind, p, x, y):
    if kind == "rect":
        x0, y0, x1, y1 = p
        return x0 <= x <= x1 and y0 <= y <= y1
    if kind == "circ":
        cx, cy, r = p
        return (x - cx) ** 2 + (y - cy) ** 2 <= r * r
    x0, y0, x1, y1, r = p
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return False
    cx = min(max(x, x0 + r), x1 - r)
    cy = min(max(y, y0 + r), y1 - r)
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def render(n, ss=4):
    sh = shapes()
    rows = []
    for j in range(n):
        row = bytearray()
        for i in range(n):
            acc = [0, 0, 0, 0]
            for b in range(ss):
                for a in range(ss):
                    x, y = (i + (a + 0.5) / ss) / n, (j + (b + 0.5) / ss) / n
                    col = None
                    for kind, p, c in sh:
                        if inside(kind, p, x, y):
                            col = c
                    if col is not None:
                        acc[0] += col[0]; acc[1] += col[1]; acc[2] += col[2]; acc[3] += 255
            k = ss * ss
            al = acc[3] // k
            if al:
                cov = acc[3] / 255
                row += bytes((int(acc[0] / cov), int(acc[1] / cov), int(acc[2] / cov), al))
            else:
                row += b"\0\0\0\0"
        rows.append(bytes(row))
    return rows


def png(rows, n):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"".join(b"\0" + r for r in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    imgs = {}
    for n in sizes:
        imgs[n] = png(render(n), n)
        open(os.path.join(out, f"botplayer_{n}.png"), "wb").write(imgs[n])
    hdr = struct.pack("<HHH", 0, 1, len(sizes))
    off = 6 + 16 * len(sizes)
    dirs, data = b"", b""
    for n in sizes:
        d = imgs[n]
        dirs += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(d), off + len(data))
        data += d
    open(os.path.join(out, "botplayer.ico"), "wb").write(hdr + dirs + data)
    # preview: all sizes side by side on a light and a dark background (256 + 128 + ... in one 2x PNG)
    W = sum(sizes) + 10 * (len(sizes) + 1)
    H = 256 + 20
    for name, bg in (("preview_light.png", (240, 240, 240)), ("preview_dark.png", (30, 30, 30))):
        canvas = [bytearray(bytes(bg) * W) for _ in range(H)]
        x = 10
        for n in sizes:
            rows = render(n)
            for j in range(n):
                for i in range(n):
                    r, g, b, a = rows[j][4 * i:4 * i + 4]
                    if a:
                        y = 10 + (256 - n) + j
                        base = canvas[y][3 * (x + i):3 * (x + i) + 3]
                        mix = bytes(int((c * a + bg_c * (255 - a)) / 255) for c, bg_c in zip((r, g, b), base))
                        canvas[y][3 * (x + i):3 * (x + i) + 3] = mix
            x += n + 10
        rgba = [bytes(b"".join(bytes(row[3 * i:3 * i + 3]) + b"\xff" for i in range(W))) for row in canvas]
        open(os.path.join(out, name), "wb").write(png_wh(rgba, W, H))


def png_wh(rows, w, h):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"".join(b"\0" + r for r in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    main()
