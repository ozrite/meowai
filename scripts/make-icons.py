#!/usr/bin/env python3
"""Generate the MeowAI desktop app icons from code (no binary assets in git).

Usage: python3 scripts/make-icons.py
Requires Pillow (pip install pillow); macOS `iconutil` (optional) for .icns.
Outputs to apps/desktop/src-tauri/icons/.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    sys.exit("Pillow is required: python3 -m pip install pillow")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "apps", "desktop", "src-tauri", "icons")
WEB_PUBLIC = os.path.join(ROOT, "apps", "web", "public")
S = 1024  # master size, drawn supersampled then downscaled


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def draw_icon() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    px = img.load()
    # Rounded-square gradient background (amethyst -> pink) matching the web logo.
    c0 = (139, 92, 246)
    c1 = (236, 72, 153)
    radius = int(S * 0.27)
    for y in range(S):
        for x in range(S):
            # distance inside rounded rect
            dx = max(radius - x, x - (S - radius), 0)
            dy = max(radius - y, y - (S - radius), 0)
            if dx * dx + dy * dy <= radius * radius:
                t = (x / S + y / S) / 2
                px[x, y] = (
                    int(lerp(c0[0], c1[0], t)),
                    int(lerp(c0[1], c1[1], t)),
                    int(lerp(c0[2], c1[2], t)),
                    255,
                )
    d = ImageDraw.Draw(img)

    white = (255, 255, 255, 240)
    ink = (27, 23, 38, 255)

    # Cat head: cat-eared silhouette (two triangles + rounded face).
    head_cy = S * 0.57
    head_r = S * 0.26
    # ears
    d.polygon(
        [(S * 0.245, S * 0.40), (S * 0.20, S * 0.175), (S * 0.43, S * 0.335)],
        fill=white,
    )
    d.polygon(
        [(S * 0.755, S * 0.40), (S * 0.80, S * 0.175), (S * 0.57, S * 0.335)],
        fill=white,
    )
    # inner ears (subtle accent)
    d.polygon(
        [(S * 0.265, S * 0.37), (S * 0.238, S * 0.235), (S * 0.385, S * 0.34)],
        fill=(255, 210, 235, 255),
    )
    d.polygon(
        [(S * 0.735, S * 0.37), (S * 0.762, S * 0.235), (S * 0.615, S * 0.34)],
        fill=(255, 210, 235, 255),
    )
    # face: ellipse slightly wider than tall
    d.ellipse(
        [S * 0.22, S * 0.365, S * 0.78, S * 0.855],
        fill=white,
    )

    # eyes
    eye_r = S * 0.046
    for ex in (S * 0.395, S * 0.605):
        d.ellipse([ex - eye_r, head_cy - eye_r - S * 0.015, ex + eye_r, head_cy + eye_r - S * 0.015], fill=ink)
    # eye highlights
    hi = S * 0.015
    for ex in (S * 0.382, S * 0.592):
        d.ellipse(
            [ex - hi, head_cy - eye_r - S * 0.045, ex + hi, head_cy - eye_r - S * 0.045 + 2 * hi],
            fill=(255, 255, 255, 235),
        )

    # nose (small pink triangle)
    nx, ny = S * 0.5, S * 0.635
    d.polygon([(nx - S * 0.022, ny - S * 0.012), (nx + S * 0.022, ny - S * 0.012), (nx, ny + S * 0.02)], fill=(244, 114, 182, 255))

    # mouth: classic "w" shape
    lw = int(S * 0.014)
    d.line([(nx, ny + S * 0.018), (nx, ny + S * 0.05)], fill=ink, width=lw)
    arc_w = S * 0.05
    d.arc([nx - arc_w * 2, ny + S * 0.005, nx, ny + S * 0.085], start=10, end=170, fill=ink, width=lw)
    d.arc([nx, ny + S * 0.005, nx + arc_w * 2, ny + S * 0.085], start=10, end=170, fill=ink, width=lw)

    # whiskers
    wcol = (27, 23, 38, 190)
    ww = int(S * 0.011)
    for side in (-1, 1):
        d.line([(nx + side * S * 0.085, ny + S * 0.028), (nx + side * S * 0.205, ny + S * 0.012)], fill=wcol, width=ww)
        d.line([(nx + side * S * 0.085, ny + S * 0.048), (nx + side * S * 0.205, ny + S * 0.072)], fill=wcol, width=ww)
    return img


def rounded(img: Image.Image, size: int) -> Image.Image:
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    master = draw_icon()
    master.save(os.path.join(OUT, "icon.png"))

    for name, size in [("32x32.png", 32), ("128x128.png", 128), ("128x128@2x.png", 256), ("256x256.png", 256), ("512x512.png", 512)]:
        rounded(master, size).save(os.path.join(OUT, name))

    # The web UI uses the same artwork for its brand mark and favicon, so the
    # app icon, DMG icon and in-app logo can never drift apart.
    os.makedirs(WEB_PUBLIC, exist_ok=True)
    rounded(master, 256).save(os.path.join(WEB_PUBLIC, "logo.png"))

    # Windows .ico with common sizes
    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    ico_frames = [rounded(master, s) for s in ico_sizes]
    ico_frames[-1].save(os.path.join(OUT, "icon.ico"), format="ICO", sizes=[(s, s) for s in ico_sizes], append_images=ico_frames[:-1])

    # macOS .icns via iconutil (skip cleanly on other platforms)
    if shutil.which("iconutil"):
        with tempfile.TemporaryDirectory() as tmp:
            iconset = os.path.join(tmp, "icon.iconset")
            os.makedirs(iconset)
            for size, scale in [(16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2), (256, 1), (256, 2), (512, 1), (512, 2)]:
                px = size * scale
                fname = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
                rounded(master, px).save(os.path.join(iconset, fname))
            dst = os.path.join(OUT, "icon.icns")
            if os.path.exists(dst):
                os.remove(dst)
            subprocess.run(["iconutil", "-c", "icns", iconset, "-o", dst], check=True)
    else:
        print("iconutil not found; skipped icon.icns (only needed for macOS bundles)")

    print("Icons written to", OUT)


if __name__ == "__main__":
    main()
