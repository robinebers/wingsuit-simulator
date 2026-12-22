"""Contrast between the glyphs and what directly surrounds them, with and without the shadow.

usage: python -I contrast.py <dir written by contrast.mjs>
For every glyph edge pixel: luminance of the letter against the mean of the picture one to three device pixels outside.
Printed as WCAG ratios: median and the worst tenth of each text.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, uniform_filter


def lum(p):
    a = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)


d = Path(sys.argv[1]); boxes = json.loads((d / "boxes.json").read_text()); worst = {}
for case, items in boxes.items():
    ui, bg = lum(d / f"{case}_ui.png"), lum(d / f"{case}_bg.png"); mask = np.asarray(Image.open(d / f"{case}_mask.png").convert("L"))
    for it in items:
        x0, y0, x1, y1 = (int(max(0, v * 2)) for v in it["box"]); s = np.s_[y0:y1, x0:x1]
        m, u, b = mask[s], ui[s], bg[s]; core = m > 250
        if core.sum() < 40: continue
        ring = binary_dilation(m > 20, iterations=3) & ~binary_dilation(m > 20, iterations=1)
        w = uniform_filter(ring.astype(np.float32), 9) + 1e-6
        near = lambda img: uniform_filter(np.where(ring, img, 0).astype(np.float32), 9) / w
        edge = binary_dilation(ring, iterations=3) & core
        if edge.sum() < 20: continue
        lt = float(np.median(u[core])); r = lambda img: (lt + 0.05) / (near(img)[edge] + 0.05)
        a, c = r(u), r(b); key = " ".join(it["name"].split()[:3])
        worst.setdefault(key, []).append((case, float(np.median(c)), float(np.median(a)), float(np.percentile(a, 10))))
print(f"{'text':24s} {'worst case':18s} without   with   worst tenth")
for k, v in sorted(worst.items()):
    c = min(v, key=lambda t: t[2]); print(f"{k:24s} {c[0]:18s} {c[1]:6.2f}  {c[2]:6.2f}  {c[3]:6.2f}")
