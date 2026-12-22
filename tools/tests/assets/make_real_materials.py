"""Pack a few scanned materials the way loadLayerArray expects them, for quality tests on real data.

usage: python -I make_real_materials.py <out_dir> <cache_dir> name [name ...]
       <cache_dir> holds <name>_2048.npz files of the materials area (only read): alb linear colour, h height in metres, rough

Normals come from the height gradient over a tile of 2 m, occlusion from how deep a texel lies below its surroundings.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

TILE_M = 2.0


def job(a):
    out, cache, i, name = a
    d = np.load(cache / f"{name}_2048.npz")
    alb, h, rough = (d[k].astype(np.float32) for k in ("alb", "h", "rough"))
    px = TILE_M / h.shape[0]
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px)
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * px)
    l = 1 / np.sqrt(gx * gx + gy * gy + 1)
    ao = np.clip(1 - 12 * (gaussian_filter(h, 12, mode="wrap") - h).clip(0) / max(1e-6, np.ptp(h)), 0, 1)
    srgb = np.where(alb <= 0.0031308, alb * 12.92, 1.055 * np.maximum(alb, 1e-6) ** (1 / 2.4) - 0.055)
    save = lambda a, n: Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(out / n, compress_level=1)
    save(np.dstack([-gx * l * 0.5 + 0.5, -gy * l * 0.5 + 0.5, rough, ao]), f"real_nra_{i}.png")
    save(np.dstack([srgb, (h - h.min()) / max(1e-6, np.ptp(h))]), f"real_dh_{i}.png")
    return i, name, "mean slope", round(float(np.hypot(gx, gy).mean()), 2)


if __name__ == "__main__":
    out, cache = Path(sys.argv[1]), Path(sys.argv[2])
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job, [(out, cache, i, n) for i, n in enumerate(sys.argv[3:])]):
            print(*r)
