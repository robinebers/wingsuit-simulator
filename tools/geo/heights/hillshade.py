"""Shaded relief of a window of a mosaic, for looking at terrain quality.

usage: python -I hillshade.py <array.npy> <x0> <z0> <cell> <out.png> [x_min z_min x_max z_max] [max_px] [azimuth altitude]
Combines four light directions so walls facing away from the main light stay readable.
"""
import sys

import numpy as np
from PIL import Image


def shade(h, cell, az=315.0, alt=40.0):
    gz, gx = np.gradient(h.astype(np.float32), cell)
    nx, ny, nz = -gx, np.ones_like(gx), -gz
    inv = 1.0 / np.sqrt(nx * nx + 1 + nz * nz)
    out = np.zeros_like(nx)
    for a, w in ((az, .55), (az + 90, .2), (az - 90, .2), (az + 180, .05)):
        a, e = np.radians(a), np.radians(alt)
        lx, ly, lz = np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)
        out += w * np.clip((nx * lx + ny * ly + nz * lz) * inv, 0, 1)
    return out


def main():
    a = np.load(sys.argv[1], mmap_mode="r")
    x0, z0, cell = (float(v) for v in sys.argv[2:5])
    win = [float(v) for v in sys.argv[6:10]] if len(sys.argv) > 9 else [x0, z0, x0 + a.shape[1] * cell, z0 + a.shape[0] * cell]
    px = int(sys.argv[10]) if len(sys.argv) > 10 else 1600
    az, alt = (float(v) for v in sys.argv[11:13]) if len(sys.argv) > 12 else (315.0, 40.0)
    c0, r0, c1, r1 = (int((win[0] - x0) / cell), int((win[1] - z0) / cell), int((win[2] - x0) / cell), int((win[3] - z0) / cell))
    h = np.asarray(a[r0:r1, c0:c1])
    k = max(1, int(np.ceil(max(h.shape) / px)))
    if k > 1:
        h = h[:h.shape[0] // k * k, :h.shape[1] // k * k].reshape(h.shape[0] // k, k, h.shape[1] // k, k).mean((1, 3))
    s = shade(h, cell * k, az, alt)
    im = Image.fromarray((np.clip(s * 1.25, 0, 1) ** .8 * 255).astype(np.uint8))
    up = max(1, px // max(im.size))
    if up > 1:
        im = im.resize((im.width * up, im.height * up), Image.NEAREST)
    im.save(sys.argv[5])
    print(sys.argv[5], im.size, "cell", cell * k, "h", float(h.min()), float(h.max()))


main()
