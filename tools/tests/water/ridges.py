"""Snow-bearing ridge lines above 2900 m, where the wind lifts spindrift. Writes src/render/water/data/ridges.bin (gzip it):
f32 little-endian, 8 per point: x, y, z, sharpness 0..1, ridge direction x and z, exposure 0..1 (height over the
surroundings), length in metres that the point stands for.
usage: python -I ridges.py <shared_dir> <out.bin> [preview.png]
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter

t0 = time.time()
shared, out = Path(sys.argv[1]), Path(sys.argv[2])
CELL, X0, Z0 = 2.0, -8192.0, -8192.0
h = np.asarray(np.load(shared / "dtm_L1_2m.npy", mmap_mode="r"), np.float32)
rows = np.nonzero((h > 2850).any(1))[0]; cols = np.nonzero((h > 2850).any(0))[0]
r0, r1, c0, c1 = max(rows[0] - 80, 0), min(rows[-1] + 80, 8192), max(cols[0] - 80, 0), min(cols[-1] + 80, 8192)
a = h[r0:r1, c0:c1]
g = gaussian_filter(a, 4.0)                                   # 8 m: the crest that shapes the wind, not single boulders
gz, gx = np.gradient(g, CELL)
zz, zx = np.gradient(gz, CELL); xz, xx = np.gradient(gx, CELL)
# Strongest negative curvature and the direction along the crest (the other eigenvector of the Hessian).
m = (xx + zz) / 2; d = np.sqrt(((xx - zz) / 2) ** 2 + zx ** 2); k = m - d
ang = .5 * np.arctan2(2 * zx, xx - zz)                        # direction of the largest curvature: along the crest
tx, tz = np.cos(ang), np.sin(ang)
# A crest point is a maximum across the crest.
nx, nz = -tz, tx
I, J = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[1]), indexing="ij")
def at(s):
    return g[np.clip(np.rint(I + nz * s).astype(int), 0, a.shape[0] - 1), np.clip(np.rint(J + nx * s).astype(int), 0, a.shape[1] - 1)]
crest = (g >= at(2)) & (g >= at(-2)) & (g > at(6) + .8) & (g > at(-6) + .8) & (k < -.012) & (a > 2900)
prom = g - uniform_filter(g, 121)                             # over the mean of 240 m around
score = np.where(crest, np.clip(-k / .06, 0, 1) * .5 + np.clip(prom / 90, 0, 1) * .5, 0)
keep = crest & (score >= maximum_filter(score, 7) - 1e-6) & (score > .22)     # one point every 14 m or so
i, j = np.nonzero(keep)
x = X0 + (c0 + j + .5) * CELL; z = Z0 + (r0 + i + .5) * CELL
P = np.column_stack([x, a[i, j], z, np.clip(-k[i, j] / .06, 0, 1), tx[i, j], tz[i, j], np.clip(prom[i, j] / 90, 0, 1), np.full(len(i), 14.0)]).astype("<f4")
# Strongest first, so that a prefix of the list is the best choice for a small budget.
P = P[np.argsort(-(P[:, 3] * .4 + P[:, 6] * .6 + (P[:, 1] - 2900) / 1300 * .5))][:4096]
P.tofile(out)
near = np.hypot(P[:, 0] - 2192, P[:, 2] - 2923)
print("ridge points", len(i), "kept", len(P), "height", P[:, 1].min().round(), P[:, 1].max().round(), "within 300 m of the exit", int((near < 300).sum()), round(time.time() - t0, 1), "s")
if len(sys.argv) > 3:
    from PIL import Image, ImageDraw
    s = np.clip((gx * -.6 + gz * -.4 + .7) / np.sqrt(gx ** 2 + gz ** 2 + 1), 0, 1)[::4, ::4]
    im = Image.fromarray((np.repeat(s[..., None], 3, 2) * 200 + 20).astype(np.uint8)); dr = ImageDraw.Draw(im)
    for p in P:
        u, v = ((p[0] - X0) / CELL - c0) / 4, ((p[2] - Z0) / CELL - r0) / 4
        dr.line((u - p[4] * 2, v - p[5] * 2, u + p[4] * 2, v + p[5] * 2), fill=(255, int(80 + 170 * p[6]), 40), width=1)
    im.save(sys.argv[3]); print(im.size)
