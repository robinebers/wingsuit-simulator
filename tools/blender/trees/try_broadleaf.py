"""Shape look-dev for broadleaf trees and shrubs. usage: try_broadleaf.py out.png kind seed"""
import os
import sys
import time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '2')
import numpy as np
import broadleaf as B
import lod
import look
import mesh as M

out, kind, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0 = time.time()
s = B.make_spec(kind)
t = B.grow(s, seed)
t1 = time.time()
vol = B.volume(t)
h = B.hero(t, vol)
fr = lod.frame_for(h['P'], s.H)
cov = lod.coverage(h['P'], h['T'], fr, 24 if s.H > 6 else 110)
small = s.H < 6
print(f'{kind} nodes {len(t["pos"])} leaves {len(t["a"])} tris {len(h["T"])} height {h["P"][:, 1].max():.1f} radius {np.hypot(h["P"][:, 0], h["P"][:, 2]).max():.1f} coverage {np.round(cov, 1)} grow {t1 - t0:.1f}s')
old = lod.coverage
if small:
    lod.coverage = lambda P, T, f, ppm=110: old(P, T, f, ppm)
L = [B.level(t, vol, cov, fr, lod.TARGET[i], q) for i, q in (B.SHRUB_LEVELS if small else B.LEVELS).items()]
ppm = 26 if not small else 150
ims = []
for m, az, el in ((h, 120, 8), (h, 120, 60), (L[0], 120, 8)):
    c, a = look.render(m, M.albedo(m, s.pal), az, el, s.H, ppm, 3, sun=(170, 38))
    ims.append(c)
for m in [h] + L:
    c, a = look.render(m, M.albedo(m, s.pal), 120, 8, s.H, ppm / 3, 6, sun=(170, 38))
    fg = (c - np.array([.20, .27, .38]) * (1 - a[..., None])).sum((0, 1)) / a.sum()
    print('  tris', len(m['T']), 'mean', np.round(fg, 4))
    ims.append(np.repeat(np.repeat(c, 2, 0), 2, 1))
look.save(out, ims)
print('total', round(time.time() - t0, 1))
