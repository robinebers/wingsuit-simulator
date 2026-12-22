"""Compares mesh levels with the reference tree at the pixel size they are used at.
usage: try_lod.py out.png spruce|larch H R base seed"""
import os
import sys
import time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '3')
import numpy as np
from PIL import Image
import conifer
import mesh as M
import lod
import look

out, kind = sys.argv[1], sys.argv[2]
H, R, base = (float(x) for x in sys.argv[3:6])
seed = int(sys.argv[6])
t0 = time.time()
p = getattr(conifer, kind)(H, R, base)
sk = conifer.grow(p, seed)
vol = M.crown_volume(sk)
hero = M.hero(sk, p, vol)
fr = lod.frame_for(hero['P'], H)
cov = lod.coverage(hero['P'], hero['T'], fr)
print(f'reference {len(hero["T"])} tris, coverage {np.round(cov, 1)} m2, {time.time() - t0:.1f}s')
levels = [lod.conifer_level(sk, p, vol, cov, fr, lod.TARGET[i], lod.SPECS[i]) for i in (0, 1, 2)]
print('levels', round(time.time() - t0, 1))
# pixels per metre at the switch distances with the game's lens (911 px per radian)
rows = []
for name, ppm, sets in (('40 m', 911 / 40, (hero, levels[0], levels[1])), ('110 m', 911 / 110, (hero, levels[1], levels[2])), ('250 m', 911 / 250, (hero, levels[2]))):
    ims = []
    for m in sets:
        c, a = look.render(m, M.albedo(m, kind), 120, 12, H, ppm, 4, sun=(170, 38))
        ims.append(c)
        fg = (c - np.array([.20, .27, .38]) * (1 - a[..., None])).sum((0, 1)) / a.sum()
        print(name, 'tris', len(m['T']), 'mean colour', np.round(fg, 4), 'alpha', round(float(a.sum() / ppm ** 2), 1))
    f = out[:-4] + '_' + name.replace(' ', '') + '.png'
    look.save(f, ims, 6)
    rows.append(Image.open(f))
z = [r.resize((r.width * k, r.height * k), Image.NEAREST) for r, k in zip(rows, (1, 3, 6))]
W = sum(r.width for r in z)
Hh = max(r.height for r in z)
S = Image.new('RGB', (W, Hh), (180, 200, 220))
x = 0
for r in z:
    S.paste(r, (x, Hh - r.height))
    x += r.width
S.save(out)
np.savez(out[:-4] + '.npz', **{f'L{i}_{q}': v for i, m in enumerate(levels) for q, v in m.items()})
print('total', round(time.time() - t0, 1), S.size)
