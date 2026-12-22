"""Fits the sun term of the occlusion cone against ray marched transmittance on visible crown blocks.
usage: fit_cone.py"""
import math
import os
import sys
sys.dont_write_bytecode = True
os.nice(10)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import build
import broadleaf as B
import conifer
import lod
import look
import mesh as M
from core import raster_views, resolve, view_basis

SUNS = [(20, 15), (130, 25), (250, 36), (340, 52)]
VIEWS = [(40, 0), (160, 24), (280, 50), (0, 85)]
data = {}
for name in ('spruce_b', 'spruce_c', 'maple'):
    sp, gen, args, seed, pal = build.VARIANTS[name]
    if gen == 'maple':
        t = B.grow(B.make_spec(gen, **args), seed)
        vol = B.volume(t)
        P, T = B.hero(t, vol)['P'], None
        h = B.hero(t, vol)
        H = t['spec'].H
    else:
        p = getattr(conifer, gen)(**args)
        sk = conifer.grow(p, seed)
        vol = M.crown_volume(sk)
        cov = np.ones(6)
        h = M.hero(sk, p, vol)
        H = p.H
    fol = (h['K'] == 0).astype(np.float32)
    ts = np.stack([vol.transmit(h['P'], look.sun_dir(*s)) for s in SUNS], 1)
    c = np.array([0, H * .5, 0], np.float32)
    R = np.stack([view_basis(math.radians(a), math.radians(e)) for a, e in VIEWS])
    half = np.array([[np.abs((h['P'] - c) @ r[0]).max(), np.abs((h['P'] - c) @ r[1]).max()] for r in R], np.float32)
    ppm = 24
    for v in range(len(VIEWS)):
        W, Hh = int(2 * half[v, 0] * ppm) // 8 * 8, int(2 * half[v, 1] * ppm) // 8 * 8
        ids, b1, b2, _ = raster_views(h['P'], h['T'], R[v:v + 1], c, half[v:v + 1], W, Hh)
        at = resolve(ids, b1, b2, h['T'], np.concatenate([h['S'], h['A'][:, None], fol[:, None], ts], 1).astype(np.float32))[0]
        hit = (ids[0] >= 0) & (at[..., 4] > .5)

        def blk(x):
            return x.reshape(Hh // 8, 8, W // 8, 8, -1).mean((1, 3))
        w = blk(hit.astype(np.float32))[..., 0]
        q = blk(at * hit[..., None]) / np.maximum(w, 1e-3)[..., None]
        data.setdefault(name, []).append(q[w > .5])
suns = np.stack([look.sun_dir(*s) for s in SUNS])


def model(x, A, nl):
    w, bias, g = x
    k = np.clip((nl - (1 - 2 * A) - bias) / w + .5, 0, 1)
    return (k * k * (3 - 2 * k)) ** g


for name, d in data.items():
    d = np.concatenate(d)
    N, A, T = M.unit(d[:, :3]), d[:, 3], d[:, 5:]
    nl = N @ suns.T
    best = []
    for w in (.5, .7, .9, 1.1, 1.4):
        for bias in (-.1, 0, .1, .2, .3):
            for g in (1, 1.5, 2):
                y = model((w, bias, g), A[:, None], nl)
                best.append((float(((y - T) ** 2).mean() ** .5), w, bias, g, float(y.mean() / T.mean()), float(np.corrcoef(y.ravel(), T.ravel())[0, 1]), float(y.std() / T.std())))
    best.sort()
    old = [b for b in best if b[1:4] == (1.1, 0, 1)][0]
    print(f'{name}: blocks {len(d)} truth mean {T.mean():.3f} sd {T.std():.3f}\n   now  rms {old[0]:.3f} mean ratio {old[4]:.2f} corr {old[5]:.3f} contrast {old[6]:.2f}')
    for b in best[:4]:
        print(f'   w {b[1]} bias {b[2]} power {b[3]}: rms {b[0]:.3f} mean ratio {b[4]:.2f} corr {b[5]:.3f} contrast {b[6]:.2f}')
