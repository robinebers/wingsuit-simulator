"""Checks a camera's clock with the shadows in its own picture.

  python -I clock.py <scratch S> <photo dir> <pose dir> <id> [id ...]

For every half hour of the day the survey says which slopes the sun reaches and how steeply. The right time is the one whose pattern
explains the brightness of the picture best (correlation inside each material, haze removed by comparing equal distances only).
"""
import json
import os
import sys
from datetime import timedelta

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import Survey, maps
from measure import LUM, lin
from world import sun, swiss, to_wgs

S, pdir, posed = sys.argv[1:4]
recs = {r['id']: r for r in json.load(open(f'{S}/raw/look/cand1.json'))}
poses = json.load(open(f'{posed}/poses.json'))
sv = Survey(S)
for i in sys.argv[4:]:
    p = poses[i]
    img = ImageOps.exif_transpose(Image.open(f'{pdir}/{i}.jpg')).convert('RGB')
    a, az, el, d, x, z, ok, cam = maps(sv, p, img, 700)
    m = np.isfinite(d) & ok & (d > 300) & (d < 9000) & (a.max(-1) < 250)
    xs, zs, ds = x[m], z[m], d[m]
    c, n = sv.classify(xs, zs)
    y = np.log(lin(a[m]) @ LUM + 0.003)
    ys = sv.dsm.heights(xs, zs)
    n = sv.dtm.normal(xs, zs, 6.0)
    grp = c.astype(int) * 100 + (np.log(ds) * 4).astype(int)
    r = y.copy()
    for g in np.unique(grp):
        k = grp == g
        r[k] = (y[k] - y[k].mean()) if k.sum() > 300 else np.nan
    good = np.isfinite(r)
    t = recs[int(i)]['exif']['DateTimeOriginal']
    t = t[:10].replace(':', '-') + ' ' + t[11:19]
    out = []
    for h in np.arange(-10, 10.1, 0.5):
        u = swiss(t) + timedelta(hours=float(h))
        A, E = sun(*to_wgs(p['pos'][0], p['pos'][2]), u)
        if E < 4:
            continue
        lit = sv.dsm.lit(xs[good], ys[good], zs[good], A, E, off=2.0)
        q = np.radians(A), np.radians(E)
        s = np.array([np.sin(q[0]) * np.cos(q[1]), np.sin(q[1]), -np.cos(q[0]) * np.cos(q[1])])
        v = np.log(0.18 + lit * np.maximum(n[good] @ s, 0))
        gg = grp[good]
        w = v.copy()
        for g in np.unique(gg):
            k = gg == g
            w[k] -= v[k].mean()
        cc = float((w * r[good]).sum() / np.sqrt((w * w).sum() * (r[good] ** 2).sum() + 1e-9))
        out.append((cc, h, round(A), round(E)))
    out.sort(reverse=True)
    print(i, recs[int(i)]['title'][5:45], t, '| best shift:', ', '.join(f'{h:+.1f} h r={cc:.2f} (sun {A}/{E})' for cc, h, A, E in out[:4]), '| as is:', [round(cc, 2) for cc, h, A, E in out if h == 0], flush=True)
