"""Reflectance and sun : shade ratios from photographs with solved poses and known exposure.

  python -I albedo.py <scratch S> <photo dir> <pose dir> <out.json> <id> [id ...]

For pixels closer than 5 km: slope from the survey, sunlight from a clear-sky formula, sky light from the open hemisphere. The air light
measured by haze.py (typical value) is removed first. Reflectance = pi L / E. Prints medians per material, sunlit and shaded.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import NAMES, Survey, maps
from measure import LUM, exposure, hsv, lin, scene, srgb

S, pdir, posed, out = sys.argv[1:5]
recs = {r['id']: r for r in json.load(open(f'{S}/raw/look/cand1.json'))}
poses = json.load(open(f'{posed}/poses.json'))
sv = Survey(S)
res = json.load(open(out)) if os.path.exists(out) else {}


def sunlight(h, el):
    """klux on a surface facing the sun: altitude in metres, sun elevation in degrees (arrays allowed)"""
    m = 1 / (np.sin(np.radians(el)) + 0.15 * (el + 3.885) ** -1.253)
    return 128 * np.exp(-(0.10 * np.exp(-h / 8400) + 0.10 * np.exp(-h / 1400) + 0.02) * m)


for i in sys.argv[5:]:
    p = poses[i]
    r = recs[int(i)]
    k = exposure(r['exif'])
    img = ImageOps.exif_transpose(Image.open(f'{pdir}/{i}.jpg')).convert('RGB')
    a, az, el, d, x, z, ok, cam = maps(sv, p, img, 1200)
    L = scene(lin(a)) * (k or 1)
    m = np.isfinite(d) & ok & (d > 150) & (d < 7000) & (a.max(-1) < 250)
    xs, zs, ds = x[m], z[m], d[m] / 1000
    c, _ = sv.classify(xs, zs)
    y = sv.dsm.heights(xs, zs)
    n = sv.dtm.normal(xs, zs, 4.0)
    A, E = np.radians(p['sun'][0]), np.radians(p['sun'][1])
    s = np.array([np.sin(A) * np.cos(E), np.sin(E), -np.cos(A) * np.cos(E)])
    mu = n @ s
    lit = sv.dsm.lit(xs, y, zs, *p['sun'], off=2.0).astype(bool)
    air = np.array([0.09, 0.17, 0.33])[None] * ds[:, None] if k else 0
    V = np.maximum(L[m] - air, 1e-4)
    Y = V @ LUM
    Ed = sunlight(y, p['sun'][1]) * np.maximum(mu, 0) * lit
    Es = 14 * np.exp(-y / 9000) * (0.5 + 0.5 * n[:, 1]) + 5 * (0.5 - 0.5 * n[:, 1])
    rho = np.pi * Y / (Ed + Es)
    print(f"## {i} {r['title'][5:55]} sun {p['sun']} k {k}")
    o = {}
    for ci in (1, 2, 3, 4):
        for nm, q in (('sun', lit & (mu > 0.35)), ('grazing', lit & (mu > 0.05) & (mu <= 0.35)), ('shade', ~lit), ('self shade', lit & (mu < -0.05))):
            q = q & (c == ci)
            if q.sum() < 500:
                continue
            v = np.median(V[q], 0); med = np.median(a[m][q], 0)
            e = {'n': int(q.sum()), 'km': round(float(np.median(ds[q])), 2), 'rgb': [int(t) for t in med], 'kcd': round(float(np.median(Y[q])), 3), 'rho': [round(float(t), 3) for t in np.percentile(rho[q], [15, 50, 85])], 'rg': round(float(v[0] / v[1]), 2), 'bg': round(float(v[2] / v[1]), 2)}
            o[f'{NAMES[ci]} {nm}'] = e
            print(f"   {NAMES[ci]:7s} {nm:10s} n{e['n']:7d} {e['km']:5.2f} km  sRGB {e['rgb'][0]:3d} {e['rgb'][1]:3d} {e['rgb'][2]:3d}  Y {e['kcd']:7.3f}  r/g {e['rg']:.2f} b/g {e['bg']:.2f}" + (f"   reflectance {e['rho'][0]:.3f} {e['rho'][1]:.3f} {e['rho'][2]:.3f}" if k else ''), flush=True)
    for cn in ('forest', 'rock', 'meadow', 'snow'):
        s1, s0 = o.get(cn + ' sun'), o.get(cn + ' shade') or o.get(cn + ' self shade')
        if s1 and s0:
            print(f"   ratio {cn} sun : shade = {s1['kcd'] / s0['kcd']:.1f}")
    res[i] = o
json.dump(res, open(out, 'w'), indent=0)
