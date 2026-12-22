"""Haze from photographs with solved poses: how the darkest land (forest, shaded rock) brightens with distance.

  python -I haze.py <scratch S> <photo dir> <pose dir> <out.json> <id> [id ...]
  python -I haze.py <scratch S> --render <dir with NN-name.png of heroes.py> <n> [n ...]     the same for our own frames

Dark land has almost no light of its own, so what is seen at distance d is air light:  L(d) = A (1 - exp(-b d)) + L0 exp(-b d).
Reported per photo: air light added per km near the camera (scene units, kcd/m2 when the exposure is known), b when the horizon sky A is
visible and not clipped, the colour of the air light, the angle between view and sun, and the mean altitude of the paths.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import Survey, maps
from measure import LUM, exposure, lin, scene

S = sys.argv[1]
if sys.argv[2] == '--render':
    import glob
    import math
    H = {str(h['n']): h for h in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heroes.json')))['shots']}
    pdir, out, files, poses, recs = None, os.devnull, {}, {}, {}
    for n in sys.argv[4:]:
        h = H[n]
        files[n] = glob.glob(f"{sys.argv[3]}/{int(n):02d}-*.png")[0]
        w0, h0 = Image.open(files[n]).size
        poses[n] = {'pos': h['pos'], 'yaw': h['yaw'], 'pitch': h['pitch'], 'roll': 0.0, 'f': h0 / 2 / math.tan(math.radians(h['fov'] / 2)) / max(w0, h0), 'sun': h.get('sun', [128.0, 36.0])}
        recs[int(n)] = {'exif': {}, 'title': '     ours ' + h['name']}
    res, ids = {}, sys.argv[4:]
else:
    pdir, posed, out = sys.argv[2:5]
    recs = {r['id']: r for r in json.load(open(f'{S}/raw/look/cand1.json'))}
    poses = json.load(open(f'{posed}/poses.json'))
    files, ids = {}, sys.argv[5:]
    res = json.load(open(out)) if os.path.exists(out) else {}
sv = Survey(S)
EDGES = np.array([0.3, 0.6, 1, 1.5, 2, 2.7, 3.5, 4.5, 6, 8, 10, 13, 17, 22, 30, 40, 55, 75, 100, 130])
for i in ids:
    p = poses[i]
    img = ImageOps.exif_transpose(Image.open(files.get(i) or f'{pdir}/{i}.jpg')).convert('RGB')
    a, az, el, d, x, z, ok, cam = maps(sv, p, img, 1100)
    L = scene(lin(a))
    k = exposure(recs[int(i)]['exif'])
    m = np.isfinite(d) & ok & (a.max(-1) < 250)
    c = np.full(d.shape, 9, np.uint8)
    c[m], _ = sv.classify(x[m], z[m])
    y = sv.dsm.heights(x[m], z[m])
    yy = np.zeros(d.shape); yy[m] = y
    lit = np.ones(d.shape, np.uint8)
    lit[m] = sv.dsm.lit(x[m], y, z[m], *p['sun'], off=2.0)
    dark = m & (((c == 1) & (d < 9000)) | ((c == 2) & (lit == 0) & (yy < 2600)) | (c == 6) | ((c == 1) & (lit == 0)))
    rows = []
    for e0, e1 in zip(EDGES[:-1], EDGES[1:]):
        q = dark & (d >= e0 * 1000) & (d < e1 * 1000)
        n = int(q.sum())
        if n < 400:
            continue
        Y = L[q] @ LUM
        lo, hi = np.percentile(Y, [8, 30])
        s = (Y >= lo) & (Y <= hi)
        v = L[q][s].mean(0)
        rows.append((float(np.median(d[q][s])) / 1000, v, n, float(np.mean(yy[q][s]))))
    # horizon sky: the lowest three degrees above the skyline
    sky = ~np.isfinite(d)
    hz = None
    if sky.sum() > 500:
        low = el[sky].min()
        s = sky & (el < low + 2.5) & (a.max(-1) < 250)
        if s.sum() > 300 and s.sum() > 0.6 * (sky & (el < low + 2.5)).sum():
            hz = np.median(L[s], 0)
    vd = np.radians(p['yaw']), np.radians(p['pitch'])
    sd = np.radians(p['sun'][0]), np.radians(p['sun'][1])
    ang = np.degrees(np.arccos(np.sin(vd[1]) * np.sin(sd[1]) + np.cos(vd[1]) * np.cos(sd[1]) * np.cos(vd[0] - sd[0])))
    ds = np.array([r[0] for r in rows]); V = np.array([r[1] for r in rows])
    if len(rows) < 3:
        print(i, 'too few dark pixels'); continue
    fit = {}
    for ch, cn in enumerate('rgb'):
        v = V[:, ch]
        if hz is not None:
            f = lambda q: np.log(np.maximum(hz[ch] * (1 - np.exp(-np.exp(q[0]) * ds)) + np.exp(q[1]) * np.exp(-np.exp(q[0]) * ds), 1e-5)) - np.log(v)
            s = least_squares(f, [np.log(0.05), np.log(v.min())], loss='soft_l1', f_scale=0.1)
            b = float(np.exp(s.x[0])); fit[cn] = {'beta': round(b, 4), 'per_km': round(float(hz[ch]) * b, 4), 'L0': round(float(np.exp(s.x[1])), 4), 'rms': round(float(np.sqrt(np.mean(s.fun ** 2))), 3)}
        else:
            f = lambda q: np.log(np.exp(q[0]) * (1 - np.exp(-0.05 * ds)) / 0.05 + np.exp(q[1]) * np.exp(-0.05 * ds)) - np.log(v)
            s = least_squares(f, [np.log(0.02), np.log(v.min())], loss='soft_l1', f_scale=0.1)
            fit[cn] = {'beta': None, 'per_km': round(float(np.exp(s.x[0])), 4), 'L0': round(float(np.exp(s.x[1])), 4), 'rms': round(float(np.sqrt(np.mean(s.fun ** 2))), 3)}
    pk = np.array([fit[c]['per_km'] for c in 'rgb'])
    r = {'title': recs[int(i)]['title'][5:60], 'sun': p['sun'], 'angle': round(float(ang)), 'cam_alt': p['pos'][1], 'land_alt': round(float(np.mean([r[3] for r in rows]))), 'kcd_per_unit': k,
         'fit': fit, 'air_kcd_per_km': [round(float(v), 3) for v in pk * k] if k else None, 'air_rgb': [round(float(pk[0] / pk[1]), 2), 1, round(float(pk[2] / pk[1]), 2)], 'horizon': [round(float(v), 3) for v in hz] if hz is not None else None,
         'rows': [[round(r[0], 2), [round(float(t), 4) for t in r[1]], r[2], round(r[3])] for r in rows]}
    res[i] = r
    print(f"## {i} {r['title'][:46]} | view-sun {r['angle']} deg | camera {p['pos'][1]:.0f} m, land {r['land_alt']} m | per km {[fit[c]['per_km'] for c in 'rgb']} beta {[fit[c]['beta'] for c in 'rgb']} L0 {[fit[c]['L0'] for c in 'rgb']} rms {fit['g']['rms']}"
          + (f" | {r['air_kcd_per_km']} kcd/m2 per km" if k else '') + f" | colour {r['air_rgb']} | horizon {r['horizon']}")
    print('   ' + '  '.join(f'{t[0]:.1f}km:{t[1][0]:.3f}/{t[1][1]:.3f}/{t[1][2]:.3f}' for t in r['rows']), flush=True)
if out != os.devnull:
    json.dump(res, open(out, 'w'), indent=0)
