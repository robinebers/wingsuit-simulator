"""Measures light, materials and haze in photographs whose pose is known (see pose.py).

  python -I extract.py <scratch S> <photo dir> <pose dir> <out.json> [id ...]

For every pixel: true distance, survey material (forest = surface model at least 4 m above bare ground, rock = steeper than 50 degrees and
bare, meadow = green, bare and below 2300 m, snow = bright in the aerial photo above 2300 m), and whether the sun reaches it. Then
  * median display colour and scene light per material, sun / shade and distance band
  * haze: scene light of the dark materials (forest, shaded rock) against distance, fitted with L = L0 exp(-b d) + A (1 - exp(-b d))
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import LUM, exposure, hsv, lin, scene
from world import Camera, World

Image.MAX_IMAGE_PIXELS = None
BANDS = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 40, 80, 160]


class Survey:
    def __init__(self, S):
        self.dsm = World(S, True)
        self.dtm = World(S, False)
        self.o0 = np.load(f'{S}/raw/shared/ortho_L0_rgb.npy', mmap_mode='r')
        self.o1 = np.load(f'{S}/raw/shared/ortho_L1_rgb.npy', mmap_mode='r')
        self.fp = np.load(f'{S}/raw/shared/footprints_L1.npy', mmap_mode='r')

    def ortho(self, x, z):
        out = np.zeros(x.shape + (3,), np.uint8)
        k = (x > -4600) & (x < 3580) & (z > -4090) & (z < 4090)
        if k.any():
            out[k] = self.o0[((z[k] + 4096) * 2).astype(int), ((x[k] + 4608) * 2).astype(int)]
        m = ~k & (np.abs(x) < 8190) & (np.abs(z) < 8190)
        if m.any():
            out[m] = self.o1[((z[m] + 8192) / 2).astype(int), ((x[m] + 8192) / 2).astype(int)]
        return out

    def classify(self, x, z):
        """0 other, 1 forest, 2 rock, 3 meadow, 4 snow or ice, 5 building, 6 outside the aerial photo"""
        inside = (np.abs(x) < 8180) & (np.abs(z) < 8180)
        c = np.full(x.shape, 6, np.uint8)
        xi, zi = x[inside], z[inside]
        hs = self.dsm.heights(xi, zi)
        hg = self.dtm.heights(xi, zi)
        n = self.dtm.normal(xi, zi, 5.0)
        slope = np.degrees(np.arccos(np.clip(n[:, 1], -1, 1)))
        o = self.ortho(xi, zi).astype(np.float32)
        r, g, b = o[:, 0], o[:, 1], o[:, 2]
        k = np.zeros(len(xi), np.uint8)
        k[(slope < 32) & (hs - hg < 1.2) & (g > r + 4) & (g > b + 12) & (hg < 2400)] = 3
        k[(slope > 50) & (hs - hg < 3)] = 2
        k[(hg > 2300) & (o.min(1) > 165)] = 4
        k[(hs - hg > 4) & (hg < 2150)] = 1
        f = self.fp[np.clip(((zi + 8192) / 2).astype(int), 0, 8191), np.clip(((xi + 8192) / 2).astype(int), 0, 8191)] > 0
        k[f] = 5
        c[inside] = k
        return c, n if inside.all() else None


NAMES = ['other', 'forest', 'rock', 'meadow', 'snow', 'building', 'outside']


def maps(sv, p, img, width=1200):
    im = ImageOps.contain(img, (width, width), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    H, W = a.shape[:2]
    c = Camera(p['pos'], p['yaw'], p['pitch'], p['roll'], p['f'] * max(W, H), W, H)
    az, el = c.rays()
    de = daz = 0.02 if p['f'] > 1.6 else 0.04
    lo, hi = el.min() - 0.5, el.max() + 0.5
    ref = p['yaw']
    rel = (az - ref + 180) % 360 - 180
    a0, a1 = rel.min() - 0.3, rel.max() + 0.3
    dist, sky = sv.dsm.pano(p['pos'], ref + a0, daz, int((a1 - a0) / daz) + 1, lo, de, int((hi - lo) / de) + 1, dmin=20.0)
    i = np.clip(((rel - a0) / daz).astype(int), 0, dist.shape[1] - 1)
    j = np.clip(((el - lo) / de).astype(int), 0, dist.shape[0] - 1)
    d = dist[j, i].astype(np.float64)
    sr = np.radians(az)
    x = p['pos'][0] + np.sin(sr) * d
    z = p['pos'][2] - np.cos(sr) * d
    # near silhouettes the pose error mixes materials: drop pixels where the distance jumps within 3 px
    ld = np.log(np.where(np.isfinite(d), d, 4e5))
    ok = np.ones_like(ld, bool)
    for s in (1, 3):
        for ax in (0, 1):
            g = np.abs(np.roll(ld, s, ax) - ld) > 0.10
            ok &= ~g & ~np.roll(g, -s, ax)
    return a, az, el, d, x, z, ok, c


def analyse(sv, r, p, img, quiet=False):
    a, az, el, d, x, z, ok, cam = maps(sv, p, img)
    L = scene(lin(a))
    Y = L @ LUM
    k = exposure(r['exif'])
    land = np.isfinite(d) & ok
    cls = np.full(d.shape, 255, np.uint8)
    lit = np.zeros(d.shape, np.uint8)
    xs, zs = x[land], z[land]
    c, _ = sv.classify(xs, zs)
    cls[land] = c
    if p.get('sun') and p['sun'][1] > 2:
        ys = sv.dsm.heights(xs, zs)
        lit[land] = sv.dsm.lit(xs, ys, zs, *p['sun'], off=2.0)
    res = {'id': r['id'], 'title': r['title'], 'kcd_per_unit': k, 'sun': p.get('sun'), 'pos': p['pos'], 'yaw': p['yaw'], 'bands': [], 'sky': []}
    clip = (a.max(-1) >= 252)
    for ci in (1, 2, 3, 4, 6):
        for li in ((1, 0) if p.get('sun') else (0,)):
            for b0, b1 in zip(BANDS[:-1], BANDS[1:]):
                m = land & (cls == ci) & (lit == li) & (d >= b0 * 1000) & (d < b1 * 1000)
                n = int(m.sum())
                if n < 250:
                    continue
                y = Y[m]
                res['bands'].append({'cls': NAMES[ci], 'lit': li, 'd': round(float(np.median(d[m])) / 1000, 2), 'n': n, 'rgb': [int(v) for v in np.median(a[m], 0)], 'scene': [round(float(v), 4) for v in np.median(L[m], 0)],
                                     'p5': [round(float(v), 4) for v in np.percentile(L[m], 5, 0)], 'p95': round(float(np.percentile(y, 95)), 4), 'kcd': round(float(np.median(y)) * k, 2) if k else None, 'clip': round(float(clip[m].mean()), 2)})
    sky = ~np.isfinite(dist_fill(d)) & ok
    for e0 in np.arange(np.floor(el.min()), min(90, el.max()), 4):
        m = sky & (el >= e0) & (el < e0 + 4)
        if m.sum() < 400:
            continue
        # clouds are left out: keep the bluest half
        s = a[m]; sat = (s.max(1) - s.min(1)) / np.maximum(s.max(1), 1)
        q = sat >= np.median(sat)
        res['sky'].append({'el': round(float(e0 + 2), 1), 'rgb': [int(v) for v in np.median(s[q], 0)], 'scene': [round(float(v), 4) for v in np.median(L[m][q], 0)], 'kcd': round(float(np.median(Y[m][q])) * k, 2) if k else None,
                           'clip': round(float(clip[m].mean()), 2)})
    res['haze'] = haze(res)
    if not quiet:
        show(res)
    return res


def dist_fill(d):
    return d


def haze(res):
    """Fits extinction and air light per channel on forest and shaded rock."""
    pts = [b for b in res['bands'] if b['cls'] in ('forest',) or (b['cls'] == 'rock' and not b['lit'])]
    if len(pts) < 4 or max(p['d'] for p in pts) / min(p['d'] for p in pts) < 3:
        return None
    out = {}
    d = np.array([p['d'] for p in pts])
    grp = np.array([(p['cls'] == 'rock') * 2 + p['lit'] for p in pts])
    gs = sorted(set(grp))
    w = np.sqrt(np.minimum(np.array([p['n'] for p in pts]), 20000))
    for ci, cn in enumerate('rgb'):
        v = np.array([p['scene'][ci] for p in pts])

        def f(q):
            b, A = np.exp(q[0]), np.exp(q[1])
            L0 = np.exp(q[2:])
            t = np.exp(-b * d)
            return w * (np.log(L0[[gs.index(g) for g in grp]] * t + A * (1 - t)) - np.log(np.maximum(v, 1e-5)))
        q = least_squares(f, [np.log(0.06), np.log(v.max() * 2)] + [np.log(max(v.min(), 1e-4))] * len(gs), loss='soft_l1', f_scale=20)
        out[cn] = {'beta_km': round(float(np.exp(q.x[0])), 4), 'air': round(float(np.exp(q.x[1])), 4), 'L0': [round(float(np.exp(t)), 4) for t in q.x[2:]], 'rms': round(float(np.sqrt(np.mean((f(q.x) / w) ** 2))), 3)}
    return out


def show(res):
    print(f"## {res['id']} {res['title'][5:60]}  sun {res['sun']}  yaw {res['yaw']}")
    for b in res['bands']:
        h, s, v = hsv(b['rgb'])
        print(f"   {b['cls']:8s} {'sun  ' if b['lit'] else 'shade'} {b['d']:6.2f} km n{b['n']:7d}  sRGB {b['rgb'][0]:3d} {b['rgb'][1]:3d} {b['rgb'][2]:3d}  hsv {h:3.0f} {s:.2f} {v:.2f}  scene {b['scene'][1]:.4f} r/g {b['scene'][0] / b['scene'][1]:.2f} b/g {b['scene'][2] / b['scene'][1]:.2f}"
              + (f"  {b['kcd']:.2f} kcd" if b['kcd'] is not None else '') + (f" clip {b['clip']}" if b['clip'] > 0.02 else ''))
    for s in res['sky']:
        h, sa, v = hsv(s['rgb'])
        print(f"   sky el {s['el']:5.1f}  sRGB {s['rgb'][0]:3d} {s['rgb'][1]:3d} {s['rgb'][2]:3d}  hsv {h:3.0f} {sa:.2f}  r/g {s['scene'][0] / s['scene'][1]:.2f} b/g {s['scene'][2] / s['scene'][1]:.2f}" + (f"  {s['kcd']:.2f} kcd" if s['kcd'] is not None else '') + (f" clip {s['clip']}" if s['clip'] > 0.02 else ''))
    if res['haze']:
        print('   haze', res['haze'])


if __name__ == '__main__':
    S, pdir, posed, out = sys.argv[1:5]
    ids = [int(x) for x in sys.argv[5:]]
    recs = {r['id']: r for r in json.load(open(f'{S}/raw/look/cand1.json'))}
    poses = json.load(open(f'{posed}/poses.json'))
    sv = Survey(S)
    allr = json.load(open(out)) if os.path.exists(out) else {}
    for i in ids or [int(k) for k in poses]:
        img = ImageOps.exif_transpose(Image.open(f'{pdir}/{i}.jpg')).convert('RGB')
        allr[str(i)] = analyse(sv, recs[i], poses[str(i)], img)
        json.dump(allr, open(out, 'w'), indent=0)
