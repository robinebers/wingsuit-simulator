"""Finds where a photograph was looking, by matching terrain silhouettes from the survey data with the edges in the picture.

  python -I pose.py <scratch S> <photo dir> <out dir> <jobs.json>

jobs: [{"id": 7502458, "yaw": [120, 200], "alt": null, "f": 1.0, "pos": [x, z]}...]   yaw = search range, alt = metres above sea level
(default: ground + 1.7 m), f = focal length in units of image width (default from EXIF). Writes <out>/poses.json and overlays.
"""
import json
import math
import os
import sys

from datetime import timedelta

import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import num
from world import Camera, World, sun, swiss, to_wgs, to_world

SENSOR = {  # width in mm of the sensor's long side
    'NIKON D90': 23.6, 'NIKON D5300': 23.5, 'NIKON D80': 23.6, 'NIKON D7500': 23.5, 'NIKON D750': 35.9, 'NIKON D50': 23.7, 'NIKON D800E': 35.9, 'NIKON D7100': 23.5, 'E-M10MarkIV': 17.4, 'E-M10 Mark III': 17.4,
    'Canon EOS 7D': 22.3, 'Canon EOS 1200D': 22.3, 'Canon EOS 5D Mark': 36.0, 'Canon EOS 700D': 22.3, 'Canon EOS 60D': 22.3, 'Canon EOS 600D': 22.3, 'NIKON D40': 23.7, 'NEX-7': 23.5, 'NEX-5': 23.4, 'DSC-H1': 5.75, 'Canon EOS 350D': 22.2, 'Canon EOS 40D': 22.2,
    'Canon PowerShot A6': 7.18, 'Canon PowerShot G1': 7.44, 'ILCE-7RM3': 35.9, 'ILCE-6300': 23.5, 'ILCE-7M2': 35.8, 'DC-S1R': 36.0, 'COOLPIX P90': 6.08, 'DMC-FZ18': 5.75,
}


def focal(r):
    e = r['exif']
    f35 = num(e.get('FocalLengthIn35mmFilm'))
    f = num(e.get('FocalLength'))
    m = e.get('Model') or ''
    for k, w in SENSOR.items():
        if m.startswith(k) and f:
            return f / w
    if f35 and f35 > 10:
        return f35 / 36.0
    return None


@njit(parallel=True)
def _score(E, W, H, dx, dy, dz, wt, nx, ny, poses, w0):
    n = poses.shape[0]
    out = np.zeros(n); cov = np.zeros(n)
    for i in prange(n):
        y, p, r, f = poses[i]
        cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
        fx, fy, fz = sy * cp, sp, -cy * cp
        rx, ry, rz = cy, 0.0, sy
        ux, uy, uz = -sy * sp, cp, cy * sp
        ax, ay, az = rx * cr - ux * sr, ry * cr - uy * sr, rz * cr - uz * sr
        bx, by, bz = ux * cr + rx * sr, uy * cr + ry * sr, uz * cr + rz * sr
        s = 0.0; w = 0.0
        for k in range(dx.shape[0]):
            z = dx[k] * fx + dy[k] * fy + dz[k] * fz
            if z < 0.1:
                continue
            u = W / 2 + f * (dx[k] * ax + dy[k] * ay + dz[k] * az) / z
            v = H / 2 - f * (dx[k] * bx + dy[k] * by + dz[k] * bz) / z
            iu = int(u); iv = int(v)
            if iu < 1 or iv < 1 or iu >= W - 1 or iv >= H - 1:
                continue
            q = nx[k] * nx[k] * E[0, iv, iu] + 2 * nx[k] * ny[k] * E[1, iv, iu] + ny[k] * ny[k] * E[2, iv, iu]
            s += wt[k] * (math.sqrt(max(q, 0.0)) - E[3, iv, iu]); w += wt[k]
        out[i] = s / (w + w0); cov[i] = w
    return out, cov


def contours(dist, az0, daz, el0, de, dmin):
    """Silhouettes in a depth panorama: azimuth, elevation, weight and the image direction of their normal."""
    a = np.where(np.isfinite(dist), dist, 4e5)
    L = np.log(a)
    v = L[1:] - L[:-1]
    j, i = np.nonzero((v > 0.16) & (a[1:] > dmin))
    wt = np.minimum(v[j, i], 1.4)
    wt = np.where(~np.isfinite(dist[1:][j, i]), 2.2, wt)
    h = np.abs(L[:, 1:] - L[:, :-1])
    jj, ii = np.nonzero((h > 0.3) & (np.maximum(a[:, 1:], a[:, :-1]) > dmin))
    az = np.concatenate([az0 + (i + 0.5) * daz, az0 + (ii + 1.0) * daz])
    el = np.concatenate([el0 + (j + 1.0) * de, el0 + (jj + 0.5) * de])
    wt = np.concatenate([wt, np.minimum(h[jj, ii], 1.0) * 0.6])
    S = gaussian_filter(np.minimum(L, 12.9).astype(np.float32), 2.5, mode=('nearest', 'wrap'))
    gy, gx = np.gradient(S)
    J = np.concatenate([j, jj]); I = np.concatenate([i, ii])
    nx = gx[J, I] * np.cos(np.radians(el)); ny = -gy[J, I]
    n = np.hypot(nx, ny) + 1e-9
    return az, el, wt, nx / n, ny / n


CUT = [0.0]


def edges(img, sig):
    """Structure tensor of the picture, blurred by sig pixels: xx, xy, yy and the usual response of a random direction."""
    g = np.log(np.asarray(img, dtype=np.float32) + 12.0)
    J = [0, 0, 0]
    for c in range(3):
        b = gaussian_filter(g[..., c], max(0.8, sig * 0.4))
        gy, gx = np.gradient(b)
        J = [J[0] + gx * gx, J[1] + gx * gy, J[2] + gy * gy]
    e = J[0] + J[2]
    m = np.sqrt(e)
    loc = gaussian_filter(m, 45) + 0.25 * m.mean()
    k = 1 / (loc * loc)
    over = np.minimum(1.0, 9.0 / np.maximum(e * k, 1e-6))   # one very strong edge must not decide everything
    J = [gaussian_filter(q * k * over, sig) for q in J]
    r = np.sqrt(np.maximum(J[0] + J[2], 0) / 2)
    r = gaussian_filter(r, 30)
    f = 1 / (np.sqrt((J[0] + J[2]) / 2).std() + 1e-6)
    out = np.stack([J[0] * f * f, J[1] * f * f, J[2] * f * f, r * f]).astype(np.float32)
    out[:, :int(CUT[0] * out.shape[1])] = 0
    return out


def solve(w, img, cam, f, yaw=(0, 360), pitch=(-25, 30), dmin=250.0, ffree=0.06, near=8.0):
    W = 1000
    im = ImageOps.contain(img, (W, W), Image.LANCZOS)
    W, H = im.size
    long = max(W, H)
    fpx = f * long
    dist, sky = w.pano(cam, 0.0, 0.05, 7200, -60.0, 0.05, 2400, dmin=near)
    az, el, wt, nx, ny = contours(dist, 0.0, 0.05, -60.0, 0.05, dmin)
    a, e = np.radians(az), np.radians(el)
    D = [np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e), wt, nx, ny]
    rng = np.random.default_rng(1)

    def sub(n, keep=None):
        idx = np.arange(len(wt)) if keep is None else np.nonzero(keep)[0]
        if len(idx) > n:
            idx = rng.choice(idx, n, replace=False)
        return [d[idx].astype(np.float64) for d in D]

    Ec = edges(im, 7)
    ys = np.arange(yaw[0], yaw[1] + 0.01, 0.8)
    ps = np.arange(pitch[0], pitch[1] + 0.01, 0.8)
    hf = math.degrees(math.atan(W / 2 / fpx)) + 3
    keep = (((az - yaw[0] + hf) % 360) <= (yaw[1] - yaw[0] + 2 * hf)) if yaw[1] - yaw[0] < 300 else None
    P = sub(12000, keep)
    grid = np.array([[math.radians(y), math.radians(p), 0.0, fpx * k] for y in ys for p in ps for k in ((1.0,) if ffree < 0.1 else (1 - ffree / 2, 1.0, 1 + ffree / 2))])
    # views that show hardly any silhouettes must not win: a full skyline across the picture weighs 44 per degree
    full = 0.8 * 44 * 2 * math.degrees(math.atan(W / 2 / fpx)) * (0.05 / 0.05)
    n = len(wt) if keep is None else int(keep.sum())
    w0 = full * len(P[0]) / max(n, 1)
    s, _ = _score(Ec, W, H, *P, grid, w0)
    order = np.argsort(-s)
    cand = []
    for i in order:
        if all(abs(((grid[i, 0] - c[0] + math.pi) % (2 * math.pi)) - math.pi) > 0.05 or abs(grid[i, 1] - c[1]) > 0.05 for c in cand):
            cand.append(grid[i])
        if len(cand) >= 8:
            break
    best = None
    for c in cand:
        x = np.array([c[0], c[1], 0.0, 0.0])
        val = 0
        for sig in (5, 2.5, 1.3):
            E = edges(im, sig)
            Q = sub(16000, keep)
            wq = w0 * len(Q[0]) / len(P[0])

            def cost(q):
                pen = (q[2] / 0.05) ** 2 * 0.02 + (q[3] / ffree) ** 2 * 0.05
                return -_score(E, W, H, *Q, np.array([[q[0], q[1], q[2], fpx * math.exp(q[3])]]), wq)[0][0] + pen
            st = 0.004 * sig
            r = minimize(cost, x, method='Nelder-Mead', options={'initial_simplex': np.array([x] + [x + d for d in np.diag([st, st, st, 0.4 * ffree * min(1, sig / 3)])]), 'maxiter': 260, 'xatol': 1e-5, 'fatol': 1e-5})
            x, val = r.x, -r.fun
        if best is None or val > best[0]:
            second = best[0] if best else 0
            best = (val, x)
        else:
            second = max(second, val)
    val, x = best
    c = Camera(cam, math.degrees(x[0]) % 360, math.degrees(x[1]), math.degrees(x[2]), f * math.exp(x[3]) * long, W, H)
    return c, val, second, dist, (az, el, wt, nx, ny), im


def search_position(w, img, f, area, agl, yaw, pitch, dmin, near):
    """Tries every place of a grid [x0, x1, z0, z1, step] and returns the best few: (score, x, z, yaw, pitch)."""
    im = ImageOps.contain(img, (1000, 1000), Image.LANCZOS)
    W, H = im.size
    fpx = f * max(W, H)
    E = edges(im, 6)
    hf = math.degrees(math.atan(W / 2 / fpx))
    grid = np.array([[math.radians(y), math.radians(p), 0.0, fpx] for y in np.arange(yaw[0], yaw[1] + 0.1, 0.9) for p in np.arange(pitch[0], pitch[1] + 0.1, 0.9)])
    rng = np.random.default_rng(2)
    out = []
    for x in np.arange(area[0], area[1] + 1, area[4]):
        for z in np.arange(area[2], area[3] + 1, area[4]):
            y = w.height(x, z) + agl
            d, _ = w.pano((x, y, z), 0.0, 0.1, 3600, -60.0, 0.1, 1200, dmin=near, k=0.002)
            az, el, wt, nx, ny = contours(d, 0.0, 0.1, -60.0, 0.1, dmin)
            k = ((az - yaw[0] + hf + 3) % 360) <= (yaw[1] - yaw[0] + 2 * hf + 6)
            idx = np.nonzero(k)[0]
            m = len(idx)
            if m < 100:
                continue
            if m > 6000:
                idx = rng.choice(idx, 6000, replace=False)
            a, e = np.radians(az[idx]), np.radians(el[idx])
            s, _ = _score(E, W, H, np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e), wt[idx].astype(np.float64), nx[idx].astype(np.float64), ny[idx].astype(np.float64), grid, 0.8 * 22 * 2 * hf * len(idx) / m)
            j = int(np.argmax(s))
            out.append((float(s[j]), float(x), float(z), math.degrees(grid[j, 0]), math.degrees(grid[j, 1])))
    return sorted(out, reverse=True)


def refine_position(w, img, c, f, agl, dmin, step=80.0, rounds=3, near=8.0):
    """Position tags are off by tens of metres. Moves the viewpoint on the ground and re-aligns until the silhouettes fit best."""
    im = ImageOps.contain(img, (1000, 1000), Image.LANCZOS)
    W, H = im.size
    long = max(W, H)
    E = edges(im, 2.5)
    x = np.array([math.radians(c.yaw), math.radians(c.pitch), math.radians(c.roll), c.f])
    pos = [c.pos[0], c.pos[2]]
    hf = math.degrees(math.atan(W / 2 / c.f)) + 6
    rng = np.random.default_rng(3)
    w0 = 0.8 * 44 * 2 * hf

    def value(px, pz, x):
        y = w.height(px, pz) + agl
        d, _ = w.pano((px, y, pz), 0.0, 0.05, 7200, -60.0, 0.05, 2400, dmin=near)
        az, el, wt, nx, ny = contours(d, 0.0, 0.05, -60.0, 0.05, dmin)
        k = np.nonzero(np.abs((az - c.yaw + 180) % 360 - 180) < hf)[0]
        if len(k) > 12000:
            k = rng.choice(k, 12000, replace=False)
        a, e = np.radians(az[k]), np.radians(el[k])
        Q = [v.astype(np.float64) for v in (np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e), wt[k], nx[k], ny[k])]
        r = None
        for sc in (0.01, 0.003):
            g = np.array([[x[0] + i * sc, x[1] + j * sc, x[2] + k * sc, x[3]] for i in range(-4, 5) for j in range(-3, 4) for k in (-1, 0, 1)])
            s, cov = _score(E, W, H, *Q, g, w0 * min(1.0, 12000 / max(1, int((np.abs((az - c.yaw + 180) % 360 - 180) < hf).sum()))))
            i = int(np.argmax(s))
            x, r = g[i], s[i]
        return r, x
    best, xb = value(*pos, x)
    for _ in range(rounds):
        moved = True
        while moved:
            moved = False
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = [pos[0] + dx * step, pos[1] + dz * step]
                v, xn = value(*q, xb)
                if v > best + 0.004:
                    best, xb, pos, moved = v, xn, q, True
                    break
        step /= 2.5
    return pos


def overlay(im, c, con, path):
    az, el, wt = con[:3]
    u, v = c.project(az, el)
    k = np.isfinite(u) & (u > 0) & (u < c.w) & (v > 0) & (v < c.h)
    o = im.copy()
    p = o.load()
    for a, b, g in zip(u[k], v[k], wt[k]):
        p[int(a), int(b)] = (255, 30, 60) if g > 2 else (255, 220, 0)
    o2 = Image.new('RGB', (im.width * 2 + 6, im.height))
    o2.paste(im, (0, 0)); o2.paste(o, (im.width + 6, 0))
    o2.save(path, quality=88)


if __name__ == '__main__':
    S, pdir, out, jobs = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    recs = {r['id']: r for r in json.load(open(f'{S}/raw/look/cand1.json'))}
    w = World(S)
    pf = f'{out}/poses.json'
    ck = f'{S}/raw/look/clock.json'
    clock = json.load(open(ck)) if os.path.exists(ck) else {}
    poses = json.load(open(pf)) if os.path.exists(pf) else {}
    for j in json.load(open(jobs)):
        r = recs[j['id']]
        path = f"{pdir}/{j['id']}.jpg"
        if not os.path.exists(path):
            print(j['id'], 'not downloaded'); continue
        img = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
        x, z = j.get('pos') or (to_world(*r['cam']) if r['cam'] else (0.0, 0.0))
        if j.get('look'):  # a landmark that is somewhere near the middle of the picture
            a = math.degrees(math.atan2(j['look'][0] - x, -(j['look'][1] - z)))
            j['yaw'] = [a - j.get('spread', 14), a + j.get('spread', 14)]
        y = j.get('alt') or w.height(x, z) * 0 + max(w.height(x, z), 0) + 1.7
        if j.get('agl') is not None:
            y = w.height(x, z) + j['agl']
        f = j.get('f') or focal(r)
        if not f:
            print(j['id'], 'no focal length', r['exif'].get('Model')); continue
        near, dm = j.get('near', 8.0), j.get('dmin', 250.0)
        CUT[0] = j.get('cut', 0.0)
        yr, pr = tuple(j.get('yaw', (0, 360))), tuple(j.get('pitch', (-25, 30)))
        if j.get('area'):
            agl = j.get('agl', 2.0)
            top = search_position(w, img, f, j['area'], agl, yr, pr, dm, near)
            print('   best places', [tuple(round(v, 2) for v in t) for t in top[:4]], flush=True)
            _, x, z, yb, pb = top[0]
            y = w.height(x, z) + agl
            yr, pr = (yb - 5, yb + 5), (pb - 4, pb + 4)
        c, val, second, dist, con, im = solve(w, img, (x, y, z), f, yr, pr, dm, j.get('ffree', 0.06), near)
        if j.get('move'):
            agl = y - w.height(x, z)
            (x, z) = refine_position(w, img, c, f, agl, dm, j['move'], near=near)
            y = w.height(x, z) + agl
            c, val, second, dist, con, im = solve(w, img, (x, y, z), f, (c.yaw - 4, c.yaw + 4), (c.pitch - 4, c.pitch + 4), dm, j.get('ffree', 0.06), near)
        overlay(im, c, con, f"{out}/{j['id']}.jpg")
        t = j.get('time') or (r['exif'].get('DateTimeOriginal') or '')
        sa = None
        if len(t) >= 19:
            try:
                t = t[:10].replace(':', '-') + ' ' + t[11:19]
                sa = sun(*to_wgs(x, z), swiss(t) + timedelta(hours=clock.get(str(j['id']), 0)))
            except ValueError:
                pass
        poses[str(j['id'])] = {'pos': [round(x, 1), round(y, 1), round(z, 1)], 'yaw': round(c.yaw, 2), 'pitch': round(c.pitch, 2), 'roll': round(c.roll, 2), 'f': round(c.f / max(c.w, c.h), 4),
                               'hfov': round(2 * math.degrees(math.atan(c.w / 2 / c.f)), 1), 'vfov': round(2 * math.degrees(math.atan(c.h / 2 / c.f)), 1), 'score': round(float(val), 2), 'second': round(float(second), 2),
                               'time': t, 'sun': [round(v, 1) for v in sa] if sa else None}
        print(j['id'], r['title'][5:45], poses[str(j['id'])], flush=True)
        json.dump(poses, open(pf, 'w'), indent=1)
