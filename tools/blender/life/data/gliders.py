"""Closed flight paths for the paragliders, flown by a small simulator over the real surface model.

Every glider follows a plan made of thermals, beats along the wall and glides. A pursuit controller with a bank limit and
roll inertia flies the plan again and again until the track repeats itself; that lap is resampled as control points of a
periodic cubic B-spline. All periods divide MASTER, so the whole sky repeats and can be checked for collisions once.

usage: python -I gliders.py <scratch dir> <out.npz>
"""
import json
import sys
import time

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter1d, grey_dilation

MASTER = 1800.0     # s, every period divides it
PERIODS = (300.0, 360.0, 450.0, 600.0, 900.0)
RATE = 2.0          # control points per second
G = 9.81
CELL = 4.0
X0, Z0 = -4608.0, -4096.0

# Plans. Thermal: (x, z, y0, y1, turn +1 right / -1 left, radius). Beat: figures of eight along an edge given as (x, z) points,
# turning away from the wall: (points, y0, y1, pairs, out) with out = +1 when the open air lies to the east.
# Glide: way points (x, z, y).
PLANS = [
    dict(name='wall north', kind='solo', v=10.3, plan=[('beat', [(-2150, -2010), (-2215, -1750), (-2330, -1480), (-2400, -1210)], 1440, 1490, 2)]),
    dict(name='wall middle', kind='solo', v=10.5, plan=[('beat', [(-2400, -930), (-2385, -620), (-2440, -330), (-2590, 40)], 1540, 1600, 2)]),
    dict(name='wall south', kind='tandem', v=10.0, plan=[('beat', [(-2810, 1000), (-2830, 1250), (-2840, 1480), (-2790, 1700)], 1455, 1500, 3)]),
    dict(name='gaggle 1', kind='solo', v=10.3, plan=[
        ('thermal', -2610, -330, 1700, 2080, 1, 23), ('glide', [(-2420, 250, 2010), (-2330, 900, 1930), (-2520, 1150, 1890), (-2560, 500, 1800)])]),
    dict(name='gaggle 2', kind='solo', v=10.6, plan=[
        ('thermal', -2600, -345, 1770, 2130, 1, 25), ('glide', [(-2300, -900, 2060), (-2250, -1700, 1960), (-2420, -1900, 1920), (-2470, -1200, 1850)])]),
    dict(name='gaggle 3', kind='tandem', v=10.0, plan=[
        ('thermal', -2620, -320, 1640, 1960, 1, 27), ('glide', [(-2200, 100, 1890), (-2060, -500, 1810), (-2150, -1150, 1740), (-2380, -900, 1690)])]),
    dict(name='winteregg 1', kind='solo', v=10.4, plan=[
        ('thermal', -2620, -1780, 1690, 2010, -1, 24), ('glide', [(-2150, -2150, 1930), (-1800, -2650, 1850), (-2000, -2950, 1810), (-2230, -2350, 1740)])]),
    dict(name='winteregg 2', kind='solo', v=10.2, plan=[
        ('thermal', -2610, -1800, 1800, 2160, -1, 22), ('glide', [(-2350, -1100, 2070), (-1950, -700, 2000), (-1850, -1300, 1930), (-2200, -1750, 1860)])]),
    dict(name='valley 1', kind='tandem', v=10.2, plan=[
        ('thermal', -2130, -620, 1180, 1500, 1, 26), ('glide', [(-2240, 150, 1420), (-2420, 900, 1330), (-2520, 1250, 1290), (-2450, 700, 1240)])]),
    dict(name='valley 2', kind='tandem', v=10.0, plan=[
        ('thermal', -2470, 1080, 1130, 1420, -1, 27), ('glide', [(-2190, 420, 1340), (-1930, -480, 1250), (-1890, -980, 1210), (-2100, -40, 1165)])]),
    dict(name='valley 3', kind='solo', v=10.5, plan=[
        ('thermal', -1960, -1750, 1150, 1490, 1, 23), ('glide', [(-1900, -2300, 1420), (-1880, -2750, 1360), (-2050, -2900, 1330), (-2060, -2200, 1250)])]),
    dict(name='wengen', kind='solo', v=10.4, plan=[
        ('thermal', -1130, -2750, 1690, 2060, -1, 24), ('glide', [(-1500, -2250, 1990), (-1560, -1500, 1890), (-1330, -1700, 1850), (-1250, -2250, 1770)])]),
    dict(name='wengernalp', kind='solo', v=10.7, plan=[
        ('thermal', -120, -1350, 2060, 2420, 1, 24), ('glide', [(-700, -1100, 2340), (-1250, -900, 2260), (-1000, -500, 2210), (-450, -900, 2130)])]),
    dict(name='muerren high', kind='solo', v=10.5, plan=[
        ('thermal', -3420, -420, 2080, 2440, -1, 23), ('glide', [(-3150, 300, 2350), (-3000, 950, 2270), (-3250, 1000, 2230), (-3380, 300, 2150)])]),
]


@njit(cache=True, fastmath=True)
def bil(a, x, z):
    fj = min(max((x - X0) / CELL - 0.5, 0.0), a.shape[1] - 1.001)
    fi = min(max((z - Z0) / CELL - 0.5, 0.0), a.shape[0] - 1.001)
    j = int(fj); i = int(fi); u = fj - j; v = fi - i
    return (a[i, j] * (1 - u) + a[i, j + 1] * u) * (1 - v) + (a[i + 1, j] * (1 - u) + a[i + 1, j + 1] * u) * v


def polyline(w, step=2.0):
    """Way points to evenly spaced points, corners rounded."""
    w = np.asarray(w, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(w[:, :2], axis=0).T))]
    s = np.arange(0, d[-1], step)
    p = np.stack([np.interp(s, d, w[:, k]) for k in range(w.shape[1])], 1)
    return np.stack([gaussian_filter1d(p[:, k], 20, mode='nearest') for k in range(w.shape[1])], 1), d[-1]


def build(plan, v):
    """Reference polyline (x, y, z), closed, about 2 m between points, and the period it is meant for."""
    glide = sum(polyline(p[1])[1] for p in plan if p[0] == 'glide')
    if plan[0][0] == 'thermal':
        _, cx, cz, y0, y1, turn, r = plan[0]
        way = plan[1][1]
        glide += np.hypot(way[0][0] - cx, way[0][1] - cz) + np.hypot(way[-1][0] - cx, way[-1][1] - cz)
        period = min(PERIODS, key=lambda T: abs(T - (glide / v + (y1 - y0) / 1.6)))
        length = v * period - glide                                   # what is left of the lap is spent turning
    else:
        _, edge, y0, y1, pairs = plan[0]
        E = polyline([(x, z) for x, z in edge])[1]
        period = min(PERIODS, key=lambda T: abs(T - 2 * pairs * (E + 45) / v))
        keep = np.clip((v * period / (2 * pairs) - 45) / E, 0.6, 1.0)
    seg = []
    for p in plan:
        if p[0] == 'thermal':
            n = max(int(length / 2.0), 50)
            t = np.arange(n) / n
            y = y0 + (y1 - y0) * t
            ang = turn * np.arange(n) * 2.0 / r
            # Real circles are never round: the pilot shifts the centre towards the better side and widens at times.
            rr = r * (1 + 0.10 * np.sin(t * 21 + cx) + 0.06 * np.sin(t * 47 + cz))
            dx = 9 * np.sin(t * 9 + cz) + 14 * t; dz = 9 * np.cos(t * 7 + cx) - 10 * t
            seg.append(np.stack([cx + dx + rr * np.sin(ang), y, cz + dz - rr * np.cos(ang)], 1))
        elif p[0] == 'beat':
            line, E = polyline(p[1])
            cut = int(len(line) * (1 - keep) / 2); line = line[cut:len(line) - cut]
            tan = np.gradient(line, axis=0); tan /= np.linalg.norm(tan, axis=1)[:, None]
            out_ = np.stack([-tan[:, 1], tan[:, 0]], 1); out_ *= np.sign(out_[:, :1])       # open air lies to the east
            legs = []
            for k in range(2 * pairs):
                q = np.arange(len(line)) if k % 2 == 0 else np.arange(len(line))[::-1]
                u = np.linspace(0, 1, len(q))
                # After the turn away from the wall the glider is one turn further out and slides back in.
                o = 41 * np.exp(-u * 5.0) + 7 * np.sin(u * 9 + k) + 4 * np.sin(u * 23 + 2 * k)
                a = line[q] + out_[q] * o[:, None]
                legs.append(np.stack([a[:, 0], np.zeros(len(a)), a[:, 1]], 1))
            ref = np.concatenate(legs)
            u = np.arange(len(ref)) / len(ref)
            ref[:, 1] = 0.5 * (y0 + y1) + 0.35 * (y1 - y0) * np.sin(2 * np.pi * u + y0) + 0.15 * (y1 - y0) * np.sin(6 * np.pi * u + y1)
            seg.append(ref)
        else:
            seg.append(polyline(p[1])[0][:, [0, 2, 1]])
    full = []
    for a, b in zip(seg, seg[1:] + seg[:1]):
        full.append(a)
        d = b[0] - a[-1]; n = int(np.hypot(d[0], d[2]) / 2)
        if n > 1:
            full.append(a[-1] + d * (np.arange(1, n)[:, None] / n))
    r = np.concatenate(full)
    r[:, 1] = gaussian_filter1d(r[:, 1], 25, mode='wrap')              # height changes gently at the joints
    return r, period


@njit(cache=True, fastmath=True)
def fly(ref, look, v, laps, dt):
    """Nonlinear path following (L1 guidance) with a bank limit and roll inertia. Returns the states of the last lap."""
    n = len(ref)
    out = np.empty((int(4000 / dt), 4)); m = 0
    x, z = ref[0, 0], ref[0, 2]
    k = 0
    psi = np.arctan2(ref[5, 0] - ref[0, 0], ref[5, 2] - ref[0, 2])
    bank = 0.0; rate = 0.0; lap = 0; t = 0.0; t_lap = 0.0
    y = ref[0, 1]
    while lap < laps and t < 9000:
        # Progress: the closest reference point a little ahead of the last one.
        best = 1e18; kb = k
        for i in range(0, 14):
            q = (k + i) % n
            d = (ref[q, 0] - x) ** 2 + (ref[q, 2] - z) ** 2
            if d < best:
                best = d; kb = k + i
        if kb >= n:
            kb -= n; lap += 1
            if lap == laps - 1:
                m = 0; t_lap = t
            elif lap == laps:
                break
        k = kb
        c = (k + look[k]) % n
        hx = ref[c, 0] - x; hz = ref[c, 2] - z
        L = max(np.sqrt(hx * hx + hz * hz), 8.0)
        eta = np.arctan2(hx, hz) - psi
        eta = np.arctan2(np.sin(eta), np.cos(eta))
        a = 2 * v * v / L * np.sin(max(min(eta, 1.4), -1.4))
        want = max(min(np.arctan(a / G), 0.62), -0.62)
        acc = 11.0 * (want - bank) - 5.6 * rate                    # about one second to roll into a turn
        rate = max(min(rate + acc * dt, 0.6), -0.6)
        bank += rate * dt
        psi += G * np.tan(bank) / v * dt
        x += v * np.sin(psi) * dt; z += v * np.cos(psi) * dt
        y += (ref[k, 1] - y) * dt / 1.5
        if lap == laps - 1 and m < len(out):
            out[m, 0] = x; out[m, 1] = y; out[m, 2] = z; out[m, 3] = bank; m += 1
        t += dt
    return out[:m], t - t_lap


def lap_track(ref, v, period):
    """Fits the airspeed so that one lap takes exactly the period, then closes the last centimetres."""
    dt = 1 / 60
    d = np.gradient(ref[:, [0, 2]], axis=0); a = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    bend = gaussian_filter1d(np.abs(gaussian_filter1d(np.gradient(a), 5)), 8) / 2                 # 1 / radius
    look = np.round(np.clip(0.42 / np.maximum(bend, 1e-4), 9, 17)).astype(np.int64)              # look further ahead on straights
    for _ in range(14):
        tr, T = fly(ref, look, v, 4, dt)
        if abs(T - period) < 0.03:
            break
        v *= T / period if T / period < 1.3 else 1.3
    n = int(round(period * RATE))
    s = np.arange(n) / n * (len(tr) - 1)
    i = np.minimum(s.astype(int), len(tr) - 2); f = (s - i)[:, None]
    p = tr[i, :3] * (1 - f) + tr[i + 1, :3] * f
    gap = tr[-1, :3] - tr[0, :3]
    w = np.clip((np.arange(n) - (n - 30 * RATE)) / (30 * RATE), 0, 1); w = w * w * (3 - 2 * w)
    p -= gap * w[:, None]
    return p, v, T, float(np.linalg.norm(gap))


def spline(p, t, rate=RATE):
    """Uniform periodic cubic B-spline: position, velocity, acceleration."""
    n = len(p); s = (t * rate) % n
    i = np.floor(s).astype(int); f = (s - i)[:, None]
    a, b, c, d = p[(i - 1) % n], p[i % n], p[(i + 1) % n], p[(i + 2) % n]
    pos = ((1 - f) ** 3 * a + (3 * f ** 3 - 6 * f ** 2 + 4) * b + (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) * c + f ** 3 * d) / 6
    vel = (-(1 - f) ** 2 * a + (3 * f ** 2 - 4 * f) * b + (-3 * f ** 2 + 2 * f + 1) * c + f ** 2 * d) / 2 * rate
    acc = ((1 - f) * a + (3 * f - 2) * b + (-3 * f + 1) * c + f * d) * rate * rate
    return pos, vel, acc


@njit(cache=True, parallel=True, fastmath=True)
def pair_min(P, shift):
    """Smallest distance between every pair over the master period; P is (gliders, samples, 3), shift in samples."""
    g, n = P.shape[0], P.shape[1]
    D = np.full((g, g), 1e9)
    for a in prange(g):
        for b in range(a + 1, g):
            m = 1e18
            for i in range(n):
                p = P[a, (i + shift[a]) % n]; q = P[b, (i + shift[b]) % n]
                d = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
                if d < m: m = d
            D[a, b] = np.sqrt(m)
    return D


def cable_distance(P, S):
    """Distance of every glider to every ropeway, ropes taken as straight lines between their towers."""
    from pyproj import Transformer
    tf = Transformer.from_crs(4326, 2056, always_xy=True)
    top = np.load(S + '/raw/shared/dsm_L0_1m.npy', mmap_mode='r')
    seg = []
    for e in json.load(open(S + '/raw/vectors/osm/infra.json'))['elements']:
        t = e.get('tags', {})
        if e['type'] != 'way' or t.get('aerialway') not in ('cable_car', 'gondola', 'goods', 'chair_lift', 'zip_line'): continue
        g = [p for p in e['geometry'] if p]
        E, N = tf.transform([p['lon'] for p in g], [p['lat'] for p in g])
        x, z = np.array(E) - 2638000, 1157000 - np.array(N)
        ok = (x > X0 + 3) & (x < X0 + 8189) & (z > Z0 + 3) & (z < Z0 + 8189)
        y = np.array([top[int(b - Z0), int(a - X0)] + 12 if o else np.nan for a, b, o in zip(x, z, ok)])
        q = np.stack([x, y, z], 1)
        seg += [(a, b) for a, b in zip(q[:-1], q[1:]) if np.isfinite(a).all() and np.isfinite(b).all()]
    best = np.full(len(P), 1e9)
    for a, b in seg:
        d = b - a; L = d @ d
        for k, p in enumerate(P):
            u = np.clip(((p - a) @ d) / L, 0, 1)[:, None]
            best[k] = min(best[k], np.linalg.norm(p - (a + d * u), axis=1).min())
    return best


def main():
    t0 = time.time()
    S, dst = sys.argv[1], sys.argv[2]
    top = np.load(S + '/raw/shared/dsm_L0_1m.npy', mmap_mode='r')
    top = np.asarray(top, np.float32).reshape(2048, 4, 2048, 4).max((1, 3))
    r = 7                                                                   # 28 m: half the span plus a safety margin
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    near = grey_dilation(top, footprint=(xx * xx + yy * yy) <= r * r + 1)
    tracks, info = [], []
    for g in PLANS:
        ref, period = build(g['plan'], g['v'])
        p, v, T, gap = lap_track(ref, g['v'], period)
        t = np.arange(0, period, 0.25)
        pos, vel, acc = spline(p, t)
        clear = np.array([q[1] - bil(near, q[0], q[2]) for q in pos])
        k = int(clear.argmin())
        sp = np.hypot(vel[:, 0], vel[:, 2])
        lat = (vel[:, 2] * acc[:, 0] - vel[:, 0] * acc[:, 2]) / sp
        bank = np.degrees(np.arctan(lat / G))
        info.append(dict(name=g['name'], kind=g['kind'], period=period, n=len(p)))
        tracks.append(p.astype(np.float32))
        print(f"{g['name']:13s} T {period:5.0f}  airspeed {v:5.2f}  gap {gap:5.2f}  clearance {clear.min():6.1f} at ({pos[k,0]:.0f},{pos[k,1]:.0f},{pos[k,2]:.0f})"
              f"  bank {bank.min():4.0f}..{bank.max():3.0f}  climb {vel[:,1].min():5.2f}..{vel[:,1].max():4.2f}  y {pos[:,1].min():.0f}..{pos[:,1].max():.0f}", flush=True)
    # Phases: random search for the arrangement that keeps every pair furthest apart.
    n = int(MASTER * 4); t = np.arange(n) / 4
    P = np.stack([spline(p, t)[0] for p in tracks])
    rng = np.random.default_rng(5)
    best, shift = -1, None
    cand = np.zeros(len(P), np.int64)
    for it in range(400):
        c = rng.integers(0, n, len(P)) if it < 40 else cand.copy()
        if it >= 40:
            c[rng.integers(0, len(P), 2)] = rng.integers(0, n, 2)
        D = pair_min(P, c); m = D[np.triu_indices(len(P), 1)].min()
        if m > best:
            best, shift, cand = m, c.copy(), c.copy()
    D = pair_min(P, shift)
    i, j = np.unravel_index(D.argmin(), D.shape)
    print(f"closest pair {best:.1f} m: {info[i]['name']} / {info[j]['name']}")
    cd = cable_distance(P, S)
    print('ropeways, closest:', ', '.join(f"{a['name']} {d:.0f}" for a, d in sorted(zip(info, cd), key=lambda q: q[1])[:5]))
    for a, s in zip(info, shift):
        a['phase'] = float((s / 4) % a['period'])
    np.savez_compressed(dst, info=json.dumps(info), rate=RATE, **{f'p{i}': p for i, p in enumerate(tracks)})
    print('saved', dst, sum(p.nbytes for p in tracks) // 1024, 'KB', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
