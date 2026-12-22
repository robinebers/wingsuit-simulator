"""Flocks of alpine choughs and alpine swifts, simulated offline and baked as closed paths.

Each bird steers towards its own slowly wandering orbit around the flock's path, keeps its distance, falls in with its
neighbours, stays clear of the real terrain, trades height for speed, beats its wings when it needs power and glides when the
updraught carries it. Choughs also fold their wings and drop for a second or two, as they do all day.
The end of a run is blended into its start, so every flock repeats after its period without a seam.

Flocks named 'exit:<id>' circle in the open air in front of that exit point of public/world/exits.json.

usage: python -I birds.py <scratch dir> <public/world> <out.npz>
"""
import json
import sys
import time

import numpy as np
from numba import njit

RATE = 5.0       # control points per second
DT = 1 / 30
FADE = 12.0      # s
X0, Z0 = -4608.0, -4096.0

# way points of the flock's middle (x, height above the ground or absolute y, z). 'up' is the rising air that lets birds glide.
FLOCKS = [
    dict(name='exit:jungfrau', kind='chough', n=13, T=96, up=1.8, spread=14, seed=3, way=None),
    dict(name='exit:silberhorn', kind='chough', n=9, T=92, up=1.8, spread=14, seed=12, way=None),
    dict(name='summit', kind='chough', n=6, T=90, up=1.6, spread=14, seed=4, way=[
        (2180, 4182, 2925), (2150, 4176, 2900), (2160, 4170, 2860), (2205, 4180, 2880), (2215, 4186, 2930), (2195, 4184, 2950)]),
    dict(name='rotbrett', kind='chough', n=8, T=100, up=1.7, spread=18, seed=5, way='rotbrett'),
    dict(name='schwarzmoench', kind='chough', n=10, T=104, up=1.9, spread=18, seed=6, way='schwarzmoench'),
    dict(name='muerren edge', kind='chough', n=7, T=92, up=1.8, spread=15, seed=7, way=[
        (-2780, 1585, 330), (-2750, 1572, 250), (-2705, 1560, 160), (-2670, 1565, 200), (-2700, 1580, 310), (-2745, 1590, 400)]),
    dict(name='staubbach', kind='swift', n=12, T=80, up=1.0, spread=13, seed=8, way=[
        (-2165, 1090, -2960), (-2150, 1060, -2780), (-2205, 1085, -2600), (-2130, 1130, -2450), (-2040, 1120, -2560), (-2070, 1070, -2800), (-2090, 1060, -3000)]),
    dict(name='wall', kind='swift', n=12, T=84, up=1.0, spread=14, seed=9, way=[
        (-2350, 1230, -1350), (-2370, 1210, -1120), (-2360, 1240, -880), (-2330, 1290, -650), (-2250, 1270, -620), (-2240, 1215, -900), (-2260, 1200, -1200), (-2290, 1220, -1400)]),
    dict(name='muerrenbach', kind='swift', n=10, T=80, up=1.0, spread=13, seed=10, way=[
        (-2770, 1130, 780), (-2790, 1105, 960), (-2810, 1140, 1160), (-2780, 1190, 1330), (-2690, 1170, 1290), (-2680, 1110, 1080), (-2690, 1095, 860)]),
]
KIND = dict(
    #            cruise vmin  vmax  amax  reach  sink  dive every (s)
    chough=np.array([10.0, 6.8, 19.0, 13.0, 1.5, 1.0, 17.0]),
    swift=np.array([18.0, 12.0, 29.0, 22.0, 1.1, 1.2, 0.0]),
)


@njit(cache=True, fastmath=True)
def ground(h, x, z):
    fj = min(max(x - X0 - 0.5, 0.0), 8190.0); fi = min(max(z - Z0 - 0.5, 0.0), 8190.0)
    j = int(fj); i = int(fi); u = fj - j; v = fi - i
    return (h[i, j] * (1 - u) + h[i, j + 1] * u) * (1 - v) + (h[i + 1, j] * (1 - u) + h[i + 1, j + 1] * u) * v


def loop(way, T, t):
    """Periodic cubic B-spline through evenly timed way points (approximating, so it is smooth), at times t."""
    w = np.asarray(way, float); n = len(w)
    s = (t / T * n) % n; i = np.floor(s).astype(int); f = (s - i)[:, None]
    a, b, c, d = w[(i - 1) % n], w[i % n], w[(i + 1) % n], w[(i + 2) % n]
    return ((1 - f) ** 3 * a + (3 * f ** 3 - 6 * f ** 2 + 4) * b + (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) * c + f ** 3 * d) / 6


@njit(cache=True, fastmath=True)
def simulate(h, C, n, K, up, spread, seed, T, pre):
    """C is the flock path at every step. Returns positions, wing beat (0..1) and folded wings (0..1).
    Everything that drives a bird repeats after T, so that the last seconds of the loop nearly meet the first."""
    np.random.seed(seed)
    steps = len(C)
    cruise, vmin, vmax, amax, reach, sink, dive_every = K
    P = np.empty((steps, n, 3)); B = np.empty((steps, n)); F = np.empty((steps, n))
    p = np.empty((n, 3)); v = np.empty((n, 3))
    w1 = np.empty(n); w2 = np.empty(n); r = np.empty(n); ph = np.empty((n, 3)); sgn = 1.0
    for i in range(n):
        r[i] = spread * np.random.uniform(0.35, 1.25)
        w1[i] = np.round(cruise / max(r[i], 0.6 * cruise) * np.random.uniform(0.75, 1.0) * T / 6.2831853) * 6.2831853 / T
        w2[i] = np.random.randint(1, 4) * 6.2831853 / T
        for k in range(3): ph[i, k] = np.random.uniform(0, 6.283)
        a = ph[i, 0]
        p[i, 0] = C[0, 0] + r[i] * np.sin(a); p[i, 1] = C[0, 1] + np.random.uniform(-4, 4); p[i, 2] = C[0, 2] + r[i] * np.cos(a)
        v[i, 0] = cruise * np.cos(a); v[i, 1] = 0; v[i, 2] = -cruise * np.sin(a)
    beat = np.zeros(n); fold = np.zeros(n)
    # A timetable of dives and short bursts of wing beats, the same in every round.
    M = int(T / DT); drop = np.zeros((n, M)); burst = np.zeros((n, M))
    for i in range(n):
        q = np.random.uniform(2, dive_every + 3)
        while dive_every > 0 and q < T - 3:
            drop[i, int(q / DT):int((q + np.random.uniform(0.7, 1.6)) / DT)] = 1
            q += np.random.uniform(0.4, 1.8) * dive_every
        q = np.random.uniform(0, 5)
        while q < T - 2:
            burst[i, int(q / DT):int((q + np.random.uniform(0.5, 1.4)) / DT)] = 1
            q += np.random.uniform(2.0, 9.0)
    acc = np.zeros(3); f = np.zeros(3)
    for s in range(steps):
        t = s * DT
        now = int((t - pre) / DT + M) % M
        for i in range(n):
            # The bird's own orbit: it circles, wanders off and comes back.
            a = ph[i, 0] + w1[i] * t * sgn
            rr = r[i] * (1 + 0.45 * np.sin(w2[i] * t * 2 + ph[i, 1]))
            tx = C[s, 0] + rr * np.sin(a) + 0.5 * spread * np.sin(w2[i] * t + ph[i, 2])
            tz = C[s, 2] + rr * np.cos(a) + 0.5 * spread * np.cos(w2[i] * 2 * t + ph[i, 1])
            ty = C[s, 1] + 0.45 * spread * np.sin(w2[i] * 2 * t + ph[i, 2]) + 0.10 * spread * np.sin(a)
            f[0] = (tx - p[i, 0]) * 0.55; f[1] = (ty - p[i, 1]) * 0.42 - 0.75 * v[i, 1]; f[2] = (tz - p[i, 2]) * 0.55
            # Neighbours: keep a distance, fall in with the ones close by.
            for j in range(n):
                if j == i: continue
                dx = p[i, 0] - p[j, 0]; dy = p[i, 1] - p[j, 1]; dz = p[i, 2] - p[j, 2]
                d2 = dx * dx + dy * dy + dz * dz + 1e-6
                if d2 < 36.0:
                    q = (6.0 - np.sqrt(d2)) / np.sqrt(d2) * 1.5
                    f[0] += dx * q; f[1] += dy * q; f[2] += dz * q
                if d2 < 200.0:
                    f[0] += 0.05 * (v[j, 0] - v[i, 0]); f[1] += 0.03 * (v[j, 1] - v[i, 1]); f[2] += 0.05 * (v[j, 2] - v[i, 2])
            sp = np.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2)
            # Terrain: look ahead, push away along its normal.
            push = 0.0
            for q in (0.0, 0.5, 1.1, 1.8):
                x = p[i, 0] + v[i, 0] * q; y = p[i, 1] + v[i, 1] * q; z = p[i, 2] + v[i, 2] * q
                e = 6.0
                gx = (ground(h, x + e, z) - ground(h, x - e, z)) / (2 * e); gz = (ground(h, x, z + e) - ground(h, x, z - e)) / (2 * e)
                inv = 1 / np.sqrt(1 + gx * gx + gz * gz)
                gap = (y - ground(h, x, z)) * inv                       # distance to the local plane
                if gap < 11:
                    k = (11 - gap) * (2.6 if q == 0 else 1.7)
                    f[0] -= gx * inv * k; f[2] -= gz * inv * k; f[1] += inv * k; push += k
            down = drop[i, now] > 0 and push < 6
            if down: f[1] -= 8.0
            # Split into along the flight and across it; the wings can only pull so hard.
            ux, uy, uz = v[i, 0] / sp, v[i, 1] / sp, v[i, 2] / sp
            al = f[0] * ux + f[1] * uy + f[2] * uz
            acc[0] = f[0] - al * ux; acc[1] = f[1] - al * uy; acc[2] = f[2] - al * uz
            m = np.sqrt(acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2); lim = amax * min(1.0, (sp / cruise) ** 2)
            if m > lim:
                for k in range(3): acc[k] *= lim / m
            # Height against speed: diving gains, climbing costs, the wing beat brings it back to cruise.
            want = cruise + (6.0 if down else 0.0) + 0.02 * al
            thrust = max(min((want - sp) * 0.9 + 9.81 * uy * 0.75, 4.5), -2.0)
            dv = -9.81 * uy + thrust
            climb = v[i, 1] - up + sink + sp * (dv + 0.0) / 9.81 * 0.6
            target = min(max((climb - 0.55) / 1.8, 0.0), 1.0)
            if burst[i, now] > 0: target = max(target, 0.75)
            if down: target = 0.0
            beat[i] += (target - beat[i]) * DT / 0.22
            fold[i] += ((1.0 if down else 0.0) - fold[i]) * DT / 0.18
            for k in range(3):
                acc[k] += (ux if k == 0 else uy if k == 1 else uz) * dv
                v[i, k] += acc[k] * DT
            sp = np.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2)
            c = min(max(sp, vmin), vmax) / sp
            for k in range(3):
                v[i, k] *= c; p[i, k] += v[i, k] * DT
                P[s, i, k] = p[i, k]
            B[s, i] = beat[i]; F[s, i] = fold[i]
    return P, B, F


@njit(cache=True, fastmath=True)
def clearance(h, P):
    """Lowest height over the ground within 2 m of any bird, per step."""
    out = np.full(P.shape[0], 1e9)
    for s in range(P.shape[0]):
        for i in range(P.shape[1]):
            for dx in (-2.0, 0.0, 2.0):
                for dz in (-2.0, 0.0, 2.0):
                    out[s] = min(out[s], P[s, i, 1] - ground(h, P[s, i, 0] + dx, P[s, i, 2] + dz))
    return out


def peak(h, x0, z0, x1, z1):
    a = np.asarray(h[int(z0 - Z0):int(z1 - Z0), int(x0 - X0):int(x1 - X0)])
    i, j = np.unravel_index(a.argmax(), a.shape)
    return x0 + j + 0.5, float(a[i, j]), z0 + i + 0.5


def main():
    t0 = time.time()
    S, W, dst = sys.argv[1:4]
    exits = {e['id']: e for e in json.load(open(W + '/exits.json'))['exits']}
    h = np.load(S + '/raw/shared/dtm_L0_1m.npy', mmap_mode='r')
    h = np.asarray(h, np.float32)
    # Two rocky heads on the way from the summit to the valley.
    where = dict(rotbrett=peak(h, 300, 900, 900, 1700), schwarzmoench=peak(h, -800, 1000, 0, 1800))
    out, info = {}, []
    for k, fl in enumerate(FLOCKS):
        way = fl['way']
        if fl['name'].startswith('exit:'):
            # A loop beside the line of flight: the birds are in the picture on the title screen but not in the way of the jump.
            e = exits[fl['name'][5:]]; a = np.radians(e['heading']); f = np.array([np.sin(a), -np.cos(a)]); r = np.array([np.cos(a), np.sin(a)])
            way = [(e['x'] + f[0] * u + r[0] * v, e['y'] + y, e['z'] + f[1] * u + r[1] * v) for u, v, y in ((20, 16, 7), (42, 30, 2), (62, 16, -7), (58, -14, -9), (36, -26, -2), (18, -14, 6))]
        if isinstance(way, str):
            x, y, z = where[way]
            print(way, 'top at', round(x), round(y), round(z))
            way = [(x - 5, y + 14, z), (x - 45, y + 6, z - 20), (x - 75, y - 4, z - 5), (x - 60, y + 4, z + 40), (x - 15, y + 16, z + 45), (x + 20, y + 20, z + 15)]
        T = fl['T']; pre = 15.0
        t = np.arange(int((pre + 7 * T + FADE) / DT)) * DT
        C = loop(way, T, t - pre)
        # Of all laps in a few runs take the one that stays clear of the rock and whose end comes closest to its own start.
        n = int(T * RATE); m = int(T / DT); w = int(FADE / DT); best = None
        for seed in range(fl['seed'], fl['seed'] + 80, 10):
            P, B, F = simulate(h, C, fl['n'], KIND[fl['kind']], fl['up'], fl['spread'], seed, float(T), pre)
            low = clearance(h, P)
            c = np.cumsum(np.concatenate([np.zeros((1, fl['n'])), np.linalg.norm(P[m:] - P[:-m], axis=2) ** 2]), axis=0)
            for at in range(int(pre / DT), len(P) - m - w - 1, 6):
                score = np.sqrt((c[at + w] - c[at]).max() / w)
                if (best is None or score < best[0]) and low[at:at + m + w].min() > 4:
                    best = (score, at, P, B, F, low[at:at + m + w].min())
        score, at, P, B, F, clear = best
        s = np.arange(n) / RATE / DT + at; i = s.astype(int)
        w = np.clip(np.arange(n) / RATE / FADE, 0, 1); w = w * w * (3 - 2 * w)
        j = np.minimum(i + m, len(P) - 1)
        mix = lambda A: A[i] * w.reshape(-1, *[1] * (A.ndim - 1)) + A[j] * (1 - w).reshape(-1, *[1] * (A.ndim - 1))
        p, b, f = mix(P), mix(B), mix(F)
        v = np.linalg.norm(np.diff(np.concatenate([p, p[:1]]), axis=0), axis=2) * RATE
        gap = min(np.linalg.norm(p[:, a] - p[:, c], axis=1).min() for a in range(fl['n']) for c in range(a))
        jump = np.linalg.norm(P[at + m] - P[at], axis=1)
        print(f"{fl['name']:14s} {fl['kind']:7s} n {fl['n']:3d} T {T}  speed {v.min():5.1f} {np.median(v):5.1f} {v.max():5.1f}  beating {np.mean(b > 0.3) * 100:3.0f}%  folded {np.mean(f > 0.5) * 100:3.0f}%"
              f"  clearance {clear:5.1f}  closest birds {gap:4.1f}  seam {np.median(jump):4.1f} m  extent {np.ptp(p.reshape(-1, 3), axis=0).round()}", flush=True)
        out[f'p{k}'] = p.astype(np.float32); out[f'b{k}'] = b.astype(np.float32); out[f'f{k}'] = f.astype(np.float32)
        info.append(dict(name=fl['name'], kind=fl['kind'], n=fl['n'], period=T, samples=n))
    np.savez_compressed(dst, info=json.dumps(info), rate=RATE, **out)
    print('saved', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
