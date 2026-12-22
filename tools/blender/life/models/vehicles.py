"""Rail car, post bus and two passenger cars.

railcar  14.6 m, after the older cars of the Wengernalp railway and the Muerren railway. Tints: 1 lower body, 2 upper body, 3 line, 4 roof
bus      12.0 m low-floor country bus. Tints: 1 body, 2 stripe
hatch    4.28 m, estate  4.65 m tall. Tint 1 paint. Bones: body, front axle, rear axle; clip "roll" is one turn of the wheels

Origin on the ground (top of the rails) in the middle, -Z forward.
usage: python -I vehicles.py <out dir>
"""
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from human import mat_quat, rx
from meshkit import GLASS, METAL, PAINT, PLASTIC, RUBBER, CLOTH, SHADE, Part, box, join, loft, normals, occlusion, orient, save, superring, tube

W1 = (1, 1, 1); DARK = (0.020, 0.021, 0.022); GUM = (0.018, 0.018, 0.018); PANE = (0.012, 0.015, 0.016)


def quads(P, mats, nb=1, bone=0, inset=0.0):
    """Grid of points (rows, cols, 3) and a material per cell (color, slot, surface, pattern) or None. Every cell keeps hard edges to
    neighbours of another material; glass lies a little deeper."""
    groups = {}
    r, c = P.shape[0] - 1, P.shape[1] - 1
    for i in range(r):
        for j in range(c):
            m = mats[i][j]
            if m is not None: groups.setdefault(m, []).append((i, j))
    idx = np.arange(P.shape[0] * P.shape[1]).reshape(P.shape[:2]); flat = P.reshape(-1, 3); out = []
    for (color, slot, surf, pat), cells in groups.items():
        f = np.array([[idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j]] for i, j in cells]); u, inv = np.unique(f, return_inverse=True)
        out.append(Part(flat[u], inv.reshape(-1, 4), color, slot, surf, pat, nb=nb, bone=bone, crease=35))
    return out


def outward(parts, center):
    for q in parts:
        fc = q.p[q.f].mean(1); fn = np.cross(q.p[q.f[:, 1]] - q.p[q.f[:, 0]], q.p[q.f[:, 2]] - q.p[q.f[:, 0]]); d = fc - (np.asarray(center) + (0, 0, 1) * np.clip(fc[:, 2:3], -5, 5) * 0.8)
        flip = (fn * d).sum(1) < 0; q.f[flip] = q.f[flip][:, ::-1]; q.n = normals(q.p, q.f) if flip.any() else q.n
        q.split(35)
    return parts


# Rail car ------------------------------------------------------------------------------------------------------------------

def coach(level, L, half, rows, windows, doors, colours, nose, roof_h, floor, pillar=0.06):
    """Body with windows cut into a grid. rows: (y, half width at that height). windows: list of (z0, z1). nose: how far the ends
    draw in, per row."""
    ys = np.array([r[0] for r in rows]); xs = np.array([r[1] for r in rows]); H = L / 2
    zb = sorted({-H, H, *[z for w in windows for z in w], *[z for w in doors for z in w]})
    if level: zb = [-H, -H + 0.55, H - 0.55, H] if level == 1 else [-H, H]
    zb = np.array(zb); out = []; low, line, band0, band1, gutter = colours['rows']
    def mat(i, j, side):
        z = (zb[j] + zb[j + 1]) / 2; lo, hi = ys[i], ys[i + 1]; m = (lo + hi) / 2
        glass = band0 < m < band1
        in_w = any(a < z < b for a, b in windows) or (level == 1 and abs(z) < H - 0.6); in_d = any(a < z < b for a, b in doors)
        if glass and (in_w or in_d or level > 1): return (PANE, 0, GLASS, 0)
        if m < low: return (DARK, 0, RUBBER, 0)
        if in_d and m < band0: return (tuple(0.85 * k for k in W1), colours['door'], PAINT, 1)
        if line[0] < m < line[1]: return (W1, 3, PAINT, 1)
        return (W1, colours['lower'] if m < line[0] else colours['upper'], PAINT, 1)
    for side in (-1, 1):
        P = np.stack([np.stack([np.full(len(zb), side * x), np.full(len(zb), y), zb], 1) for y, x in zip(ys, xs)])
        # Ends draw in.
        for i in range(len(ys)):
            for e in (0, -1): P[i, e, 2] = np.sign(P[i, e, 2]) * (H - nose(ys[i])); P[i, e, 0] *= 0.93 if level < 2 else 1
        M = [[mat(i, j, side) for j in range(len(zb) - 1)] for i in range(len(ys) - 1)]; out += quads(P, M)
        if level == 0:
            for a, b in windows:                                                       # frames
                for z in (a, b): p, f = box((side * half * 1.0 - 0.012, band0, z - 0.02), (side * half * 1.0 + 0.012, band1, z + 0.02)); out.append(Part(p, f, DARK, 0, RUBBER, crease=30))
    # Roof.
    n = {0: 9, 1: 5, 2: 3, 3: 3}[level]; a = np.linspace(-1, 1, n); x = np.sign(a) * np.abs(a) ** 0.85 * xs[-1]; y = ys[-1] + (1 - np.abs(a) ** 2.6) * roof_h
    zr = np.array([-H + nose(ys[-1]), -H + 0.7, H - 0.7, H - nose(ys[-1])]) if level < 2 else np.array([-H, H]); k = np.array([0.55, 1, 1, 0.55]) if level < 2 else np.ones(2)
    P = np.stack([np.stack([x * (0.93 if kk < 1 else 1), ys[-1] + (y - ys[-1]) * kk, np.full(n, z)], 1) for z, kk in zip(zr, k)]); out += quads(P, [[(W1, 4, PAINT, 0)] * (n - 1)] * (len(zr) - 1))
    # Ends with windscreens.
    for e in (-1, 1):
        cols = np.array([-1, -0.86, -0.06, 0.06, 0.86, 1]) if level < 2 else np.array([-1, 1.0]); P = np.stack([np.stack([cols * x_ * (0.93 if level < 2 else 1), np.full(len(cols), y_), e * (H - nose(y_) + 0.10 * (1 - np.abs(cols) ** 2.5) * (level < 2))], 1) for y_, x_ in zip(ys, xs)])
        M = []
        for i in range(len(ys) - 1):
            m = (ys[i] + ys[i + 1]) / 2; row = []
            for j in range(len(cols) - 1):
                c = abs((cols[j] + cols[j + 1]) / 2)
                if band0 < m < band1 and (level > 1 or pillar <= c < 0.86): row.append((PANE, 0, GLASS, 0))
                elif m < low: row.append((DARK, 0, RUBBER, 0))
                elif line[0] < m < line[1]: row.append((W1, 3, PAINT, 1))
                else: row.append((W1, colours['lower'] if m < line[0] else colours['upper'], PAINT, 1))
            M.append(row)
        out += quads(P, M); g = ys[-1]; x_ = xs[-1] * (0.93 if level < 2 else 1)
        a = np.linspace(-1, 1, n); top = np.stack([np.sign(a) * np.abs(a) ** 0.85 * x_, g + (1 - np.abs(a) ** 2.6) * roof_h * (0.55 if level < 2 else 1), np.full(n, e * (H - nose(g)))], 1); base = top.copy(); base[:, 1] = g; out += quads(np.stack([base, top]), [[(W1, colours['upper'], PAINT, 0)] * (n - 1)])
    p, f = box((-half * 0.95, floor, -H + 0.3), (half * 0.95, floor + 0.05, H - 0.3)); out.append(Part(p, f, DARK, 0, RUBBER))
    return outward(out, (0, (ys[0] + ys[-1]) / 2, 0))


def railcar(level):
    L, half = 14.6, 1.13
    ys = [(0.62, 1.06), (0.86, 1.10), (1.52, 1.13), (1.60, 1.13), (1.74, 1.13), (2.52, 1.115), (2.72, 1.10)]
    win = [(z, z + 1.02) for z in np.arange(-3.72, 3.4, 1.24)]; doors = [(-5.55, -4.35), (4.35, 5.55)]; cab = [(-6.95, -5.85), (5.85, 6.95)]
    out = coach(level, L, half, ys, win + cab, doors, dict(rows=(0.80, (1.52, 1.60), 1.74, 2.52, 2.72), lower=1, upper=2, door=1), lambda y: 0.10 + 0.16 * np.clip((y - 1.6) / 1.1, 0, 1), 0.40, 0.66)
    if level < 2:
        # Running gear, plough, roof gear, lamps.
        for z in (-4.6, 4.6):
            p, f = box((-0.72, 0.30, z - 1.15), (0.72, 0.62, z + 1.15)); out.append(Part(p, f, DARK, 0, RUBBER, crease=30))
            for w in (-0.68, 0.68):
                for x in (-0.46, 0.46):
                    p, f = tube([(x - 0.055, 0.34, z + w), (x + 0.055, 0.34, z + w)], 0.34, 12 if level == 0 else 7); out.append(Part(p, f, (0.09, 0.075, 0.065), 0, METAL if level == 0 else RUBBER, crease=40))
        for e in (-1, 1):
            p, f = box((-0.95, 0.16, e * 7.02 - 0.05), (0.95, 0.60, e * 7.02 + 0.05)); out.append(Part(p, f, DARK, 0, RUBBER, crease=30))
            for x in (-0.62, 0.62):
                p, f = tube([(x, 1.20, e * 7.10), (x, 1.20, e * 7.235)], 0.115, 10); out.append(Part(p, f, (0.75, 0.74, 0.68), 0, PLASTIC, crease=40))
        for a, b, w, h in ((-5.2, -3.4, 0.55, 0.26), (-2.7, 1.4, 0.42, 0.20), (3.2, 5.4, 0.60, 0.24)):
            p, f = box((-w, 3.05, a), (w, 3.08 + h, b)); out.append(Part(p, f, (0.28, 0.29, 0.30), 0, METAL, crease=30))
        # Pantograph.
        r = 0.022 if level == 0 else 0.03
        for x in (-0.5, 0.5):
            for path in ([(x, 3.25, 2.1), (x * 0.9, 3.85, 2.95)], [(x * 0.9, 3.85, 2.95), (x * 0.8, 4.45, 2.2)]): p, f = tube(path, r, 5 if level == 0 else 3); out.append(Part(p, f, (0.12, 0.12, 0.13), 0, METAL))
        p, f = tube([(-0.75, 4.45, 2.2), (0.75, 4.45, 2.2)], 0.028, 5); out.append(Part(p, f, (0.10, 0.10, 0.10), 0, METAL))
    return finish(out, half, L, 0.35, level=level)


def bus(level):
    L, half = 11.9, 1.27
    ys = [(0.30, 1.22), (0.44, 1.26), (0.90, 1.27), (1.02, 1.27), (1.18, 1.27), (2.42, 1.26), (2.72, 1.25)]
    win = [(z, z + 1.36) for z in np.arange(-4.30, 3.9, 1.42)] + [(-5.85, -5.72)]; doors = [(-5.62, -4.42)] if level < 2 else []
    out = coach(level, L, half, ys, win, doors, dict(rows=(0.42, (0.90, 1.02), 1.18, 2.42, 2.72), lower=1, upper=1, door=1), lambda y: 0.03 + 0.17 * np.clip((y - 1.1) / 1.6, 0, 1), 0.22, 0.32, pillar=0.0)
    for q in out:
        q.m[q.m[:, 0] == 3, 0] = 2; q.m[q.m[:, 0] == 4, 0] = 1                              # stripe, roof in body colour
    if level < 2:
        for z in (-3.35, 2.75):
            for x in (-1.10, 1.10):
                p, f = tube([(x - 0.17 * np.sign(x), 0.48, z), (x + 0.175 * np.sign(x), 0.48, z)], 0.48, 16 if level == 0 else 8); out.append(Part(p, f, GUM, 0, RUBBER, crease=40))
                p, f = tube([(x + 0.172 * np.sign(x), 0.48, z), (x + 0.182 * np.sign(x), 0.48, z)], 0.27, 12 if level == 0 else 6); out.append(Part(p, f, (0.35, 0.35, 0.36), 0, METAL, crease=40))
        p, f = box((-0.85, 2.90, -1.2), (0.85, 3.16, 2.0)); out.append(Part(p, f, W1, 1, PAINT, crease=30))
        p, f = box((-0.72, 2.46, -5.93), (0.72, 2.68, -5.80)); out.append(Part(p, f, (0.02, 0.018, 0.012), 0, GLASS, crease=30))
        for x in (-0.95, 0.95):
            p, f = box((x - 0.16, 0.62, -5.96), (x + 0.16, 0.80, -5.90)); out.append(Part(p, f, (0.6, 0.6, 0.58), 0, GLASS, crease=30))
            p, f = box((x - 0.10, 0.75, 5.90), (x + 0.10, 1.25, 5.955)); out.append(Part(p, f, (0.35, 0.01, 0.01), 0, PLASTIC, crease=30))
        for x in (-1.42, 1.42): p, f = box((x - 0.09, 1.95, -6.02), (x + 0.09, 2.32, -5.92)); out.append(Part(p, f, DARK, 0, PLASTIC, crease=30))
    return finish(out, half, L, 0.5, level=level)


# Passenger cars --------------------------------------------------------------------------------------------------------------

def car(level, kind):
    """Body as cross-sections along the car: width and heights of sill, belt line and roof change from nose to tail."""
    est = kind == 'estate'; L = 4.65 if est else 4.28; H = L / 2; top = 1.66 if est else 1.46; W = 0.915 if est else 0.895
    t = np.array([0, .008, .022, .045, .075, .115, .165, .215, .262, .292, .330, .368, .400, .445, .50, .56, .62, .68, .74, .80, .85, .89, .925, .955, .978, .992, 1.0])
    if level == 1: t = np.array([0, .022, .06, .13, .262, .330, .390, .50, .62, .74, .85, .925, .97, 1.0])
    if level > 1: t = np.array([0, .275, .39, .80, 1.0])
    f_ = lambda k, v: PchipInterpolator(k, v)(t); back = 0.965 if est else 0.90
    belt = f_([0, .012, .04, .13, .27, .5, .9, .985, 1], [.60, .68, .745, .855, .935, .95, 1.00, .97, .90] if not est else [.70, .79, .87, .975, 1.055, 1.07, 1.09, 1.06, .98])
    roof = f_([0, .012, .04, .13, .27, .40, .55, .75, back, .985, 1], [.60, .68, .745, .855, .940, top * 0.975, top, top * 0.985, top * 0.80, .985, .91] if not est else [.70, .79, .87, .975, 1.060, top * 0.97, top, top * 0.99, top * 0.93, 1.085, .99])
    wid = f_([0, .012, .04, .10, .2, .5, .85, .95, .985, 1], [.60, .74, .86, .945, .985, 1.0, .985, .935, .86, .76]) * W; sill = f_([0, .02, .06, .2, .8, .95, 1], [.40, .30, .23, .20, .20, .27, .40]); zz = -H + t * L
    P = []
    for z, b, r, w, s in zip(zz, belt, roof, wid, sill):
        g = max(r - b, 0.0); k = np.clip(g / 0.25, 0, 1); shoulder = w * 0.975; rail = w * (0.975 - 0.20 * k); y = lambda u: s + 0.10 + (b - s - 0.10) * u
        half = [(0.0, s), (w * 0.86, s), (w * 0.965, s + 0.10), (w * 0.995, y(.35)), (w, y(.62)), (w * 0.993, y(.86)), (shoulder, b), (shoulder - 0.012 * k, b + 0.05 * k),
                (rail + 0.055 * w * k, b + g * 0.60), (rail, b + g * 0.88), (rail * 0.90, r - 0.020 * k), (rail * 0.70, r + 0.008 * k), (rail * 0.35, r + 0.022 * k), (0.0, r + 0.026 * k)]
        P.append([(x, y_, z) for x, y_ in half])
    P = np.array(P); n = P.shape[1]; out = []; pillars = (0.515, 0.70, 0.86) if est else (0.515, 0.735)
    def mat(i, j):
        m = (t[i] + t[i + 1]) / 2; g = min(roof[i] - belt[i], roof[i + 1] - belt[i + 1]); tall = max(roof[i] - belt[i], roof[i + 1] - belt[i + 1])
        if j == 0: return (DARK, 0, RUBBER, 0)
        if j == 1: return (DARK, 0, PLASTIC, 1)
        if j == 4 and level < 2 and .008 < m < 0.072: return ((0.20, 0.215, 0.235), 0, GLASS, 0)     # head lamps, tail lamps
        if j in (4, 5) and level < 2 and .955 < m < .992: return ((0.30, 0.010, 0.008), 0, PLASTIC, 0)
        if j == 6 and tall > 0.16 and level < 2: return (DARK, 0, RUBBER, 0)                            # rubber along the panes
        if 6 <= j <= 8 and tall > 0.16: return (PANE, 0, GLASS, 0) if g > 0.05 or tall > 0.3 else (W1, 1, PAINT, 0)
        if j >= 9 and ((.262 < m < .385) or m > back - 0.005 and tall > 0.12): return (PANE, 0, GLASS, 0)
        return (W1, 1, PAINT, 1)
    for side in (-1, 1): Q = P * (side, 1, 1); out += quads(Q, [[mat(i, j) for j in range(n - 1)] for i in range(len(t) - 1)], nb=3)
    if level < 2:
        # Things that lie on the body: door seams, pillars between the panes, handles. x and y at any place along the car.
        X = lambda j, m: np.interp(m, t, P[:, j, 0]); Y = lambda j, m: np.interp(m, t, P[:, j, 1])
        for s_ in (-1, 1):
            for m in pillars:
                for j0, j1 in ((7, 8), (8, 9)):
                    c0, c1 = np.array([s_ * (X(j0, m) + .003), Y(j0, m), -H + m * L]), np.array([s_ * (X(j1, m) + .003), Y(j1, m), -H + m * L]); w_ = np.array([0, 0, 0.032]); p = np.array([c0 - w_, c0 + w_, c1 + w_, c1 - w_]); out.append(Part(p, np.array([[0, 1, 2, 3]]), DARK, 0, PLASTIC, nb=3))
            if level == 0:
                for m in (0.335, *pillars[:2]):
                    for j in (2, 3, 4, 5):
                        c0, c1 = np.array([s_ * (X(j, m) + .002), Y(j, m), -H + m * L]), np.array([s_ * (X(j + 1, m) + .002), Y(j + 1, m), -H + m * L]); w_ = np.array([0, 0, 0.0045]); p = np.array([c0 - w_, c0 + w_, c1 + w_, c1 - w_]); out.append(Part(p, np.array([[0, 1, 2, 3]]), (0.01, 0.01, 0.01), 0, RUBBER, nb=3))
                for m in (pillars[0] - 0.035, pillars[1] - 0.030):
                    y_ = Y(5, m) + 0.02; p, f = box((s_ * (X(5, m)) - 0.012, y_, -H + m * L - 0.075), (s_ * (X(5, m)) + 0.018, y_ + 0.026, -H + m * L + 0.075)); out.append(Part(p, f, W1, 1, PAINT, nb=3, crease=30))
    # Nose and tail caps.
    for e, ring in ((-1, P[0]), (1, P[-1])):
        both = np.concatenate([ring, (ring * (-1, 1, 1))[::-1][1:-1]]); c = both.mean(0); p = np.r_[both, [c]]; k = np.arange(len(both)); out.append(Part(p, np.stack([k, (k + 1) % len(both), np.full(len(both), len(both))], 1), W1, 1, PAINT, 1, nb=3, crease=35))
    out = outward(out, (0, 0.8, 0))
    ax = (-H + 0.185 * L, H - 0.185 * L); r = 0.345 if est else 0.32
    if level < 2:
        seg = 18 if level == 0 else 9
        for z in ax:
            for s in (-1, 1):
                # Dark arch over the wheel, a hand's breadth larger than the tyre.
                a = np.linspace(-0.12, np.pi + 0.12, 13 if level == 0 else 7); x = s * (W * 0.995 + 0.004); rim = np.stack([np.full(len(a), x), r + np.sin(a) * (r + 0.055), z + np.cos(a) * (r + 0.055)], 1); p = np.r_[rim, [[x, r * 0.75, z]]]; k = np.arange(len(a) - 1)
                q = Part(p, np.stack([k, k + 1, np.full(len(k), len(a))], 1), (0.008, 0.008, 0.008), 0, RUBBER, nb=3); out.append(q)
                bone = 1 if z < 0 else 2; x0, x1 = s * (W - 0.215), s * (W + 0.010)
                R = [superring((x_, r, z), (0, 0, 1), (0, 1, 0), q_, q_, seg) for x_, q_ in ((x0, r * 0.93), (x0 + s * 0.02, r), (x1 - s * 0.03, r), (x1, r * 0.95), (x1 - s * 0.008, r * 0.72))]
                p, f = loft(np.array(R)); out.append(Part(p, f, GUM, 0, RUBBER, nb=3, bone=bone, crease=40))
                if level == 0:                                                              # ten-spoke rim
                    for i in range(5):
                        b = i / 5 * 2 * np.pi; d = np.array([0, np.sin(b), np.cos(b)]); m = np.array([0, np.cos(b), -np.sin(b)]); o = np.array([x1 - s * 0.012, r, z])
                        p = np.array([o + d * 0.03 - m * 0.045, o + d * 0.03 + m * 0.045, o + d * r * 0.72 + m * 0.034, o + d * r * 0.72 - m * 0.034]) + (s * 0.012, 0, 0); out.append(Part(p, np.array([[0, 1, 2, 3]]), (0.30, 0.31, 0.32), 0, PLASTIC, nb=3, bone=bone))
                else:
                    p = superring((x1 + s * 0.002, r, z), (0, 0, 1), (0, 1, 0), r * 0.6, r * 0.6, 7); out.append(Part(np.r_[p, [p.mean(0)]], np.stack([np.arange(7), (np.arange(7) + 1) % 7, np.full(7, 7)], 1), (0.30, 0.31, 0.32), 0, METAL, nb=3, bone=bone))
        y = 0.70 if not est else 0.80
        for s in (-1, 1):
            p, f = box((s * (W + 0.02) - 0.09, np.interp(.33, t, belt) + 0.01, -H + 0.31 * L), (s * (W + 0.02) + 0.09, np.interp(.33, t, belt) + 0.14, -H + 0.345 * L)); out.append(Part(p, f, W1, 1, PAINT, nb=3, crease=30))
        p, f = box((-0.46, 0.33, -H - 0.004), (0.46, 0.43, -H + 0.05)); out.append(Part(p, f, DARK, 0, PLASTIC, nb=3, crease=30))
        p, f = box((-0.40, belt[0] - 0.12, -H - 0.004), (0.40, belt[0] - 0.02, -H + 0.05)); out.append(Part(p, f, (0.015, 0.015, 0.016), 0, PLASTIC, nb=3, crease=30))
        p, f = box((-0.26, 0.445, -H - 0.012), (0.26, 0.555, -H + 0.02)); out.append(Part(p, f, (0.6, 0.6, 0.58), 0, PLASTIC, nb=3, crease=30))
        p, f = box((-0.26, 0.66, H - 0.03), (0.26, 0.77, H + 0.008)); out.append(Part(p, f, (0.6, 0.6, 0.58), 0, PLASTIC, nb=3, crease=30))
    elif level == 2:
        for z in ax:
            p, f = box((-W * 1.0, 0.0, z - r * 0.85), (W * 1.0, r * 1.5, z + r * 0.85)); out.append(Part(p, f, GUM, 0, RUBBER, nb=3, crease=30))
    m = finish(out, W, L, 0.42, 3, level); hubs = [(0, r, ax[0]), (0, r, ax[1])]
    return m, hubs


def finish(parts, half=1.0, length=4.0, soft=0.45, nb=1, level=0):
    """Joins everything, adds occlusion and the dark patch that a vehicle leaves on the ground even without sun: occlusion holds
    its density, which falls off towards a rounded edge."""
    m = join(parts); m.c[:, 3] = occlusion((m.p, m.f), m.p, m.n, cell=0.05, reach=0.5, floor=0.0, strength=0.8)
    if level > 1: return m
    ring = ((0.50, 0.0, 0.80), (0.90, 0.0, 0.76), (0.985, 0.0, 0.58), (1.0, 0.07, 0.26), (1.0, 0.5 * soft, 0.0)); n = 36
    R = np.stack([superring((0, 0.03, 0), (1, 0, 0), (0, 0, 1), half * k + o, length / 2 * k + o, n, 6.0) for k, o, _ in ring]); p, f = loft(R, cap=False)
    p = np.r_[p, [[0, 0.03, 0]]]; k = np.arange(n); f = np.r_[f, np.stack([k, (k + 1) % n, np.full(n, len(p) - 1)], 1)]
    q = Part(p, f, (0.02, 0.02, 0.022), 0, SHADE, nb=nb, n=np.tile([0, 1.0, 0], (len(p), 1))); q.c[:, 3] = np.r_[np.repeat([a for *_, a in ring], n), 0.78]
    return join([m, q])


def roll(hubs, n=16):
    q = np.zeros((n + 1, 3, 4)); q[..., 3] = 1; t = np.zeros((n + 1, 3, 3))
    for k in range(n + 1):
        R = rx(-360.0 * k / n)
        for b, h in enumerate(hubs): q[k, b + 1] = mat_quat(R); t[k, b + 1] = np.array(h) - R @ np.array(h)
    from human import continuous
    return 1, continuous(q), t


def main():
    d = sys.argv[1]; only = sys.argv[2:]
    if not only or 'railcar' in only: save(f'{d}/mesh_railcar.npz', [railcar(i) for i in range(4)])
    if not only or 'bus' in only: save(f'{d}/mesh_bus.npz', [bus(i) for i in range(4)])
    for kind in ('hatch', 'estate'):
        if only and kind not in only: continue
        L = [car(i, kind) for i in range(4)]; hubs = L[0][1]
        save(f'{d}/mesh_{kind}.npz', [m for m, _ in L], dict(roll=roll(hubs)), dict(wheel=[round(float(hubs[0][1]), 3)], base=[round(float(hubs[1][2] - hubs[0][2]), 3)]), [(0, 0, 0), *hubs])


if __name__ == '__main__':
    main()
