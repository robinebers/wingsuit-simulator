"""People: paraglider pilots (solo in a pod harness, tandem with passenger), hikers and spectators.

The CC0 base bodies are dressed: clothes are offset, smoothed and creased copies of the body with their own edges, shoes, helmet,
harness, backpack and glasses are built around the posed skeleton. Tint slots
  solo    1 jacket  2 helmet  3 harness  4 accent        tandem  1 pilot's jacket  2 passenger's jacket  3 helmets  4 harness
  hiker   1 jacket or shirt  2 bare arms  3 trousers or shorts  4 bare legs
Parameter (4th material byte) picks a colour from the figure's seed in the shader: 1 backpack, 2 hair, 3 cap.

usage: python -I people.py <bodies.npz> <weights.npz> <out dir> [name ...]
"""
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from human import BONES, INDEX, Skeleton, between, continuous, rot, rx, ry, rz
from meshkit import CLOTH, GLASS, HAIR, METAL, PLASTIC, RUBBER, SKIN, Part, box, edges, ellipsoid, join, loft, normals, occlusion, save, simplify, smooth, superring, tube

NB = len(BONES)
SKIN_TONE = (0.50, 0.295, 0.21)
BLACK = (0.022, 0.022, 0.025)
FACE, SCALP, HAND, SHIRT, SLEEVE, THIGH, SHIN, FOOT, CAP = range(9)


def noise(p, seed=0):
    """Smooth value noise, about -1..1."""
    p = np.asarray(p, float) + seed * 17.31; i = np.floor(p).astype(np.int64); f = p - i; u = f * f * (3 - 2 * f); out = 0
    for k in range(8):
        o = np.array([k & 1, k >> 1 & 1, k >> 2 & 1]); q = i + o
        h = (q[:, 0] * 374761393 + q[:, 1] * 668265263 + q[:, 2] * 2147483647) & 0xffffffff
        h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff; h = (h ^ (h >> 16)) / 4294967295 * 2 - 1
        out = out + h * np.prod(np.where(o, u, 1 - u), 1)
    return out


class Figure:
    def __init__(self, sex, height, data, weights):
        male, body = data['male_v0'].astype(float), data[f'{sex}_v0'].astype(float)
        self.f = data[f'{sex}_f0']; self.W = weights[f'{sex}_w'].astype(float)
        self.s = height / np.ptp(body[:, 2]); self.sex = sex
        self.sk = Skeleton(male, body, self.s)
        self.v = self.sk.verts; self.e = edges(self.f)
        # Rest coordinates of the unscaled male, for rules that hold for both.
        self.u = np.stack([-male[:, 0], male[:, 2] + 0.0055, male[:, 1]], 1)

    def regions(self, style):
        """Region per vertex and, for every pair of neighbours, the surface that cuts them: signed distance and direction."""
        W, u = self.W, self.u; g = lambda *b: sum(W[:, INDEX[k]] for k in b); k = len(u); Y = np.array([0, 1.0, 0])
        arms = g('upperarm_L', 'upperarm_R', 'forearm_L', 'forearm_R', 'hand_L', 'hand_R') > 0.5
        side = np.where(u[:, 0] < 0, 0, 1)                                                          # game x < 0 is the left
        def along(bone):
            h = np.array([self.sk.head[f'{bone}_{q}'] for q in 'LR'])[side]; t = np.array([self.sk.tail[f'{bone}_{q}'] for q in 'LR'])[side]
            d = t - h; L = np.linalg.norm(d, axis=1, keepdims=True); d = d / L
            return ((self.v - h) * d).sum(1) / self.s, d, L[:, 0] / self.s
        cuts = {}; r = np.full(k, SHIRT)
        waist = u[:, 1] - style.get('waist', 0.945); r[(waist < 0) & ~arms] = THIGH; cuts[SHIRT, THIGH] = (waist, np.tile(Y, (k, 1)))
        if style.get('shorts'): q = u[:, 1] - 0.52; r[(q < 0) & ~arms] = SHIN; cuts[THIGH, SHIN] = (q, np.tile(Y, (k, 1)))
        low = SHIN if style.get('shorts') else THIGH
        q = u[:, 1] - 0.088; r[(q < 0) & ~arms] = FOOT; cuts[low, FOOT] = (q, np.tile(Y, (k, 1)))
        inner = SHIRT
        if style.get('bare'): t, d, L = along('upperarm'); q = 0.62 * L - t; r[arms & (q < 0)] = SLEEVE; cuts[SHIRT, SLEEVE] = (q, -d); inner = SLEEVE
        t, d, L = along('forearm'); q = L * (0.93 if inner == SHIRT else 0.98) - t; r[arms & (q < 0) & (g('forearm_L', 'forearm_R', 'hand_L', 'hand_R') > 0.5)] = HAND; cuts[inner, HAND] = (q, -d)
        neck = u[:, 1] - (1.452 + 0.32 * u[:, 2]) + (0.018 if style.get('bare') else 0); top = (neck > 0) & (np.abs(u[:, 0]) < 0.12); r[top] = FACE; cuts[SHIRT, FACE] = (neck, np.tile(Y, (k, 1)))
        y, z = u[:, 1], u[:, 2]
        line = np.interp(z, [-0.145, -0.125, -0.09, -0.055, -0.015, 0.02, 0.055], [1.652, 1.645, 1.612, 1.585, 1.545, 1.512, 1.500])
        ear = (np.abs(u[:, 0]) > 0.0725) & (y < 1.612) & (z > -0.075) & (z < 0.01)
        r[(y > line) & ~ear & (r == FACE)] = SCALP
        if style.get('cap'):
            q = y - (1.624 - 0.28 * (z + 0.04)); r[(q > 0) & (y > 1.57)] = CAP; cuts[CAP, SCALP] = cuts[CAP, FACE] = (q, np.tile(Y, (k, 1)))
        return r, cuts

    def dress(self, style):
        """Clothed body in the rest pose. Returns parts with bone weights."""
        u, W = self.u, self.W; r, cuts = self.regions(style); s = self.s; v = self.v.copy()
        jacket = style['jacket']; k = len(v)
        fr = np.array([region_of(r[q[q >= 0]]) for q in self.f])
        # Hems are straight: vertices between two garments move onto the surface that cuts them.
        touch = [set() for _ in range(k)]
        for q, g in zip(self.f, fr):
            for i in q[q >= 0]: touch[i].add(g)
        for i, g in enumerate(touch):
            if len(g) == 2:
                c = cuts.get(tuple(sorted(g))) or cuts.get(tuple(sorted(g))[::-1])
                if c is not None and abs(c[0][i]) < 0.03: v[i] -= c[0][i] * s * c[1][i]
        soft = np.zeros(k); soft[np.isin(r, (SHIRT, THIGH))] = 0.5; soft[r == CAP] = 0.5; soft[r == SCALP] = 0.3
        hem = np.array([len(g) > 1 for g in touch]); soft[hem] = np.minimum(soft[hem], 0.12)
        p = smooth(v, self.e, soft, 14 if jacket else 9); n = normals(p, tri(self.f))
        y = u[:, 1]; ax = np.abs(u[:, 0]); off = np.zeros(k)
        bell = lambda c, w: np.exp(-((y - c) / w) ** 2)
        arm = W[:, [INDEX[b] for b in ('upperarm_L', 'upperarm_R', 'forearm_L', 'forearm_R')]].sum(1)
        body = 0.017 + 0.013 * bell(1.02, 0.12) + 0.004 * bell(1.30, 0.1) if jacket else 0.009 + 0.010 * bell(1.02, 0.12)
        off = np.where(r == SHIRT, body * (1 - arm) + (0.0165 if jacket else 0.012) * arm, off)
        loose = style.get('loose', 1.0)
        off = np.where(r == THIGH, 0.010 + 0.014 * loose * np.clip((0.75 - y) / 0.3, 0, 1) + 0.008 * loose * np.clip((0.35 - y) / 0.25, 0, 1), off)
        off = np.where(r == SCALP, style.get('hair', 0.010), off)
        off = np.where(r == CAP, 0.014, off)
        # Creases: tight folds round elbows, knees, waist and ankles, broad ones elsewhere.
        elbow = np.hypot(ax - 0.29, y - 1.09)
        fold = 0.35 + 1.2 * np.exp(-(elbow / 0.07) ** 2) * (ax > 0.2) + 1.0 * bell(0.47, 0.05) * (ax < 0.3) + 0.9 * bell(0.97, 0.05) + 1.1 * bell(0.13, 0.06) + 0.8 * bell(0.86, 0.05)
        q = np.stack([u[:, 0] * 9, u[:, 1] * 26 + 1.6 * noise(u * 7, 3), u[:, 2] * 9], 1)
        ridge = 1 - 2 * np.abs(noise(q, 1)); broad = noise(u * (8, 11, 8), 2)
        cloth = np.isin(r, (SHIRT, THIGH))
        amp = 0.0050 if jacket else 0.0035
        off += cloth * (amp * fold * ridge + 0.0035 * broad) * np.where(hem, 0.3, 1.0)
        # Cloth hangs from the shoulder blades and the seat, it does not follow the hollow of the back.
        hang = np.clip((n[:, 2] > 0.2) * bell(1.08, 0.10) * (ax < 0.2), 0, 1); off += cloth * hang * 0.016
        hair = r == SCALP
        off[hair] += 0.004 * noise(u[hair] * 60, 5) + style.get('volume', 0.0) * np.clip((u[hair, 1] - 1.50) / 0.12, 0, 1) * np.clip(1.2 - np.abs(u[hair, 0]) / 0.09, 0, 1)
        look = style['look']; parts = []; gone = style.get('hide', ()) + (FOOT,)
        for g in np.unique(fr):
            if g in gone: continue
            sel = self.f[fr == g]; ids = np.unique(sel[sel >= 0]); back = np.full(k, -1); back[ids] = np.arange(len(ids))
            q = np.where(sel >= 0, back[np.maximum(sel, 0)], -1)
            o = off[ids].copy()
            for i in np.nonzero(r[ids] != g)[0]: o[i] = off_for(g, r, off, self.f, ids[i])
            pos = p[ids] + n[ids] * (o * s)[:, None]
            color, slot, surf, param = look[g]
            parts.append(Part(pos, q, color, slot, surf, 0, param, w=W[ids])); parts[-1].region = g
        parts += lips(self.f, fr, p, n, r, off, s, W, look, gone)
        parts += self.shoes(style) if FOOT not in style.get('hide', ()) else []
        parts += self.head_gear(style)
        return parts

    # Things that are worn ------------------------------------------------------------------------------------------------

    def shoes(self, style):
        out = []; s = self.s
        for side, sx in (('L', -1), ('R', 1)):
            a = self.sk.head[f'foot_{side}']; b = self.sk.tail[f'foot_{side}']
            fwd = (b - a) * (1, 0, 1); fwd /= np.linalg.norm(fwd); right = np.array([-fwd[2], 0, fwd[0]])
            L = 0.292 * s; heel = np.array([a[0], 0, a[2]]) - fwd * 0.070 * s
            t = np.array([0, .03, .10, .22, .34, .46, .60, .74, .86, .95, 1.0])
            half = np.interp(t, [0, .05, .15, .35, .55, .72, .88, .96, 1], [.012, .030, .036, .034, .041, .049, .044, .030, .010]) * s
            high = np.interp(t, [0, .04, .12, .26, .36, .50, .68, .85, .96, 1], [.075, .118, .128, .126, .108, .083, .064, .056, .046, .022]) * s
            rings = []
            for q, h, y in zip(t, half, high):
                c = heel + fwd * q * L + right * 0.012 * sx * s * np.sin(q * 2.5)
                ang = np.arange(16) / 16 * 2 * np.pi; x = np.sign(np.cos(ang)) * np.abs(np.cos(ang)) ** 0.8 * h; yy = np.sin(ang)
                yy = np.maximum(yy, 0) ** 0.75 * y
                up = np.where(np.sin(ang) > 0, 0.020 * s + yy * (1 - 0.020 * s / y), np.where(np.sin(ang) < -0.3, 0.0, 0.012 * s))
                rings.append(c + right * x[:, None] + np.array([0, 1, 0]) * up[:, None])
            p, f = loft(np.array(rings))
            c = np.where((p[:, 1] < 0.024 * s)[:, None], (0.03, 0.03, 0.03), style.get('shoe', (0.075, 0.06, 0.045)))
            out.append(Part(p, f, c, 0, RUBBER, bone=INDEX[f'foot_{side}'], nb=NB))
            if style.get('shorts'):
                p, f = tube([a + (0, 0.035 * s, 0), a + (0, 0.10 * s, 0.004)], [0.047 * s, 0.050 * s], 10, False)
                out.append(Part(p, f, (0.20, 0.20, 0.20), 0, CLOTH, bone=INDEX[f'shin_{side}'], nb=NB))
        return out

    def head_gear(self, style):
        s = self.s; h = INDEX['head']; out = []
        # The gear is made for a skull centred on (1.610, -0.043); every head has its own place.
        skull = (self.u[:, 1] > 1.60) & (self.u[:, 1] < 1.66) & (np.abs(self.u[:, 0]) < 0.1); own = self.v[skull] / s
        at = np.array([0, (own[:, 1].min() + own[:, 1].max()) / 2 - 1.630, (own[:, 2].min() + own[:, 2].max()) / 2 + 0.043])
        up = lambda x, y, z: (np.array([x, y, z]) + at) * s
        # Sunglasses: two lenses wrapped round the face, a bridge and temples.
        if style.get('glasses', True):
            dark = (0.012, 0.012, 0.014)
            wrap = lambda x, y, out=0.0: (np.stack([np.sin(x / 0.0785) * (0.0785 + out), y, -0.060 - np.cos(x / 0.0785) * (0.0885 + out)], -1) + at) * s
            for sx in (-1, 1):
                a = np.arange(14) / 14 * 2 * np.pi; c, q = np.cos(a), np.sin(a)
                x = sx * (0.0335 + 0.0265 * np.sign(c) * np.abs(c) ** 0.75); y = 1.5775 + np.sign(q) * np.abs(q) ** 0.8 * np.where(q > 0, 0.0155, 0.0205 - 0.004 * c)
                rim, mid = wrap(x, y), wrap(np.array([sx * 0.034]), np.array([1.576]), 0.004); k = np.arange(14)
                f = np.stack([k, (k + 1) % 14, np.full(14, 14)], 1); out.append(Part(np.r_[rim, mid], f if sx < 0 else f[:, ::-1], dark, 0, GLASS, bone=h, nb=NB))
                x = np.linspace(0.059, 0.128, 6); p, f = tube(np.r_[wrap(sx * x[:4], np.full(4, 1.586), 0.001), (np.array([[0.0835 * sx, 1.584, -0.045], [0.0835 * sx, 1.572, -0.022]]) + at) * s], 0.0022 * s, 4)
                out.append(Part(p, f, dark, 0, PLASTIC, bone=h, nb=NB))
            p, f = tube(wrap(np.linspace(-0.010, 0.010, 4), np.full(4, 1.583), 0.001), 0.0024 * s, 4); out.append(Part(p, f, dark, 0, PLASTIC, bone=h, nb=NB))
        if style.get('helmet'):
            col, slot = style['helmet']
            p, f = ellipsoid((0, 0, 0), (1, 1, 1), 26, 18)
            ctr = up(0, 1.612, -0.040); d = p[f].mean(1); d /= np.linalg.norm(d, axis=1)[:, None]
            brow = 0.10 + 0.9 * np.clip(-d[:, 2] - 0.55, 0, 1) * 0.3
            keep = np.where(d[:, 2] < -0.12, d[:, 1] > brow, d[:, 1] > np.interp(d[:, 2], [-0.12, 0.25, 1.0], [-0.62, -0.62, -0.50]))
            q = p * np.array([0.108, 0.128, 0.137]) * s
            q[:, 1] *= np.where(q[:, 1] < 0, 0.95, 1.0); q[:, 2] *= np.where(q[:, 2] > 0, 1.06, 1.0)
            out.append(Part(q + ctr, f[keep], col, slot, PLASTIC, bone=h, nb=NB))
            q2 = q * 0.93; out.append(Part(q2 + ctr, f[keep][:, ::-1], BLACK, 0, CLOTH, bone=h, nb=NB))
            for sx in (-1, 1):                                                        # chin strap
                p, f = tube((np.array([[0.088 * sx, 1.580, -0.040], [0.070 * sx, 1.510, -0.085], [0.026 * sx, 1.478, -0.112], [0, 1.474, -0.116]]) + at) * s, 0.0055 * s, 5)
                out.append(Part(p, f, BLACK, 0, CLOTH, bone=h, nb=NB))
        if style.get('cap'):
            a = np.radians(np.linspace(-62, 62, 13)); e = np.sin(a); cz = np.cos(a)
            rim = np.stack([e * 0.082, 1.648 - 0.022 * e ** 2, -0.052 - cz * 0.090], 1); tip = np.stack([e * 0.080, 1.632 - 0.020 * e ** 2, -0.060 - cz ** 0.6 * 0.150], 1)
            R = (np.stack([rim, tip, tip - (0, 0.004, 0), rim - (0, 0.007, 0)]) + at) * s; p, f = loft(R, cap=False, close=False)
            out.append(Part(p, f, (1, 1, 1), 0, CLOTH, 0, 3, bone=h, nb=NB))
        if style.get('ponytail'):
            path = (np.array([[0, 1.615, 0.035], [0, 1.622, 0.075], [0, 1.588, 0.105], [0.004, 1.53, 0.108], [0.008, 1.47, 0.100], [0.006, 1.42, 0.092]]) + at) * s
            p, f = tube(CubicSpline(np.arange(6), path)(np.linspace(0, 5, 14)), np.interp(np.linspace(0, 1, 14), [0, .1, .4, .8, 1], [.018, .020, .031, .021, .006]) * s, 9)
            out.append(Part(p, f, (1, 1, 1), 0, HAIR, 0, 2, bone=h, nb=NB))
        return out


def tri(f):
    t = f[:, 3] < 0
    return np.concatenate([f[:, [0, 1, 2]], f[~t][:, [0, 2, 3]]])


def region_of(r):
    v, c = np.unique(r, return_counts=True)
    return v[c.argmax()]


def normals_from(N, ids):
    return N[ids].copy()


def off_for(g, r, off, f, i):
    """Offset a border vertex would have if it belonged to region g: that of its nearest neighbour which does."""
    near = f[(f == i).any(1)]; near = near[near >= 0]; near = near[r[near] == g]
    if len(near): return off[near].mean()
    return off[i]


def lips(f, fr, p, n, r, off, s, W, look, gone):
    """Strips across the step where one garment ends over another."""
    owner = {}; out = {}
    for q, g in zip(f, fr):
        q = q[q >= 0]
        for a, b in zip(q, np.roll(q, -1)): owner[(a, b)] = g
    for (a, b), g in owner.items():
        h = owner.get((b, a))
        if h is None or h == g or g in gone or h in gone: continue
        pa = [p[i] + n[i] * (off[i] if r[i] == g else off_for(g, r, off, f, i)) * s for i in (a, b)]
        pb = [p[i] + n[i] * (off[i] if r[i] == h else off_for(h, r, off, f, i)) * s for i in (a, b)]
        if np.linalg.norm(pa[0] - pb[0]) < 1e-4: continue
        higher = np.linalg.norm(pa[0] - p[a]) > np.linalg.norm(pb[0] - p[a])
        if not higher: continue
        L = out.setdefault(g, ([], [])); k = len(L[0]); L[0].extend([pa[1], pa[0], pb[0], pb[1]]); L[1].extend([b, a, a, b])
    parts = []
    for g, (pos, src) in out.items():
        k = len(pos) // 4; q = np.arange(4 * k).reshape(k, 4); color, slot, surf, param = look[g]
        parts.append(Part(np.array(pos), q, np.array(color) * 0.7, slot, surf, 0, param, w=W[src]))
    return parts


def curl(fig, part_p, side, amount=190):
    """Rolls the fingers of one hand into a fist around the hand's own axes."""
    sk = fig.sk; a = sk.head[f'hand_{side}']; b = sk.tail[f'hand_{side}']; s = fig.s
    d = (b - a) / np.linalg.norm(b - a); hand = np.linalg.norm(part_p - (a + b) / 2, axis=1) < 0.14 * s
    q = part_p[hand] - a; t = q @ d; knuckle = 0.080 * s
    # Palm direction: across the thinnest extent of the hand, towards the body.
    tip = q[t > 0.03 * s]; x = tip - tip.mean(0); x = x - np.outer(x @ d, d); w, V = np.linalg.eigh(x.T @ x); m = V[:, 1] if abs(V[:, 0] @ d) > 0.5 else V[:, 0]
    if m @ (-a * (1, 0, 0)) < 0: m = -m
    over = np.maximum(t - knuckle, 0); L = 0.10 * s; th = np.radians(amount) * over / L; rad = L / np.radians(amount)
    base = q - np.outer(over, d); h = base @ m
    new = base + np.outer(np.sin(th) * (rad + 0 * h), d) + np.outer((1 - np.cos(th)) * rad, m) + np.outer(h * (np.cos(th) - 1), m) - np.outer(h * np.sin(th), d)
    out = part_p.copy(); out[hand] = np.where((over > 0)[:, None], new, q) + a
    return out


# Harness and kit ---------------------------------------------------------------------------------------------------------

def banded(R, bands, surface=CLOTH):
    """Loft whose colours run lengthways: bands = [(first column, last column, colour, slot)], covering the whole ring."""
    R = np.asarray(R); n = R.shape[1]; out = []; whole, wf = loft(R); N = normals(whole, wf)
    for a, b, color, slot in bands:
        cols = np.arange(a, b + 1) % n; p, f = loft(R[:, cols], cap=False, close=False)
        idx = (np.arange(R.shape[0])[:, None] * n + cols).ravel(); m = N[idx]
        if (np.einsum('ij,ij->', np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), m[f[:, 0]])) < 0: f = f[:, ::-1]
        out.append(Part(p, f, color, slot, surface, nb=NB, bone=0, n=m))
    for ring, first in ((R[0], True), (R[-1], False)):
        p = np.r_[ring, ring.mean(0)[None]]; j = np.arange(n); f = np.stack([j, (j + 1) % n, np.full(n, n)], 1)
        d = R[0].mean(0) - R[1].mean(0) if first else R[-1].mean(0) - R[-2].mean(0)
        if np.cross(p[1] - p[0], p[n] - p[0]) @ d < 0: f = f[:, ::-1]
        out.append(Part(p, f, bands[0][2], bands[0][3], surface, nb=NB, bone=0))
    return out


def hull_loft(path, rx_, ry_, power, tilt_from, n=20, rings=False):
    """Loft along a path in the y-z plane. rx half width, ry half thickness per point."""
    P = np.asarray(path, float); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; R = []
    for q, d, a, b in zip(P, t, rx_, ry_):
        up = np.cross(d, (1, 0, 0)); up *= np.sign(up @ np.asarray(tilt_from)) or 1
        R.append(superring(q, (1, 0, 0), up, a, b, n, power))
    return np.array(R) if rings else loft(np.array(R))


def fine(path, m):
    P = np.asarray(path, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return CubicSpline(d, P)(np.linspace(0, d[-1], m)), d / d[-1]


def solo(fig):
    style = dict(jacket=True, helmet=((1, 1, 1), 2), hide=(THIGH, FOOT), look={
        FACE: (SKIN_TONE, 0, SKIN, 0), SCALP: ((0.05, 0.035, 0.025), 0, HAIR, 0), HAND: (BLACK, 0, CLOTH, 0), SHIRT: ((1, 1, 1), 1, CLOTH, 0), THIGH: (BLACK, 0, CLOTH, 0)})
    parts = fig.dress(style); s = fig.s
    for q in parts:
        for sd in 'LR': q.p = curl(fig, q.p, sd, 245)
    hip = np.array([0, -0.20, 0.10])
    lean = rx(34)
    aim = {}
    for sd, x in (('L', -1), ('R', 1)):
        aim[f'thigh_{sd}'] = (0.0, 0.16, -1); aim[f'shin_{sd}'] = (-0.03 * x, -0.04, -1); aim[f'foot_{sd}'] = (0.02 * x, 0.62, -0.6)
        aim[f'clavicle_{sd}'] = (0.93 * x, 0.24, 0.12)
        aim[f'upperarm_{sd}'] = (0.80 * x, 0.20, -0.46); aim[f'forearm_{sd}'] = (-0.42 * x, 0.92, -0.16); aim[f'hand_{sd}'] = (-0.30 * x, 0.90, -0.2)
    R0, J0 = fig.sk.solve(world={'hips': lean, 'spine': rx(30), 'chest': rx(24), 'neck': rx(8), 'head': rx(-3)}, aim=aim, move=hip - fig.sk.head['hips'])
    body = [posed(fig, q, R0, J0) for q in parts]
    knee, ankle = (J0['shin_L'] + J0['shin_R']) / 2, (J0['foot_L'] + J0['foot_R']) / 2
    H, C = J0['hips'], J0['chest']
    kit = []
    # Pod: a smooth cocoon from the belly to the foot plate.
    path = [H + (0, 0.050, 0.00), H + (0, 0.05, -0.17), knee * 0.5 + H * 0.5 + (0, 0.02, -0.10), knee + (0, 0.005, 0), knee * 0.45 + ankle * 0.55 + (0, 0.02, 0), ankle + (0, 0.06, -0.02), ankle + (0, 0.085, -0.13), ankle + (0, 0.09, -0.21)]
    P, _ = fine(path, 22); t = np.linspace(0, 1, 22)
    rxs = np.interp(t, [0, .15, .4, .6, .85, .95, 1], [.232, .238, .205, .172, .148, .125, .05]); rys = np.interp(t, [0, .15, .4, .6, .85, .95, 1], [.165, .168, .138, .118, .145, .135, .055])
    R = hull_loft(P, rxs, rys, 2.5, (0, 1, 0), 24, rings=True)
    W1 = (1, 1, 1); kit += banded(R, [(22, 26, W1, 4), (2, 10, W1, 3), (10, 14, W1, 4), (14, 22, BLACK, 0)])
    # Seat, back protector and the tapering back fairing.
    path = [H + (0, -0.135, -0.26), H + (0, -0.165, -0.08), H + (0, -0.135, 0.10), H + (0, 0.02, 0.215), C + (0, -0.03, 0.205), C + (0, 0.13, 0.215), C + (0, 0.255, 0.25)]
    P, _ = fine(path, 18); t = np.linspace(0, 1, 18)
    R = hull_loft(P, np.interp(t, [0, .2, .5, .8, 1], [.17, .225, .22, .185, .12]), np.interp(t, [0, .25, .5, .8, 1], [.05, .105, .125, .085, .035]), 3.0, (0, 1, 0), 22, rings=True)
    kit += banded(R, [(20, 24, W1, 3), (2, 9, BLACK, 0), (9, 13, W1, 3), (13, 20, BLACK, 0)])
    # Cockpit with instruments on the lap.
    p, f = box((-0.11, -0.02, -0.075), (0.11, 0.02, 0.075)); kit.append(Part(p, f, BLACK, 0, CLOTH, nb=NB, bone=0, crease=30).move(rx(28), H + (0, 0.225, -0.215)))
    p, f = box((-0.05, 0.02, -0.04), (0.05, 0.034, 0.03)); kit.append(Part(p, f, (0.05, 0.06, 0.06), 0, GLASS, nb=NB, bone=0, crease=30).move(rx(28), H + (0, 0.225, -0.215)))
    kit += straps(body, C, H, s) + toggles(J0)
    return finish(fig, body, kit, R0, J0)


def tandem(pil, pas):
    out = []
    base = {FACE: (SKIN_TONE, 0, SKIN, 0), SCALP: ((0.05, 0.035, 0.025), 0, HAIR, 0), HAND: (BLACK, 0, CLOTH, 0), THIGH: ((0.045, 0.05, 0.06), 0, CLOTH, 0)}
    rigs = []
    for fig, slot, hip, lean, who in ((pil, 1, (0, -0.10, 0.30), 6, 'pilot'), (pas, 2, (0, -0.30, -0.27), 14, 'guest')):
        look = {**base, SHIRT: ((1, 1, 1), slot, CLOTH, 0)}
        if who == 'guest': look[HAND] = (SKIN_TONE, 0, SKIN, 0); look[THIGH] = ((0.075, 0.10, 0.17), 0, CLOTH, 0); look[SCALP] = ((0.13, 0.07, 0.035), 0, HAIR, 0)
        parts = fig.dress(dict(jacket=True, helmet=((1, 1, 1), 3), look=look, ponytail=who == 'guest', shoe=(0.35, 0.35, 0.34) if who == 'guest' else (0.05, 0.045, 0.04)))
        for q in parts:
            for sd in 'LR': q.p = curl(fig, q.p, sd, 245)
        aim = {}
        for sd, x in (('L', -1), ('R', 1)):
            if who == 'pilot':
                aim[f'thigh_{sd}'] = (0.62 * x, -0.42, -0.72); aim[f'shin_{sd}'] = (-0.06 * x, -0.97, 0.10); aim[f'foot_{sd}'] = (0.25 * x, -0.42, -0.85)
                aim[f'clavicle_{sd}'] = (0.90 * x, 0.32, 0.05); aim[f'upperarm_{sd}'] = (0.72 * x, 0.42, -0.42); aim[f'forearm_{sd}'] = (-0.28 * x, 0.95, -0.10); aim[f'hand_{sd}'] = (-0.2 * x, 0.95, -0.1)
            else:
                aim[f'thigh_{sd}'] = (0.16 * x, -0.12, -0.98); aim[f'shin_{sd}'] = (0.05 * x, -0.93, -0.34 if x > 0 else -0.20); aim[f'foot_{sd}'] = (0.12 * x, -0.25, -0.95)
                aim[f'upperarm_{sd}'] = (0.34 * x, -0.86, -0.34); aim[f'forearm_{sd}'] = (-0.12 * x, 0.88, -0.44); aim[f'hand_{sd}'] = (-0.35 * x, 0.90, -0.1)
        R0, J0 = fig.sk.solve(world={'hips': rx(lean), 'spine': rx(lean * 0.8), 'chest': rx(lean * 0.6), 'neck': rx(0), 'head': rx(-6 if who == 'pilot' else 4)}, aim=aim, move=np.array(hip) - fig.sk.head['hips'])
        body = [posed(fig, q, R0, J0) for q in parts]; H, C = J0['hips'], J0['chest']; kit = []
        thick = 1.0 if who == 'pilot' else 0.75
        path = [H + (0, -0.115, -0.36), H + (0, -0.135, -0.16), H + (0, -0.12, 0.05), H + (0, 0.02, 0.17), C + (0, -0.06, 0.16), C + (0, 0.12, 0.175), C + (0, 0.23, 0.17)]
        P, _ = fine(path, 16); t = np.linspace(0, 1, 16)
        R = hull_loft(P, np.interp(t, [0, .2, .5, .8, 1], [.17, .20, .20, .175, .13]), np.interp(t, [0, .3, .5, .8, 1], [.035, .085, .11 * thick, .085 * thick, .03]), 3.0, (0, 1, 0), 20, rings=True)
        kit += banded(R, [(18, 22, (1, 1, 1), 4), (2, 8, BLACK, 0), (8, 12, (1, 1, 1), 4), (12, 18, BLACK, 0)])
        kit += straps(body, C, H, fig.s)
        if who == 'pilot': kit += toggles(J0)
        # Webbing up to the spreader bars.
        for x in (-1, 1):
            p, f = tube([H + (0.17 * x, 0.10, -0.06), (0.25 * x, 0.02, 0.10 if who == 'pilot' else -0.08)], 0.011, 5); kit.append(Part(p, f, BLACK, 0, CLOTH, nb=NB, bone=0))
            if who == 'pilot':
                p, f = tube([(0.25 * x, 0.0, 0.14), (0.245 * x, 0.035, 0.0), (0.25 * x, 0.0, -0.13)], 0.016, 6); kit.append(Part(p, f, (0.25, 0.26, 0.27), 0, METAL, nb=NB, bone=0))
        rigs.append((fig, body, kit, R0, J0))
    return finish_two(rigs)


def straps(body, C, H, s):
    """Shoulder straps laid over the jacket."""
    cloth = np.concatenate([q.p for q in body if getattr(q, 'region', -1) in (SHIRT, THIGH)]); norm = np.concatenate([q.n for q in body if getattr(q, 'region', -1) in (SHIRT, THIGH)])
    tree = cKDTree(cloth); out = []
    top = C + (0, 0.27 * s, 0)
    for x in (-1, 1):
        g = np.array([[0.085 * x, -0.10, 0.16], [0.095 * x, 0.02, 0.10], [0.105 * x, 0.045, 0.0], [0.112 * x, -0.03, -0.12], [0.118 * x, -0.15, -0.19], [0.125 * x, -0.28, -0.20]]) + top
        q = CubicSpline(np.arange(6), g)(np.linspace(0, 5, 15)); d, i = tree.query(q, k=8); w = 1 / (d + 0.01); w /= w.sum(1, keepdims=True)
        on = (cloth[i] * w[..., None]).sum(1); nn = (norm[i] * w[..., None]).sum(1); nn /= np.linalg.norm(nn, axis=1)[:, None]
        for _ in range(2): on[1:-1] = 0.5 * on[1:-1] + 0.25 * (on[:-2] + on[2:]); nn[1:-1] = 0.5 * nn[1:-1] + 0.25 * (nn[:-2] + nn[2:])
        t = np.gradient(on, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; b = np.cross(t, nn); b /= np.linalg.norm(b, axis=1)[:, None]
        R = np.stack([on - b * 0.024 + nn * 0.004, on - b * 0.022 + nn * 0.016, on + b * 0.022 + nn * 0.016, on + b * 0.024 + nn * 0.004], 1)
        p, f = loft(R); out.append(Part(p, f, BLACK, 0, CLOTH, nb=NB, bone=INDEX['chest'], crease=50))
    return out


def toggles(J):
    out = []
    for sd, x in (('L', -1), ('R', 1)):
        h = J[f'hand_{sd}'] + (0, 0.085, -0.02); p, f = tube([h + (-0.05, 0, 0.0), h + (0.05, 0, 0.0)], 0.013, 6)
        out.append(Part(p, f, (0.5, 0.06, 0.03), 0, CLOTH, nb=NB, bone=INDEX[f'hand_{sd}']))
    return out


def posed(fig, q, R, J):
    o = Part.__new__(Part); o.f, o.c, o.m, o.w = q.f, q.c, q.m, q.w; o.p = fig.sk.skin(q.w, R, J, q.p); o.n = normals(o.p, o.f)
    if hasattr(q, 'region'): o.region = q.region
    return o


# Animated bones of seated people: everything below the arms stays put.
SEAT = ['hips', 'head', 'upperarm_L', 'forearm_L', 'upperarm_R', 'forearm_R']
SEAT_OF = {b: 'head' if b in ('head', 'neck') else b if b in SEAT else b.replace('hand', 'forearm') if b.startswith('hand') else 'hips' for b in BONES}


def seat_weights(w):
    out = np.zeros((len(w), len(SEAT)))
    for b in BONES: out[:, SEAT.index(SEAT_OF[b])] += w[:, INDEX[b]]
    return out


def seat_clip(fig, R0, J0, seconds, fps, seed, busy):
    """Hands working the brakes and a head that looks around. Loops."""
    n = int(seconds * fps); q = np.zeros((n + 1, len(SEAT), 4)); t = np.zeros((n + 1, len(SEAT), 3)); rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 12)
    w = lambda k, i: np.sin(2 * np.pi * k * np.arange(n + 1) / n + ph[i])
    yaw = 26 * w(1, 0) + 14 * w(3, 1); nod = 7 * w(2, 2) + 4 * w(5, 3)
    pull = {'L': busy * (3.5 * w(2, 4) + 2.5 * w(5, 5) + 1.5 * w(9, 6)), 'R': busy * (3.5 * w(3, 7) + 2.5 * w(4, 8) + 1.5 * w(8, 9))}
    for k in range(n + 1):
        L = {b: np.eye(3) for b in SEAT}
        L['head'] = ry(yaw[k]) @ rx(nod[k])
        for sd, x in (('L', 1), ('R', -1)):
            L[f'upperarm_{sd}'] = rz(x * pull[sd][k]); L[f'forearm_{sd}'] = rx(-0.8 * pull[sd][k]) @ rz(-0.6 * x * pull[sd][k])
        G, P = {}, {}
        for b in SEAT:
            par = 'hips' if b != 'hips' and not b.startswith('forearm') else b.replace('forearm', 'upperarm') if b.startswith('forearm') else None
            pivot = J0['neck'] if b == 'head' else J0[b]
            G[b] = (G[par] if par else np.eye(3)) @ L[b]
            P[b] = pivot if par is None else G[par] @ (pivot - (J0['neck'] if par == 'head' else J0[par])) + P[par]
            from human import mat_quat
            q[k, SEAT.index(b)] = mat_quat(G[b]); t[k, SEAT.index(b)] = P[b] - G[b] @ pivot
    q[n], t[n] = q[0], t[0]
    return continuous(q), t


def shade(parts, floor=None):
    whole = join(parts); ao = occlusion((whole.p, whole.f), whole.p, whole.n, floor=floor)
    whole.c[:, 3] = ao
    return whole


def finish(fig, body, kit, R0, J0):
    m = shade(body + kit); m.w = seat_weights(m.w)
    q, t = seat_clip(fig, R0, J0, 14, 10, 3, 1.0)
    return m, dict(fly=(10, q, t)), {}, seat_joints(J0)


def seat_joints(J0):
    return [J0['neck' if b == 'head' else b] for b in SEAT]


def finish_two(rigs):
    parts, Q, T, rest = [], [], [], []
    for i, (fig, body, kit, R0, J0) in enumerate(rigs):
        for q in body + kit:
            w = seat_weights(q.w); q.w = np.concatenate([w if i == 0 else np.zeros_like(w), np.zeros_like(w) if i == 0 else w], 1); parts.append(q)
        q, t = seat_clip(fig, R0, J0, 14, 10, 11 + i, 1.0 if i == 0 else 0.35); Q.append(q); T.append(t); rest += seat_joints(J0)
    return shade(parts), dict(fly=(10, np.concatenate(Q, 1), np.concatenate(T, 1))), {}, rest


# Hikers -------------------------------------------------------------------------------------------------------------------

def cyc(keys, vals, ph):
    keys = np.r_[keys, 1.0]; vals = np.r_[vals, vals[0]]
    return CubicSpline(keys, vals, bc_type='periodic')(np.mod(ph, 1))


def walk(fig, n=24, lean=7.0, arm=1.0):
    """One stride (two steps). Returns the clip and the distance covered so that the feet do not slide."""
    sk = fig.sk; q = np.zeros((n + 1, NB, 4)); t = np.zeros((n + 1, NB, 3)); track = []
    for k in range(n + 1):
        ph = (k % n) / n; local = {}; w = 2 * np.pi * ph
        root = ry(4.5 * np.sin(w)) @ rz(3.0 * np.sin(w + 0.4)) @ rx(-lean * 0.4)
        local['spine'] = rx(-lean * 0.35) @ ry(-4.0 * np.sin(w)); local['chest'] = rx(-lean * 0.25) @ ry(-6.5 * np.sin(w)) @ rz(-3 * np.sin(w + 0.4))
        local['neck'] = rx(lean * 0.35) @ ry(3 * np.sin(w)); local['head'] = rx(lean * 0.45 - 4) @ ry(3 * np.sin(w))
        for sd, o, x in (('L', 0.0, 1), ('R', 0.5, -1)):
            p = ph + o
            hip = cyc([0, .12, .30, .50, .60, .72, .86], [27, 24, 8, -10, -7, 14, 29], p)
            knee = cyc([0, .10, .28, .45, .60, .72, .86, .95], [4, 16, 8, 9, 38, 60, 26, 5], p)
            ank = cyc([0, .07, .30, .48, .60, .72, .88], [2, -5, 7, 11, -16, -4, 4], p)
            local[f'thigh_{sd}'] = rz(x * 5.0) @ rx(hip); local[f'shin_{sd}'] = rx(-knee) @ rz(-x * 1.5); local[f'foot_{sd}'] = rx(ank) @ rz(-x * 3.5) @ ry(x * 5)
            a = -np.cos(2 * np.pi * p)
            local[f'upperarm_{sd}'] = rx(arm * (19 * a - 6)) @ rz(x * 17); local[f'forearm_{sd}'] = rx(16 + 11 * a) @ rz(x * 9); local[f'hand_{sd}'] = rx(6)
        R, J = sk.solve(local=local, root=root)
        # Stand on whichever sole is lowest.
        low, sole = 1e9, {}
        for sd in 'LR':
            pts = []
            for dz, dy in ((0.07, 0), (-0.17, 0), (-0.05, 0)):
                a = sk.head[f'foot_{sd}']; r = np.array([a[0], 0.0, a[2] + dz * fig.s]); pts.append(R[f'foot_{sd}'] @ (r - a) + J[f'foot_{sd}'])
            sole[sd] = np.array(pts); low = min(low, sole[sd][:, 1].min())
        move = np.array([0.018 * np.sin(w), -low, 0])
        R, J = sk.solve(local=local, root=root, move=move)
        track.append([(sole[s_][:, 2].mean(), sole[s_][:, 1].min() - low) for s_ in 'LR'])
        q[k], t[k] = sk.transforms(R, J)
    track = np.array(track); v = []
    for i in range(2):                                          # speed of a foot while it is on the ground
        z, h = track[:, i, 0], track[:, i, 1]; on = (h[:-1] < 0.006) & (h[1:] < 0.006); v.append(np.diff(z)[on])
    step = np.median(np.concatenate(v))
    return (n, continuous(q), t), float(step * n)


def standing(fig, seconds=16, fps=8, seed=1):
    """Shifts its weight, looks around."""
    n = int(seconds * fps); q = np.zeros((n + 1, NB, 4)); t = np.zeros((n + 1, NB, 3)); rng = np.random.default_rng(seed); ph = rng.uniform(0, 6.28, 10)
    s = lambda k, i, m: np.sin(2 * np.pi * k * m / n + ph[i])
    for k in range(n + 1):
        sway = s(1, 0, k); local = {}
        root = rz(2.2 * sway) @ ry(4 * s(1, 1, k))
        local['spine'] = rz(-1.8 * sway); local['chest'] = rx(1.0 * s(5, 2, k)) @ ry(5 * s(1, 3, k)); local['neck'] = ry(12 * s(1, 4, k) + 6 * s(3, 5, k)); local['head'] = ry(14 * s(1, 4, k) + 8 * s(3, 5, k)) @ rx(4 * s(2, 6, k))
        for sd, x in (('L', 1), ('R', -1)):
            local[f'thigh_{sd}'] = rz(-2.2 * sway) @ rz(x * 3); local[f'foot_{sd}'] = rz(-x * 3); local[f'upperarm_{sd}'] = rz(x * 16) @ rx(3 * s(2, 7, k) - 4); local[f'forearm_{sd}'] = rx(14 + 4 * s(1, 8, k)) @ rz(x * 9)
        R, J = fig.sk.solve(local=local, root=root)
        q[k], t[k] = fig.sk.transforms(R, J)
    q[n], t[n] = q[0], t[0]
    return fps, continuous(q), t


def watching(fig, shade_eyes):
    """Not a film but a fan of poses: frame = elevation of the thing looked at / 10 degrees, 0 to 9."""
    q = np.zeros((10, NB, 4)); t = np.zeros((10, NB, 3))
    for k in range(10):
        e = k * 10.0; local = {}
        local['spine'] = rx(e * 0.08); local['chest'] = rx(e * 0.14); local['neck'] = rx(e * 0.28); local['head'] = rx(e * 0.36)
        for sd, x in (('L', 1), ('R', -1)):
            local[f'thigh_{sd}'] = rz(x * 3); local[f'foot_{sd}'] = rz(-x * 3); local[f'upperarm_{sd}'] = rz(x * 16) @ rx(-4); local[f'forearm_{sd}'] = rx(12) @ rz(x * 9)
        R, J = fig.sk.solve(local=local); world = {}
        aim = {}
        if shade_eyes:
            # The right hand goes to the brow, whatever the head does.
            brow = R['head'] @ (np.array([0.055, 1.645, -0.135]) * fig.s - fig.sk.head['head']) + J['head']
            sh = J['upperarm_R']; L1 = np.linalg.norm(fig.sk.tail['upperarm_R'] - fig.sk.head['upperarm_R']); L2 = np.linalg.norm(fig.sk.tail['forearm_R'] - fig.sk.head['forearm_R'])
            wrist = brow + np.array([0.145, -0.035, 0.03]); d = wrist - sh; D = min(np.linalg.norm(d), (L1 + L2) * 0.98); d = d / np.linalg.norm(d)
            c = (L1 * L1 + D * D - L2 * L2) / (2 * L1 * D); out = np.array([0.8, -0.55, -0.2]); out -= (out @ d) * d; out /= np.linalg.norm(out)
            up = d * c + out * np.sqrt(max(1 - c * c, 0)); elbow = sh + up * L1
            aim = {'upperarm_R': up, 'forearm_R': wrist - elbow, 'hand_R': brow - wrist}
        else:
            aim = {'upperarm_L': (-0.45, -0.85, 0.25), 'forearm_L': (0.62, -0.55, -0.45), 'upperarm_R': (0.45, -0.85, 0.25), 'forearm_R': (-0.62, -0.55, -0.45)}   # hands on the hips
        for a in list(aim): local.pop(a, None)
        R, J = fig.sk.solve(local=local, aim=aim)
        q[k], t[k] = fig.sk.transforms(R, J)
    return 1, continuous(q), t


def backpack(fig, body):
    s = fig.s; nb = NB; c = INDEX['chest']; out = []
    ys = np.array([0.985, 1.00, 1.06, 1.16, 1.28, 1.38, 1.44, 1.465]); wx = np.array([.06, .115, .142, .150, .148, .138, .115, .06]); wz = np.array([.04, .080, .098, .104, .100, .090, .070, .035]); cz = np.array([.190, .190, .190, .190, .182, .180, .185, .185])
    R = [superring(np.array([0, y, z]) * s, (1, 0, 0), (0, 0, 1), a * s, b * s, 18, 3.2) for y, a, b, z in zip(ys, wx, wz, cz)]
    p, f = loft(np.array(R)); out.append(Part(p, f, (1, 1, 1), 0, CLOTH, 0, 1, bone=c, nb=nb))
    p, f = loft(np.array([superring(np.array([0, y, z]) * s, (1, 0, 0), (0, 0, 1), a * s, b * s, 16, 3.0) for y, a, b, z in ((1.435, .10, .06, .185), (1.448, .132, .088, .187), (1.478, .128, .084, .187), (1.492, .07, .045, .187))]))
    out.append(Part(p, f, (0.35, 0.35, 0.35), 0, CLOTH, 0, 1, bone=c, nb=nb))                 # lid
    p, f = loft(np.array([superring(np.array([0, y, z]) * s, (1, 0, 0), (0, 0, 1), a * s, b * s, 14, 3.0) for y, a, b, z in ((1.05, .05, .02, .285), (1.08, .10, .045, .283), (1.22, .10, .045, .277), (1.26, .05, .02, .272))]))
    out.append(Part(p, f, (0.5, 0.5, 0.5), 0, CLOTH, 0, 1, bone=c, nb=nb))                    # front pocket
    for x in (-1, 1):
        p, f = tube(np.array([[0.158 * x, 1.0, 0.19], [0.160 * x, 1.10, 0.19], [0.158 * x, 1.20, 0.19]]) * s, 0.034 * s, 10)
        out.append(Part(p, f, (0.10, 0.22, 0.30) if x > 0 else BLACK, 0, PLASTIC if x > 0 else CLOTH, bone=c, nb=nb))
    C = fig.sk.head['chest']; H = fig.sk.head['hips']
    return out + straps(body, C, H, s)


def poles(fig):
    out = []; s = fig.s
    for sd, x in (('L', -1), ('R', 1)):
        a = fig.sk.head[f'hand_{sd}'] + (fig.sk.tail[f'hand_{sd}'] - fig.sk.head[f'hand_{sd}']) * 0.55; d = np.array([0.02 * x, -0.90, 0.40]); d /= np.linalg.norm(d)
        p, f = tube([a - d * 0.09, a + d * 1.02], [0.008, 0.006], 5); out.append(Part(p, f, (0.25, 0.27, 0.30), 0, METAL, bone=INDEX[f'forearm_{sd}'], nb=NB))
        p, f = tube([a - d * 0.10, a + d * 0.05], [0.017, 0.014], 7); out.append(Part(p, f, BLACK, 0, RUBBER, bone=INDEX[f'forearm_{sd}'], nb=NB))
    return out


def hiker(fig, style, pack, sticks, arm):
    parts = fig.dress(style)
    for q in parts:
        for sd in 'LR': q.p = curl(fig, q.p, sd, 120 if not sticks else 190)
    kit = (backpack(fig, parts) if pack else []) + (poles(fig) if sticks else [])
    m = shade(parts + kit, floor=0.0)
    (fps, q, t), stride = walk(fig, arm=arm)
    return m, dict(walk=(fps, q, t), stand=standing(fig), watch=watching(fig, False), shade=watching(fig, True)), dict(stride=[round(stride, 4)]), [fig.sk.head[b] for b in BONES]


def main():
    data, weights, dst = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]; only = sys.argv[4:]
    him = Figure('male', 1.80, data, weights); her = Figure('female', 1.68, data, weights)
    body = {FACE: (SKIN_TONE, 0, SKIN, 0), SCALP: ((1, 1, 1), 0, HAIR, 2), CAP: ((1, 1, 1), 0, CLOTH, 3), HAND: (SKIN_TONE, 0, SKIN, 0), SHIRT: ((1, 1, 1), 1, CLOTH, 0), THIGH: ((1, 1, 1), 3, CLOTH, 0),
            SLEEVE: ((1, 1, 1), 2, SKIN, 0), SHIN: ((1, 1, 1), 4, SKIN, 0)}
    jobs = {
        'pilot': (lambda: solo(him), (9000, 2600, 520, 90)),
        'tandem': (lambda: tandem(him, her), (15000, 4200, 800, 130)),
        'hiker_m': (lambda: hiker(him, dict(jacket=True, look=body, cap=True, hair=0.008), True, False, 1.0), (9000, 2400, 480, 80)),
        'hiker_f': (lambda: hiker(her, dict(jacket=False, bare=True, shorts=True, look=body, ponytail=True, hair=0.012, volume=0.006, loose=0.3), True, False, 1.1), (9000, 2400, 480, 80)),
        'walker_m': (lambda: hiker(him, dict(jacket=False, bare=True, look=body, hair=0.010, volume=0.004), False, False, 1.0), (8000, 2200, 450, 80)),
    }
    for name, (make, sizes) in jobs.items():
        if only and name not in only: continue
        m, clips, extra, rest = make()
        lods = [simplify(m, k) for k in sizes]
        save(f'{dst}/mesh_{name}.npz', lods, clips, extra, rest)
        if extra: print('  ', extra)


if __name__ == '__main__':
    main()
