"""Wingsuit pattern: six welded quad grids around the posed pilot.

Grids (rows run chordwise / head to feet, columns run across):
  BT, BB   centre panel top / bottom: rows 0..NZ (neck -> tail edge), cols 0..NX (left -> right)
  RT, RB   right arm wing top / bottom: rows 0..NK (leading -> trailing edge), cols 0..NU (body -> wing tip)
  LT, LB   left arm wing, mirrored
Seams (ribs) sit on fixed columns: centre every CX columns, arm wing every CU columns.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline, RectBivariateSpline
import scipy.sparse as sp
import rig
import cloth

NZ, NK, NX, NU = 112, 80, 56, 40
CX, CU = 8, 8
NOSE = 8            # rows wrapped around the leading edge
RING = 16           # rows of the wrist cuff at the wing tip
COLLAR = 3          # centre cells covered by the neck opening


def pch(xs, ys):
    f = PchipInterpolator(np.asarray(xs, float), np.asarray(ys, float), axis=0)
    return f


def smax(a, b, k):
    d = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b + (a - b) * d + k * d * (1 - d)


def sstep(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Body:
    """Posed collider and height maps."""

    def __init__(self, data, pose, h=0.008):
        W = data['W1']; self.v, _ = rig.skin(data['v1'], W, pose.mats()); self.f = data['f1']
        gone = [b for f in rig.FINGERS for k in (1, 2, 3) for s in 'LR' for b in [f'{f}{k}_{s}'] if b in rig.BINDEX]
        gone += ['head', 'hand_L', 'hand_R', 'foot_L', 'foot_R', 'toe_L', 'toe_R']
        w = W[:, [rig.BINDEX[b] for b in gone]].sum(1)
        self.mask = w < 0.55
        lo = self.v[self.mask].min(0) - 0.11; hi = self.v[self.mask].max(0) + 0.11
        self.field = cloth.body_field(self.v, self.f, lo, hi, h, mask=self.mask)
        self.lo, self.h = lo, h
        vol = self.field['vol']; ny = vol.shape[1]
        ins = vol < 0
        y = lo[1] + h * np.arange(ny)
        any_ = ins.any(1)
        t = ny - 1 - ins[:, ::-1].argmax(1); b = ins.argmax(1)
        ii, kk = np.indices(any_.shape)
        def cross(a, o):  # linear zero crossing between cell a (inside) and o (outside)
            va, vo = vol[ii, a, kk], vol[ii, np.clip(o, 0, ny - 1), kk]
            return y[a] + (y[np.clip(o, 0, ny - 1)] - y[a]) * np.clip(-va / (vo - va + 1e-9), 0, 1)
        self.top = np.where(any_, cross(t, t + 1), -1.0); self.bot = np.where(any_, cross(b, b - 1), 1.0)
        # what a suit sees: hollows (spine, between the buttocks) are bridged by the fabric
        from scipy.ndimage import grey_closing, gaussian_filter
        r = int(round(0.075 / h)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disk = (xx ** 2 + yy ** 2) <= r * r
        for nm, sg in (('top', 1), ('bot', -1)):
            m = getattr(self, nm) * sg
            c = grey_closing(m, footprint=disk)
            c = np.where(any_, c, m)
            g = gaussian_filter(np.where(any_, c, 0), 1.5) / np.maximum(gaussian_filter(any_.astype(float), 1.5), 1e-3)
            setattr(self, nm, np.where(any_, np.maximum(g, m), m) * sg)

    def heights(self, x, z):
        from scipy.ndimage import map_coordinates
        c = np.stack([(x - self.lo[0]) / self.h, (z - self.lo[2]) / self.h])
        return (map_coordinates(self.top, c, order=1, cval=-1.0), map_coordinates(self.bot, c, order=1, cval=1.0))


# ---------------------------------------------------------------------------------------------- neutral pattern
def pattern(P, body):
    """Design surface (rest shape) in the neutral flight pose P. Returns dict name -> (R,C,3), right side built and
    mirrored so the pattern itself is symmetric."""
    J = P.J
    j = np.arange(NZ + 1); s = np.linspace(-1, 1, NX + 1); a = np.abs(s)
    # --- side line (joint of arm wing and centre) and outer leg line, right side, planform (x,z)
    ank, knee, hip = J['shin_R'] + (P.tail('shin_R') - J['shin_R']), J['shin_R'], J['thigh_R']
    K = np.array([0.372, 0.50])
    side = np.array([[0.185, -0.566], [0.182, -0.50], [0.174, -0.35], [0.166, -0.15], [0.186, 0.0], [0.226, 0.15],
                     [0.286, 0.32], K])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(side, axis=0), axis=1))]; fs = pch(d, side)
    q = np.zeros(NK + 1)
    ph = np.arange(NOSE + 1) / NOSE * np.pi / 2
    q[:NOSE + 1] = 0.055 * (1 - np.cos(ph)); q[NOSE:] = np.linspace(0.055, d[-1], NK - NOSE + 1)
    side_k = fs(q)
    leg = np.array([K, [0.432, 0.63], [0.474, 0.74], [0.497, 0.806]])
    d2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(leg, axis=0), axis=1))]
    side_l = pch(d2, leg)(np.linspace(0, d2[-1], NZ - NK + 1))
    sd = np.concatenate([side_k, side_l[1:]])                         # (NZ+1, 2)
    # --- rows on the centre line, separate for back and front because the neck opening is slanted
    def centre(z0, z1):
        r = np.zeros(NZ + 1)
        r[:NOSE + 1] = np.linspace(z0, z0 + (z1 - z0), NOSE + 1)
        r[NOSE:NK + 1] = np.linspace(z1, 0.565, NK - NOSE + 1); r[NK:] = np.linspace(0.565, 0.950, NZ - NK + 1)
        return r
    zc_t, zc_b = centre(-0.560, -0.495), centre(-0.500, -0.445)
    # leg axis (column 5/7) as x(z)
    ax = pch([-0.62, -0.50, -0.30, -0.12, 0.045, 0.25, knee[2], 0.62, ank[2], 0.935],
             [0.120, 0.122, 0.118, 0.104, 0.103, 0.190, knee[0], 0.5 * (knee[0] + ank[0]), ank[0] - 0.012, 0.437])
    s5 = 5 / 7
    out = {}
    for top in (True, False):
        zc = zc_t if top else zc_b
        # row shape: z at column 5/7
        g = sstep(j / NZ, NK / NZ * 0.9, 1.0)
        z5 = (zc + (sd[:, 1] - zc) * 0.51) * (1 - g) + 0.935 * g
        w0 = np.exp(-(j / 7.0) ** 2)                                   # shoulder seam is a straight line to the neck
        z5 = z5 * (1 - w0) + (sd[:, 1] + (-0.578 - sd[0, 1])) * w0 + 0
        x5 = ax(z5)
        x5 = x5 * (1 - w0) + 0.122 * w0
        X = np.zeros((NZ + 1, NX + 1)); Z = np.zeros_like(X)
        ins = a <= s5 + 1e-9
        u = np.where(ins, a / s5, 0)
        X[:, ins] = x5[:, None] * u[ins]
        Z[:, ins] = zc[:, None] + (z5 - zc)[:, None] * u[ins] ** 2
        t = np.clip((a - s5) / (1 - s5), 0, 1)
        kk = sstep(j / NK, 0.35, 0.95)[:, None]
        tt = (1 - kk) * t[None] + kk * np.sin(t[None] * np.pi / 2)
        Xo = x5[:, None] + (sd[:, 0] - x5)[:, None] * tt; Zo = z5[:, None] + (sd[:, 1] - z5)[:, None] * tt
        X = np.where(ins[None], X, Xo); Z = np.where(ins[None], Z, Zo)
        out['BT' if top else 'BB'] = [X, Z]
    # --- heights of the centre panel
    ym = pch([-0.62, -0.50, -0.2, 0.05, knee[2], ank[2], 0.95], [0.0, -0.004, -0.012, -0.010, knee[1] + 0.004, ank[1], -0.036])
    T = pch([-0.6, 0.0, 0.10, 0.30, 0.50, 0.70, 0.85, 0.915, 0.950], [0.10, 0.16, 0.172, 0.160, 0.130, 0.090, 0.050, 0.026, 0.0])
    # thickness of the arm wing root along the side line (row 0..NK)
    c_root = np.clip((q - 0) / d[-1], 0, 1)
    Tr = pch([0, 0.04, 0.12, 0.28, 0.45, 0.65, 0.82, 0.93, 1.0], [0.110, 0.125, 0.150, 0.165, 0.152, 0.118, 0.074, 0.036, 0.0])(c_root)
    nose = np.ones(NK + 1); nose[:NOSE + 1] = np.sin(ph)
    side_y_m = ym(sd[:, 1])
    hs = np.zeros(NZ + 1); hs[:NK + 1] = Tr * nose
    B = {}
    for top in (True, False):
        X, Z = out['BT' if top else 'BB']
        sg, fr = (1, 0.56) if top else (-1, 0.44)
        ht, hb = body.heights(np.abs(X), Z)                           # symmetric pattern: use the right half
        h = ht if top else hb
        wing = ym(Z) + sg * fr * T(np.clip(Z, -0.6, 0.950))
        ease = 0.016
        hh = np.where(np.abs(h) < 0.9, h + sg * ease, -sg * 1.0)
        y = smax(sg * wing, sg * hh, 0.045) * sg
        # outer cell: roll down to the side line
        t = np.clip((a - s5) / (1 - s5), 0, 1)[None]
        ys = (side_y_m + sg * fr * hs)[:, None]
        kk = sstep(j / NK, 0.35, 0.95)[:, None]
        roll = (1 - kk) * (1 - t ** 2) + kk * np.cos(t * np.pi / 2)
        y5 = y[:, [CX]]                                                # column at -5/7
        y = np.where(t > 0, ys + (y5 - ys) * roll, y)
        # shoulder seam / neck: roll the first rows into the merged seam
        r = np.ones(NZ + 1); r[:NOSE + 1] = np.sin(ph)
        ysh = pch([0, 3 / 7, 5 / 7, 1], [0.010, 0.010, 0.006, side_y_m[0]])(a)[None]
        y = ysh + (y - ysh) * r[:, None]
        B['BT' if top else 'BB'] = np.stack([X * np.sign(s + 0.0)[None] if False else np.where(s[None] < 0, -np.abs(X), np.abs(X)), y, Z], -1)
    # neck ring (3 middle cells): tilted ellipse around the neck
    n0, n1 = 2 * CX, 5 * CX
    c = J['neck'] + np.array([0, 0.018, 0.0])
    th = np.linspace(np.pi, 0, n1 - n0 + 1)
    for top in (True, False):
        g = B['BT' if top else 'BB']
        sg = 1 if top else -1
        ring = np.stack([0.074 * np.cos(th), c[1] + sg * 0.072 * np.sin(th) - 0.004,
                         c[2] - 0.045 + (-0.012 if top else 0.052) * np.sin(th)], 1)
        dl = ring - g[0, n0:n1 + 1]
        w = np.exp(-(np.arange(NZ + 1) / 7.0) ** 2)[:, None, None]
        g[:, n0:n1 + 1] += dl[None] * w
        # neighbours of the ring follow
        for k in range(1, CX + 1):
            f = (1 - k / CX) ** 2
            g[:, n0 - k] += dl[0] * f * w[:, 0]; g[:, n1 + k] += dl[-1] * f * w[:, 0]
    # ankle ring of the outer cell, tail edge corner at the inner side of the shoe
    for top in (True, False):
        g = B['BT' if top else 'BB']; sg = 1 if top else -1
        # web edge along the inner side of the shoe, then once around the ankle (hidden inside the bootie collar)
        way = np.array([[0.437, -0.036, 0.935], [0.421, -0.032, 0.893], [0.409, -0.026, 0.853], [0.424, sg * 0.036 - 0.022, 0.832],
                        [0.455, sg * 0.047 - 0.022, 0.819], [0.484, sg * 0.032 - 0.022, 0.810], [side_l[-1][0], ank[1], side_l[-1][1]]])
        dw = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
        ring = pch(dw, way)(np.linspace(0, dw[-1], CX + 1))
        dl = ring - g[NZ, 6 * CX:]
        w = np.exp(-((NZ - np.arange(NZ + 1)) / 9.0) ** 2)[:, None, None]
        g[:, 6 * CX:] += dl[None] * w
        g[:, :CX + 1] += (dl * [-1, 1, 1])[::-1][None] * w
        # keep the merged tail edge straight
        dd = np.array([0.437, -0.036, 0.935])
    # --- arm wing
    W = J['hand_R']
    le = np.array([[0.185, side_y_m[0], -0.566], [0.27, -0.012, -0.561], [0.40, -0.022, -0.529], [0.53, -0.036, -0.487],
                   [0.63, -0.054, -0.448], [W[0] - 0.004, W[1] - 0.002, W[2] - 0.040]])
    dl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(le, axis=0), axis=1))]
    uq = np.linspace(0, 1, NU + 1)
    LE = CubicSpline(dl, le)(uq * dl[-1])
    bar0, bar1 = grip_bar(P)
    T1 = bar1 + (bar1 - bar0) * 0.10
    Kp = np.array([K[0], side_y_m[NK], K[1]])
    m = 0.5 * (T1 + Kp) + np.array([-0.030, 0.0, -0.030])
    TE = pch([0, 0.5, 1], np.stack([Kp, m, T1]))(uq)
    rear = W + np.array([0.006, -0.002, 0.037])
    tipl = np.array([rear, rear + [0.022, -0.012, 0.036], bar0 + (bar1 - bar0) * 0.36, bar0 + (bar1 - bar0) * 0.7, bar1, T1])
    dt = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tipl, axis=0), axis=1))]
    tipc = pch(dt, tipl)(np.linspace(0, dt[-1], NK - RING + 1))
    A = {}
    v = np.arange(NK + 1)
    # chord fraction and nose for the wing profile rows
    cf = np.zeros(NK + 1); cf[:NOSE + 1] = 0.06 * (1 - np.cos(ph)); cf[NOSE:] = np.linspace(0.06, 1, NK - NOSE + 1)
    root_xz = side_k
    root_m = side_y_m[:NK + 1]
    tip_m = pch([0, 0.2, 1], [LE[-1, 1], rear[1], T1[1]])(cf)
    Tt = pch([0, 0.1, 0.25, 0.5, 0.8, 1.0], [0.070, 0.082, 0.080, 0.066, 0.040, 0.0])(cf)
    for top in (True, False):
        sg, fr = (1, 0.56) if top else (-1, 0.44)
        # planform Coons patch
        tip_xz = LE[-1, [0, 2]] + (T1[[0, 2]] - LE[-1, [0, 2]]) * cf[:, None]
        U = uq[None, :, None]; C = cf[:, None, None]
        r_xz = root_xz[:, None]; t_xz = tip_xz[:, None]
        L = LE[None][..., [0, 2]]; E = TE[None][..., [0, 2]]
        P0, P1, P2, P3 = root_xz[0], tip_xz[0], root_xz[-1], tip_xz[-1]
        rc = (root_xz - root_xz[0]) @ (root_xz[-1] - root_xz[0]) / np.sum((root_xz[-1] - root_xz[0]) ** 2)
        XZ = (1 - C) * L + C * E + (1 - U) * r_xz + U * t_xz \
            - ((1 - C) * (1 - U) * P0 + (1 - C) * U * P1 + C * (1 - U) * P2 + C * U * P3)
        yl = (1 - cf)[:, None] * LE[None, :, 1] + cf[:, None] * TE[None, :, 1]
        yb = (1 - uq)[None] * root_m[:, None] + uq[None] * tip_m[:, None]
        yc = (1 - cf)[:, None] * ((1 - uq) * LE[0, 1] + uq * LE[-1, 1])[None] + cf[:, None] * ((1 - uq) * TE[0, 1] + uq * TE[-1, 1])[None]
        mean = yl + yb - yc
        Th = (1 - uq)[None] ** 0.9 * (Tr)[:, None] + (1 - (1 - uq)[None] ** 0.9) * Tt[:, None]
        close = np.sqrt(np.clip(1 - np.clip((uq - 0.93) / 0.07, 0, 1) ** 2, 0, 1))[None]
        near_ring = sstep(v, RING + 6, RING - 2)[:, None]
        Th = Th * np.maximum(close, near_ring)
        wing = mean + sg * fr * Th
        ht, hb = body.heights(XZ[..., 0], XZ[..., 1]); h = ht if top else hb
        hh = np.where(np.abs(h) < 0.9, h + sg * 0.014, -sg * 1.0)
        w_far = sstep(uq, 0.02, 0.16)[None]                                # next to the body the wing decides
        full = smax(sg * wing, sg * hh, 0.03) * sg
        full = wing * (1 - w_far) + full * w_far
        y = mean + (full - mean) * nose[:, None]
        G = np.stack([XZ[..., 0], y, XZ[..., 1]], -1)
        # wrist ring and tip edge
        th = np.linspace(0, np.pi, RING + 1)
        c = W + np.array([0.001, -0.002, -0.0015])
        ring = c + np.stack([0.005 * -np.cos(th) * 0 + 0.0 * th, sg * 0.036 * np.sin(th), -0.0385 * np.cos(th)], 1)
        ring[0] = LE[-1]; ring[-1] = rear
        tipedge = np.concatenate([ring, tipc[1:]])
        dl_ = tipedge - G[:, -1]
        k = sstep(uq, 0.55, 1.0) ** 1.3
        G = G + dl_[:, None] * k[None, :, None]
        A['RT' if top else 'RB'] = G
    out = {'BT': B['BT'], 'BB': B['BB'], 'RT': A['RT'], 'RB': A['RB']}
    # side line of the centre panel is the master for the wing root
    for n, b in (('RT', 'BT'), ('RB', 'BB')):
        dl_ = out[b][:NK + 1, NX] - out[n][:, 0]
        out[n] = out[n] + dl_[:, None] * (np.clip(1 - uq * 3, 0, 1) ** 2)[None, :, None]
    M = np.array([-1, 1, 1.0])
    out['LT'] = out['RT'] * M; out['LB'] = out['RB'] * M
    return out


def grip_bar(P, side='R'):
    """Gripper bar held in the closed hand: start (thumb side) and end (aft), root space."""
    d, n, w = rig.hand_axes(side)
    R = P.R[f'hand_{side}']; h = P.J[f'hand_{side}']
    pc = 0.5 * (P.J[f'index1_{side}'] + P.J[f'pinky1_{side}'])
    c = pc - R @ n * 0.036 + R @ d * 0.004        # under the knuckles, inside the curled fingers
    ax = -(R @ w)                                  # from index to little finger = aft
    ax = rig.norm(ax + np.array([0, 0, 0.25]))
    return c - ax * 0.058, c + ax * 0.235


# ------------------------------------------------------------------------------------------------- topology
def index_maps(k=1):
    """Global ids per grid at refinement k, welded along the seams."""
    nz, nk, nx, nu, cx, ring = NZ * k, NK * k, NX * k, NU * k, CX * k, RING * k
    shp = {'BT': (nz + 1, nx + 1), 'BB': (nz + 1, nx + 1)}
    for g in ('RT', 'RB', 'LT', 'LB'): shp[g] = (nk + 1, nu + 1)
    I, o = {}, 0
    for g, s in shp.items():
        I[g] = np.arange(o, o + s[0] * s[1]).reshape(s); o += s[0] * s[1]
    pairs = []
    def weld(a, b): pairs.append(np.stack([np.ravel(a), np.ravel(b)], 1))
    for S, col in (('R', nx), ('L', 0)):
        weld(I[S + 'T'][:, 0], I['BT'][:nk + 1, col]); weld(I[S + 'B'][:, 0], I['BB'][:nk + 1, col])
        weld(I[S + 'T'][0], I[S + 'B'][0]); weld(I[S + 'T'][-1], I[S + 'B'][-1])
        weld(I[S + 'T'][ring:, -1], I[S + 'B'][ring:, -1])
        weld(I['BT'][nk:, col], I['BB'][nk:, col])
    n0, n1 = 2 * cx, 5 * cx
    weld(I['BT'][0, :n0 + 1], I['BB'][0, :n0 + 1]); weld(I['BT'][0, n1:], I['BB'][0, n1:])
    weld(I['BT'][-1, cx:nx - cx + 1], I['BB'][-1, cx:nx - cx + 1])
    pr = np.concatenate(pairs)
    n, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(o, o)), directed=False)
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first)); gid = order[inv]
    return {g: gid[v] for g, v in I.items()}, n


def gather(grids, I, n):
    X = np.zeros((n, 3)); c = np.zeros(n)
    for g in grids:
        np.add.at(X, I[g].ravel(), grids[g].reshape(-1, 3)); np.add.at(c, I[g].ravel(), 1)
    return X / c[:, None]


def refine(grids, k):
    """Smooth subdivision of every grid by k (cubic spline through the coarse vertices)."""
    if k == 1: return {g: v.copy() for g, v in grids.items()}
    o = {}
    for g, v in grids.items():
        R, C = v.shape[:2]
        a = CubicSpline(np.arange(R), v, axis=0)(np.arange((R - 1) * k + 1) / k)
        o[g] = CubicSpline(np.arange(C), a, axis=1)(np.arange((C - 1) * k + 1) / k)
    return o


def faces(I, names=('BT', 'BB', 'RT', 'RB', 'LT', 'LB')):
    """Outward facing quads and the grid number per quad."""
    F, T = [], []
    for t, g in enumerate(names):
        i = I[g]
        q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        flip = (g[1] == 'B') ^ (g[0] == 'L')
        F.append(q[:, ::-1] if flip else q); T.append(np.full(len(q), t))
    return np.concatenate(F), np.concatenate(T)


SGN = {'BT': -1, 'BB': 1, 'RT': -1, 'RB': 1, 'LT': 1, 'LB': -1}   # makes the grid normal point outwards


def smooth_pattern(grids, body, iters=60, ease=0.014):
    """Relax the design surface so the pattern has no kinks, outlines stay fixed."""
    I, n = index_maps(1); X = gather(grids, I, n)
    e = []
    for g, i in I.items():
        e += [np.stack([i[1:].ravel(), i[:-1].ravel()], 1), np.stack([i[:, 1:].ravel(), i[:, :-1].ravel()], 1)]
    e = np.concatenate(e)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = ((A + A.T) > 0).astype(float).tocsr()
    D = sp.diags(1 / np.asarray(A.sum(1)).ravel())
    fix = np.zeros(n, bool)
    for g, i in I.items():
        if g[0] == 'B': fix[i[0]] = True; fix[i[-1]] = True; fix[i[NK:, 0]] = True; fix[i[NK:, -1]] = True
        else: fix[i[0]] = True; fix[i[-1]] = True; fix[i[:, -1]] = True
    L = D @ A
    for it in range(iters):
        Y = X + 0.6 * (L @ X - X)
        Y[fix] = X[fix]
        if it % 5 == 4 or it == iters - 1:
            d, gr = cloth.sample_field(body.field['vol'], body.field['lo'], body.field['h'], Y.astype(np.float32))
            m = np.clip(ease - d, 0, 0.02) * ~fix
            Y += gr * m[:, None]
        X = Y
    return {g: X[i] for g, i in I.items()}
