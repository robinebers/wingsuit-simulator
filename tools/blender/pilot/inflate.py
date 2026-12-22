"""Inflate the wingsuit pattern over a posed body, coarse to fine."""
import time
import numpy as np
import rig, cloth, suit
from suit import NZ, NK, NX, NU, CX, CU, NOSE, RING, sstep

F = np.float32
RIB_B = [2, 3, 4, 5]        # centre ribs (cell borders)
RIB_B0 = 50                 # first rib row behind the buttocks
RIB_A = [1, 2, 3, 4]


def cell_scale(k, n_cells, w, rows, g):
    """Spanwise ballooning: extra fabric per cell, g(row) in 0..1, w = extra width."""
    c = n_cells * w * k
    e = np.broadcast_to(np.asarray(g)[:, None], (rows * k + 1, c))
    return e


def rowf(k, rows, xs, ys):
    return np.interp(np.arange(rows * k + 1) / k, xs, ys)


def build(pat, k, field, balloon=0.105, slack=0.010, seed=1, fabric=1.0, pinned=True):
    """pat: pattern grids at k=1. Returns Sim at refinement k with X at the pattern shape."""
    g = suit.refine(pat, k); I, n = suit.index_maps(k)
    X = suit.gather(g, I, n)
    rng = np.random.default_rng(seed)
    grids = []
    # stiffness per level: bending must fade with resolution so wrinkles can form at a physical size
    be = {1: 0.10, 2: 0.07, 4: 0.045, 8: 0.03}[k] * fabric
    sh = {1: 0.16, 2: 0.13, 4: 0.10, 8: 0.08}[k]
    gB = rowf(k, NZ, [0, 14, 34, 46, 60, 100, 108, 112], [0.0, 0.25, 0.38, 0.55, 1.0, 1.0, 0.75, 0.55])
    colB = np.repeat([0.0, 0.9, 1, 1, 1, 0.9, 0.0], CX * k)
    gA = rowf(k, NK, [0, 9, 18, 30, 66, 76, 80], [0.0, 0.06, 0.55, 1.0, 1.0, 0.8, 0.6])
    colA = np.repeat([0.75, 1.0, 1.0, 0.95, 0.8], CU * k)
    hemB = rowf(k, NZ, [0, 107, 110, 112], [0, 0, 0.3, 1.0]); hemA = rowf(k, NK, [0, 75, 78, 80], [0, 0, 0.3, 1.0])
    for name, i in I.items():
        if name[0] == 'B':
            sc = 1 + balloon * gB[:, None] * colB[None]
            sc = sc - 0.030 * hemB[:, None]
            w = CX * k                                                    # lower legs are cut close to the calf
            tight = rowf(k, NZ, [0, 66, 80, 112], [0, 0, 0.035, 0.035])[:, None]
            sc[:, :w] -= tight; sc[:, -w:] -= tight
            sr = np.full((NZ * k, NX * k + 1), 1 + slack)
            sr[:, :w] -= tight[1:] * 0.5; sr[:, -w:] -= tight[1:] * 0.5
        else:
            sc = 1 + balloon * gA[:, None] * colA[None]
            sc = sc - 0.030 * hemA[:, None]
            sr = np.full((NK * k, NU * k + 1), 1 + slack)
            lead = rowf(k, NK, [0, 12, 18], [1, 1, 0])[1:, None]
            sr = sr - lead * slack * 0.7
            if name[0] == 'L': pass
        # slow random variation of the cut, real suits are not perfect
        nz = rng.normal(size=(sc.shape[0] // (6 * k) + 3, sc.shape[1] // (4 * k) + 3))
        from scipy.ndimage import zoom
        z = zoom(nz, (sc.shape[0] / nz.shape[0], sc.shape[1] / nz.shape[1]), order=3)[:sc.shape[0], :sc.shape[1]]
        z = np.pad(z, ((0, sc.shape[0] - z.shape[0]), (0, sc.shape[1] - z.shape[1])), mode='edge')
        sc = sc + 0.008 * z
        stiff = np.ones(i.shape)
        if name[0] == 'B': stiff += 5 * np.broadcast_to(hemB[:, None], i.shape)
        else:
            stiff += 5 * np.broadcast_to(hemA[:, None], i.shape)
            stiff += 3.0 * np.broadcast_to(rowf(k, NK, [0, 12, 17], [1, 1, 0])[:, None], i.shape)   # foam-lined leading edge
        grids.append(cloth.Grid(name, i, g[name], suit.SGN[name], sr, sc, np.minimum(sh * stiff ** 0.5, 0.6), np.minimum(be * stiff, 0.6)))
    pins = np.zeros(n, bool)
    if pinned:
        for t in 'TB':
            b = I['B' + t]; n0, n1 = 2 * CX * k, 5 * CX * k
            pins[b[0, n0:n1 + 1]] = True
            pins[b[-1, :CX * k + 1]] = True; pins[b[-1, -CX * k - 1:]] = True
            for s in 'RL':
                a = I[s + t]
                pins[a[:RING * k + 1, -1]] = True
                pins[a[(RING + 14) * k:, -1]] = True          # sewn onto the gripper bar
    S = cloth.Sim(X, grids, field, 0.012, pins)
    # ribs: tension-only webs between the skins
    A, B, L, K = [], [], [], []
    def rib(it, ib, r0, r1, pt, pb):
        rows = np.arange(r0 * k, r1 * k)
        for o, w in ((0, 0.9), (3 * k, 0.5), (-3 * k, 0.5)):
            r2 = rows + o; m = (r2 >= r0 * k) & (r2 < r1 * k)
            a, b = it[rows[m]], ib[r2[m]]
            d = np.linalg.norm(pt[rows[m]] - pb[r2[m]], axis=1)
            A.append(a); B.append(b); L.append(d * (0.96 if o == 0 else 1.0)); K.append(np.full(len(a), w))
    for c in RIB_B:
        rib(I['BT'][:, c * CX * k], I['BB'][:, c * CX * k], RIB_B0, NZ, g['BT'][:, c * CX * k], g['BB'][:, c * CX * k])
    for s in 'RL':
        for c, r0 in zip(RIB_A, (17, 17, 18, 20)):
            rib(I[s + 'T'][:, c * CU * k], I[s + 'B'][:, c * CU * k], r0, NK, g[s + 'T'][:, c * CU * k], g[s + 'B'][:, c * CU * k])
    A, B, L, K = [np.concatenate(q) for q in (A, B, L, K)]
    o = rng.permutation(len(A))
    S.links.append((A[o].astype(np.int32), B[o].astype(np.int32), L[o].astype(F), K[o].astype(F), 0.0))
    bar = [[], [], []]
    for s in 'RL':
        e = I[s + 'T'][(RING + 14) * k:, -1]; m = len(e); q = X[e]
        for a in range(0, m, max(1, k)):
            for b in (a + 6 * k, a + 14 * k, a + 30 * k, m - 1, 0):
                if 0 <= b < m and b != a: bar[0].append(e[a]); bar[1].append(e[b]); bar[2].append(np.linalg.norm(q[a] - q[b]))
    S.links.append((np.array(bar[0], np.int32), np.array(bar[1], np.int32), np.array(bar[2], F), np.full(len(bar[0]), .5, F), .5))
    S.I, S.n, S.k, S.rest = I, n, k, X
    hold_seams(S)
    return S


def hold_seams(S):
    """Seams stitched to the inner liner: over the lower back (rib columns) and along both legs. The skin may rise only a
    little above the pattern there. Implemented as one-sided limits along the outward direction."""
    k, I = S.k, S.I
    ids, lim = [], []
    for t, sg in (('T', 1), ('B', -1)):
        b = I['B' + t]
        up = np.interp(np.arange(NZ * k + 1) / k, [0, 34, 50, 58, 112], [0.004, 0.006, 0.010, 0.012, 0.012])
        j0 = 30 if t == 'T' else 9                                        # in front the main lift webs hold the suit to the body
        for c, r0, r1 in [(c, 30, RIB_B0) for c in RIB_B] + [(1, j0, 108), (6, j0, 108)]:
            rows = np.arange(r0 * k, r1 * k + 1)
            ids.append(np.stack([b[rows, c * CX * k], np.full(len(rows), sg)], 1)); lim.append(up[rows])
    ids = np.concatenate(ids); lim = np.concatenate(lim)
    S.hold = (ids[:, 0].astype(np.int64), ids[:, 1].astype(np.float32), lim.astype(np.float32))
    S.anchor = S.rest[ids[:, 0]].astype(np.float32)
    S.hold_n = np.stack([0 * lim, ids[:, 1], 0 * lim], 1).astype(np.float32)


def container_clamp(S, pat, ztop=-0.505, zbot=-0.055, half=0.150):
    """The pack presses the back panel flat."""
    b = S.I['BT']; r = S.rest[b]
    m = (np.abs(r[..., 0]) < half) & (r[..., 2] > ztop) & (r[..., 2] < zbot) & (r[..., 1] > 0)
    ids = np.unique(b[m]); S.clamps.append((ids.astype(np.int32), (S.rest[ids, 1] + 0.003).astype(F)))


def pressures(S, top, bot, c):
    """Uniform pressure per skin, faded near openings. c = displacement per step^2 of a mean vertex."""
    out = {}
    for G in S.grids:
        P = S.rest[G.I]
        ar = 0.5 * np.linalg.norm(np.cross(P[1:, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, 1:]), axis=-1)
        S.mean_area = getattr(S, 'mean_area', ar.mean())
        p = np.full(ar.shape, (top if G.name[1] == 'T' else bot) * c / S.mean_area)
        if G.name[0] == 'B':
            k = S.k; w = CX * k
            leg = np.interp((np.arange(NZ * k) + .5) / k, [0, 40, 66, 82, 112], [1, 1, 0.7, 0.35, 0.3])[:, None]
            p[:, :w] *= leg; p[:, -w:] *= leg
        out[G.name] = np.ascontiguousarray(p.astype(F))
    return out


LEVELS = {1: (900, 5.0e-6), 2: (1000, 1.3e-6), 4: (1100, 3.6e-7), 8: (700, 1.0e-7)}


def prolong(S, X1, k0, k1):
    """Carry a solved level to the next one."""
    I0, n0 = suit.index_maps(k0); m = k1 // k0
    g = suit.refine({q: X1[i] for q, i in I0.items()}, m)
    return suit.gather(g, S.I, S.n)


def inflate(pat, field, levels=(1, 2, 4), top=1.0, bot=0.5, grav=0.0, start=None, clamp=True, verbose=True, log='', **kw):
    X, kp = start, 1
    for q, k in enumerate(levels):
        t0 = time.time()
        S = build(pat, k, field, **kw)
        if clamp: container_clamp(S, pat)
        if X is not None:
            Y = prolong(S, X, kp, k) if k != kp else X
            pin = S.W == 0
            Y[pin] = S.rest[pin] if start is None else Y[pin]
            rng = np.random.default_rng(7 + k); Y = Y + rng.normal(size=Y.shape) * 1.2e-4 * (S.W[:, None] > 0) / k ** 0.5
            S.X[:] = Y; S.Xp[:] = Y
        n, c = LEVELS[k]
        p = pressures(S, top, bot, c)
        S.run(n, p, grav=(0, -grav * c, 0), iters=2, damp=0.985, vmax=0.0015, report=n if verbose else 0, ramp=100 if q == 0 else 0)
        S.run(n // 4, p, grav=(0, -grav * c, 0), iters=2, damp=0.92, vmax=0.0008, report=0)
        X, kp = S.X.astype(float).copy(), k
        if verbose: print(f'{log} level {k}: {S.n} verts, {time.time() - t0:.1f} s', flush=True)
    return X, S
