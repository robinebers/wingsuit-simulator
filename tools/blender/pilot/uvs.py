"""Flatten the suit skins into two UV islands (top, bottom) like sewing patterns, and pack them into one square atlas."""
import numpy as np
import suit, cloth
from suit import NZ, NK, NX, NU, CX, NOSE

F = np.float32
SHEETS = {'T': ('BT', 'RT', 'LT'), 'B': ('BB', 'RB', 'LB')}


def sheet_ids(t, k=1):
    """Ids of one skin only: the wing roots are welded to the centre panel, all outlines stay open."""
    nz, nk, nx, nu = NZ * k, NK * k, NX * k, NU * k
    b = np.arange((nz + 1) * (nx + 1)).reshape(nz + 1, nx + 1); o = b.size
    I = {'B' + t: b}
    for s, col in (('R', nx), ('L', 0)):
        a = np.zeros((nk + 1, nu + 1), int); a[:, 0] = b[:nk + 1, col]
        a[:, 1:] = o + np.arange((nk + 1) * nu).reshape(nk + 1, nu); o += (nk + 1) * nu
        I[s + t] = a
    return I, o


def flatten(P3, t, iters=2500):
    """P3: dict grid -> (R,C,3) shape whose lengths the flat pattern should have."""
    I, n = sheet_ids(t); X = np.zeros((n, 3))
    ln = lambda d: np.linalg.norm(d, axis=-1)
    for g in SHEETS[t]:
        p = P3[g]; x, z = p[..., 0].copy(), p[..., 2].copy()
        d = ln(p[1:] - p[:-1])
        for r in range(NOSE - 1, -1, -1): z[r] = z[r + 1] - d[r]           # unroll the leading edge
        if g[0] == 'B':
            c = ln(p[:, 1:] - p[:, :-1])
            for i in range(6 * CX, NX): x[:, i + 1] = np.maximum(x[:, i + 1], x[:, i] + c[:, i] * 0.98)
            for i in range(CX, 0, -1): x[:, i - 1] = np.minimum(x[:, i - 1], x[:, i] - c[:, i - 1] * 0.98)
        else:
            sx = 1 if g[0] == 'R' else -1
            x += sx * 0.04
        X[I[g].ravel()] = np.stack([x, z, 0 * x], -1).reshape(-1, 3)
    grids = [cloth.Grid(g, I[g], P3[g], 1, shear=0.5, bend=0.02) for g in SHEETS[t]]
    S = cloth.Sim(X, grids, None, 0, None, k_st=0.6, k_co=0.6)
    zero = np.zeros_like(S.X)
    for q in range(iters):
        S.X[:, 2] = 0
        for G in grids if q % 2 else grids[::-1]:
            cloth.solve_grid(S.X, S.W, G.I, G.Lr, G.Lc, G.Da, G.Db, G.Br, G.Bc, F(.6), F(.6), G.sh, G.be, q % 2 == 1)
    uv = S.X[:, :2].astype(float)
    st = [ln(np.diff(uv[I[g]], axis=0)) / G.Lr for g, G in zip(SHEETS[t], grids)] + [ln(np.diff(uv[I[g]], axis=1)) / G.Lc for g, G in zip(SHEETS[t], grids)]
    st = np.concatenate([s.ravel() for s in st])
    print(f'flat {t}: length error p2 {np.percentile(st, 2) - 1:+.3f}, p98 {np.percentile(st, 98) - 1:+.3f}')
    ar = 0
    for g in SHEETS[t]:
        q = uv[I[g]]; a = q[1:, 1:] - q[:-1, :-1]; b = q[1:, :-1] - q[:-1, 1:]
        cr = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]; s = np.sign(np.median(cr))
        ar += (np.sign(cr) != s).sum()
    print('  flipped quads', ar)
    return {g: uv[I[g]] for g in SHEETS[t]}


def pack(U, size=4096, pad=10):
    """Top sheet as is, bottom sheet rotated by 180 degrees, slid together until they fit, common scale."""
    from skimage.draw import polygon
    def mask(sh, res, rot):
        q = [np.concatenate([u[:-1, :-1].reshape(-1, 1, 2), u[1:, :-1].reshape(-1, 1, 2), u[1:, 1:].reshape(-1, 1, 2), u[:-1, 1:].reshape(-1, 1, 2)], 1) for u in sh.values()]
        q = np.concatenate(q); lo = q.reshape(-1, 2).min(0); hi = q.reshape(-1, 2).max(0)
        if rot: q = hi + lo - q
        m = np.zeros(tuple(np.ceil((hi - lo)[::-1] / res).astype(int) + 1), bool)
        for p in q:
            r, c = polygon((p[:, 1] - lo[1]) / res, (p[:, 0] - lo[0]) / res, m.shape); m[r, c] = True
        return m, lo, hi
    from scipy.ndimage import binary_dilation
    res = 0.008
    A, la, ha = mask(U['T'], res, False); B, lb, hb = mask(U['B'], res, True)
    B2 = binary_dilation(np.pad(B, 1), iterations=1)[1:-1, 1:-1]
    best = None
    ay, ax = A.shape; by, bx = B.shape
    for dy in range(0, ay + 1, 2):
        for dx in range(-bx + 10, ax, 3):
            y0, y1 = max(0, dy), min(ay, dy + by); x0, x1 = max(0, dx), min(ax, dx + bx)
            W = max(ax, dx + bx) - min(0, dx); H = max(ay, dy + by)
            s = max(W, H)
            if best is not None and s >= best[0]: continue
            if y1 > y0 and x1 > x0 and (A[y0:y1, x0:x1] & B2[y0 - dy:y1 - dy, x0 - dx:x1 - dx]).any(): continue
            best = (s, dy, dx)
    s, dy, dx = best; W = s * res
    ppm = (size - 2 * pad) / (W + res)
    ox = -min(0, dx) * res
    out = {}
    for g, u in U['T'].items(): out[g] = (u - la + [ox, 0]) * ppm + pad
    for g, u in U['B'].items(): out[g] = (hb + lb - u - lb + [ox + dx * res, dy * res]) * ppm + pad
    print(f'atlas: {W:.2f} m square, {ppm:.0f} px/m = {1000 / ppm:.2f} mm/px, fill {(A.sum() + B.sum()) * res * res / W ** 2:.2f}')
    return out, ppm           # pixel coordinates (x right, y down)
