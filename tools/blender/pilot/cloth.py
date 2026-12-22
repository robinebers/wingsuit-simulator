"""Cloth solver for the wingsuit and the parachute (numba, position based with small steps).

Fabric is a set of structured quad grids whose rows/columns follow warp and weft. Grids share welded vertices through
global index maps, so every grid can be solved row-parallel without colouring conflicts.
Constraints: warp/weft stretch (stiff), bias shear (soft), bending (weak), ribs between skins (tension only),
body collision against a sampled distance field with friction, pins, and per-face pressure.
"""
import os
import numpy as np
import numba
from numba import njit, prange, set_num_threads
# OpenMP has far less overhead per parallel loop than the default layer. It needs libomp on the library path:
# DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib
if 'libomp' in os.environ.get('DYLD_FALLBACK_LIBRARY_PATH', ''): numba.config.THREADING_LAYER = 'omp'
from scipy.spatial import cKDTree
from scipy import ndimage

set_num_threads(min(3, numba.config.NUMBA_NUM_THREADS))
F = np.float32


# ----------------------------------------------------------------------------------------------- distance field
def body_field(v, f, lo, hi, h, band=0.09, mask=None):
    """Signed distance volume around a posed quad mesh. mask: vertices to keep (e.g. without head and hands)."""
    v = v.astype(np.float64)
    q = v[f]
    fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    vn = np.zeros_like(v)
    for k in range(4): np.add.at(vn, f[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-12
    fnn = fn / (np.linalg.norm(fn, axis=1)[:, None] + 1e-12)
    if mask is not None:
        fm = mask[f].all(1)
        P = np.concatenate([v[mask], q[fm].mean(1)]); N = np.concatenate([vn[mask], fnn[fm]])
    else:
        P = np.concatenate([v, q.mean(1)]); N = np.concatenate([vn, fnn])
    n = np.ceil((np.asarray(hi) - lo) / h).astype(int) + 1
    ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]
    g = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    d, i = cKDTree(P).query(g, k=4, distance_upper_bound=band, workers=3)
    hit = np.isfinite(d[:, 0])
    out = np.full(len(g), band, F)
    dh, ih = d[hit], np.minimum(i[hit], len(P) - 1)
    w = np.where(np.isfinite(dh), 1.0 / (dh ** 2 + 1e-6), 0.0); w /= w.sum(1)[:, None]
    pl = ((g[hit][:, None, :] - P[ih]) * N[ih]).sum(-1)
    s = (pl * w).sum(1)
    # near the surface the plane distance is smoother, further out the euclidean one is right
    e = np.sign(s) * dh[:, 0]; k = np.clip((dh[:, 0] - 0.012) / 0.02, 0, 1)
    out[hit] = s * (1 - k) + e * k
    vol = out.reshape(n); far = ~hit.reshape(n)
    lab, _ = ndimage.label(far)
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                     lab[..., 0].ravel(), lab[..., -1].ravel()]))
    inside = far & ~np.isin(lab, edge)
    vol[inside] = -band
    vol = ndimage.gaussian_filter(vol, 0.7).astype(F)
    return dict(vol=vol, lo=np.asarray(lo, F), h=F(h))


@njit(fastmath=True, inline='always')
def _samp(vol, lo, h, x, y, z):
    fx = (x - lo[0]) / h; fy = (y - lo[1]) / h; fz = (z - lo[2]) / h
    i = int(np.floor(fx)); j = int(np.floor(fy)); k = int(np.floor(fz))
    nx, ny, nz = vol.shape
    if i < 0 or j < 0 or k < 0 or i >= nx - 1 or j >= ny - 1 or k >= nz - 1:
        return F(1.0), F(0), F(0), F(0)
    a = fx - i; b = fy - j; c = fz - k
    c000 = vol[i, j, k]; c100 = vol[i + 1, j, k]; c010 = vol[i, j + 1, k]; c110 = vol[i + 1, j + 1, k]
    c001 = vol[i, j, k + 1]; c101 = vol[i + 1, j, k + 1]; c011 = vol[i, j + 1, k + 1]; c111 = vol[i + 1, j + 1, k + 1]
    x00 = c000 + a * (c100 - c000); x10 = c010 + a * (c110 - c010)
    x01 = c001 + a * (c101 - c001); x11 = c011 + a * (c111 - c011)
    y0 = x00 + b * (x10 - x00); y1 = x01 + b * (x11 - x01)
    d = y0 + c * (y1 - y0)
    gz = y1 - y0
    gy = (x10 - x00) * (1 - c) + (x11 - x01) * c
    gx = ((c100 - c000) * (1 - b) + (c110 - c010) * b) * (1 - c) + ((c101 - c001) * (1 - b) + (c111 - c011) * b) * c
    return d, gx, gy, gz


@njit(parallel=True, fastmath=True, cache=True)
def sample_field(vol, lo, h, X):
    n = len(X); d = np.empty(n, np.float32); g = np.empty((n, 3), np.float32)
    for q in prange(n):
        dd, a, b, c = _samp(vol, lo, h, X[q, 0], X[q, 1], X[q, 2])
        l = np.sqrt(a * a + b * b + c * c) + F(1e-12)
        d[q] = dd; g[q, 0] = a / l; g[q, 1] = b / l; g[q, 2] = c / l
    return d, g


# ------------------------------------------------------------------------------------------------ constraints
@njit(fastmath=True, inline='always')
def _edge(X, W, a, b, L, ks, kc):
    dx = X[b, 0] - X[a, 0]; dy = X[b, 1] - X[a, 1]; dz = X[b, 2] - X[a, 2]
    l = np.sqrt(dx * dx + dy * dy + dz * dz) + F(1e-9)
    w = W[a] + W[b]
    if w <= F(0): return
    k = ks if l > L else kc
    s = k * (l - L) / (l * w)
    sa = s * W[a]; sb = s * W[b]
    X[a, 0] += sa * dx; X[a, 1] += sa * dy; X[a, 2] += sa * dz
    X[b, 0] -= sb * dx; X[b, 1] -= sb * dy; X[b, 2] -= sb * dz


@njit(parallel=True, fastmath=True, cache=True)
def solve_grid(X, W, I, Lr, Lc, Da, Db, Br, Bc, k_st, k_co, k_sh, k_be, rev):
    """I: (R,C) global ids. Lr: rows j->j+1, Lc: cols i->i+1, Da/Db diagonals, Br/Bc bending over two cells.
    k_sh, k_be are per-row-pair arrays so panels can have different fabric."""
    R, C = I.shape
    # bending (only resists folding, i.e. compression over two cells)
    for col in range(2):
        for q in prange((R - 2 + 3) // 4 + 1):
            for o in range(2):
                r = q * 4 + col * 2 + o
                if r + 2 >= R: continue
                for c in range(C): _edge(X, W, I[r, c], I[r + 2, c], Br[r, c], F(0), k_be[r, c])
    for r in prange(R):
        for o in range(2):
            for c in range(o, C - 2, 2): _edge(X, W, I[r, c], I[r, c + 2], Bc[r, c], F(0), k_be[r, c])
    # bias
    for col in range(2):
        for q in prange((R - 1 - col + 1) // 2):
            r = q * 2 + col
            for c in range(C - 1):
                _edge(X, W, I[r, c], I[r + 1, c + 1], Da[r, c], k_sh[r, c], k_sh[r, c] * F(0.5))
                _edge(X, W, I[r, c + 1], I[r + 1, c], Db[r, c], k_sh[r, c], k_sh[r, c] * F(0.5))
    # warp and weft
    for r in prange(R):
        if rev:
            for c in range(C - 2, -1, -1): _edge(X, W, I[r, c], I[r, c + 1], Lc[r, c], k_st, k_co)
        else:
            for c in range(C - 1): _edge(X, W, I[r, c], I[r, c + 1], Lc[r, c], k_st, k_co)
    for col in range(2):
        for q in prange((R - 1 - col + 1) // 2):
            r = q * 2 + col
            for c in range(C): _edge(X, W, I[r, c], I[r + 1, c], Lr[r, c], k_st, k_co)


@njit(fastmath=True, cache=True)
def solve_links(X, W, A, B, L, k, kc):
    """Tension-only (kc = 0) or two-sided distance links, sequential."""
    for q in range(len(A)):
        _edge(X, W, A[q], B[q], L[q], k[q], kc)


@njit(parallel=True, fastmath=True, cache=True)
def collide(X, X0, W, vol, lo, h, ease, mu):
    n = len(X)
    for q in prange(n):
        if W[q] == F(0): continue
        d, a, b, c = _samp(vol, lo, h, X[q, 0], X[q, 1], X[q, 2])
        e = ease[q]
        if d < e:
            l = np.sqrt(a * a + b * b + c * c) + F(1e-9)
            a /= l; b /= l; c /= l
            m = min(e - d, F(0.012))
            X[q, 0] += a * m; X[q, 1] += b * m; X[q, 2] += c * m
            tx = X[q, 0] - X0[q, 0]; ty = X[q, 1] - X0[q, 1]; tz = X[q, 2] - X0[q, 2]
            dn = tx * a + ty * b + tz * c
            tx -= dn * a; ty -= dn * b; tz -= dn * c
            X[q, 0] -= mu * tx; X[q, 1] -= mu * ty; X[q, 2] -= mu * tz


@njit(parallel=True, fastmath=True, cache=True)
def pressure(X, Fo, I, sgn, p):
    """Add per-vertex pressure force of one grid. p: (R-1,C-1) pressure per quad (already scaled)."""
    R, C = I.shape
    for col in range(2):
        for q in prange((R - 1 - col + 1) // 2):
            r = q * 2 + col
            for c in range(C - 1):
                a = I[r, c]; b = I[r, c + 1]; e = I[r + 1, c + 1]; d = I[r + 1, c]
                ux = X[e, 0] - X[a, 0]; uy = X[e, 1] - X[a, 1]; uz = X[e, 2] - X[a, 2]
                vx = X[d, 0] - X[b, 0]; vy = X[d, 1] - X[b, 1]; vz = X[d, 2] - X[b, 2]
                s = sgn * p[r, c] * F(0.125)
                nx = (uy * vz - uz * vy) * s; ny = (uz * vx - ux * vz) * s; nz = (ux * vy - uy * vx) * s
                for g in (a, b, e, d):
                    Fo[g, 0] += nx; Fo[g, 1] += ny; Fo[g, 2] += nz


@njit(parallel=True, fastmath=True, cache=True)
def integrate(X, Xp, X0, Fo, W, g, damp, vmax):
    n = len(X); m = 0.0
    for q in prange(n):
        if W[q] == F(0):
            for k in range(3): X0[q, k] = X[q, k]; Xp[q, k] = X[q, k]
            continue
        s = F(0)
        for k in range(3):
            d = (X[q, k] - Xp[q, k]) * damp + (Fo[q, k] + g[k]) * W[q]
            Fo[q, k] = d; s += d * d
        l = np.sqrt(s); f = F(1) if l < vmax else vmax / l
        for k in range(3):
            Xp[q, k] = X[q, k]
            X[q, k] += Fo[q, k] * f
            X0[q, k] = Xp[q, k]


@njit(parallel=True, fastmath=True, cache=True)
def clamp_top(X, W, ids, ymax):
    for q in prange(len(ids)):
        i = ids[q]
        if W[i] > F(0) and X[i, 1] > ymax[q]: X[i, 1] = ymax[q]


@njit(parallel=True, fastmath=True, cache=True)
def separate(X, W, A, B, N, gap):
    """Keep two skins apart: (X[A]-X[B]).N >= gap."""
    for q in prange(len(A)):
        a = A[q]; b = B[q]
        if a == b: continue
        d = (X[a, 0] - X[b, 0]) * N[q, 0] + (X[a, 1] - X[b, 1]) * N[q, 1] + (X[a, 2] - X[b, 2]) * N[q, 2]
        if d < gap[q]:
            w = W[a] + W[b]
            if w <= F(0): continue
            s = (gap[q] - d) / w * F(0.5)
            for k in range(3):
                X[a, k] += s * W[a] * N[q, k]; X[b, k] -= s * W[b] * N[q, k]


@njit(fastmath=True, cache=True)
def repel(X, W, A, B, dmin, k):
    """Self-collision: vertices of different cloth layers keep their distance."""
    d2 = dmin * dmin
    for q in range(len(A)):
        a = A[q]; b = B[q]; dx = X[a, 0] - X[b, 0]; dy = X[a, 1] - X[b, 1]; dz = X[a, 2] - X[b, 2]; r = dx * dx + dy * dy + dz * dz
        if r >= d2 or r < F(1e-12): continue
        w = W[a] + W[b]
        if w <= F(0): continue
        r = np.sqrt(r); s = k * (dmin - r) / (r * w); X[a, 0] += s * W[a] * dx; X[a, 1] += s * W[a] * dy; X[a, 2] += s * W[a] * dz; X[b, 0] -= s * W[b] * dx; X[b, 1] -= s * W[b] * dy; X[b, 2] -= s * W[b] * dz


class Grid:
    """One fabric panel grid: positions of the pattern (rest shape) give the rest lengths."""

    def __init__(self, name, ids, rest, sgn, scale_r=1.0, scale_c=1.0, shear=0.12, bend=0.05):
        self.name, self.I, self.sgn = name, ids.astype(np.int32), F(sgn)
        P = rest.astype(np.float64)
        ln = lambda a: np.sqrt((a ** 2).sum(-1))
        R, C = ids.shape
        sr = np.broadcast_to(scale_r, (R - 1, C)); sc = np.broadcast_to(scale_c, (R, C - 1))
        self.Lr = (ln(P[1:] - P[:-1]) * sr).astype(F)
        self.Lc = (ln(P[:, 1:] - P[:, :-1]) * sc).astype(F)
        # diagonals follow the stretched warp/weft so ballooning cloth stays shear free
        d1 = ln(P[1:, 1:] - P[:-1, :-1]); d2 = ln(P[1:, :-1] - P[:-1, 1:])
        r0 = ln(P[1:] - P[:-1]); c0 = ln(P[:, 1:] - P[:, :-1])
        q0 = (r0[:, 1:] ** 2 + r0[:, :-1] ** 2 + c0[1:] ** 2 + c0[:-1] ** 2)
        q1 = (self.Lr[:, 1:] ** 2 + self.Lr[:, :-1] ** 2 + self.Lc[1:] ** 2 + self.Lc[:-1] ** 2)
        k = np.sqrt(q1 / q0)
        self.Da = (d1 * k).astype(F); self.Db = (d2 * k).astype(F)
        self.Br = (self.Lr[1:] + self.Lr[:-1]).astype(F); self.Bc = (self.Lc[:, 1:] + self.Lc[:, :-1]).astype(F)
        self.sh = np.ascontiguousarray(np.broadcast_to(np.asarray(shear, F), (R, C)).astype(F))
        self.be = np.ascontiguousarray(np.broadcast_to(np.asarray(bend, F), (R, C)).astype(F))


class Sim:
    def __init__(self, X, grids, field, ease, pins=None, k_st=1.0, k_co=0.9):
        self.X = np.ascontiguousarray(X.astype(F)); self.Xp = self.X.copy(); self.X0 = self.X.copy()
        self.W = np.ones(len(X), F)
        if pins is not None: self.W[pins] = 0
        self.grids, self.field = grids, field
        self.ease = np.broadcast_to(np.asarray(ease, F), (len(X),)).astype(F).copy()
        self.k_st, self.k_co = F(k_st), F(k_co)
        self.links = []      # (A,B,L,k,kc)
        self.clamps = []     # (ids, ymax)
        self.seps = []       # (A,B,N,gap)
        self.mu = F(0.5)
        self.hold = None; self.anchor = None; self.hold_n = None
        self.thick = 0.0          # > 0: self-collision distance in metres, needs self.rest
        self._pairs = None; self._age = 0

    def run(self, steps, press, grav=(0, 0, 0), damp=0.985, iters=1, vmax=0.004, wind=None, report=0, ramp=0):
        """press: dict grid name -> (R-1,C-1) array: displacement per step^2 and mean vertex area (metres)."""
        g = np.asarray(grav, F)
        Fo = np.zeros_like(self.X)
        n = len(self.X); set_num_threads(min(int(os.environ.get('CLOTH_THREADS', 5)), 1 if n < 40000 else 3 if n < 200000 else 5))
        fd = self.field
        for s in range(steps):
            Fo[:] = 0
            r = min(1.0, (s + 1) / ramp) if ramp else 1.0
            for G in self.grids:
                p = press.get(G.name)
                if p is not None: pressure(self.X, Fo, G.I, G.sgn, (p * r).astype(F) if ramp and s < ramp else p)
            if wind is not None: wind(self, Fo, s)
            integrate(self.X, self.Xp, self.X0, Fo, self.W, g, F(damp), F(vmax))
            if self.thick > 0:
                if self._pairs is None or self._age >= 8:
                    p = cKDTree(self.X).query_pairs(self.thick * 1.45, output_type='ndarray'); r = np.linalg.norm(self.rest[p[:, 0]] - self.rest[p[:, 1]], axis=1); p = p[r > 2.1 * self.thick].astype(np.int32)
                    self._pairs = (np.ascontiguousarray(p[:, 0]), np.ascontiguousarray(p[:, 1])); self._age = 0
                self._age += 1
            for it in range(iters):
                for A, B, L, k, kc in self.links: solve_links(self.X, self.W, A, B, L, k, F(kc))
                for G in (self.grids if (s + it) % 2 == 0 else self.grids[::-1]):
                    solve_grid(self.X, self.W, G.I, G.Lr, G.Lc, G.Da, G.Db, G.Br, G.Bc, self.k_st, self.k_co, G.sh, G.be,
                               (s + it) % 2 == 1)
                for A, B, N, gap in self.seps: separate(self.X, self.W, A, B, N, gap)
                if self.thick > 0: repel(self.X, self.W, self._pairs[0], self._pairs[1], F(self.thick), F(.5))
                for ids, ym in self.clamps: clamp_top(self.X, self.W, ids, ym)
                if self.hold is not None:
                    i, sg, lim = self.hold
                    N = self.hold_n
                    d = ((self.X[i] - self.anchor) * N).sum(1) - lim
                    self.X[i] -= (N * (np.maximum(d, 0) * 0.6 * (self.W[i] > 0))[:, None]).astype(F)
                if fd is not None:
                    collide(self.X, self.X0, self.W, fd['vol'], fd['lo'], fd['h'], self.ease, self.mu)
            if report and (s % report == report - 1 or s == steps - 1):
                mv = np.abs(self.X - self.Xp).max()
                st = []
                for G in self.grids:
                    P = self.X[G.I]; l = np.sqrt(((P[1:] - P[:-1]) ** 2).sum(-1)) / G.Lr
                    st.append(np.percentile(l, 98) - 1)
                print(f'  step {s + 1}: max move {mv * 1000:.3f} mm, warp strain p98 {max(st) * 100:.2f}%', flush=True)
        return self.X
