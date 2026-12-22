"""Shared numerics for the tree generator: noise-free helpers, tubes, the crown light volume and a small rasteriser.

Everything works in tree space: metres, y up, trunk base at the origin.
"""
import math
import numpy as np
from numba import njit, prange

D2R = math.pi / 180.0


# ---------------------------------------------------------------- small helpers
@njit(cache=True)
def interp1(t, xs, ys):
    if t <= xs[0]:
        return ys[0]
    n = xs.shape[0]
    for i in range(1, n):
        if t <= xs[i]:
            f = (t - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[n - 1]


@njit(cache=True)
def norm3(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + 1e-12
    return np.array([v[0] / l, v[1] / l, v[2] / l])


@njit(cache=True)
def cross3(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def smooth(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


# ---------------------------------------------------------------- tubes
def tube(points, radii, sides, close_tip=False):
    """Tube along a polyline. Returns vertices, outward normals, triangles and the axial parameter 0..1 per vertex."""
    P = np.asarray(points, np.float64)
    R = np.asarray(radii, np.float64)
    n = len(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.array([1.0, 0, 0]) if abs(T[0][0]) < 0.8 else np.array([0, 0, 1.0])
    u = np.cross(T[0], ref)
    u /= np.linalg.norm(u)
    a = np.arange(sides) * (2 * math.pi / sides)
    ca, sa = np.cos(a), np.sin(a)
    V, N, S = [], [], []
    for i in range(n):
        u = u - T[i] * np.dot(u, T[i])
        u /= np.linalg.norm(u) + 1e-12
        w = np.cross(T[i], u)
        d = ca[:, None] * u + sa[:, None] * w
        V.append(P[i] + d * R[i])
        N.append(d)
        S.append(np.full(sides, i / (n - 1)))
    tris = []
    last = n - 1
    for i in range(last):
        for k in range(sides):
            a0, a1 = i * sides + k, i * sides + (k + 1) % sides
            b0, b1 = a0 + sides, a1 + sides
            if close_tip and i == last - 1:
                tris.append((a0, a1, b0))
            else:
                tris.append((a0, a1, b1))
                tris.append((a0, b1, b0))
    return np.concatenate(V), np.concatenate(N), np.array(tris, np.int32), np.concatenate(S)


# ---------------------------------------------------------------- crown light volume
def sphere_dirs(n):
    i = np.arange(n) + 0.5
    y = 1 - 2 * i / n
    r = np.sqrt(1 - y * y)
    p = i * math.pi * (3 - math.sqrt(5))
    return np.stack([np.cos(p) * r, y, np.sin(p) * r], 1).astype(np.float32)


class Volume:
    """Leaf area density on a regular grid. Transmittance along any ray is exp(-sum(density * k * step))."""

    def __init__(self, lo, hi, cell):
        self.lo = np.asarray(lo, np.float32) - cell * 1.5
        self.cell = float(cell)
        self.dim = (np.ceil((np.asarray(hi) - self.lo) / cell).astype(int) + 2)
        self.area = np.zeros(self.dim, np.float32)

    def splat(self, p, area):
        _splat(self.area, self.lo, self.cell, np.asarray(p, np.float32), np.asarray(area, np.float32))

    def finish(self, k=0.5):
        self.sigma = self.area * (k / self.cell ** 3)
        return self

    def visibility(self, p, dirs, weight, start=0.22, step=None):
        """Per point: weighted mean transmittance and the mean open direction (not normalised)."""
        step = step or self.cell
        return _vis(self.sigma, self.lo, self.cell, np.asarray(p, np.float32), dirs.astype(np.float32),
                    np.asarray(weight, np.float32), start, step)

    def transmit(self, p, d, start=0.22):
        return _vis(self.sigma, self.lo, self.cell, np.asarray(p, np.float32), np.asarray([d], np.float32),
                    np.ones(1, np.float32), start, self.cell)[0]


@njit(cache=True)
def _splat(area, lo, cell, p, a):
    nx, ny, nz = area.shape
    for i in range(p.shape[0]):
        fx = (p[i, 0] - lo[0]) / cell - 0.5
        fy = (p[i, 1] - lo[1]) / cell - 0.5
        fz = (p[i, 2] - lo[2]) / cell - 0.5
        ix, iy, iz = int(math.floor(fx)), int(math.floor(fy)), int(math.floor(fz))
        fx -= ix
        fy -= iy
        fz -= iz
        for dx in range(2):
            wx = fx if dx else 1 - fx
            for dy in range(2):
                wy = fy if dy else 1 - fy
                for dz in range(2):
                    wz = fz if dz else 1 - fz
                    x, y, z = ix + dx, iy + dy, iz + dz
                    if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
                        area[x, y, z] += a[i] * wx * wy * wz


@njit(cache=True, fastmath=True)
def _sample(v, x, y, z):
    ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    if ix < 0 or iy < 0 or iz < 0 or ix + 1 >= v.shape[0] or iy + 1 >= v.shape[1] or iz + 1 >= v.shape[2]:
        return -1.0
    fx, fy, fz = x - ix, y - iy, z - iz
    a = (v[ix, iy, iz] * (1 - fx) + v[ix + 1, iy, iz] * fx) * (1 - fy) + (v[ix, iy + 1, iz] * (1 - fx) + v[ix + 1, iy + 1, iz] * fx) * fy
    b = (v[ix, iy, iz + 1] * (1 - fx) + v[ix + 1, iy, iz + 1] * fx) * (1 - fy) + (v[ix, iy + 1, iz + 1] * (1 - fx) + v[ix + 1, iy + 1, iz + 1] * fx) * fy
    return a * (1 - fz) + b * fz


@njit(cache=True, parallel=True, fastmath=True)
def _vis(sig, lo, cell, p, dirs, w, start, step):
    n = p.shape[0]
    out = np.zeros(n, np.float32)
    bent = np.zeros((n, 3), np.float32)
    wsum = w.sum()
    ic = 1.0 / cell
    for i in prange(n):
        acc = 0.0
        bx = by = bz = 0.0
        for d in range(dirs.shape[0]):
            od = 0.0
            t = start
            while od < 6.0:
                x = (p[i, 0] + dirs[d, 0] * t - lo[0]) * ic - 0.5
                y = (p[i, 1] + dirs[d, 1] * t - lo[1]) * ic - 0.5
                z = (p[i, 2] + dirs[d, 2] * t - lo[2]) * ic - 0.5
                s = _sample(sig, x, y, z)
                if s < 0:
                    break
                od += s * step
                t += step
            T = math.exp(-od)
            acc += T * w[d]
            bx += T * dirs[d, 0]
            by += T * dirs[d, 1]
            bz += T * dirs[d, 2]
        out[i] = acc / wsum
        m = dirs.shape[0]
        bent[i, 0] = bx / m
        bent[i, 1] = by / m
        bent[i, 2] = bz / m
    return out, bent


# ---------------------------------------------------------------- orthographic rasteriser
@njit(cache=True, parallel=True, fastmath=True)
def raster_views(V, T, R, centre, half, W, H):
    """Z-buffered triangle ids for many orthographic views at once.

    R[v] holds the rows right, up, towards-viewer. half[v] is the half extent (x, y) of the frame in metres.
    Returns id (views, H, W), barycentrics of corners 1 and 2, and depth towards the viewer in metres. Row 0 is the top.
    """
    nv = R.shape[0]
    ids = np.full((nv, H, W), -1, np.int32)
    b1 = np.zeros((nv, H, W), np.float32)
    b2 = np.zeros((nv, H, W), np.float32)
    zb = np.full((nv, H, W), -1e9, np.float32)
    for v in prange(nv):
        sx = W / (2 * half[v, 0])
        sy = H / (2 * half[v, 1])
        P = np.empty((V.shape[0], 3), np.float32)
        for i in range(V.shape[0]):
            x, y, z = V[i, 0] - centre[0], V[i, 1] - centre[1], V[i, 2] - centre[2]
            P[i, 0] = (R[v, 0, 0] * x + R[v, 0, 1] * y + R[v, 0, 2] * z) * sx + W * 0.5
            P[i, 1] = H * 0.5 - (R[v, 1, 0] * x + R[v, 1, 1] * y + R[v, 1, 2] * z) * sy
            P[i, 2] = R[v, 2, 0] * x + R[v, 2, 1] * y + R[v, 2, 2] * z
        for t in range(T.shape[0]):
            i0, i1, i2 = T[t, 0], T[t, 1], T[t, 2]
            x0, y0, x1, y1, x2, y2 = P[i0, 0], P[i0, 1], P[i1, 0], P[i1, 1], P[i2, 0], P[i2, 1]
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(ar) < 1e-9:
                continue
            xa = max(0, int(math.ceil(min(x0, x1, x2) - 0.5)))
            xb = min(W - 1, int(math.floor(max(x0, x1, x2) - 0.5)))
            ya = max(0, int(math.ceil(min(y0, y1, y2) - 0.5)))
            yb = min(H - 1, int(math.floor(max(y0, y1, y2) - 0.5)))
            if xa > xb or ya > yb:
                continue
            ia = 1.0 / ar
            z0, z1, z2 = P[i0, 2], P[i1, 2], P[i2, 2]
            for yy in range(ya, yb + 1):
                py = yy + 0.5
                for xx in range(xa, xb + 1):
                    px = xx + 0.5
                    w1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) * ia
                    w2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) * ia
                    if w1 < 0 or w2 < 0 or w1 + w2 > 1:
                        continue
                    z = z0 + w1 * (z1 - z0) + w2 * (z2 - z0)
                    if z > zb[v, yy, xx]:
                        zb[v, yy, xx] = z
                        ids[v, yy, xx] = t
                        b1[v, yy, xx] = w1
                        b2[v, yy, xx] = w2
    return ids, b1, b2, zb


def view_basis(az, el):
    """Rows right, up, towards-viewer for a viewer at azimuth az (from +z towards +x) and elevation el."""
    f = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    r = np.array([math.cos(az), 0.0, -math.sin(az)])
    u = np.cross(f, r)
    return np.stack([r, u, f]).astype(np.float32)


def resolve(ids, b1, b2, T, attr):
    """Interpolates a per-vertex attribute array (n, c) over an id buffer. Background is 0."""
    m = ids >= 0
    out = np.zeros(ids.shape + (attr.shape[1],), np.float32)
    t = T[ids[m]]
    w1, w2 = b1[m][:, None], b2[m][:, None]
    out[m] = attr[t[:, 0]] * (1 - w1 - w2) + attr[t[:, 1]] * w1 + attr[t[:, 2]] * w2
    return out
