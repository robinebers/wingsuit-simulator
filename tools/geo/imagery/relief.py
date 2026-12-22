"""Terrain lighting kernels (numba): normals, directional horizons, soft sun visibility, sky openness.

Rasters: row 0 north, column 0 west. Azimuth is clockwise from north, in degrees.
World frame: x east, y up, z south (= +row).
"""
import math
import numpy as np
from numba import njit, prange

SUN_R = math.radians(0.2666)          # angular radius of the sun


@njit(parallel=True, fastmath=True, cache=True)
def normals(h, cell):
    """Unit normals (nx east, ny up, nz south) from central differences."""
    H, W = h.shape
    n = np.empty((H, W, 3), np.float32)
    for i in prange(H):
        a, b = max(i - 1, 0), min(i + 1, H - 1)
        for j in range(W):
            c, d = max(j - 1, 0), min(j + 1, W - 1)
            gx = (h[i, d] - h[i, c]) / ((d - c) * cell)
            gz = (h[b, j] - h[a, j]) / ((b - a) * cell)
            s = 1.0 / math.sqrt(gx * gx + gz * gz + 1.0)
            n[i, j, 0] = -gx * s; n[i, j, 1] = s; n[i, j, 2] = -gz * s
    return n


@njit(parallel=True, cache=True)
def _maxmip(h, k):
    H, W = h.shape
    A, B = (H + k - 1) // k, (W + k - 1) // k
    m = np.empty((A, B), np.float32)
    for a in prange(A):
        for b in range(B):
            v = -1e9
            for i in range(a * k, min(a * k + k, H)):
                for j in range(b * k, min(b * k + k, W)):
                    if h[i, j] > v:
                        v = h[i, j]
            m[a, b] = v
    # dilate by one block, so a lookup at any point covers the bilinear footprint and block edges
    d = np.empty_like(m)
    for a in prange(A):
        for b in range(B):
            v = -1e9
            for i in range(max(a - 1, 0), min(a + 2, A)):
                for j in range(max(b - 1, 0), min(b + 2, B)):
                    if m[i, j] > v:
                        v = m[i, j]
            d[a, b] = v
    return d


@njit(parallel=True, fastmath=True, cache=True)
def _horizon(h, src, cell, dx, dy, m4, m16, m64, maxd, hmax, bias, stride, start, lo, hi, r0, c0, nr, nc):
    """tan of the horizon angle towards (dx, dy) seen from src (the receiver heights), clamped to lo..hi."""
    H, W = h.shape
    A, B = (nr + stride - 1) // stride, (nc + stride - 1) // stride
    out = np.empty((A, B), np.float32)
    lim = maxd / cell
    # cells until the ray leaves the raster are bounded per pixel, so the loop needs no edge test
    for a in prange(A):
        i = r0 + a * stride
        for b in range(B):
            j = c0 + b * stride
            h0 = src[i, j] + bias
            best = lo
            e = lim
            if dy < -1e-6: e = min(e, (i - 0.001) / -dy)
            elif dy > 1e-6: e = min(e, (H - 1.01 - i) / dy)
            if dx < -1e-6: e = min(e, (j - 0.001) / -dx)
            elif dx > 1e-6: e = min(e, (W - 1.01 - j) / dx)
            t = start
            while t < e:
                r = best * t * cell + h0                     # height a sample must exceed to matter
                if r >= hmax or best >= hi:
                    break
                y = i + dy * t; x = j + dx * t
                iy = int(y); ix = int(x)
                if t > 6:
                    if m64[iy >> 6, ix >> 6] <= r:
                        t += 63.0; continue                  # dilated mips cover one block all around
                    if m16[iy >> 4, ix >> 4] <= r:
                        t += 15.0; continue
                    if m4[iy >> 2, ix >> 2] <= r:
                        t += 3.0; continue
                fy = y - iy; fx = x - ix
                v = ((h[iy, ix] * (1 - fx) + h[iy, ix + 1] * fx) * (1 - fy)
                     + (h[iy + 1, ix] * (1 - fx) + h[iy + 1, ix + 1] * fx) * fy)
                if v > r:
                    best = (v - h0) / (t * cell)
                t += 1.0 if t < 400 else t * 0.0025          # below the penumbra width at that range
            out[a, b] = best if best < hi else hi
    return out


class Relief:
    """Holds a surface and its max pyramids. src: receiver heights (defaults to the surface itself)."""

    def __init__(self, h, cell, src=None):
        self.h = np.ascontiguousarray(h, np.float32); self.cell = float(cell)
        self.src = self.h if src is None else np.ascontiguousarray(src, np.float32)
        self.m4 = _maxmip(self.h, 4); self.m16 = _maxmip(self.h, 16); self.m64 = _maxmip(self.h, 64)
        self.hmax = float(self.h.max())

    def horizon(self, az, maxd=9000.0, bias=0.0, stride=1, start=1.0, lo=0.0, hi=50.0, win=None):
        """lo and hi are tangents. A narrow range around the sun elevation makes sun visibility fast.
        win = (row, col, rows, cols) limits the receivers; occluders always come from the whole raster."""
        a = math.radians(az)
        win = win or (0, 0) + self.h.shape
        return _horizon(self.h, self.src, self.cell, math.sin(a), -math.cos(a), self.m4, self.m16, self.m64, maxd,
                        self.hmax, bias, stride, start, lo, hi, *win)

    def sun(self, az, el, blur=1.0, **kw):
        """Visible part of the solar disc, 0..1."""
        m = 0.27 * blur + 0.05
        hor = self.horizon(az, lo=math.tan(math.radians(el - m)), hi=math.tan(math.radians(el + m)), **kw)
        return visibility(hor, el, blur)


def sun_vec(az, el):
    a, e = math.radians(az), math.radians(el)
    return np.array([math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)], np.float32)


@njit(parallel=True, fastmath=True, cache=True)
def disc_visibility(hor, el, r):
    """Visible part of the solar disc above a straight horizon with tangent hor."""
    H, W = hor.shape
    out = np.empty((H, W), np.float32)
    for i in prange(H):
        for j in range(W):
            u = (el - math.atan(hor[i, j])) / r
            if u >= 1:
                out[i, j] = 1.0
            elif u <= -1:
                out[i, j] = 0.0
            else:
                out[i, j] = 1.0 - (math.acos(u) - u * math.sqrt(1 - u * u)) / math.pi
    return out


def visibility(hor, el, blur=1.0):
    """blur widens the disc a little, for haze and raster error."""
    return disc_visibility(hor, math.radians(el), SUN_R * blur)


@njit(parallel=True, fastmath=True, cache=True)
def ndotl(n, l):
    H, W, _ = n.shape
    out = np.empty((H, W), np.float32)
    for i in prange(H):
        for j in range(W):
            v = n[i, j, 0] * l[0] + n[i, j, 1] * l[1] + n[i, j, 2] * l[2]
            out[i, j] = v if v > 0 else 0.0
    return out


@njit(parallel=True, fastmath=True, cache=True)
def _sky_add(acc, hor, n, sa, ca, wt):
    """Cosine-weighted irradiance of one azimuth wedge of a uniform sky, above horizon and tangent plane."""
    H, W = hor.shape
    for i in prange(H):
        for j in range(W):
            t = max(hor[i, j], 0.0)
            nu = n[i, j, 1]; nd = n[i, j, 0] * sa - n[i, j, 2] * ca      # up part, part towards the azimuth
            # tangent plane of the receiver: elevation where nu*sin + nd*cos = 0
            if nd < 0:
                t = max(t, -nd / max(nu, 1e-3))
            e = math.atan(t); s = math.sin(e); c = math.cos(e)
            # integral over elevation e..pi/2 of (nu*sin + nd*cos)*cos
            v = nu * 0.5 * (1 - s * s) + nd * 0.5 * (math.pi / 2 - e - s * c)
            if v > 0:
                acc[i, j] += wt * v


def openness(rel, nrm, n_az=24, maxd=6000.0, stride=1, bias=0.0, start=1.0):
    """Sky irradiance over that of an open horizontal plane, 0..1, for a uniform sky."""
    acc = None
    for k in range(n_az):
        az = (k + 0.5) * 360.0 / n_az
        hor = rel.horizon(az, maxd, bias, stride, start)
        if acc is None:
            acc = np.zeros(hor.shape, np.float32)
            nn = nrm[::stride, ::stride] if stride > 1 else nrm
            nn = np.ascontiguousarray(nn)
        a = math.radians(az)
        _sky_add(acc, hor, nn, math.sin(a), math.cos(a), 2.0 / n_az)
    return acc


def forest_mask(can, cell):
    """1 on trees and inside closed forest, 0 on open ground (also between single trees)."""
    import cv2
    k = max(int(round(13 / cell)) | 1, 3)
    share = cv2.blur((can > 3).astype(np.float32), (k, k))
    a = np.clip((can - 1.5) / 1.5, 0, 1); b = np.clip((share - .4) / .25, 0, 1)
    return np.maximum(a, b).astype(np.float32)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
