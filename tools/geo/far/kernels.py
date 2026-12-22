"""Numba kernels: upsampling, least-squares reduction, crest lift, land cover votes."""
import numpy as np
from numba import njit, prange


@njit(inline="always")
def _cr(t):
    """Catmull-Rom weights for the samples at -1, 0, 1, 2."""
    t2, t3 = t * t, t * t * t
    return (-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)


@njit(parallel=True, fastmath=True, cache=True)
def upsample(src, sx0, sy0, scell, dx0, dy0, dcell, n):
    """Catmull-Rom interpolation of src at the n x n cell centres of a finer grid.
    (sx0, sy0) is the west/north corner of src, (dx0, dy0) that of the destination; y grows south in both."""
    H, W = src.shape
    out = np.empty((n, n), np.float32)
    xi, xw = np.empty(n, np.int64), np.empty((n, 4), np.float32)
    for c in range(n):
        u = (dx0 + (c + 0.5) * dcell - sx0) / scell - 0.5
        i = min(max(int(np.floor(u)), 1), W - 3)
        xi[c] = i
        xw[c, 0], xw[c, 1], xw[c, 2], xw[c, 3] = _cr(min(max(u - i, 0.0), 1.0))
    for r in prange(n):
        v = (dy0 + (r + 0.5) * dcell - sy0) / scell - 0.5
        j = min(max(int(np.floor(v)), 1), H - 3)
        w0, w1, w2, w3 = _cr(min(max(v - j, 0.0), 1.0))
        line = np.empty(W, np.float32)
        for c in range(xi[0] - 1, xi[-1] + 3):
            line[c] = w0 * src[j - 1, c] + w1 * src[j, c] + w2 * src[j + 1, c] + w3 * src[j + 2, c]
        for c in range(n):
            i = xi[c]
            out[r, c] = xw[c, 0] * line[i - 1] + xw[c, 1] * line[i] + xw[c, 2] * line[i + 1] + xw[c, 3] * line[i + 2]
    return out


@njit(parallel=True, fastmath=True, cache=True)
def block_mean(src, k):
    n, m = src.shape[0] // k, src.shape[1] // k
    out = np.empty((n, m), np.float32)
    for r in prange(n):
        for c in range(m):
            s = 0.0
            for i in range(r * k, r * k + k):
                for j in range(c * k, c * k + k):
                    s += src[i, j]
            out[r, c] = s / (k * k)
    return out


@njit(parallel=True, cache=True)
def block_range(src, k):
    """Lowest and highest value of every k x k block."""
    n, m = src.shape[0] // k, src.shape[1] // k
    lo, hi = np.empty((n, m), np.float32), np.empty((n, m), np.float32)
    for r in prange(n):
        for c in range(m):
            a = b = src[r * k, c * k]
            for i in range(r * k, r * k + k):
                for j in range(c * k, c * k + k):
                    a, b = min(a, src[i, j]), max(b, src[i, j])
            lo[r, c], hi[r, c] = a, b
    return lo, hi


@njit(parallel=True, fastmath=True, cache=True)
def hat_mean(f, K):
    """Average of f weighted with the bilinear hat of every coarse sample (spans two cells)."""
    n = f.shape[0] // K
    N, H = n * K, 2 * K
    w = np.array([1.0 - abs((i + 0.5) / K - 1.0) for i in range(H)], np.float32)
    out = np.empty((n, n), np.float32)
    for r in prange(n):
        for c in range(n):
            s, q = 0.0, 0.0
            for i in range(H):
                y = r * K + i - K // 2
                if y < 0 or y >= N:
                    continue
                for j in range(H):
                    x = c * K + j - K // 2
                    if 0 <= x < N:
                        s += w[i] * w[j] * f[y, x]
                        q += w[i] * w[j]
            out[r, c] = s / q
    return out


@njit(parallel=True, fastmath=True, cache=True)
def crest_lift(f, h, K):
    """How far crests of f stand above h: the highest point on the line across the crest through the cell centre,
    limited by the convexity of h itself, best of four directions. Zero on any plane, whatever its slope."""
    n, a = h.shape[0], K // 2
    out = np.zeros((n, n), np.float32)
    for r in prange(1, n - 1):
        for c in range(1, n - 1):
            y0, x0, b, h0 = r * K, c * K, 0.0, h[r, c]
            k = h0 - 0.5 * (h[r, c - 1] + h[r, c + 1])
            if k > b:
                m = -1e9
                for j in range(K):
                    m = max(m, 0.5 * (f[y0 + a - 1, x0 + j] + f[y0 + a, x0 + j]))
                b = max(b, min(m - h0, k))
            k = h0 - 0.5 * (h[r - 1, c] + h[r + 1, c])
            if k > b:
                m = -1e9
                for j in range(K):
                    m = max(m, 0.5 * (f[y0 + j, x0 + a - 1] + f[y0 + j, x0 + a]))
                b = max(b, min(m - h0, k))
            k = h0 - 0.5 * (h[r - 1, c - 1] + h[r + 1, c + 1])
            if k > b:
                m = -1e9
                for j in range(K):
                    m = max(m, f[y0 + j, x0 + j])
                b = max(b, min(m - h0, k))
            k = h0 - 0.5 * (h[r - 1, c + 1] + h[r + 1, c - 1])
            if k > b:
                m = -1e9
                for j in range(K):
                    m = max(m, f[y0 + j, x0 + K - 1 - j])
                b = max(b, min(m - h0, k))
            out[r, c] = b
    return out


@njit(parallel=True, cache=True)
def class_votes(src, ax, ay, k, n, lut, nc, out):
    """Add votes per class from k x k nearest samples in each cell. ax, ay are source pixel coordinates (float) of the
    cell corners on an (n + 1)^2 lattice; lut maps source values to class indices (255 is ignored)."""
    H, W = src.shape
    for r in prange(n):
        for c in range(n):
            for p in range(k):
                fy = (p + 0.5) / k
                for q in range(k):
                    fx = (q + 0.5) / k
                    x = (ax[r, c] * (1 - fx) + ax[r, c + 1] * fx) * (1 - fy) + (ax[r + 1, c] * (1 - fx) + ax[r + 1, c + 1] * fx) * fy
                    y = (ay[r, c] * (1 - fx) + ay[r, c + 1] * fx) * (1 - fy) + (ay[r + 1, c] * (1 - fx) + ay[r + 1, c + 1] * fx) * fy
                    i, j = int(np.floor(y)), int(np.floor(x))
                    if 0 <= i < H and 0 <= j < W:
                        v = lut[src[i, j]]
                        if v < nc:
                            out[v, r, c] += 1


@njit(parallel=True, fastmath=True, cache=True)
def sun_shadow(h, cell, sun, reach):
    """1 where the terrain hides the sun, soft over the solar disc and half a cell. sun is a (g, g, 3) grid of vectors
    pointing at the sun (x east, y up, z south), reach the longest ray in metres."""
    n, g = h.shape[0], sun.shape[0]
    out = np.zeros((n, n), np.float32)
    top = h.max()
    for r in prange(n):
        for c in range(n):
            s = sun[r * g // n, c * g // n]
            m = np.sqrt(s[0] ** 2 + s[2] ** 2)
            dx, dz, t = s[0] / m, s[2] / m, s[1] / m
            y0, worst = h[r, c], 1.0
            q = 1.0
            while q * cell < reach:
                a, b = c + dx * q, r + dz * q
                j, i = int(np.floor(a)), int(np.floor(b))
                if i < 0 or j < 0 or i >= n - 1 or j >= n - 1:
                    break
                y = y0 + t * q * cell
                if y > top:
                    break
                fx, fy = a - j, b - i
                g_ = (h[i, j] * (1 - fx) + h[i, j + 1] * fx) * (1 - fy) + (h[i + 1, j] * (1 - fx) + h[i + 1, j + 1] * fx) * fy
                worst = min(worst, (y - g_) / (0.35 * cell + 0.012 * q * cell))
                if worst < -1:
                    break
                q += 1.0 if q < 60 else 1.5
            out[r, c] = min(max(0.5 - 0.5 * worst, 0.0), 1.0)
    return out


@njit(inline="always")
def _solve3(a, b):
    """Solve the symmetric 3 x 3 system a x = b, a = (xx, xy, xz, yy, yz, zz)."""
    c0 = a[3] * a[5] - a[4] * a[4]
    c1 = a[2] * a[4] - a[1] * a[5]
    c2 = a[1] * a[4] - a[2] * a[3]
    d = a[0] * c0 + a[1] * c1 + a[2] * c2
    e0 = a[0] * a[5] - a[2] * a[2]
    e1 = a[1] * a[2] - a[0] * a[4]
    f0 = a[0] * a[3] - a[1] * a[1]
    return ((c0 * b[0] + c1 * b[1] + c2 * b[2]) / d, (c1 * b[0] + e0 * b[1] + e1 * b[2]) / d, (c2 * b[0] + e1 * b[1] + f0 * b[2]) / d)


@njit(parallel=True, fastmath=True, cache=True)
def guided_predict(G, L, T, W, R, eps):
    """Local colour regression. In a (2R+1)^2 window T (smooth target) is explained by L (guide blurred like the target);
    the sharp guide G is then pushed through the same relation. W weights valid guide pixels.
    Returns the prediction and in the fourth channel the share of T's variance it explains; -1 where there is no fit."""
    H, N = T.shape[0], T.shape[1]
    out = np.zeros((H, N, 4), np.float32)
    M = 23  # weight, 3 guide, 6 guide products, 3 target, 9 cross products, target squared
    for r in prange(H):
        col = np.zeros((N, M), np.float64)
        for i in range(max(0, r - R), min(H, r + R + 1)):
            for c in range(N):
                w = W[i, c]
                if w <= 0:
                    continue
                x, y, z = L[i, c, 0], L[i, c, 1], L[i, c, 2]
                p, q, s = T[i, c, 0], T[i, c, 1], T[i, c, 2]
                k = col[c]
                k[0] += w
                k[1] += w * x; k[2] += w * y; k[3] += w * z
                k[4] += w * x * x; k[5] += w * x * y; k[6] += w * x * z; k[7] += w * y * y; k[8] += w * y * z; k[9] += w * z * z
                k[10] += w * p; k[11] += w * q; k[12] += w * s
                k[13] += w * x * p; k[14] += w * y * p; k[15] += w * z * p
                k[16] += w * x * q; k[17] += w * y * q; k[18] += w * z * q
                k[19] += w * x * s; k[20] += w * y * s; k[21] += w * z * s
                k[22] += w * (p * p + q * q + s * s)
        run = np.zeros(M)
        for c in range(0, min(R, N)):
            run += col[c]
        a, b = np.empty(6), np.empty(3)
        for c in range(N):
            if c + R < N:
                run += col[c + R]
            if c - R - 1 >= 0:
                run -= col[c - R - 1]
            w = run[0]
            out[r, c, 3] = -1
            if w < 0.35 * (2 * R + 1) ** 2 or W[r, c] <= 0:
                continue
            m0, m1, m2 = run[1] / w, run[2] / w, run[3] / w
            a[0] = run[4] / w - m0 * m0 + eps
            a[1] = run[5] / w - m0 * m1
            a[2] = run[6] / w - m0 * m2
            a[3] = run[7] / w - m1 * m1 + eps
            a[4] = run[8] / w - m1 * m2
            a[5] = run[9] / w - m2 * m2 + eps
            d0, d1, d2 = G[r, c, 0] - m0, G[r, c, 1] - m1, G[r, c, 2] - m2
            explained, total = 0.0, run[22] / w
            for k in range(3):
                t = run[10 + k] / w
                b[0] = run[13 + 3 * k] / w - m0 * t
                b[1] = run[14 + 3 * k] / w - m1 * t
                b[2] = run[15 + 3 * k] / w - m2 * t
                u, v, z = _solve3(a, b)
                out[r, c, k] = t + u * d0 + v * d1 + z * d2
                explained += u * b[0] + v * b[1] + z * b[2]
                total -= t * t
            out[r, c, 3] = min(max(explained / max(total, 1e-9), 0.0), 1.0)
    return out
