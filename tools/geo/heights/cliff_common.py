"""Shared parts of the cliff builder: grids, points, raster access and a small surface extractor."""
import os
import sys
import tempfile
from pathlib import Path

# compiled code is kept outside the project, so every short-lived worker starts at once
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba-cliffs"))
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

nb.set_num_threads(min(3, nb.get_num_threads()))
X0, Z0, N = -4608, -4096, 8192   # L0 grid
BLOCK = 192                      # solver blocks, metres
MARGIN = 46                      # points taken from around a block
BLEND = 26                       # half width of the zone in which neighbouring solutions are mixed
CARE = 14                        # rock kept beyond the part that is used, so the nearest surface is always there
BRICK = 4                        # cells per fine brick


def raster(raw):
    return np.load(Path(raw).parent / "shared" / "dtm_L0_1m.npy", mmap_mode="r")


def window(a, x0, x1, z0, z1):
    """Cut a window given in metres out of an L0 raster."""
    return np.asarray(a[int(z0) - Z0:int(z1) - Z0, int(x0) - X0:int(x1) - X0])


@nb.njit(parallel=True, cache=True)
def bilinear(h, x, z):
    """Raster value at world positions, sample centres at half metres."""
    n, m = h.shape
    out = np.empty(x.size, np.float32)
    for k in nb.prange(x.size):
        u = min(max(x[k] - X0 - 0.5, 0.0), m - 1.001)
        v = min(max(z[k] - Z0 - 0.5, 0.0), n - 1.001)
        i, j = int(u), int(v)
        a, b = u - i, v - j
        out[k] = (h[j, i] * (1 - a) + h[j, i + 1] * a) * (1 - b) + (h[j + 1, i] * (1 - a) + h[j + 1, i + 1] * a) * b
    return out


@nb.njit(nogil=True, cache=True)
def bilinear1(h, x, z):
    """Same on one thread, safe to call from several Python threads."""
    n, m = h.shape
    out = np.empty(x.size, np.float32)
    for k in range(x.size):
        u = min(max(x[k] - X0 - 0.5, 0.0), m - 1.001)
        v = min(max(z[k] - Z0 - 0.5, 0.0), n - 1.001)
        i, j = int(u), int(v)
        a, b = u - i, v - j
        out[k] = (h[j, i] * (1 - a) + h[j, i + 1] * a) * (1 - b) + (h[j + 1, i] * (1 - a) + h[j + 1, i + 1] * a) * b
    return out


def squares(x0, x1, z0, z1):
    """Names of the survey squares that touch a window."""
    e = range(int((2638000 + x0) // 1000), int((2638000 + x1 - 1e-3) // 1000) + 1)
    n = range(int((1157000 - z1 + 1e-3) // 1000), int((1157000 - z0) // 1000) + 1)
    return [f"{a}-{b}" for b in n for a in e]


def points(raw, x0, x1, z0, z1):
    """Ground points and directions to the aircraft inside a window. Missing squares are reported by name."""
    P, D, missing = [], [], []
    for key in squares(x0, x1, z0, z1):
        f = Path(raw) / "lidar" / f"{key}.npz"
        if not f.exists():
            missing.append(key)
            continue
        with np.load(f) as d:
            p, s = d["p"], d["s"]
        m = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 2] >= z0) & (p[:, 2] < z1)
        P.append(p[m])
        D.append(s[m])
    if not P:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int8), missing
    return np.concatenate(P), np.concatenate(D), missing


def pack(i, j, k):
    """Three small signed integers in one sortable int64: z slowest, then y, then x."""
    return ((np.asarray(k, np.int64) + 32768) << 32) | ((np.asarray(j, np.int64) + 32768) << 16) | (np.asarray(i, np.int64) + 32768)


def unpack(q):
    return (q & 0xFFFF) - 32768, ((q >> 16) & 0xFFFF) - 32768, (q >> 32) - 32768


# --- surface nets on sparse bricks, for looking at the result and for the coarse field

EDGES = np.array([(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)], np.int64)


@nb.njit(nogil=True, cache=True)
def _net_vertices(key, val):
    """One vertex per cell with a sign change. key: packed brick corner in cells, val: [bricks, 5, 5, 5] (z, y, x)."""
    cap = 0
    for b in range(key.size):
        for z in range(4):
            for y in range(4):
                for x in range(4):
                    s = 0
                    for c in range(8):
                        s += val[b, z + (c >> 2), y + ((c >> 1) & 1), x + (c & 1)] < 0
                    cap += 0 < s < 8
    cell = np.empty(cap, np.int64)
    pos = np.empty((cap, 3), np.float32)
    src = np.empty(cap, np.int32)
    m = 0
    v = np.empty(8)
    for b in range(key.size):
        i0, j0, k0 = (key[b] & 0xFFFF) - 32768, ((key[b] >> 16) & 0xFFFF) - 32768, (key[b] >> 32) - 32768
        for z in range(4):
            for y in range(4):
                for x in range(4):
                    s = 0
                    for c in range(8):
                        v[c] = val[b, z + (c >> 2), y + ((c >> 1) & 1), x + (c & 1)]
                        s += v[c] < 0
                    if s == 0 or s == 8:
                        continue
                    px = py = pz = 0.0
                    n = 0
                    for e in range(12):
                        a, d = EDGES[e, 0], EDGES[e, 1]
                        if (v[a] < 0) != (v[d] < 0):
                            t = v[a] / (v[a] - v[d])
                            px += (a & 1) + t * ((d & 1) - (a & 1))
                            py += ((a >> 1) & 1) + t * (((d >> 1) & 1) - ((a >> 1) & 1))
                            pz += (a >> 2) + t * ((d >> 2) - (a >> 2))
                            n += 1
                    i, j, k = i0 + x, j0 + y, k0 + z
                    cell[m] = ((k + 32768) << 32) | ((j + 32768) << 16) | (i + 32768)
                    pos[m, 0], pos[m, 1], pos[m, 2] = i + px / n, j + py / n, k + pz / n
                    src[m] = b
                    m += 1
    return cell, pos, src


@nb.njit(nogil=True, cache=True)
def _net_quads(key, val, cell):
    """Two triangles per lattice edge with a sign change, joining the four cells around it."""
    step = np.array([1, 1 << 16, 1 << 32], np.int64)
    out = np.empty((cell.size * 6, 3), np.int32)
    m = 0
    for b in range(key.size):
        for z in range(4):
            for y in range(4):
                for x in range(4):
                    a = val[b, z, y, x]
                    q = key[b] + x + (y << 16) + (z << 32)
                    for ax in range(3):
                        d = val[b, z + (ax == 2), y + (ax == 1), x + (ax == 0)]
                        if (a < 0) == (d < 0):
                            continue
                        u, w = step[(ax + 1) % 3], step[(ax + 2) % 3]
                        idx = (-1, -1, -1, -1)
                        good = True
                        f = [q, q - u, q - u - w, q - w]
                        r = np.empty(4, np.int64)
                        for c in range(4):
                            p = np.searchsorted(cell, f[c])
                            if p >= cell.size or cell[p] != f[c]:
                                good = False
                                break
                            r[c] = p
                        if not good:
                            continue
                        if a < 0:
                            out[m] = (r[0], r[1], r[2])
                            out[m + 1] = (r[0], r[2], r[3])
                        else:
                            out[m] = (r[0], r[2], r[1])
                            out[m + 1] = (r[0], r[3], r[2])
                        m += 2
    return out[:m]


def surface(ijk, val, cell=1.0):
    """Mesh of the zero level. ijk: brick corners in bricks, val: [n, 5, 5, 5] in z, y, x order. Triangles face the air."""
    key = pack(*(np.asarray(ijk).T.astype(np.int64) * BRICK))
    o = np.argsort(key)
    key, val = key[o], np.asarray(val, np.float32)[o]
    c, p, s = _net_vertices(key, val)
    q = np.argsort(c)
    c, p, s = c[q], p[q], o[s[q]]
    t = _net_quads(key, val, c)
    return p * cell, t, s


def progress(*a):
    print(*a, flush=True)


def here():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
