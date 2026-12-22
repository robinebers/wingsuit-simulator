"""Wind erosion of a layered snow pack on a torus. The wind blows along +column.

Faces that look into the wind are cut back, quickly where the layer is soft and slowly where it is a hard crust. Cells
below a shallow plane cast from upwind relief are sheltered and collect a little drift. These rules alone give the real
shapes: noses pointing into the wind, undercut steps along strata, long streamlined tails.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matlib import *  # noqa: E402,F403


@njit(parallel=True, fastmath=True, cache=True)
def _erode(h, soft_, wind, off, iters, K, tan_sh, dx, dep, lat):
    n = h.shape[0]
    m = soft_.shape[0]
    a = h.copy()
    b = h.copy()
    for it in range(iters):
        for y in prange(n):
            s = -1e9
            for i in range(2 * n):
                x = i % n
                s -= tan_sh * dx
                hh = a[y, x]
                if i >= n:
                    up = a[y, (x - 1) % n]
                    sl = (hh - up) / dx
                    if hh >= s:
                        z = (hh + off[y, x]) * m
                        k = int(np.floor(z))
                        f = z - k
                        so = soft_[k % m] * (1 - f) + soft_[(k + 1) % m] * f
                        e = K * wind[y, x] * so * (0.10 + min(max(sl, 0.0), 1.2) * 2.2)
                        b[y, x] = hh - e
                    else:
                        b[y, x] = hh + dep * min((s - hh) / 0.02, 1.0)
                if hh > s:
                    s = hh
        # weak cross-wind smoothing keeps neighbouring rows coherent
        for y in prange(n):
            for x in range(n):
                a[y, x] = b[y, x] * (1 - 2 * lat) + lat * (b[(y - 1) % n, x] + b[(y + 1) % n, x])
    return a


def erode(h, dx, seed, iters=140, depth=0.05, shelter_deg=5.0, gust=0.9, lat=0.06, gust_lam=(0.10, 0.9)):
    """h: metres, periodic, wind along +column. depth: rough total cut of an exposed cell in metres."""
    n = h.shape[0]
    r = np.random.default_rng(seed)
    m = 160  # layers per metre of table, the table repeats every metre
    t = r.random(m)
    sft = np.where(t < 0.22, 0.10, 0.45 + 0.55 * r.random(m)).astype(F)  # hard crusts between soft slabs
    off = 0.014 * noise(n, 0.6 / dx, 5 / dx, 1.6, seed + 1) + 0.0012 * noise(n, 0.05 / dx, 0.4 / dx, 1.0, seed + 2)
    w = np.exp(gust * noise(n, gust_lam[0] / dx, gust_lam[1] / dx, 1.0, seed + 3, aniso=(5.0, 1.0)))
    w = np.minimum(w / w.mean(), 4)
    return _erode(h.astype(F), sft, w.astype(F), (off + 5).astype(F), iters, F(depth / iters / 0.45),
                  F(np.tan(np.radians(shelter_deg))), F(dx), F(depth / iters * 0.12), F(lat))
