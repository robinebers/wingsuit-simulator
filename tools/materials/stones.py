"""Scatter individual stones on a periodic height field.

Each stone is a convex polyhedron (random facet planes on an ellipsoid) or, for river cobbles, a smooth superellipsoid,
partly sunk into the ground and z-buffered over it, so edges, contact lines and overlaps are geometrically exact. The
skin (fine relief and mottling) comes from real rock scans. Large stones go first and small ones settle around them.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matlib import *  # noqa: E402,F403


@njit(parallel=False, fastmath=True, cache=True)
def _splat(h, own, x0, y0, ax, ay, az, ang, base, planes, nplanes, soft_, seedv, lip):
    n = h.shape[0]
    for i in range(x0.shape[0]):
        R = max(ax[i], ay[i]) * 1.08
        r = int(np.ceil(R)) + 1
        c = np.cos(ang[i]); s = np.sin(ang[i])
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                fx = dx - (x0[i] - np.floor(x0[i])); fy = dy - (y0[i] - np.floor(y0[i]))
                u = (fx * c + fy * s) / ax[i]
                v = (-fx * s + fy * c) / ay[i]
                rr = u * u + v * v
                if rr > 1.16:
                    continue
                # convex hull of facets: z = min over planes of (d - nx u - ny v) / nz, smooth minimum for worn edges
                z = 9.0
                acc = 0.0
                k = soft_[i]
                for p in range(nplanes[i]):
                    a = planes[i, p, 0]; b = planes[i, p, 1]; cc = planes[i, p, 2]; d = planes[i, p, 3]
                    q = (d - a * u - b * v) / cc
                    if k > 1e-3:
                        acc += np.exp(-q / k)
                    elif q < z:
                        z = q
                if k > 1e-3:
                    z = -k * np.log(acc)
                if z <= -0.6:
                    continue
                hh = base[i] + z * az[i]
                yy = (int(np.floor(y0[i])) + dy) % n; xx = (int(np.floor(x0[i])) + dx) % n
                if hh > h[yy, xx]:
                    h[yy, xx] = hh
                    own[yy, xx] = i + 1


def _planes(r, count, facets, round_):
    """Facet planes of stones inside the unit ellipsoid (upper half matters)."""
    m = 40
    P = np.zeros((count, m, 4), F)
    K = np.zeros(count, np.int64)
    for i in range(count):
        k = int(r.integers(facets[0], facets[1] + 1))
        # a top facet, slightly tilted, then sides
        th = np.concatenate([[r.uniform(0, 0.28)], np.arccos(r.uniform(0.02, 0.93, k))])
        ph = np.concatenate([[r.uniform(0, 6.28)], (np.arange(k) + r.uniform(-0.38, 0.38, k)) * 2.39996 + r.uniform(0, 6.28)])
        d = np.concatenate([[r.uniform(0.55, 0.92)], r.uniform(0.70, 1.0, k)]) * (1 - 0.25 * round_) + 0.25 * round_
        a = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.maximum(np.cos(th), 0.03), d], 1)
        P[i, :k + 1] = a
        K[i] = k + 1
    return P, K


def scatter_stones(h, l, r, px, skins, count, dia, power, flat, facets, round_, bury, tone, seed, skin_slope=1.0):
    """dia: diameter range in metres with number density ~ d^-power. flat: height over width. bury: sunk fraction."""
    g = np.random.default_rng(seed)
    n = h.shape[0]
    u = g.random(count)
    a, b, p = dia[0], dia[1], 1 - power
    d = np.sort((a ** p + u * (b ** p - a ** p)) ** (1 / p))[::-1]
    # best-candidate positions keep the coverage even: no clump can become a landmark
    pos = np.zeros((count, 2))
    for i in range(count):
        c = g.uniform(0, n, (14, 2))
        if i:
            dd = np.abs(c[:, None] - pos[None, :i])
            dd = np.minimum(dd, n - dd)
            q = np.sqrt((dd ** 2).sum(-1)) * px / (0.5 * (d[:i][None] + d[i])) / 1.0
            c = c[np.argmax(np.sort(q, 1)[:, :3].mean(1))][None]
        pos[i] = c[0]
    ax = d / 2 / px
    ay = ax * g.uniform(0.55, 0.95, count)
    fl = g.uniform(*flat, count)
    az = d / 2 * fl
    ang = g.uniform(0, 6.28, count)
    low = gauss(h, 0.02 / px)
    ground = low[(pos[:, 1].astype(int)) % n, (pos[:, 0].astype(int)) % n]
    base = ground + az * (1 - 2 * g.uniform(*bury, count)) * 0.55
    P, K = _planes(g, count, facets, round_)
    soft_ = np.full(count, 0.004 + 0.11 * round_)
    H = h.astype(F).copy()
    own = np.zeros((n, n), np.int32)
    _splat(H, own, pos[:, 0], pos[:, 1], ax, ay, az, ang, base, P, K, soft_, 0, 0.0)
    mask = own > 0
    # skin relief and mottling, a different window for every stone
    sid = own - 1
    ii = np.where(mask, sid, 0)
    which = g.integers(len(skins), size=count)
    ox, oy = g.integers(0, 4096, count), g.integers(0, 4096, count)
    yy, xx = np.mgrid[0:n, 0:n]
    col = np.zeros(l.shape, F)
    rel = np.zeros((n, n), F)
    ton = np.clip(g.normal(0, tone, count), -1.3 * tone, 1.5 * tone).astype(F)  # no single black or white stone
    hue = g.normal(0, 0.055, count).astype(F)
    for s, sk in enumerate(skins):
        m = mask & (which[ii] == s)
        # offsets from the stone's own centre, so that a stone across the tile edge keeps one unbroken skin
        im = ii[m]
        cx_, cy_ = pos[im, 0].astype(int), pos[im, 1].astype(int)
        yv = ((yy[m] - cy_ + n // 2) % n + oy[im]) % sk.n
        xv = ((xx[m] - cx_ + n // 2) % n + ox[im]) % sk.n
        col[m] = sk.full[yv, xv, 2:5]
        if not hasattr(sk, "relief"):
            sk.relief = integrate(sk.full[..., 0], sk.full[..., 1], px)
            sk.relief -= gauss(sk.relief, 0.12 / px / 5.3 * 2)
        rel[m] = sk.relief[yv, xv]
    col += ton[ii][..., None] + hue[ii][..., None] * np.array([1.0, 0.1, -1.1], F)
    H = np.where(mask, H + rel * skin_slope, H)
    e = gauss(mask.astype(F), 0.7)[..., None]
    l2 = l * (1 - e) + np.where(mask[..., None], col, l) * e
    r2 = np.where(mask, r + 0.25 * (g.normal(0, 1, count).astype(F)[ii]) * r.std(), r)
    # a little fine dirt where stones meet the ground
    occ = np.clip((gauss(H, 0.03 / px) - H) / 0.02, 0, 1)
    l2 = l2 - (0.10 * occ * (~mask))[..., None]
    return H.astype(F), l2.astype(F), r2.astype(F), f"stones: {count}, cover {mask.mean():.0%}, largest {d[0]:.2f} m"
