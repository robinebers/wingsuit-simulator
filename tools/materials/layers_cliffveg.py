"""11 ledges (rock steps with moss and grass) and the large-scale macro_cliff relief.
usage: python -I layers_cliffveg.py <raw_dir> key [key ...]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layers_rock import micro  # noqa: E402
from quilt import *  # noqa: E402,F403
from plants import Bed  # noqa: E402
from finish import finish, save_layer, stats  # noqa: E402


def ledges(raw):
    """Stepped limestone with moss in the damp corners and grass on every ledge. 12 m. Up on the wall is image up."""
    size, n = 12.0, N
    t = size / n
    m = lambda a: a / t
    log = []
    src = [
        Source(raw, "Rock023", t, 1.0, 1.25, slope=1.25, contrast=0.18, chroma=1.0, hp_m=2.4),
        Source(raw, "marble_cliff_03", t, 0.9, 1.35, contrast=0.18, chroma=0.45, hp_m=2.4),
        Source(raw, "marble_cliff_06", t, 0.7, 1.0, contrast=0.18, chroma=0.45, hp_m=2.4),
    ]
    c = quilt(src, n, (3.4 / t, 4.4 / t), seed=71, refine=24, log=log, reuse=0.9)
    c = equalise(c, t, 1.1, 0.6)
    p, q, l = micro(raw, "rock_face_03", n, t, 4, contrast=0.09)
    c[..., 0] += p; c[..., 1] += q; c[..., 2:5] += l
    h, l, _ = finish_canvas(c, t, 6.0, limit=2.8)
    # bedding steps: every bed stands back a little from the one below, which makes shelves that face up
    r = np.random.default_rng(6)
    edge = np.cumsum(np.exp(r.uniform(np.log(0.45), np.log(1.5), 40)))
    k = int(np.searchsorted(edge, size))
    edge = np.concatenate([[0], edge[:k] / edge[k - 1]])               # 0..1 from bottom to top
    dep = r.uniform(0.05, 0.13, k)
    y = (np.arange(n)[::-1] + 0.5) / n                                  # up
    wob = noise(n, m(0.35), m(3.5), 1.4, 8, aniso=(1.6, 1.0)) * 0.10 / size
    v = (y[:, None] + wob) % 1.0
    i = np.clip(np.searchsorted(edge, v.ravel(), side="right").reshape(v.shape) - 1, 0, k - 1)
    f = (v - edge[i]) / (edge[i + 1] - edge[i])                         # 0 bottom .. 1 top of the bed
    thick = (edge[i + 1] - edge[i]) * size
    # the face leans out towards the top of the bed, then the shelf cuts back over 12 cm
    lip = smoothstep(0, 1, (1 - f) * thick / 0.12)
    gap = smoothstep(-0.9, 0.5, noise(n, m(0.5), m(3.0), 1.1, 9, aniso=(1.5, 1.0)))
    step = dep[i] * (0.35 + 0.65 * f) * lip * gap
    h = h * 0.75 + step
    # where soil and water collect: surfaces that face up, and corners
    hs = gauss(h, m(0.035))
    _, up = slopes(hs, t)
    shelf = smoothstep(0.25, 0.95, -up)
    corner = smoothstep(0.0, 0.03, gauss(h, m(0.10)) - h)
    wet = smoothstep(-0.7, 0.9, noise(n, m(0.5), m(4), 1.0, 10))
    mo = np.clip((shelf * 1.1 + 0.75 * corner * wet + 0.30 * smoothstep(0.7, 1.7, noise(n, m(0.12), m(0.9), 0.8, 12)) * wet), 0, 1)
    mo = smoothstep(0.25, 0.85, mo + 0.12 * noise(n, m(0.02), m(0.12), 0.6, 13))
    rock = np.array([0.290, 0.275, 0.245], F) * np.exp(l - l.mean((0, 1)))
    # moss from a real cushion scan, repeated small, broken by its own mask
    mp, mq, ml = micro(raw, "Moss001", n, t, 16, max_wave_m=0.3, slope=1.2, contrast=0.28, chroma=0.6)
    mk = noise(n, m(0.3), m(2), 1.0, 14)[..., None]
    moss = (np.array([0.070, 0.088, 0.020], F) * smoothstep(-0.6, 0.8, mk) + np.array([0.060, 0.056, 0.022], F) * (1 - smoothstep(-0.6, 0.8, mk))) * np.exp(ml)
    a = rock * (1 - mo[..., None]) + moss * mo[..., None]
    h = h + 0.016 * mo + integrate(mp, mq, t) * mo * 0.6
    # lichen: small pale and ochre discs on dry faces
    b = Bed(n, t, h, a, 15)
    dry = np.clip(1 - 1.4 * mo, 0, 1) * smoothstep(0.0, 1.2, noise(n, m(0.4), m(2.5), 1.0, 16))
    k2 = 5200
    p = b.scatter(k2, dry)
    s = np.exp(b.r.uniform(np.log(0.006), np.log(0.030), k2))
    tone = np.where(b.r.random((k2, 1)) < 0.72, np.array([[0.40, 0.40, 0.35]]), np.array([[0.44, 0.27, 0.06]]))
    z0 = b.z.copy()
    b.leaves(p, b.r.uniform(0, 6.28, k2), s, s * b.r.uniform(0.6, 1, k2), 0.03, 0, 0, tone, tone * 0.92)
    disc = gauss((b.z > z0).astype(F), 1.0)[..., None]
    a = a * (1 - 0.55 * disc) + b.col * 0.55 * disc
    # grass: tufts root on shelves, rise, arch outwards and hang over the edge
    b = Bed(n, t, h, a, 17)
    U = b.r.uniform
    tk = 3400
    root = np.clip(shelf * 1.3 - 0.35, 0, 1) * smoothstep(-0.6, 1.0, noise(n, m(0.25), m(3.5), 1.1, 18)) ** 1.5 + 0.10 * np.clip(corner * wet - 0.3, 0, 1) + 0.0015 * mo
    tp = b.scatter(tk, root)
    per = 34
    kk = tk * per
    p = np.repeat(tp, per, 0) + np.stack([b.r.normal(0, m(0.035), kk), b.r.normal(0, m(0.012), kk)], 1)
    vig = np.repeat(np.clip(np.exp(b.r.normal(-0.25, 0.42, tk)), 0.28, 1.6), per)
    ang = np.pi / 2 + b.r.normal(0, 0.62, kk)
    bend = np.where(np.cos(ang) > 0, -1, 1) * U(0.6, 2.4, kk)              # tips turn over sideways and down
    green = np.repeat(b.tint((0.066, 0.086, 0.023), tk, 0.26, 0.18), per, 0)
    straw = np.repeat(b.tint((0.200, 0.165, 0.080), tk, 0.18, 0.08), per, 0)
    mix = (b.r.random((kk, 1)) < np.repeat(U(0.05, 0.75, (tk, 1)), per, 0))
    col = np.where(mix, straw, green) * np.exp(b.r.normal(0, 0.12, (kk, 1)))
    L = U(0.10, 0.30, kk) * vig
    b.ribbons(p, ang, L, U(0.004, 0.008, kk), bend, 0.004, U(0.03, 0.075, kk) * vig, U(0.015, 0.075, kk) * vig, 0.001, 0.6, col * 0.8, col * 1.3)
    # hanging thatch below the tufts
    k3 = tk * 9
    p = np.repeat(tp, 9, 0) + np.stack([b.r.normal(0, m(0.05), k3), b.r.normal(m(0.02), m(0.02), k3)], 1)
    c3 = b.tint((0.165, 0.130, 0.066), k3, 0.25, 0.08)
    b.ribbons(p, -np.pi / 2 + b.r.normal(0, 0.35, k3), U(0.06, 0.20, k3), 0.006, b.r.normal(0, 0.5, k3), 0.030, U(0.03, 0.05, k3), 0.006, 0.0, 0.5, c3, c3 * 0.9)
    veg = np.maximum(mo, gauss((b.flag >= 0).astype(F) * (b.z > h + 1e-5), 1.0))
    ext = np.maximum(b.z - h, 0)
    h = h + 0.35 * gauss(ext, 1.2) + 0.30 * gauss(ext, 5.0)
    a = b.col.astype(F)
    mean = a.mean((0, 1))
    l = np.log(np.maximum(a, 0.004) / mean)
    y2 = l @ LUM
    l = l + (soft(y2 * 0.95, 1.1, 0.45) - y2)[..., None]
    log.append(f"ledges: beds {k}, moss {mo.mean():.0%}, grass {(ext > 0.002).mean():.0%}, mean albedo {mean.round(3)}")
    return finish("ledges", l.astype(F), h, veg + 0.12 * noise(n, 3, 30, 0.6, 19), size, 2.0, mean, 0.8, (0.76, 0.95),
                  meta=dict(sources=[s.name for s in src] + ["rock_face_03", "Moss001"])), log


@njit(parallel=True, fastmath=True, cache=True)
def _cells(n, gx, gy, sx, sy, dx, dy):
    """Nearest and second nearest site of a jittered gx x gy grid on the torus, anisotropic metric in texels.
    Returns site id, border distance (texels, to the bisector) and the offset from the site."""
    idx = np.empty((n, n), np.int32)
    bd = np.empty((n, n), np.float32)
    ox = np.empty((n, n), np.float32)
    oy = np.empty((n, n), np.float32)
    cx = n / gx; cy = n / gy
    for y in prange(n):
        for x in range(n):
            u = x + dx[y, x]; v = y + dy[y, x]
            iu = int(np.floor(u / cx)); iv = int(np.floor(v / cy))
            a = 1e18; b = 1e18; k = 0; ax = 0.0; ay = 0.0; bx = 0.0; by = 0.0
            for j in range(-2, 3):
                for i in range(-2, 3):
                    ci = (iu + i) % gx; cj = (iv + j) % gy
                    px_ = (iu + i + sx[cj, ci]) * cx - u
                    py_ = ((iv + j + sy[cj, ci]) * cy - v) * (cx / cy)
                    d = px_ * px_ + py_ * py_
                    if d < a:
                        b = a; bx = ax; by = ay
                        a = d; k = cj * gx + ci; ax = px_; ay = py_
                    elif d < b:
                        b = d; bx = px_; by = py_
            idx[y, x] = k
            e = np.sqrt((bx - ax) ** 2 + (by - ay) ** 2) + 1e-6
            bd[y, x] = (b - a) / (2 * e)
            ox[y, x] = -ax; oy[y, x] = ay * (cy / cx)
    return idx, bd, ox, oy


def cells(n, gx, gy, seed, dx, dy, jitter=0.85):
    r = np.random.default_rng(seed)
    j = lambda: (0.5 + jitter * (r.random((gy, gx)) - 0.5)).astype(F)
    return _cells(n, gx, gy, j(), j(), dx, dy)


def macro_cliff(raw):
    """Large relief of a Lauterbrunnen wall, 128 m: beds with recessed marl partings, joint-bounded pillars and slabs,
    rockfall scars with overhanging roofs, a few water-worn gullies, and real rock relief scaled up inside every block."""
    size, n = 128.0, N
    t = size / n
    m = lambda a: a / t
    r = np.random.default_rng(4)
    log = []
    zero = np.zeros((n, n), F)
    # real relief, scaled up: fractured rock looks the same at 9 m and at 40 m
    src = [
        Source(raw, "Rock023", t, 1.0, 5.0, slope=1.0, hp_m=20.0),
        Source(raw, "marble_cliff_03", t, 0.9, 7.0, slope=0.85, hp_m=20.0),
        Source(raw, "marble_cliff_05", t, 0.8, 2.6, slope=1.2, hp_m=20.0),
    ]
    c = quilt(src, n, (26 / t, 30 / t), seed=81, refine=26, log=log, reuse=0.9)
    c = equalise(c, t, 9.0, 0.7)
    base = integrate(c[..., 0], c[..., 1], t)
    base -= gauss(base, m(20) / 5.3)
    # beds
    e = np.cumsum(np.exp(r.normal(np.log(3.4), 0.62, 90)))
    k = int(np.searchsorted(e, size))
    e = np.concatenate([[0], e[:k] / e[k - 1]])
    out = r.normal(0, 0.34, k)
    y = (np.arange(n)[::-1] + 0.5) / n
    dip = noise(n, m(18), m(90), 1.6, 5, aniso=(2.2, 1.0)) * 1.1 / size + noise(n, m(1.5), m(8), 1.2, 6, aniso=(1.6, 1.0)) * 0.10 / size
    v = (y[:, None] + dip) % 1.0
    i = np.clip(np.searchsorted(e, v.ravel(), side="right").reshape(v.shape) - 1, 0, k - 1)
    f = (v - e[i]) / (e[i + 1] - e[i])
    th = (e[i + 1] - e[i]) * size
    d_top, d_bot = (1 - f) * th, f * th
    part = np.where(r.random(k) < 0.45, r.uniform(0.40, 1.0, k), r.uniform(0.06, 0.28, k))     # how deep the parting above is weathered out
    along = 0.12 + 0.88 * smoothstep(-0.7, 0.9, noise(n, m(5), m(30), 1.2, 7, aniso=(2.0, 1.0)))
    below = part[(i - 1) % k]
    bed = out[i] - part[i] * along * np.exp(-(d_top / 0.45) ** 1.5) - below * along * np.exp(-(d_bot / 0.30) ** 1.5)
    # pillars and slabs between vertical joints, two sizes
    wx = noise(n, m(4), m(30), 1.5, 11, aniso=(1.0, 2.0)) * m(1.1) + noise(n, m(0.5), m(4), 1.2, 12) * m(0.14)
    wy = noise(n, m(3), m(20), 1.4, 13, aniso=(2.0, 1.0)) * m(1.3)
    A, ab, ax, ay = cells(n, 11, 4, 21, wx, wy)
    B, bb, bx, by = cells(n, 27, 13, 22, wx * 0.7, wy * 0.7)
    def blocks(idx, ox, oy, count, off, tilt, seed):
        g = np.random.default_rng(seed)
        return (g.normal(0, off, count)[idx] + g.normal(0, tilt, count)[idx] * ox * t + g.normal(0, tilt * 0.6, count)[idx] * oy * t).astype(F)
    pil = blocks(A, ax, ay, 44, 0.42, 0.040, 31) - 0.60 * np.exp(-(ab * t / 0.40) ** 1.2)
    sla = blocks(B, bx, by, 351, 0.24, 0.040, 32) - 0.24 * np.exp(-(bb * t / 0.18) ** 1.2)
    # rockfall scars: whole blocks missing, roof on top
    g = np.random.default_rng(33)
    gone = (g.random(351) < 0.11) * g.uniform(0.45, 1.05, 351)
    scar = -gone[B] * smoothstep(0.0, 0.5, bb * t)
    # water-worn gullies: soft, running down, wandering
    gu = zero.copy()
    xs = np.arange(n)[None] * t
    for j, (x0, w, dd) in enumerate(((17.0, 3.4, 1.9), (49.0, 2.2, 1.2), (71.0, 4.0, 2.1), (108.0, 2.8, 1.5))):
        path = x0 + (noise(n, m(10), m(60), 1.5, 40 + j)[:, :1]) * 2.4
        q = np.abs((xs - path + size / 2) % size - size / 2) / (w * (1 + 0.25 * noise(n, m(6), m(40), 1.3, 50 + j)[:, :1]))
        gu = np.maximum(gu, 0.45 * dd * np.exp(-q ** 2))
    big = noise(n, m(24), m(110), 1.2, 61, aniso=(1.0, 1.7))
    h = 0.62 * base + bed + pil + sla + scar - gu + 0.16 * big
    # weathering: edges lose a little rock, faces keep their planes
    for s, w in ((1.2, 0.55), (2.6, 0.30)):
        lo = gauss(h, s)
        h = np.where(h > lo, h * (1 - w) + lo * w, h * (1 - 0.35 * w) + lo * 0.35 * w)
    h = h - np.median(h)
    h = np.where(h > 0, soft(h, 0.95, 0.4), soft(h, 2.55, 0.5))       # -2.55 .. +0.95 m
    lo, hi = float(h.min()), float(h.max())
    log.append(f"macro_cliff: {k} beds, relief {hi-lo:.1f} m, std {h.std():.2f} m")
    l = np.zeros((n, n, 3), F) + 0.04 * noise(n, 2, 30, 0.6, 71)[..., None]
    return finish("macro_cliff", l, h, base, size, 12.0, np.array([0.33, 0.315, 0.285]), 9.0, (0.8, 0.95),
                  meta=dict(sources=[s.name for s in src])), log


if __name__ == "__main__":
    for k in sys.argv[2:]:
        t0 = time.time()
        L, log = globals()[k](sys.argv[1])
        save_layer(sys.argv[1], L)
        print("\n".join(log))
        print(stats(L), f"[{time.time()-t0:.0f} s]", flush=True)
