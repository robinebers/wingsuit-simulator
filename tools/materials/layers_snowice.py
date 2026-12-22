"""Synthesised layers: 4 snow, 5 ice.   usage: python -I layers_snowice.py <raw_dir> key [key ...]

There is no usable CC0 scan of wind-packed alpine snow or bare glacier ice, so both are built numerically. Shapes and
wavelengths were matched by eye to native 10 cm aerial photos of the real snowfields and glaciers at the Jungfrau:
  snow: transverse ripples 1.5 to 2 m apart with a sharp lee step, a cross texture at 0.3 to 0.5 m, scoured strata.
  ice : rounded, bleached foliation ridges 0.4 to 1.5 m apart, sharp dirty troughs, blue clear-ice bands, cracks.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matlib import *  # noqa: E402,F403
from finish import finish, save_layer, stats  # noqa: E402


def phase_field(n, lam, spread, ang, seed, theta=np.pi / 2):
    """Phase and relative amplitude of a narrow-band random wave field: ripples of wavelength ~lam texels travelling along
    theta (image frame, +Y up), relative bandwidth `spread`, angular spread `ang` radians. Forks appear by themselves."""
    rng = np.random.default_rng(seed)
    s = sfft.fft2(rng.standard_normal((n, n), dtype=F), workers=W)
    fy = -sfft.fftfreq(n).astype(F)[:, None]
    fx = sfft.fftfreq(n).astype(F)[None]
    k = np.hypot(fx, fy)
    a = np.arctan2(fy, fx) - theta
    a = np.arctan2(np.sin(a), np.cos(a))
    g = np.exp(-0.5 * (np.log(np.maximum(k, 1e-9) * lam) / spread) ** 2 - 0.5 * (a / ang) ** 2)
    g[0, 0] = 0
    z = sfft.ifft2(s * g, workers=W)
    m = np.abs(z)
    return np.angle(z).astype(F), (m / np.sqrt((m ** 2).mean())).astype(F)


def ripple_profile(ph, lee=0.2, sharp=0.06):
    """Asymmetric wave of the phase, 0..1: a long convex rise and a short lee step. ph increases along the wind."""
    t = (ph / (2 * np.pi)) % 1.0
    up = np.clip(t / (1 - lee), 0, 1)
    rise = up ** 0.85 * (1 + 0.10 * np.sin(np.pi * up))
    d = np.clip((t - (1 - lee)) / lee, 0, 1)
    fall = 1 - d * d * (3 - 2 * d)
    return np.where(t < 1 - lee, rise, fall).astype(F)


@njit(parallel=True, fastmath=True, cache=True)
def _worley(n, cells, px_, py_):
    """Periodic F1, F2 (in cell units) and the id of the nearest point."""
    f1 = np.empty((n, n), np.float32)
    f2 = np.empty((n, n), np.float32)
    idx = np.empty((n, n), np.int32)
    for y in prange(n):
        for x in range(n):
            u = (x + 0.5) / n * cells
            v = (y + 0.5) / n * cells
            iu = int(u); iv = int(v)
            a = 1e9; b = 1e9; k = 0
            for j in range(-2, 3):
                for i in range(-2, 3):
                    cx = (iu + i) % cells; cy = (iv + j) % cells
                    dx = iu + i + px_[cy, cx] - u
                    dy = iv + j + py_[cy, cx] - v
                    d = dx * dx + dy * dy
                    if d < a:
                        b = a; a = d; k = cy * cells + cx
                    elif d < b:
                        b = d
            f1[y, x] = np.sqrt(a); f2[y, x] = np.sqrt(b); idx[y, x] = k
    return f1, f2, idx


def worley(n, cells, seed):
    r = np.random.default_rng(seed)
    return _worley(n, cells, r.random((cells, cells)).astype(F), r.random((cells, cells)).astype(F))


@njit(fastmath=True, cache=True)
def _cracks(n, x0, y0, a0, ln, wd, seed):
    """Signed-distance style splat of wandering cracks: returns 0..1 opening (1 = middle of a crack)."""
    out = np.zeros((n, n), np.float32)
    np.random.seed(seed)
    for i in range(x0.shape[0]):
        x = x0[i]; y = y0[i]; a = a0[i]
        L = int(ln[i])
        turn = 0.0
        for k in range(L):
            t = k / L
            w = wd[i] * min(1.0, 5 * t, 5 * (1 - t)) + 0.35
            turn = 0.97 * turn + 0.004 * np.random.randn()
            if np.random.random() < 0.010:
                a += 0.22 * np.random.randn()
            a += turn * 0.10 + 0.05 * (a0[i] - a)
            x += np.cos(a); y -= np.sin(a)
            r = int(w * 2 + 2)
            for j in range(-r, r + 1):
                for m in range(-r, r + 1):
                    d = np.hypot(int(x) + m - x, int(y) + j - y)
                    v = 1 - d / (w + 0.5)
                    if v > 0:
                        v = min(1.0, v * 1.6)
                        yy = (int(y) + j) % n; xx = (int(x) + m) % n
                        if v > out[yy, xx]:
                            out[yy, xx] = v
    return out


def snow(raw):
    """Wind-packed alpine snow: transverse ripples cut into sastrugi, scoured crusts, pockets of fresh drift. 12.8 m.
    The wind blows towards +V. Crests run along U and the steep lee faces look towards +V, which is north when V is
    mapped to north, as on the real snowfields."""
    from winderosion import erode
    size, n = 12.8, N
    t = size / n
    m = lambda metres: metres / t
    # 1. deposition at half resolution, wind along +column
    k = n // 2
    d = size / k
    q = lambda metres: metres / d
    ph, am = phase_field(k, q(1.55), 0.20, 0.17, 12, theta=0.0)
    dw = noise(k, q(0.35), q(2.2), 1.5, 3, aniso=(1.4, 1.0)) * q(0.055)
    v = warp(np.stack([np.cos(ph), np.sin(ph), am], -1), dw, np.zeros_like(dw))
    ph, am = np.arctan2(v[..., 1], v[..., 0]), np.clip(v[..., 2], 0, 1.35) ** 0.8
    h = 0.078 * am * (ripple_profile(ph, 0.16) - 0.45) + 0.016 * noise(k, q(0.8), q(4), 1.6, 21)
    h += 0.004 * noise(k, q(0.12), q(0.9), 1.2, 22, aniso=(2.5, 1.0))
    # 2. erosion: one pass of broad tongues, one of finer flutes
    e = erode(h, d, 5, 170, 0.125, 6.0, 1.1, 0.10, gust_lam=(0.30, 1.6))
    e = erode(e, d, 9, 70, 0.026, 4.0, 0.8, 0.05, gust_lam=(0.10, 0.5))
    # 3. fresh drift fills the hollows
    lowm = gauss(e, q(0.55), q(0.32))
    level = lowm - 0.0060 + 0.012 * noise(k, q(0.7), q(4), 1.3, 31)
    w = 0.004
    x = np.clip((e - level) / w, -40, 40)
    drift = level + w * np.logaddexp(0, x) - w * 0.2
    fresh = 1 / (1 + np.exp(x))
    e2 = np.where(x > 30, e, drift)
    h = resize_periodic(np.rot90(e2).copy(), n)
    fresh = np.clip(resize_periodic(np.rot90(fresh).copy().astype(F), n), 0, 1)
    worn = np.clip(resize_periodic(np.rot90(np.maximum(gauss(e, q(0.12)) - e, 0)).copy().astype(F), n), 0, None)
    # 4. small ripples in the drift, cross texture and grain
    p2, a2 = phase_field(n, m(0.36), 0.33, 0.55, 33, theta=np.pi / 2 + 0.35)
    h += 0.0040 * np.clip(a2, 0, 1.6) * (ripple_profile(p2, 0.3) - 0.5) * (1 - 0.5 * fresh)
    p3, a3 = phase_field(n, m(0.11), 0.16, 0.20, 61, theta=np.pi / 2 - 0.15)
    shelter = fresh * smoothstep(-0.2, 1.1, noise(n, m(0.7), m(3.5), 1.2, 62))
    h += 0.0030 * np.clip(a3, 0, 1.4) * (ripple_profile(p3, 0.28) - 0.5) * shelter
    crumbs = np.maximum(noise(n, m(0.012), m(0.05), 0.6, 72) - 1.6, 0) * (1 - fresh) * smoothstep(-0.2, 1.0, noise(n, m(0.6), m(3), 1, 73))
    h += 0.0004 * noise(n, 1.4, 6, 0.3, 71) * (0.5 + 0.8 * (1 - fresh)) + 0.0032 * crumbs
    h = gauss(h, 0.6)
    # colour: dense scoured snow is slightly darker and bluer than drift, crusts hold a trace of dust
    old = 1 - fresh
    wn = np.clip(worn / 0.006, 0, 1.5)
    l = -(0.050 * (old - old.mean()) + 0.055 * wn)[..., None] * np.array([1.25, 1.0, 0.60], F)
    dust = np.maximum(noise(n, m(0.03), m(0.5), 0.8, 81) - 1.2, 0) * old
    l = l - (0.030 * dust)[..., None] * np.array([0.75, 1.0, 1.4], F) + (0.010 * noise(n, m(0.012), m(0.4), 0.6, 82))[..., None]
    # wind crust is glazed, drift is matt
    rough = 1.2 * fresh - smoothstep(-0.4, 1.2, noise(n, m(0.35), m(2.5), 1.1, 91)) * old + 0.10 * noise(n, m(0.02), m(0.2), 0.6, 92)
    mean = np.array([0.835, 0.845, 0.860])
    return finish("snow", l.astype(F), h, rough, size, 2.0, mean, 0.9, (0.40, 0.90), meta=dict(sources=[]))


def ice(raw):
    """Bare, weathered glacier ice. 12.8 m. Foliation ridges run along V."""
    size, n = 12.8, N
    t = size / n
    m = lambda metres: metres / t
    dx = noise(n, m(1.5), m(8), 1.8, 3, aniso=(1.0, 2.6)) * m(0.16) + noise(n, m(0.15), m(1.2), 1.4, 4, aniso=(1.0, 3.0)) * m(0.016)
    zero = np.zeros((n, n), F)
    # ridges: rounded tops, sharp troughs, three interleaved widths
    def ridge(lam, seed, spread, ang):
        ph, am = phase_field(n, m(lam), spread, ang, seed, theta=0.0)
        v = np.stack([np.cos(ph), np.sin(ph), am], -1)
        v = warp(v, dx, zero)
        ph = np.arctan2(v[..., 1], v[..., 0])
        c = np.abs(np.cos(ph / 2))               # 0 at the trough, V shaped
        return c, np.clip(v[..., 2], 0, 1.4)
    c1, a1 = ridge(1.25, 12, 0.42, 0.085)
    c2, a2 = ridge(0.46, 13, 0.40, 0.10)
    c3, a3 = ridge(0.15, 14, 0.40, 0.11)
    prof = lambda c, k: 1 - (1 - np.minimum(c, 1)) ** k
    brk = 0.35 + 0.65 * smoothstep(-0.9, 0.7, noise(n, m(1.0), m(4), 1.2, 22))
    a1, a2 = a1 * brk, a2 * brk
    h = 0.098 * a1 * (prof(c1, 2.6) - 0.75) + 0.030 * a2 * (prof(c2, 2.2) - 0.7) + 0.0065 * a3 * (prof(c3, 2.0) - 0.7)
    h += 0.03 * noise(n, m(1.2), m(5), 1.5, 21)
    # ablation hollows: scallops with cusped rims
    f1, f2, _ = worley(n, 74, 31)
    g1, _, _ = worley(n, 190, 32)
    wx, wy = noise(n, m(0.1), m(0.5), 1.0, 33) * m(0.02), noise(n, m(0.1), m(0.5), 1.0, 34) * m(0.02)
    f1, g1 = warp(f1, wx, wy), warp(g1, wx, wy)
    crust = smoothstep(-0.7, 0.9, noise(n, m(0.6), m(4), 1.1, 35))
    h += 0.034 * (f1 ** 2 - 0.25) * (0.45 + 0.55 * crust) + 0.0115 * (g1 ** 2 - 0.25) * (0.3 + 0.7 * crust)
    h += 0.0011 * noise(n, 2, 14, 0.5, 36) * crust
    # cracks: transverse, a few of them open
    r = np.random.default_rng(5)
    k = 30
    ck = _cracks(n, r.uniform(0, n, k), r.uniform(0, n, k), r.normal(0.10, 0.16, k) + np.pi * r.integers(0, 2, k), m(1) * np.exp(r.uniform(np.log(0.8), np.log(6), k)),
                 m(1) * np.exp(r.uniform(np.log(0.0015), np.log(0.007), k)), 7)
    ck = np.maximum(gauss(ck, 0.8), 0)
    ck = ck * (0.35 + 0.65 * smoothstep(-0.6, 0.8, noise(n, m(0.2), m(1.5), 1.0, 8)))   # healed in places
    h -= 0.020 * ck
    # cryoconite holes and grit
    f, _, ids = worley(n, 30, 41)
    rr = np.random.default_rng(42)
    rad = np.where(rr.random(900) < 0.16, np.exp(rr.uniform(np.log(0.03), np.log(0.13), 900)), 0.0).astype(F)[ids]
    hole = smoothstep(1.0, 0.72, f / np.maximum(rad, 1e-4)) * (rad > 0)
    h -= hole * np.minimum(0.16 * rad, 0.05) * 2.2
    trough = np.clip((1 - c1) * a1 * 1.15 + 0.35 * (1 - c2) * a2 - 0.25, 0, 1)
    s, _, sid = worley(n, 210, 51)
    srad = np.where(rr.random(210 * 210) < 0.030, rr.uniform(0.16, 0.46, 210 * 210), 0).astype(F)[sid]
    keep = smoothstep(0.05, 0.45, trough + 0.25 * noise(n, m(0.5), m(3), 1.0, 52))
    grit = np.sqrt(np.clip(1 - (s / np.maximum(srad, 1e-4)) ** 2, 0, 1)) * (srad > 0) * (keep > 0.45)
    h += grit * srad * (size / 210) * 0.65
    h = gauss(h, 0.7)
    # colour, absolute linear albedo first
    bleached = np.array([0.430, 0.445, 0.448], F)
    blue = np.array([0.215, 0.275, 0.305], F)
    dirt = np.array([0.135, 0.124, 0.108], F)
    # clear-ice bands follow the foliation
    u = noise(n, m(0.05), m(0.9), 0.7, 61, aniso=(1.0, 11.0))
    band = smoothstep(0.55, 1.35, warp(u, dx, zero))
    clear = np.clip(band * 0.9 + smoothstep(0.25, 0.8, trough) * 0.55 + 0.35 * (1 - crust) + 0.45 * ck, 0, 1)
    clear *= 0.85 + 0.15 * noise(n, m(0.02), m(0.2), 0.7, 62)
    a = bleached * (1 - clear[..., None]) + blue * clear[..., None]
    white = np.clip(smoothstep(0.9, 1.7, warp(noise(n, m(0.03), m(0.5), 0.6, 63, aniso=(1.0, 14.0)), dx, zero)), 0, 1)
    a = a * (1 - 0.6 * white[..., None]) + np.array([0.52, 0.535, 0.535], F) * 0.6 * white[..., None]
    fil = warp(noise(n, m(0.02), m(0.35), 0.7, 64, aniso=(1.0, 7.0)), dx, zero)         # dirt lies in filaments along the foliation
    d = np.clip(smoothstep(0.10, 1.05, trough + 0.10 + 0.30 * fil) * 0.42 + 0.06 * np.maximum(fil, 0) + 0.85 * hole, 0, 0.90)
    a = a * (1 - d[..., None]) + dirt * d[..., None]
    st = np.exp(0.35 * noise(n, 2, 20, 0.4, 66))[..., None] * np.array([0.17, 0.165, 0.155], F)
    a = np.where((grit > 0.12)[..., None], st, a)
    a = a * np.exp(0.055 * noise(n, m(0.012), m(0.12), 0.5, 67))[..., None]
    mean = a.mean((0, 1))
    l = np.log(np.maximum(a / mean, 0.12))
    l = soft_log(l, 0.62)
    wet = np.clip(clear * 1.1 - d * 0.8 - crust * 0.35, 0, 1)
    rough = -wet + 0.45 * d + 0.10 * noise(n, m(0.02), m(0.2), 0.6, 71)
    return finish("ice", l.astype(F), h, rough, size, 2.2, mean, 0.9, (0.16, 0.78), meta=dict(sources=[]))


def soft_log(l, k):
    """Compress log contrast so that ratios stay inside 0..2 after high-pass."""
    y = l @ LUM
    y2 = np.where(y > 0, k * np.tanh(y / k), 1.25 * k * np.tanh(y / (1.25 * k)))
    return l + (y2 - y)[..., None]


if __name__ == "__main__":
    for k in sys.argv[2:]:
        t0 = time.time()
        L = globals()[k](sys.argv[1])
        save_layer(sys.argv[1], L)
        print(stats(L), f"[{time.time()-t0:.0f} s]", flush=True)
