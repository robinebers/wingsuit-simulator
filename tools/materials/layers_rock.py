"""Cliff layers: 0 limestone_a, 1 limestone_b, 2 gneiss.   usage: python -I layers_rock.py <raw_dir> key [key ...]

Hue variation (chroma) is kept low on purpose: the terrain shader multiplies a wall layer at three scales at once.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quilt import *  # noqa: E402,F403
from finish import finish, save_layer, stats  # noqa: E402


def micro(raw, name, n, px, periods, max_wave_m=0.45, slope=1.0, contrast=0.1, chroma=0.5):
    """Fine grain from one scan, repeated `periods` times over the tile. Only wavelengths below max_wave_m survive, so
    the repetition cannot be seen, but every patch gets the same skin."""
    m = n // periods
    s = scan(raw, name)
    k = n * px / periods / s["size"]  # uniform stretch that makes it fit
    h = resize_periodic(s["h"] * k, m)
    a = np.maximum(resize_periodic(s["alb"], m), 1e-3)
    l, _ = delight(a, h, px, 0.4)
    sg = max_wave_m / px / 5.3
    h = h - gauss(h, sg)
    l = l - gauss(l, sg)
    y = l @ LUM
    l = (soft(y * contrast / y.std(), 0.5, 0.5)[..., None] + (l - y[..., None]) * chroma)
    p, q = slopes(h, px)
    t = lambda x: np.tile(x, (periods, periods) + (1,) * (x.ndim - 2))
    return t(p * slope), t(q * slope), t(l)


@njit(fastmath=True, cache=True)
def _streaks(n, m, xs, y0, ln, wd, amp, seed, wob):
    out = np.zeros((n, m), np.float32)
    for i in range(xs.shape[0]):
        L = int(ln[i])
        c = xs[i]
        for k in range(L):
            t = k / L
            y = (int(y0[i]) + k) % n
            # sharp start under a ledge, long fade towards the bottom, slowly breathing width
            a = amp[i] * min(1.0, k / (0.02 * L + 1)) * (1 - t) ** 0.8
            w = wd[i] * (0.75 + 0.5 * wob[y, int(c) % m]) * (1 + 0.5 * t)
            cc = c + wob[(y * 1) % n, (int(c) + 517) % m] * wd[i] * 0.5
            x0 = int(cc - 2.2 * w) - 1
            for x in range(x0, int(cc + 2.2 * w) + 2):
                d = abs(x - cc) / w
                if d < 2.2:
                    v = a * (1.0 if d < 0.55 else np.exp(-((d - 0.55) / 0.55) ** 2))
                    xx = x % m
                    if v > out[y, xx]:
                        out[y, xx] = v
    return out


def streaks(n, px, seed, count, width_m, length_m, clusters=9):
    """Water streaks ("Tintenstriche"): straight down, clustered, soft-edged, 0..1, periodic."""
    r = np.random.default_rng(seed)
    cx = r.uniform(0, n, clusters)
    xs = (cx[r.integers(clusters, size=count)] + r.normal(0, n / clusters / 2.6, count)) % n
    w = np.exp(r.uniform(np.log(width_m[0]), np.log(width_m[1]), count)) / px / 2
    ln = np.exp(r.uniform(np.log(length_m[0]), np.log(length_m[1]), count)) / px
    amp = r.uniform(0.3, 1.0, count)
    wob = np.clip(noise(n, 0.6 / px, 6 / px, 1.2, seed + 7, aniso=(0.3, 1.0)) * 0.4 + 0.5, 0, 1)
    s = _streaks(n, n, xs.astype(F), r.uniform(0, n, count).astype(F), ln.astype(F), w.astype(F), amp.astype(F), seed, wob)
    br = noise(n, 0.04 / px, 1.2 / px, 0.9, seed + 9, aniso=(1.0, 3.0))
    return np.clip(s * (1 + 0.28 * br), 0, 1.1).astype(F)


def limestone_a(raw, seed=22):
    """Blocky, bedded grey limestone: beds 0.4 to 1.5 m, joints, small ledges. 20 m."""
    size, n = 20.0, N
    t = size / n
    log = []
    src = [
        Source(raw, "Rock023", t, 1, 1.55, slope=1.1, contrast=0.19, chroma=0.55, hp_m=3.5),
        Source(raw, "marble_cliff_03", t, 1, 2.0, contrast=0.19, chroma=0.22, hp_m=3.5),
        Source(raw, "marble_cliff_06", t, 1, 1.5, slope=0.7, contrast=0.19, chroma=0.20, hp_m=3.5),
        Source(raw, "marble_cliff_04", t, 1, 1.35, slope=0.75, contrast=0.17, chroma=0.20, hp_m=3.5),
    ]
    log += [f"{s.name} delight {s.info}" for s in src]
    c = quilt(src, n, (5.0 / t, 6.4 / t), seed=seed, refine=22, log=log, reuse=1.5,
              strata=[(0, 4.0), (1, 3.6), (3, 2.6), (0, 3.4), (2, 2.2), (1, 4.2)])
    c = equalise(c, t, 1.3, 0.75)
    p, q, l = micro(raw, "rock_face_03", n, t, 8, contrast=0.09)
    c[..., 0] += p; c[..., 1] += q; c[..., 2:5] += l
    h, l, r = finish_canvas(c, t, 9.0, limit=2.5)
    h = tame_holes(h, t, 0.6, 1.9)
    mean = np.array([0.315, 0.300, 0.272])
    return finish("limestone_a", l, h, -l @ LUM * 0.5 + r, size, 3.0, mean, 1.6, (0.72, 0.95),
                  meta=dict(sources=[s.name for s in src] + ["rock_face_03"])), log


def limestone_b(raw, seed=23):
    """Smooth, massive limestone with water streaks. 20 m."""
    size, n = 20.0, N
    t = size / n
    log = []
    src = [
        Source(raw, "marble_cliff_05", t, 1.0, 1.0, slope=1.15, contrast=0.13, chroma=0.38, hp_m=3.5),
    ]
    log += [f"{s.name} delight {s.info}" for s in src]
    c = quilt(src, n, (6.0 / t, 6.4 / t), seed=seed, refine=16, log=log, reuse=1.2)
    c = equalise(c, t, 1.6, 0.8)
    p, q, l = micro(raw, "rock_08", n, t, 16, contrast=0.07)
    c[..., 0] += p; c[..., 1] += q; c[..., 2:5] += l
    h, l, r = finish_canvas(c, t, 11.0, limit=2.8)
    h = tame_holes(h, t, 0.8, 2.0)
    # black streaks: hair-thin to hand-wide threads bundled in wet zones, broken up by the relief they run over
    thread = lambda s_, k, wd, ln, cl: streaks(n, t, s_, k, wd, ln, cl)
    zone = gauss(streaks(n, t, 5, 26, (0.35, 1.3), (6, 18), 7), 0.09 / t, 0.5 / t)
    a = 0.45 * zone + 0.55 * thread(6, 420, (0.012, 0.10), (2, 12), 7) * (0.25 + zone) + 0.35 * thread(8, 240, (0.01, 0.06), (1.5, 8), 30)
    rel = h - gauss(h, 0.25 / t)
    a = a * np.clip(1 - 0.5 * rel / rel.std() * 0.6, 0.25, 1.6)
    b = 0.6 * gauss(streaks(n, t, 57, 30, (0.2, 1.2), (3, 10), 8), 0.08 / t, 0.3 / t) + 0.4 * thread(58, 160, (0.015, 0.12), (1.5, 7), 8)
    w = thread(157, 140, (0.01, 0.09), (1, 6), 12)
    l = l - (a * 1.25)[..., None] * np.array([1.0, 0.97, 0.93], F) - (b * 0.5)[..., None] * np.array([0.10, 0.24, 0.46], F) + (w * 0.24)[..., None]
    mean = np.array([0.345, 0.330, 0.300])
    return finish("limestone_b", l, h, -a * 1.3 - 0.3 * b + 0.15 * r / r.std(), size, 3.0, mean, 1.6, (0.55, 0.93),
                  meta=dict(sources=[s.name for s in src] + ["rock_08"])), log


def gneiss(raw, seed=37):
    """High alpine gneiss and schist: fractured, foliated, frost shattered. 14 m."""
    size, n = 14.0, N
    t = size / n
    log = []
    src = [
        Source(raw, "Rock026", t, 1.0, 1.9, slope=1.2, contrast=0.13, chroma=0.6, hp_m=1.2, keep=0.05),
        Source(raw, "Rock024", t, 0.9, 2.0, contrast=0.19, chroma=0.35, hp_m=2.5),
        Source(raw, "marble_cliff_06", t, 0.6, 1.1, contrast=0.17, chroma=0.20, hp_m=2.5),
        Source(raw, "marble_cliff_02", t, 0.4, 1.9, contrast=0.17, chroma=0.20, hp_m=2.5),
    ]
    log += [f"{s.name} delight {s.info}" for s in src]
    c = quilt(src, n, (4.2 / t, 4.6 / t), seed=seed, refine=30, log=log, reuse=0.8, hflip=False)
    c = equalise(c, t, 1.3)
    p, q, l = micro(raw, "rock_face_03", n, t, 8, contrast=0.08)
    c[..., 0] += p; c[..., 1] += q; c[..., 2:5] += l
    h, l, r = finish_canvas(c, t, 6.0, limit=2.3)
    # gneissic banding: quartz-feldspar against biotite layers, folded by a long wave
    dy = noise(n, 1.2 / t, 9 / t, 1.6, 71) * 0.5 / t + noise(n, 0.2 / t, 1.0 / t, 1.2, 72) * 0.03 / t
    band = warp(noise(n, 0.015 / t, 0.35 / t, 0.35, 73, aniso=(26.0, 1.0)), np.zeros_like(dy), dy)
    m = smoothstep(-0.6, 0.9, noise(n, 1.0 / t, 6 / t, 1.0, 74))
    l = l + (0.075 * band * m)[..., None] * np.array([1.0, 1.0, 0.94], F)
    h = h + 0.0005 * band * m
    mean = np.array([0.172, 0.163, 0.149])
    return finish("gneiss", l, h, -l @ LUM * 0.5 + r, size, 2.6, mean, 1.3, (0.60, 0.92),
                  meta=dict(sources=[s.name for s in src] + ["rock_face_03"])), log


if __name__ == "__main__":
    for k in sys.argv[2:]:
        t0 = time.time()
        L, log = globals()[k](sys.argv[1])
        save_layer(sys.argv[1], L)
        print("\n".join(log))
        print(stats(L), f"[{time.time()-t0:.0f} s]", flush=True)
