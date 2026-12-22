"""Synthesised plant layers: 6 meadow, 7 forest.   usage: python -I layers_plants.py <raw_dir> key [key ...]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quilt import *  # noqa: E402,F403
from plants import Bed  # noqa: E402
from finish import finish, detail_from_log, save_layer, stats  # noqa: E402

FLOWER = 1  # marks petals


def canopy(z, soft_px=1.0, broad_px=3.5, mix=0.55, k=1.0):
    """Effective surface of a leafy layer. A raw z-buffer of blades is all cliffs; light sees a softer hull."""
    return k * (mix * gauss(z, soft_px) + (1 - mix) * gauss(z, broad_px))


def meadow(raw):
    """Flowery alpine meadow seen from above. 4 m."""
    size, n = 4.0, N
    t = size / n
    m = lambda a: a / t
    r = np.random.default_rng(1)
    U = r.uniform
    g = 0.016 * noise(n, m(0.35), m(1.8), 1.5, 2) + 0.004 * noise(n, m(0.04), m(0.3), 1.0, 3)
    soil = np.array([0.048, 0.042, 0.014], F) * np.exp(0.35 * noise(n, 2, m(0.1), 0.6, 4))[..., None]
    thatch = np.array([0.094, 0.086, 0.025], F) * np.exp(0.3 * noise(n, 2, m(0.05), 0.5, 5))[..., None]
    w = smoothstep(-0.4, 0.6, noise(n, m(0.02), m(0.25), 0.8, 6))[..., None]
    b = Bed(n, t, g, soil * (1 - w) + thatch * w, 7)
    lush = np.clip(0.55 + 0.30 * noise(n, m(0.25), m(1.4), 1.0, 8), 0.12, 1)
    comb = noise(n, m(0.5), m(2.0), 1.3, 9)          # neighbouring blades lean the same way
    lean = lambda p, s: 2.2 * comb[p[:, 1].astype(int) % n, p[:, 0].astype(int) % n] + r.normal(0, s, len(p))
    # dead stems and thatch
    k = 26000
    p = b.scatter(k)
    b.ribbons(p, U(0, 6.28, k), U(0.02, 0.09, k), U(0.0012, 0.0026, k), r.normal(0, 0.5, k), 0.0, U(0.002, 0.012, k), U(0, 0.006, k), 0.0, 0.3,
              b.tint((0.140, 0.128, 0.038), k, 0.3, 0.06), b.tint((0.180, 0.162, 0.052), k, 0.3, 0.06))
    # short dense grass
    k = 150000
    p = b.scatter(k, lush)
    c = b.tint((0.052, 0.092, 0.017), k, 0.22, 0.13)
    b.ribbons(p, lean(p, 1.2), U(0.025, 0.075, k), U(0.0016, 0.0030, k), r.normal(0, 0.7, k), 0.0, U(0.018, 0.042, k), U(0.014, 0.044, k), 0.0008, 0.55, c * 0.80, c * 1.22)
    # white clover, in patches: three leaflets on short stalks
    k = 5200
    p = b.scatter(k, smoothstep(0.35, 1.3, noise(n, m(0.2), m(1.2), 1.0, 11)))
    a0, zc, s = U(0, 6.28, k), U(0.030, 0.052, k), U(0.0055, 0.0095, k)
    c = b.tint((0.046, 0.098, 0.022), k, 0.15, 0.07)
    for j in range(3):
        a = a0 + j * 2.094
        b.leaves(b.offset(p, a, s * 0.95), a, s, s * 0.82, zc + r.normal(0, 0.002, k), -0.0012, 0.0015, c * 0.95, c * 1.12, notch=0.16, vein=2)
    # lady's mantle: round, pleated, blue-green
    k = 620
    p = b.scatter(k, smoothstep(0.2, 1.2, noise(n, m(0.25), m(1.3), 1.0, 12)))
    a0, zc, s = U(0, 6.28, k), U(0.030, 0.056, k), U(0.016, 0.034, k)
    c = b.tint((0.058, 0.108, 0.036), k, 0.14, 0.05)
    for j in range(8):
        a = a0 + j * 0.70
        b.leaves(b.offset(p, a, s * 0.52), a, s * 0.52, s * 0.26, zc, 0.0035, 0.0020, c * 0.92, c * 1.16, vein=1)
    # plantain and hawkbit rosettes
    k = 330
    p = b.scatter(k)
    for j in range(8):
        a = U(0, 6.28, k)
        c = b.tint((0.055, 0.105, 0.022), k, 0.14, 0.08)
        L = U(0.05, 0.11, k)
        b.ribbons(p, a, L, L * U(0.15, 0.24, k), r.normal(0, 0.4, k), 0.012, U(0.022, 0.042, k), U(0.006, 0.026, k), 0.0022, 0.6, c * 0.85, c * 1.12)
    # tall grass in tufts
    tk = 1500
    tp = b.scatter(tk, lush)
    k = tk * 30
    p = np.repeat(tp, 30, 0) + r.normal(0, m(0.010), (k, 2))
    c = np.repeat(b.tint((0.062, 0.108, 0.020), tk, 0.22, 0.15), 30, 0) * np.exp(r.normal(0, 0.10, (k, 1)))
    b.ribbons(p, lean(p, 1.0), U(0.07, 0.19, k), U(0.0022, 0.0042, k), r.normal(0, 0.8, k), 0.004, U(0.045, 0.085, k), U(0.012, 0.070, k), 0.0012, 0.6, c * 0.75, c * 1.30)
    k = 2600                                          # seed stalks, straw coloured
    p = b.scatter(k)
    b.ribbons(p, lean(p, 0.7), U(0.08, 0.22, k), 0.0021, r.normal(0, 0.3, k), 0.01, U(0.05, 0.09, k), U(0.05, 0.10, k), 0.0, 0.15,
              b.tint((0.15, 0.15, 0.045), k, 0.2), b.tint((0.26, 0.23, 0.085), k, 0.25))
    # flowers sit in the canopy, not on poles: a height field cannot show stalks. No single showpiece.
    b.g = gauss(b.z, 5.0) + 0.004
    drift = lambda s_, lo=-0.3: smoothstep(lo, 1.1, noise(n, m(0.3), m(1.6), 1.0, s_))

    def rosette(p, petals, L, wid, z, col, eye, eye_r, tip=1.0, notch=0.0):
        k_ = len(p)
        a0_ = U(0, 6.28, k_)
        c_ = b.tint(col, k_, 0.07, 0.03)
        for j_ in range(petals):
            a_ = a0_ + j_ * 2 * np.pi / petals + r.normal(0, 0.05, k_)
            b.leaves(b.offset(p, a_, L * 0.55), a_, L * 0.5, wid * 0.5, z, r.normal(0, 0.0015, k_), 0.001, c_, c_ * tip, notch=notch, flag=FLOWER)
        if eye is not None:
            b.leaves(p, 0.0, eye_r, eye_r, z + 0.003, 0.0, -0.002, b.tint(eye, k_, 0.08, 0.03), b.tint(np.array(eye) * 0.8, k_, 0.08, 0.03), flag=FLOWER)
    k = 250   # meadow buttercup
    rosette(b.scatter(k, drift(21)), 5, U(0.009, 0.0125, k), 0.0098, U(0.004, 0.010, k), (0.74, 0.50, 0.012), (0.55, 0.40, 0.03), 0.0032)
    k = 120   # hawkbit, many narrow rays in two rings
    p = b.scatter(k, drift(22))
    z = U(0.004, 0.010, k)
    rosette(p, 17, 0.0155, 0.0040, z, (0.76, 0.46, 0.010), None, 0)
    rosette(p, 13, 0.0100, 0.0040, z + 0.003, (0.74, 0.42, 0.010), None, 0)
    k = 74    # ox-eye daisy
    rosette(b.scatter(k, drift(23)), 19, U(0.017, 0.021, k), 0.0056, U(0.006, 0.012, k), (0.80, 0.80, 0.76), (0.72, 0.44, 0.012), 0.0072)
    # red clover heads: tight balls of florets
    k = 170
    p = b.scatter(k, drift(24))
    zc = U(0.0, 0.006, k)
    for j in range(70):
        th = np.arccos(1 - 0.93 * (j + 0.5) / 70)
        a = j * 2.39996
        d = 0.0118 * np.sin(th)
        q = b.offset(p, np.full(k, a), np.full(k, d))
        b.leaves(q, a, 0.0032, 0.0012, zc + 0.009 * np.cos(th), 0.0, 0.0, b.tint((0.50, 0.135, 0.330), k, 0.12, 0.05), b.tint((0.64, 0.30, 0.50), k, 0.12, 0.05), flag=FLOWER)
    # yarrow and caraway umbels: clouds of small white florets
    k = 64
    p = b.scatter(k, drift(25))
    zc = U(0.006, 0.012, k)
    for j in range(80):
        d = 0.026 * np.sqrt(U(0, 1, k))
        q = b.offset(p, U(0, 6.28, k), d)
        b.leaves(q, 0.0, 0.0025, 0.0025, zc + r.normal(0, 0.0015, k), 0.0, 0.0, (0.70, 0.71, 0.66), (0.78, 0.78, 0.74), flag=FLOWER)
    k = 80    # bearded bellflower and scabious, violet
    rosette(b.scatter(k, drift(26)), 5, U(0.010, 0.014, k), 0.0095, U(0.004, 0.010, k), (0.20, 0.165, 0.54), (0.55, 0.50, 0.60), 0.0028)

    alb = np.clip(b.col, 0.004, 0.85).astype(F)
    fl = b.flag == FLOWER
    h = canopy(b.z, 1.2, 5.0, 0.42, 0.62)
    grass_mean = alb[~fl].mean(0)
    mean = alb.mean((0, 1))
    a = alb * np.exp(0.05 * noise(n, 1.6, 8, 0.3, 31))[..., None]
    # Everything is a factor on the photo colour. Petals use the range up to 2 and are tinted against a green photo, so that
    # white stays neutral. (A mask for absolute petal colours was tried and dropped: it does not survive roughness mips.)
    petal = np.clip(0.25 * alb / np.array([0.100, 0.125, 0.045], F), 0.2, 1.98)
    l = np.log(a / grass_mean)
    y = l @ LUM
    l = l + ((soft(y * 0.92, 1.15, 0.45) - y)[..., None])
    d = np.where(fl[..., None], np.log(petal), l).astype(F)
    det = np.exp(d)
    s = 0.8 / t / 5.3 * 2
    f3 = fl[..., None].astype(F)
    for _ in range(4):  # local mean 1 over everything, but only the green texels are allowed to move
        lm = gauss(det, s)
        gf = np.maximum(gauss((1 - f3) * det, s) / np.maximum(lm, 1e-3), 0.3)
        det = np.where(fl[..., None], det, np.clip(det * (1 - (lm - 1) / gf), 0.05, 1.98))
    log = [f"meadow: flowers cover {fl.mean():.2%}, grass mean albedo {grass_mean.round(3)}, with flowers {mean.round(3)}"]
    L = finish("meadow", l, h, l @ LUM + 0.4 * noise(n, 2, 12, 0.4, 33), size, 0.8, mean, 0.10, (0.70, 0.86), ao_gain=1.15, detail=det.astype(F),
               meta=dict(sources=[]))
    return L, log


def forest(raw):
    """Alpine spruce forest floor: needle litter, moss cushions, wood sorrel, twigs and cones. 5 m."""
    size, n = 5.0, N
    t = size / n
    m = lambda a: a / t
    r = np.random.default_rng(3)
    U = r.uniform
    log = []
    # real litter as the lowest layer
    src = [Source(raw, "Ground077", t, 1.0, 1.0, slope=2.6, contrast=0.36, chroma=0.35, hp_m=0.8),
           Source(raw, "Ground068", t, 0.8, 1.0, slope=1.7, contrast=0.32, chroma=0.35, hp_m=0.8)]
    c = quilt(src, n, (1.3 / t, 1.3 / t), seed=43, refine=20, rot=True, log=log, reuse=0.6)
    lh, ll, _ = finish_canvas(c, t, 1.0, limit=3.0)
    litter = np.array([0.050, 0.031, 0.017], F) * np.exp(ll)
    g = 0.016 * noise(n, m(0.5), m(2.0), 1.3, 9) + lh + 0.0035 * noise(n, m(0.03), m(0.25), 0.8, 10)
    # moss cushions: rounded domes that merge
    f = 0.25 + noise(n, m(0.22), m(1.3), 0.9, 12) + 0.45 * noise(n, m(0.05), m(0.22), 0.8, 13)
    mo = smoothstep(-0.15, 0.85, f)
    dome = np.sqrt(np.clip((f + 0.15) / 1.4, 0, 1)) * mo
    lump = noise(n, m(0.035), m(0.13), 0.6, 14)
    g = g + 0.030 * dome + 0.0045 * lump * mo
    b = Bed(n, t, g, litter, 5)
    # needles, twice: old dark ones, then fresh orange-brown ones
    for k, col, z in ((130000, (0.040, 0.026, 0.016), 0.002), (70000, (0.088, 0.050, 0.023), 0.004), (22000, (0.130, 0.090, 0.050), 0.005)):
        p = b.scatter(k, np.clip(1.12 - mo, 0.05, 1))
        c0 = b.tint(col, k, 0.25, 0.08)
        b.ribbons(p, U(0, 6.28, k), U(0.010, 0.019, k), 0.0013, r.normal(0, 0.25, k), U(0, z, k), U(0, 2 * z, k), U(0, z, k), 0.0, 0.2, c0, c0 * 1.08)
    # moss fronds, short and dense, feathery at cushion scale
    k = 150000
    p = b.scatter(k, np.clip(mo * 1.05, 0, 1))
    kind = smoothstep(-0.5, 0.6, noise(n, m(0.25), m(1.2), 1.0, 15))[p[:, 1].astype(int), p[:, 0].astype(int)][:, None]
    c0 = b.tint((0.060, 0.084, 0.015), k, 0.22, 0.10) * (1 - kind) + b.tint((0.032, 0.062, 0.016), k, 0.22, 0.08) * kind
    b.ribbons(p, U(0, 6.28, k), U(0.007, 0.018, k), U(0.0018, 0.0036, k), r.normal(0, 0.6, k), 0.001, U(0.003, 0.009, k), U(0.002, 0.009, k), 0.0, 0.5, c0 * 0.7, c0 * 1.45)
    # wood sorrel: pale three-part leaves in drifts
    k = 1500
    p = b.scatter(k, smoothstep(0.3, 1.3, noise(n, m(0.3), m(1.4), 1.0, 16)))
    a0, zc, s = U(0, 6.28, k), U(0.007, 0.013, k), U(0.0065, 0.0115, k)
    c0 = b.tint((0.088, 0.160, 0.034), k, 0.14, 0.05)
    for j in range(3):
        a = a0 + j * 2.094
        b.leaves(b.offset(p, a, s * 1.0), a, s, s * 0.95, zc, -0.002, 0.0, c0 * 0.9, c0 * 1.1, notch=0.30, vein=1)
    # twigs with side twigs
    k = 620
    p = b.even(k, 4)
    a, L, w = U(0, 6.28, k), np.exp(U(np.log(0.04), np.log(0.34), k)), U(0.0032, 0.0080, k)
    c0 = b.tint((0.105, 0.086, 0.066), k, 0.28, 0.05)
    bend = r.normal(0, 0.35, k)
    b.ribbons(p, a, L, w, bend, 0.006, U(0.010, 0.024, k), 0.005, -0.003, 0.25, c0, c0 * 1.1)
    for j in range(5):
        u = U(0.15, 0.85, k)
        q = b.offset(p, a, L * u)
        sa = a + r.choice([-1, 1], k) * U(0.5, 1.1, k)
        b.ribbons(q, sa, L * U(0.10, 0.34, k), w * 0.48, r.normal(0, 0.4, k), 0.010, U(0.008, 0.020, k), 0.004, 0.0, 0.3, c0 * 0.95, c0 * 1.1)
    # spruce cones: overlapping scales on a spindle
    k = 26
    p = b.even(k, 30)
    a, L = U(0, 6.28, k), U(0.085, 0.130, k)
    c0 = b.tint((0.125, 0.072, 0.036), k, 0.22, 0.05)
    for i in range(24):
        u = (i + 0.5) / 24
        rad = 0.0165 * np.sin(np.pi * (0.10 + 0.84 * u)) ** 0.7
        for j in range(-2, 3):
            off = (j + 0.5 * (i % 2)) / 2.6
            q = b.offset(p, a, L * (u - 0.5))
            q = b.offset(q, a + np.pi / 2, rad * off)
            hgt = 0.013 + 0.016 * np.sqrt(max(0.0, 1 - min(abs(off), 1.0) ** 2)) * (rad / 0.0165)
            b.leaves(q, a, 0.0062, 0.0056, hgt, 0.0022, 0.0, c0 * 1.25, c0 * 0.75)
    alb = np.clip(b.col, 0.003, 0.6).astype(F)
    h = canopy(b.z, 1.0, 3.5, 0.5, 0.85)
    mean = alb.mean((0, 1))
    l = np.log(alb / mean)
    y = l @ LUM
    l = l + ((soft(y * 0.92, 1.05, 0.45) - y)[..., None])
    log.append(f"forest: mean albedo {mean.round(3)}, moss cover {mo.mean():.0%}")
    return finish("forest", l.astype(F), h, y + 0.5 * mo, size, 1.0, mean, 0.14, (0.86, 0.97), ao_gain=1.1,
                  meta=dict(sources=[s.name for s in src])), log


if __name__ == "__main__":
    for k in sys.argv[2:]:
        t0 = time.time()
        L, log = globals()[k](sys.argv[1])
        save_layer(sys.argv[1], L)
        print("\n".join(log))
        print(stats(L), f"[{time.time()-t0:.0f} s]", flush=True)
