"""Turn fused reflectance into the shipped albedo.

usage: python -I finish.py <imagery_dir> <shared_dir> stats
       python -I finish.py <imagery_dir> <shared_dir> <L0|L1> [procs]
1. stats: per surface class, mean and spread of brightness and colour of sunlit ground and of shaded ground, as smooth
   fields on the L1 square (8 m). Classes: bare (rock and scree), snow, ice, grass, forest.
2. Shaded pixels keep their own brightness detail, but colour and mean level are matched to sunlit ground of the same
   class nearby. Amplified noise is shrunk band by band (Wiener), half-shadow borders are bridged from both sides.
3. Near-vertical walls keep their large colour patches only: the photo is smeared there.
4. Absolute albedo per class. Crystalline rock (warm grey) is darker than limestone.
Writes <level>_albedo.npy, u8 sRGB.
"""
import sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import light as LT  # noqa: E402
from apply import window  # noqa: E402

cv2.setNumThreads(1)
GROUPS = {"bare": (0, 1, 6, 7, 9, 10, 8), "snow": (2,), "ice": (3,), "grass": (4,), "forest": (5,)}
GN = list(GROUPS)
LUT = np.zeros(256, np.uint8)
for i, k in enumerate(GN):
    for c in GROUPS[k]:
        LUT[c] = i
LV = {"L0": dict(size=16384, cell=.5, x0=-4608, z0=-4096, sc=1.), "L1": dict(size=8192, cell=2., x0=-8192, z0=-8192, sc=2.)}
YW = np.array([.3, .6, .1], np.float32)
SC = 8.                                                               # cell of the statistics fields
PAD = 64
ss = LT.smoothstep
_c = {}


def ycc(lin):
    """log luminance, log R/Y, log B/Y"""
    l = np.log(np.maximum(lin, 1.5e-3)); y = np.log(np.maximum(lin @ YW, 1.5e-3))
    return np.stack([y, l[..., 0] - y, l[..., 2] - y], -1).astype(np.float32)


def rgb(q):
    y = np.exp(q[..., 0]); r, b = np.exp(q[..., 1]), np.exp(q[..., 2])
    g = np.maximum((1 - .3 * r - .1 * b) / .6, .02)
    return np.stack([r, g, b], -1) * y[..., None]


def per3(f, a):
    """OpenCV takes at most 4 channels at a time."""
    if a.ndim == 2:
        return f(a)
    return np.concatenate([np.atleast_3d(f(np.ascontiguousarray(a[..., i:i + 3]))) for i in range(0, a.shape[-1], 3)], -1)


def fill(num, w, first):
    """Normalised smoothing that widens where data is thin. num (H, W, C) already weighted."""
    out = np.zeros_like(num); left = np.ones(w.shape, np.float32)
    for s, need in ((first, .06), (first * 2.5, .02), (first * 7, .004), (first * 20, .0003), (first * 60, 0)):
        k = max(int(s // 4), 1); h, v = w.shape
        dn = lambda a: per3(lambda b: cv2.resize(b, (max(v // k, 2), max(h // k, 2)), interpolation=cv2.INTER_AREA), a)
        up = lambda a: per3(lambda b: cv2.resize(b, (v, h), interpolation=cv2.INTER_LINEAR), a)
        ws = up(cv2.GaussianBlur(dn(w), (0, 0), s / k)); vs = up(per3(lambda b: cv2.GaussianBlur(b, (0, 0), s / k), dn(num))) / np.maximum(ws, 1e-9)[..., None]
        t = (left if need == 0 else left * np.clip(ws / need, 0, 1))
        out += vs * t[..., None]; left = left - t
    return out


def stats(src):
    t0 = time.time()
    f = np.load(src / "L1_fused.npy", mmap_mode="r"); aux = np.load(src / "L1_aux.npy", mmap_mode="r"); lab = LUT[np.load(src / "L1_surf.npy")]
    n = 2048; res = {}
    acc = {(g, k): np.zeros((n, n, 7), np.float32) for g in range(5) for k in "ls"}
    for r in range(0, 8192, 1024):                                      # 2 m rows to 8 m sums
        q = ycc(np.asarray(f[r:r + 1024]).astype(np.float32)); a = aux[r:r + 1024].astype(np.float32) / 255; L = lab[r:r + 1024]
        sun = ss(.3, .85, a[..., 1]) * (1 - a[..., 2]); shd = (1 - ss(.08, .3, a[..., 1])) * (1 - a[..., 2])
        for g in range(5):
            m = cv2.erode((L == g).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
            for k, w in (("l", sun * m), ("s", shd * m)):
                x = np.concatenate([q * w[..., None], q * q * w[..., None], w[..., None]], -1)
                acc[g, k][r // 4:r // 4 + 256] = per3(lambda b: cv2.resize(b, (n, 256), interpolation=cv2.INTER_AREA), x).reshape(256, n, 7)
    for g in range(5):
        for k in "ls":
            x = acc[g, k]; v = fill(x[..., :6], x[..., 6], 5.0 if k == "l" else 6.0)
            m, s = v[..., :3], np.sqrt(np.maximum(v[..., 3:] - v[..., :3] ** 2, 1e-4))
            res[f"{GN[g]}_{k}"], res[f"{GN[g]}_{k}s"] = m.astype(np.float32), s.astype(np.float32)
        w = acc[g, "l"][..., 6]; m = (acc[g, "l"][..., :3].sum((0, 1)) / w.sum()); m2 = acc[g, "s"][..., :3].sum((0, 1)) / max(acc[g, "s"][..., 6].sum(), 1)
        print("%-7s sunlit Y %.3f R/Y %.2f B/Y %.2f | shaded Y %.3f R/Y %.2f B/Y %.2f" % (GN[g], *np.exp(m), *np.exp(m2)))
    np.savez(src / "stats.npz", **res)
    print("stats", round(time.time() - t0, 1), "s")


def load(src, shared, level):
    _c.update(level=level, f=np.load(src / f"{level}_fused.npy", mmap_mode="r"), aux=np.load(src / f"{level}_aux.npy", mmap_mode="r"),
              lab=np.load(src / f"{level}_surf.npy", mmap_mode="r"), dtm=np.load(shared / f"dtm_{'L0_1m' if level == 'L0' else 'L1_2m'}.npy", mmap_mode="r"))
    s = np.load(src / "stats.npz"); _c["st"] = {k: s[k] for k in s.files}; _c["thr"] = np.load(src / "snow_thr.npy")


SNOW_X = np.log(np.array([.05, .2, .33, .45, .56, .64, .74, 1.0, 1.6])); SNOW_Y = np.log(np.array([.05, .19, .34, .49, .645, .72, .775, .83, .86]))


def G(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def tile(job, debug=False):
    r, c, n0 = job; L = LV[_c["level"]]; cell = L["cell"]; n = n0 + 2 * PAD
    X0, Z0 = L["x0"] + (c - PAD) * cell, L["z0"] + (r - PAD) * cell
    get = lambda k, ce: window(k, _c[k], ce, L["x0"], L["z0"], X0, Z0, n, cell)
    lin = get("f", cell).astype(np.float32); aux = get("aux", cell).astype(np.float32) / 255
    hc = L["sc"]; el = get("dtm", hc).astype(np.float32)
    lab = _c["lab"]; rr = np.clip(((np.arange(n) + r - PAD) * cell / hc).astype(int), 0, 8191); cc = np.clip(((np.arange(n) + c - PAD) * cell / hc).astype(int), 0, 8191)
    full = np.asarray(lab[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1])[np.ix_(rr - rr[0], cc - cc[0])]; g = LUT[full]
    hs = G(el, 2.5 / cell); k = .125 / cell
    slope = np.degrees(np.arctan(np.hypot(cv2.Sobel(hs, cv2.CV_32F, 1, 0, scale=k), cv2.Sobel(hs, cv2.CV_32F, 0, 1, scale=k))))
    q = ycc(lin); sun, band, noise = aux[..., 1], aux[..., 2], aux[..., 3] / 2
    shade = 1 - ss(.06, .4, G(sun, .8 / cell))
    # ---- noise: shrink each detail band by its signal to noise ratio
    y = q[..., 0]; lo = y; out = np.zeros_like(y); nv = noise ** 2
    for i, (s, share) in enumerate(((.7, .55), (1.4, .22), (2.8, .06))):
        nx = G(y, s); d = lo - nx; e = G(d * d, 5.0); nb = nv * share * 1.6
        out += d * (np.maximum(e - nb, 0) / (e + 1e-6)); lo = nx
    y = lo + out
    cs = G(q[..., 1:], 1.6 / cell)
    q = np.concatenate([y[..., None], q[..., 1:] + (cs - q[..., 1:]) * (np.clip(noise * 14, 0, 1) * np.maximum(shade, .25))[..., None]], -1)
    # ---- snow against rock and ice per pixel: the class map is smooth, the photo is not
    W = {i: G((g == i).astype(np.float32), .55 / cell) for i in range(5)}
    sn = (g == 1).astype(np.uint8)
    if sn.any() and (g != 1).any():
        k3 = np.ones((int(6 / cell) | 1,) * 2, np.uint8)
        mix = G(((cv2.dilate(sn, k3) > 0) & (cv2.erode(sn, k3) == 0) & (g < 3)).astype(np.float32), 1.0 / cell) * (1 - ss(.06, .3, band))
        T = window("thr", _c["thr"], 16., -8192, -8192, X0, Z0, n, cell); ps = 1 / (1 + np.exp(-np.clip((y - T) / .07, -30, 30))); hold = W[0] + W[1] + W[2]
        ic = W[2] / np.maximum(W[0] + W[2], 1e-3)
        W[1] = W[1] * (1 - mix) + hold * ps * mix
        W[0] = W[0] * (1 - mix) + hold * (1 - ps) * (1 - ic) * mix; W[2] = W[2] * (1 - mix) + hold * (1 - ps) * ic * mix
    icy = G(W[1] + W[2], 9 / cell); k = ss(.35, .65, icy) * W[0]          # debris on a glacier belongs to the glacier
    W[0] = W[0] - k; W[2] = W[2] + k
    # ---- class by class: match shade to sun, bridge the half shadow, calibrate
    val = 1 - ss(.06, .3, band)
    if band.max() > .06:                                                 # a median takes out thin shadow outlines and keeps edges
        q = q + (np.stack([cv2.medianBlur(q[..., j], 5) for j in range(3)], -1) - q) * (1 - val)[..., None]
    num = np.zeros_like(q); den = np.zeros(y.shape, np.float32) + 1e-6
    for i, name in enumerate(GN):
        w = W[i]; m = np.clip(w * 1.2 - .1, 0, 1).astype(np.float32)
        if w.max() < .02:
            continue
        fl = lambda k: window(k, _c["st"][k], SC, -8192, -8192, X0, Z0, n, cell)
        a, b = fl(name + "_l"), fl(name + "_s")
        rs = np.clip(fl(name + "_ls") / fl(name + "_ss"), [.7, .25, .25], [1.25, 1., 1.]).astype(np.float32)
        kap = np.array([.9, 1., 1.], np.float32)
        z = q
        if name == "snow":                                               # shade compressed the contrast of snow, give it back
            s = 7 / cell; ww = m + 1e-5; low = G(q[..., 0] * ww, s) / G(ww, s)
            z = q.copy(); z[..., 0] = low + (q[..., 0] - low) * 1.7
        t = np.clip(b + (a - b) * kap + (z - b) * rs * np.array([1., .85, .85], np.float32), -7, 1.5)
        p = q + (t - q) * shade[..., None]
        if band.max() > .06 and name != "forest":
            s = 5.0 / cell; ww = m * val + 1e-4 * m + 1e-7
            br = G(p * ww[..., None], s) / G(ww, s)[..., None]
            if name == "bare":                                           # sun and shade alternate every few metres: rings and worms
                t = ss(.15, .45, G(band, 8 / cell)) * m; w2 = m + 1e-5; f = lambda v, d: G(v * w2, d / cell) / G(w2, d / cell)
                a1, a8 = f(p[..., 0], 1.2), f(p[..., 0], 8.); d = p[..., 0] - a1; sd = np.sqrt(f(d * d, 6.)) + 1e-4
                p[..., 0] -= t * (.7 * (a1 - a8) + d * (1 - np.minimum(.085 / sd, 1)))
            fine = p[..., 0] - G(p[..., 0], 1.0 / cell); lim = 1.4 * np.sqrt(G(fine * fine * ww, s) / G(ww, s)) + .006     # ordinary texture only, not the outline of the shadow
            br[..., 0] += np.clip(fine, -lim, lim); p = p + (br - p) * (1 - val)[..., None]
        yy = p[..., 0]; ref = a[..., 0]
        if name == "forest":                                             # sunlit crown tips inside shade glare: compress
            x = yy - ref; wild = ss(1.0, 1.6, x)[..., None]
            p[..., 1:] += (a[..., 1:] - p[..., 1:]) * wild                # specks: colour of ordinary sunlit crowns
            x = np.where(x > .9, .9 + .35 * np.tanh((x - .9) / .5), x); x = np.maximum(x, -1.2)
            edge = 1 - ss(.55, .98, G(m, 5 / cell))                       # towards clearings: needle litter and shade
            yy = np.log(.034) + .88 * x - .20 * edge
            p[..., 1] += .10 * edge - .07 * (1 - edge); p[..., 2] -= .06 * edge
        elif name == "grass":
            x = yy - np.log(.135); x = np.where(x > .7, .7 + .5 * np.tanh((x - .7) / .5), x); yy = np.log(.088) + .95 * x
            lg = np.log(np.maximum((1 - .3 * np.exp(p[..., 1]) - .1 * np.exp(p[..., 2])) / .6, .05)); d, u = p[..., 1] - lg, p[..., 2] - lg
            d = np.where(d < -.20, -.20 + .5 * (d + .20), d); u = np.where(u < -.35, u * 1.14, u)      # real meadows: hue 62 to 85 degrees
            lg = -np.log(.3 * np.exp(d) + .6 + .1 * np.exp(u)); p[..., 1], p[..., 2] = lg + d, lg + u
        elif name == "snow":
            low = G(yy, 4 / cell); yy = np.interp(low, SNOW_X, SNOW_Y).astype(np.float32) + 1.1 * (yy - low)   # keeps ripples and dirt lines
            yy = np.minimum(yy, np.log(.88)); p[..., 1:] = .045 * np.tanh(p[..., 1:] * .45 / .045)
        elif name == "ice":
            yy = yy + np.log(.95) - .5 * (1 - ss(np.log(.16), np.log(.36), yy))           # debris cover is as dark as the rock it came from
            dk = 1 - ss(np.log(.3), np.log(.45), yy)                                    # rock dust is grey, clean ice may be bluish
            lg = np.log(np.maximum((1 - .3 * np.exp(p[..., 1]) - .1 * np.exp(p[..., 2])) / .6, .05))
            p[..., 1:] += (.6 * np.maximum(lg - .5 * (p[..., 1] + p[..., 2]), 0))[..., None]
            p[..., 1] -= .7 * np.minimum(p[..., 1], 0) * dk; p[..., 2] -= .8 * np.maximum(p[..., 2], 0) * dk; p[..., 1:] *= .8
        else:
            warm = ss(.08, .20, a[..., 1] - a[..., 2]) * ss(1900, 2500, el)    # log R/B of sunlit rock around here: gneiss is warm
            hi = ss(1900, 2400, el)                                       # weathered upper rock is darker than the cream valley walls
            yy = yy + np.log((.83 - .21 * hi) * (1 - warm) + .43 * warm)
            hi = ss(2200, 2600, el); lg = lambda: np.log(np.maximum((1 - .3 * np.exp(p[..., 1]) - .1 * np.exp(p[..., 2])) / .6, .05))
            p[..., 1] += .67 * np.maximum(lg() + .095 - p[..., 1], 0) * warm; p[..., 2] *= 1 - .35 * hi * warm     # gneiss: r > g > b
            ex = np.maximum(lg() - .5 * (p[..., 1] + p[..., 2]), 0)       # a green cast on bare limestone is never its own colour
            p[..., 1:] += (.6 * np.minimum(ex, .06 + .3 * hi) * (.8 + .2 * hi))[..., None]
            yy = np.where(yy > np.log(.36), np.log(.36) + .45 * (yy - np.log(.36)), yy)
        p[..., 0] = yy
        num += p * w[..., None]; den += w
    q = num / den[..., None]
    # ---- near-vertical walls: a handful of smeared texels per wall, mixed with crowns and turf from the edges. Rebuild them
    # from the rock-coloured pixels around, coarse patches only (ochre and grey bands, dark water streaks)
    h1 = G(el, 1.2 / cell); k = .125 / cell
    s1 = np.degrees(np.arctan(np.hypot(cv2.Sobel(h1, cv2.CV_32F, 1, 0, scale=k), cv2.Sobel(h1, cv2.CV_32F, 0, 1, scale=k))))
    wall = ss(67, 74, G(cv2.dilate(s1, np.ones((3, 3), np.uint8)), .5 / cell)) * (1 - W[1] * .7)
    if wall.max() > .02:
        green = np.log(np.maximum((1 - .3 * np.exp(q[..., 1]) - .1 * np.exp(q[..., 2])) / .6, .05)) - .5 * (q[..., 1] + q[..., 2])
        wb = np.clip(W[0], 0, 1) * (1 - ss(.10, .22, green)) * ss(np.log(.07), np.log(.15), q[..., 0]) * ss(35, 55, s1) + 1e-6
        a = window("st", _c["st"]["bare_l"], SC, -8192, -8192, X0, Z0, n, cell); base = np.concatenate([(a[..., 0] + np.log(.9))[..., None], a[..., 1:]], -1)
        N, D = base * 1e-3, np.full(y.shape, 1e-3, np.float32)
        for s, w in ((3.0, 1.), (8.0, .1), (20., .02)):
            N = N + w * G(q * wb[..., None], s / cell); D = D + w * G(wb, s / cell)
        rk = N / D[..., None]; own = np.clip(wb * 1.3, 0, 1)              # rock pixels keep 40 % of themselves, others nothing
        q = q + (rk - q) * (wall * (1 - .4 * own))[..., None]
    out = np.clip(LT.lin_to_srgb(rgb(q)) * 255 + .5, 0, 255).astype(np.uint8)
    k = slice(PAD, -PAD)
    if debug:
        return out[k, k], dict(shade=shade[k, k], band=band[k, k], noise=noise[k, k], g=g[k, k], slope=slope[k, k])
    return r, c, out[k, k]


def main():
    src, shared, what = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if what == "stats":
        return stats(src)
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    t0 = time.time(); S = LV[what]["size"]; n = 1024
    tmp = src / f"{what}_albedo.tmp.npy"; out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(S, S, 3))
    with get_context("spawn").Pool(procs, initializer=load, initargs=(src, shared, what)) as ex:
        for r, c, a in ex.imap_unordered(tile, [(r, c, n) for r in range(0, S, n) for c in range(0, S, n)]):
            out[r:r + n, c:c + n] = a
    out.flush(); del out; tmp.rename(src / f"{what}_albedo.npy")
    print(what, "finished", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
