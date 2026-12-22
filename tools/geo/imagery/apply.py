"""De-light every epoch at full resolution and fuse them into one reflectance raster.

usage: python -I apply.py <imagery_dir> <shared_dir> <L0|L1> [procs]
Reads the lighting layers (prep_l0/prep_l1), the fields (fields.py), the shade corrections (shade.py) and the photos.
Works in 1024 px tiles with a margin. Writes <level>_fused.npy (float16, size x size x 3, linear, sunlit reference look)
and <level>_aux.npy (u8 x 4: total confidence, share of direct sun, penumbra band, noise in log units x 510).
finish.py turns them into the shipped albedo.
"""
import os, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import light as LT  # noqa: E402
import relief as R  # noqa: E402

cv2.setNumThreads(1)
E = "ABC"
LV = {"L0": dict(size=16384, cell=.5, x0=-4608, z0=-4096), "L1": dict(size=8192, cell=2., x0=-8192, z0=-8192)}
PAD = 48
SNOW = .62                                               # sunlit look of old snow in the photos
_c = {}


def ss(a, b, x):
    return LT.smoothstep(a, b, x)


def window(name, arr, cell, x0, z0, X0, Z0, n, out_cell, mode=cv2.INTER_LINEAR):
    """Resample a raster (cell, origin x0/z0) to the output window that starts at world X0, Z0."""
    h, w = arr.shape[:2]
    if cell == out_cell:
        r, c = int(round((Z0 - z0) / cell)), int(round((X0 - x0) / cell))
        ri, ci = np.clip(np.arange(r, r + n), 0, h - 1), np.clip(np.arange(c, c + n), 0, w - 1)
        return np.asarray(arr[ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1])[np.ix_(ri - ri[0], ci - ci[0])]
    a = (Z0 - z0) / cell; b = (X0 - x0) / cell; m = n * out_cell / cell
    r0, r1 = max(int(a) - 3, 0), min(int(a + m) + 4, h); c0, c1 = max(int(b) - 3, 0), min(int(b + m) + 4, w)
    s = np.asarray(arr[r0:r1, c0:c1]).astype(np.float32)
    k = out_cell / cell
    M = np.array([[k, 0, b - c0 + .5 * k - .5], [0, k, a - r0 + .5 * k - .5]], np.float32)
    return cv2.warpAffine(s, M, (n, n), flags=mode | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def load(src, shared, level):
    d = src / level.lower(); l1 = src / "l1"
    _c.update(level=level, **{f"rgb{e}": np.load(d / f"{e}_rgb.npy", mmap_mode="r") for e in E})
    for e in E:
        for k in ("vis", "nl", "seam"):
            _c[k + e] = np.load(d / f"{e}_{k}.npy", mmap_mode="r")
    _c["open"] = np.load(l1 / "open.npy", mmap_mode="r")
    t = "L0_1m" if level == "L0" else "L1_2m"
    _c["dsm"] = np.load(shared / f"dsm_{t}.npy", mmap_mode="r"); _c["dtm"] = np.load(shared / f"dtm_{t}.npy", mmap_mode="r")
    f = np.load(src / "fields.npz"); _c["f"] = {k: f[k] for k in f.files}
    for e in E:                                          # colour of the exposure varies slowly; a brown field is no colour cast
        a = _c["f"]["gain_" + e]; m = (a @ np.array([.3, .6, .1], np.float32))[..., None]
        _c["f"]["gain_" + e] = m + cv2.GaussianBlur(a - m, (0, 0), 28)
    lit, _ = LT.load_response(src / "response.json"); _c["lit"] = lit
    if (src / "snow_top.npy").exists():
        _c["top"] = np.load(src / "snow_top.npy")
    _c["ice"] = np.load(src / "vt" / "lc_ice_glacier.npy", mmap_mode="r")
    for e in E:
        if (src / f"delta_{e}.npy").exists():
            _c["delta" + e] = np.load(src / f"delta_{e}.npy", mmap_mode="r")


def G2(a, s):
    """Wide blur on a quarter of the pixels."""
    h, w = a.shape
    r = cv2.GaussianBlur(cv2.resize(a, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (0, 0), s / 2)
    return cv2.resize(r, (w, h), interpolation=cv2.INTER_LINEAR)


def views(X0, Z0, n, cell):
    """Per epoch: log albedo if sunlit (P1) and if shaded (P0), ray-cast visibility, and trust terms for a window."""
    L = LV[_c["level"]]; hc = 1.0 if _c["level"] == "L0" else 2.0
    ht = lambda k: window(k, _c[k], hc, L["x0"], L["z0"], X0, Z0, n, cell).astype(np.float32)
    fl = lambda k: window(k, _c["f"][k], 16., -8192, -8192, X0, Z0, n, cell)
    op = window("open", _c["open"], 2., -8192, -8192, X0, Z0, n, cell).astype(np.float32) / 255
    el = ht("dtm"); can = np.maximum(ht("dsm") - el, 0); forest = R.forest_mask(can, cell)
    ON = np.maximum(op, .1) ** LT.NU
    x = np.linspace(0, 1, LT.NL_N); lit = _c["lit"]; gl = (lit[0] + lit[1]) / 2
    hs = cv2.GaussianBlur(el, (0, 0), 3 / cell); kx = .125 / cell
    slope = np.hypot(cv2.Sobel(hs, cv2.CV_32F, 1, 0, scale=kx), cv2.Sobel(hs, cv2.CV_32F, 0, 1, scale=kx))
    steep = ss(.75, 1.3, slope)                          # 37 to 52 degrees: photo and terrain no longer match to the metre
    out = {}
    for e in E:
        ph = window("rgb", _c["rgb" + e], cell, L["x0"], L["z0"], X0, Z0, n, cell)
        l = np.log(LT.srgb_to_lin(ph) + .002)
        V = ht("vis" + e) / 255; N = ht("nl" + e) / 255
        N = N + (cv2.GaussianBlur(N, (0, 0), 7 / cell) - N) * steep
        ice = np.zeros((n, n), np.float32)
        if e == "C":
            ice = cv2.GaussianBlur(window("ice", _c["ice"], 2., -8192, -8192, X0, Z0, n, cell).astype(np.float32), (0, 0), 4 / cell)
            if ice.max() > .01:                          # the ice has moved since the survey: only shadows larger than seracs count
                m = cv2.medianBlur((V * 255).astype(np.uint8), int(16 / cell) | 1).astype(np.float32) / 255
                V = V + (m - V) * ice; N = N + (cv2.GaussianBlur(N, (0, 0), 8 / cell) - N) * ice
        dn = cv2.blur(ph[..., 1].astype(np.float32), (5, 5))
        noise = .9 * np.where(dn < 11, 3.04e-4 / (dn * 3.04e-4 + .002), 2.3 / (dn + 14))     # log units, .9 grey levels
        F = np.stack([np.interp(N, x, gl[c]) * (1 - forest) + np.interp(N, x, lit[3, c]) * forest for c in range(3)], -1).astype(np.float32)
        F = np.maximum(F, .15)
        if e == "C":
            sun, sky = fl("sun_C"), fl("sky_C")
        else:
            sun, sky = np.ones((n, n), np.float32), np.broadcast_to(LT.SKY0, (n, n, 3))
        g = l - fl("gain_" + e); k = sky * ON[..., None]
        P1 = g - np.log(sun[..., None] * F + k)
        P0 = g - np.log(k)
        P0 = LT.snow_shade(P0); own = 0.
        if e == "C":
            # On glaciers the brightest snow nearby is the light meter (shade.py: snow_top), apart for sunlit and shaded ground.
            # The dimmer the scene, the harder the photo's tone curve, so contrast in shade gets a slope that depends on it.
            w3 = np.array([.3, .6, .1], np.float32); ylog = np.log(np.exp(g) @ w3)
            if _c.get("meter"):
                meter = (np.log(np.exp(P1) @ w3), ylog, ice)
            elif ice.max() > .01:
                top = window("top", _c["top"], 16., -8192, -8192, X0, Z0, n, cell); kg = k[..., 1]
                P1 = P1 - (np.maximum(top[..., 0] - np.log(SNOW + .06), 0) * ice)[..., None]
                t = np.maximum(top[..., 1], np.log(SNOW * kg * (3.2 - 1.9 * ss(.1, .22, kg))))
                s = np.interp(t - np.log(SNOW), np.log([.25, .7]), [.42, .92]).astype(np.float32)
                own = ice[..., None]; P0 = P0 + (np.log(SNOW) - s * (t - ylog) - np.log(np.exp(P0) @ w3))[..., None] * own
                P0 = P0 + (P1 - P0) * (top[..., 2] * ice)[..., None]              # predicted shade that is not there
        if not _c.get("raw_shade"):
            P0 = P0 + window("delta", _c["delta" + e], 4., -8192, -8192, X0, Z0, n, cell) * (1 - .9 * own)
        d = sun * F[..., 1] / (sun * F[..., 1] + k[..., 1])                               # share of direct light in the sun
        cloud = ss(.13, .26, sky[..., 1])
        out[e] = dict(P1=P1.astype(np.float32), P0=P0.astype(np.float32), V=V, N=N, sun=np.clip(sun, 0, 1), cloud=cloud, d=d, noise=noise, ice=ice,
                      clean=.05 + .95 * ss(3, 14, ht("seam" + e)))
    if _c.get("meter"):
        return meter + (out["C"]["V"],)
    return out, el, can, forest


def decide(v, el, can, forest, cell):
    """Sunlit or shaded? The ray-cast shadow is the prior, but trees grow and rasters are a metre off, so all years vote."""
    n = el.shape[0]; alp = ss(1900, 2400, el)
    r = max(int(round(2.0 / cell)), 1); rt = max(int(round(3.5 / cell)), 1); rf = max(int(round(6.0 / cell)), 1)
    box = lambda k: np.ones((2 * k + 1, 2 * k + 1), np.uint8)
    tree = cv2.dilate((can > 2).astype(np.uint8), box(max(int(round(6 / cell)), 1))) > 0
    y1, y0, c1, c0, p1, p0, wt = (np.empty((3, n, n), np.float32) for _ in range(7))
    trust = {"A": 1 - .4 * alp, "B": 1 - .7 * alp, "C": np.ones_like(alp)}
    for i, e in enumerate(E):
        q = v[e]; V = q["V"]
        hi = np.where(tree, cv2.dilate(V, box(rt)), cv2.dilate(V, box(r))); lo = np.where(tree, cv2.erode(V, box(rt)), cv2.erode(V, box(r)))
        hi = hi + (cv2.dilate(V, box(rf)) - hi) * alp; lo = lo + (cv2.erode(V, box(rf)) - lo) * alp
        if e == "C" and q["ice"].max() > .01:                            # moving ice: predicted shadows may be far off, the photo decides
            r14 = box(int(14 / cell)); hi = hi + (cv2.dilate(V, r14) - hi) * q["ice"]; lo = lo + (cv2.erode(V, r14) - lo) * q["ice"]
        k = 1 + 2 * forest + alp + 3 * q["ice"]                                         # crowns have light and dark sides: trust the prior more
        p1[i] = -np.log(.012 + .988 * (.25 * V + .75 * hi)) * k; p0[i] = -np.log(.012 + .988 * (1 - .25 * V - .75 * lo)) * k
        a, b = cv2.GaussianBlur(q["P1"], (0, 0), 1.0), cv2.GaussianBlur(q["P0"], (0, 0), 1.0)
        if e == "C":                                                     # nothing in shade outshines snow
            p0[i] += 60 * q["ice"] * np.maximum(b[..., 1] - np.log(.74), 0); p1[i] += 60 * q["ice"] * np.maximum(a[..., 1] - np.log(.9), 0)
        y1[i], y0[i] = a[..., 1], b[..., 1]; c1[i], c0[i] = a[..., 2] - a[..., 0], b[..., 2] - b[..., 0]
        wt[i] = trust[e] * (1 if e == "C" else 1 - .95 * v["C"]["ice"])      # fresh snow of other years is no witness on ice
    cap = np.log(.26 + .5 * alp).astype(np.float32)
    cost = LT.joint_costs(y1, y0, c1, c0, p1, p0, wt, cap)
    cost = np.stack([(lambda q: q + (cv2.GaussianBlur(k, (0, 0), 1.8 / cell) - q) * alp)(cv2.GaussianBlur(k, (0, 0), 1.3)) for k in cost])
    h = cost.argmin(0)
    # crowns keep their own light and dark sides as texture: inside forest only the shadow of the terrain counts
    return {e: ((h >> i) & 1) * (1 - forest) + cv2.GaussianBlur(v[e]["V"], (0, 0), 3 / cell) * forest for i, e in enumerate(E)}


def fuse(v, el, can, forest, cell):
    """Pick the best lit epoch per pixel. High up, the 2024 photo decides what is snow and what is rock.
    Returns linear reflectance, total confidence, H, and aux: direct sun share, penumbra band, noise."""
    alp = ss(1900, 2400, el); H = decide(v, el, can, forest, cell)
    P, w, sunny, band = {}, {}, {}, {}
    for e in E:
        q = v[e]; h = H[e]
        soft = cv2.GaussianBlur(h, (0, 0), 1.6)
        lit = ss(.55, .98, soft) * ss(.06, .4, q["N"]) * q["clean"]
        sunny[e] = lit * (q["sun"] ** 2 * (1 - q["cloud"]) if e == "C" else 1)
        if e == "C":
            lit = lit * (.35 + .65 * q["sun"]) * (1 - .3 * q["cloud"]) + .8 * q["cloud"] * q["clean"]
        near = cv2.GaussianBlur(h, (0, 0), 2.2 / cell); far = cv2.GaussianBlur(h, (0, 0), 5. / cell)
        half = ss(.12, .5, 4 * near * (1 - near)); d10 = (q["P1"] - q["P0"])[..., 1]
        if alp.max() > 0 and half.max() > .1:
            # Ridges far away cast shadows with a border up to 10 m wide: blend over it. Edges close by are sharp: switch.
            ramp = cv2.GaussianBlur(((q["V"] > .03) & (q["V"] < .97)).astype(np.float32), (0, 0), 1.5 / cell)      # penumbra width from the ray cast
            pen = cv2.GaussianBlur(cv2.dilate(ss(.3, .7, ramp), np.ones((int(10 / cell) | 1,) * 2, np.uint8)), (0, 0), 2 / cell)
            wide = ss(.12, .5, 4 * far * (1 - far)) * alp * pen; hs = h + (far - h) * wide
            y = [cv2.GaussianBlur((q["P0"][..., 1] + d10 * k).astype(np.float32), (0, 0), .7) for k in (h, hs)]
            en = [cv2.GaussianBlur(cv2.Sobel(k, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(k, cv2.CV_32F, 0, 1) ** 2, (0, 0), 5. / cell) for k in y]
            t = ss(.42, .58, en[0] / (en[0] + en[1] + 1e-6)) * wide; h = h + (hs - h) * t; half = np.maximum(half, wide * ss(.1, .5, t))
        P[e] = q["P0"] + (q["P1"] - q["P0"]) * h[..., None]
        half = half * (1 - forest) * ss(.10, .40, cv2.blur(np.abs(d10), (5, 5)))    # no trace where sun and shade give the same answer
        if e == "C":
            half = half * (1 - .8 * q["cloud"])
        band[e] = half
        w[e] = (np.maximum(lit, .0) + {"A": .012 * (1 - .93 * alp), "B": .006 * (1 - .93 * alp), "C": .02}[e]) * (1 - .97 * half * (1 - (.92 * alp if e == "C" else 0)))    # high up no other year may fill in
    ice = v["C"]["ice"]; w["C"] = np.maximum(w["C"], .5 * ice); w["A"], w["B"] = w["A"] * (1 - .98 * ice), w["B"] * (1 - .98 * ice)
    w["A"] *= 1 - .45 * alp; w["B"] *= .9 - .7 * alp; w["C"] *= 2.4 - .4 * alp
    g = {e: cv2.GaussianBlur(P[e][..., 1], (0, 0), 1.5) for e in E}
    for e in "AB":                                                       # much brighter than 2024: fresh snow that year
        new = alp * (1 - np.exp(-(np.maximum(g[e] - g["C"], 0) / .42) ** 4))
        patch = ss(.08, .35, G2(new, 7 / cell))                          # and nothing else from a snowed-in neighbourhood
        w[e] *= (1 - new) * (1 - patch * alp)
    st = np.stack([g[e] for e in E]); med = np.median(st, 0)
    for i, e in enumerate(E):                                            # disagrees with both others: changed or wrongly lit
        pen = .03 + .97 * np.exp(-(np.abs(st[i] - med) / .5) ** 2)
        if e == "C":                                                     # safely in the sun: then the ground did change (mown strips)
            sure = ss(.93, .995, G2(v[e]["V"] * H[e], 2.5 / cell)) * ss(.6, .85, v[e]["sun"]) * (1 - forest)
            pen = pen + (1 - pen) * .95 * sure
        w[e] *= pen
    best = np.maximum(np.maximum(w["A"], w["B"]), w["C"])
    p = 1 + 2.0 * (1 - forest) * ss(.05, .3, best)                       # crowns and shade: average the years, lit ground: the best one
    ws = {e: cv2.GaussianBlur(w[e] ** p, (0, 0), 1.2) + 1e-9 for e in E}
    den = sum(ws.values()); sh = {e: ws[e] / den for e in E}
    lin = np.exp(sum(P[e] * sh[e][..., None] for e in E))
    aux = [sum(sh[e] * k[e] for e in E) for k in (sunny, band, {e: v[e]["noise"] for e in E})]
    return lin, sum(w.values()), H, aux


def settle(lin, conf, cell):
    """Ground no year ever showed in sunlight: keep its texture, but take colour and brightness limits from lit ground nearby."""
    t = ss(.06, .3, conf); l = np.log(np.maximum(lin, 1e-4)); num = np.zeros_like(l); den = np.zeros_like(t)
    for s, k in ((8, 1.), (24, .05), (80, .003)):
        s = s / cell
        q = max(int(s // 6), 1); h, w = t.shape; f = lambda a: cv2.resize(cv2.GaussianBlur(cv2.resize(a, (w // q, h // q), interpolation=cv2.INTER_AREA), (0, 0), s / q), (w, h), interpolation=cv2.INTER_LINEAR)
        num += k * f(l * t[..., None]); den += k * f(t)
    ref = num / np.maximum(den, 1e-6)[..., None]; have = ss(1e-5, 1e-3, den)
    y, yr = l @ np.array([.3, .6, .1], np.float32), ref @ np.array([.3, .6, .1], np.float32)
    x = y - yr; lim = np.where(x > .25, .25 + .35 * np.tanh((x - .25) / .35), x)            # no glare from sunlit crowns
    ch = (l - y[..., None]); cr = (ref - yr[..., None])
    fix = (yr + lim)[..., None] + ch * .45 + cr * .55
    a = ((1 - t) * have)[..., None]
    return np.exp(l * (1 - a) + fix * a)


def tile(a):
    r, c, n = a
    L = LV[_c["level"]]; cell = L["cell"]; N = n + 2 * PAD
    v, el, can, forest = views(L["x0"] + (c - PAD) * cell, L["z0"] + (r - PAD) * cell, N, cell)
    lin, conf, _, aux = fuse(v, el, can, forest, cell); k = slice(PAD, -PAD)
    x = np.stack([conf, aux[0], aux[1], aux[2] * 2], -1)
    return r, c, lin[k, k].astype(np.float16), np.clip(x[k, k] * 255 + .5, 0, 255).astype(np.uint8)


def main():
    src, shared, level = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    t0 = time.time(); S = LV[level]["size"]; n = 1024
    jobs = [(r, c, n) for r in range(0, S, n) for c in range(0, S, n)]
    tmp = [src / f"{level}_{k}.tmp.npy" for k in ("fused", "aux")]
    out = np.lib.format.open_memmap(tmp[0], mode="w+", dtype=np.float16, shape=(S, S, 3))
    cf = np.lib.format.open_memmap(tmp[1], mode="w+", dtype=np.uint8, shape=(S, S, 4))
    with get_context("spawn").Pool(procs, initializer=load, initargs=(src, shared, level)) as ex:
        for r, c, a, q in ex.imap_unordered(tile, jobs):
            out[r:r + n, c:c + n] = a; cf[r:r + n, c:c + n] = q
    out.flush(); cf.flush(); del out, cf
    for t in tmp:
        t.rename(str(t).replace(".tmp", ""))
    print(level, len(jobs), "tiles", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
