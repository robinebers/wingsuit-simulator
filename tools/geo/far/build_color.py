"""Turn the reflectance mosaics into de-lit albedo: remove leftover shading and cast shadow, convert the satellite bands to
sRGB colour, add aerial photo detail (L2), calm the lakes, calibrate. Run L2 before L3.
usage: python -I build_color.py <raw/far dir> <L2|L3> [<public/world>]   -> work/albedo_<L>.npy (linear sRGB, float32, shipped size)
With the world directory L2 takes over the tone of the shipped color_L1 around their border; run it again when L1 changes.
Sun geometry and the resampled photo are cached in work/; delete work/illum_*.npz after changing heights.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import reproject
from scipy import ndimage as nd
from kernels import guided_predict, hat_mean, sun_shadow
from landcover import NAMES

GROUPS = {"forest": ("tree",), "green": ("shrub", "grass", "crop", "wetland"), "bare": ("bare", "moss"), "snow": ("snow",), "town": ("built",)}
#: bands 4, 3, 2 -> linear sRGB. Four parts how the survey camera behind SWISSIMAGE renders the same ground (robust fit over
#: sunlit Swiss pixels, brightness divided out), one part the colorimetric matrix of bands_to_srgb.py. Grey stays grey.
M = (0.8 * np.array([[0.531, 0.267, 0.202], [0.139, 0.923, -0.062], [0.009, -0.041, 1.032]], np.float32)
     + 0.2 * np.array([[0.886, 0.403, -0.289], [-0.052, 0.765, 0.287], [0.076, -0.343, 1.267]], np.float32))
KN = np.array([-0.35, -0.1, 0.05, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0], np.float32)
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:5.1f} s]", *a, flush=True)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def each(f, a):
    """Apply f to every channel at the same time."""
    with ThreadPoolExecutor(a.shape[-1]) as ex:
        return np.stack(list(ex.map(lambda k: f(a[..., k]), range(a.shape[-1]))), -1)


def blur(a, s):
    f = lambda x: nd.gaussian_filter(x, s, mode="nearest", truncate=3)
    return each(f, a) if a.ndim == 3 else f(a)


def up2(a):
    """Double the resolution of a cell-centred raster, bilinear."""
    n = a.shape[0]
    p = np.pad(a, 1, mode="edge")
    out = np.empty((2 * n, 2 * n), np.float32)
    c = p[1:-1, 1:-1]
    for i, dy in ((0, slice(0, -2)), (1, slice(2, None))):
        for j, dx in ((0, slice(0, -2)), (1, slice(2, None))):
            out[i::2, j::2] = 0.5625 * c + 0.1875 * (p[dy, 1:-1] + p[1:-1, dx]) + 0.0625 * p[dy, dx]
    return out


def cover(raw, level):
    """Soft share of every group on the 8192 grid."""
    v = np.load(raw / f"work/votes_{level}.npy", mmap_mode="r")
    with ThreadPoolExecutor(3) as ex:
        a = list(ex.map(lambda ks: up2(sum(np.asarray(v[NAMES.index(k)], np.float32) for k in ks) / 16), GROUPS.values()))
    s = np.maximum(sum(a), 1e-3)
    return {g: x / s for g, x in zip(GROUPS, a)}


def illumination(raw, level, cell):
    """Cosine of the sun's incidence angle, cast shadow 0..1 and slope in degrees for the time of the pictures."""
    f = raw / f"work/illum_{level}.npz"
    if f.exists():
        z = np.load(f)
        return z["ci"].astype(np.float32), z["sh"].astype(np.float32) / 255, z["slope"].astype(np.float32)
    h = np.load(raw / f"work/dem_{level}_{'8m' if level == 'L2' else '32m'}.npy")
    sun = np.load(raw / f"work/sun_{level}.npy")
    g = nd.gaussian_filter(h, 0.7)
    gx, gz = np.gradient(g, cell, axis=1), np.gradient(g, cell, axis=0)
    n = h.shape[0]
    s = np.repeat(np.repeat(sun, n // 256, 0), n // 256, 1).astype(np.float32)
    nl = 1 / np.sqrt(1 + gx * gx + gz * gz)
    ci = (-gx * s[..., 0] + s[..., 1] - gz * s[..., 2]) * nl
    sh = sun_shadow(h.astype(np.float32), cell, sun, 3600.0)
    slope = np.degrees(np.arccos(nl))
    np.savez(f, ci=ci.astype(np.float16), sh=(sh * 255).astype(np.uint8), slope=slope.astype(np.float16))
    return ci.astype(np.float32), sh, slope.astype(np.float32)


def blueness(x):
    """Skylight only: 1 where blue clearly beats red. Sunlit ground, even snow and ice, stays below the lower bound."""
    return smooth((np.log(np.maximum(x[..., 2], 2e-3) / np.maximum(x[..., 0], 2e-3)) - 0.03) / 0.15)


def measure(rgb, ci, sh, w, water, level):
    """Median colour of each cover group against the sun angle, in light and in cast shadow, and on sunlit ground."""
    st = (slice(None, None, 3), slice(None, None, 3))
    x, c, s, wa = rgb[st], ci[st], sh[st], water[st]
    b = blueness(x)
    tab = {}
    for g, a in w.items():
        m = (a[st] > 0.9) & ~wa
        y, cc, ss, bb = x[m], c[m], s[m], b[m]
        dark_sel, lit_sel = (ss > 0.9) & (bb > 0.5), (ss < 0.05) & (bb < 0.5)
        if g == "snow":  # clean snow only, dirty ice has its own colours
            q = y.mean(-1) > np.where(ss > 0.5, 0.10, 0.42)
            dark_sel, lit_sel = dark_sel & q, lit_sel & q
        ref = np.median(y[(cc > 0.7) & lit_sel], 0)
        out = {"ref": ref.tolist()}
        for name, sel in (("lit", lit_sel), ("dark", dark_sel)):
            pts, val = [], []
            for i, k in enumerate(KN):
                lo = 0.5 * (KN[i - 1] + k) if i else -1.1
                hi = 0.5 * (KN[i + 1] + k) if i < len(KN) - 1 else 1.1
                q = sel & (cc > lo) & (cc <= hi)
                if q.sum() > 80:
                    pts.append(k), val.append(np.median(y[q], 0))
            if not pts:
                pts, val = [0.0], [ref * 0.4]
            out[name] = np.stack([np.interp(KN, pts, np.array(val)[:, k]) for k in range(3)], -1).tolist()
        tab[g] = out
        say(f"{level} {g:6s} sunlit {np.round(ref, 3)}  grazing sun {np.round(out['lit'][2], 3)}  cast shadow {np.round(out['dark'][3], 3)}")
    return tab


def delight(rgb, ci, sh, slope, w, water, tab, cell):
    """Bring every pixel to the colour it has on sunlit ground.
    Whether a pixel lies in shadow is decided by the terrain and by its colour. Rock and snow share one law per sun angle,
    fixed by the medians of both: linear in light, a power law in shadow, where haze and light from slopes around matter.
    Brightness comes from the green band. In shadow the hue is mostly that of sunlit rock or snow of the same brightness,
    because dividing three weak bands one by one would blow small errors up into tints. Plants use ratios of medians."""
    t = {g: {k: np.array(v, np.float32) for k, v in d.items()} for g, d in tab.items()}
    k = 5 if cell < 20 else 3
    prior = smooth(nd.gaussian_filter(nd.maximum_filter(sh, k), 1.0) * 1.6)
    s = prior * blueness(blur(rgb, 0.8))
    steep = smooth((slope - 44) / 14)
    plant = {g: w[g] * (1 - steep) for g in ("forest", "green")}
    mineral = 1 - plant["forest"] - plant["green"]
    bare, snow = t["bare"], t["snow"]
    grid = np.linspace(-1, 1, 1024)
    idx = np.clip((ci + 1) * 511.5 + 0.5, 0, 1023).astype(np.uint16)
    at = lambda v: np.interp(grid, KN, v).astype(np.float32)[idx]
    green = np.maximum(rgb[..., 1], 2e-3)

    lb, ls, rb, rs = bare["lit"][:, 1], snow["lit"][:, 1], bare["ref"][1], snow["ref"][1]
    gain = np.maximum((ls - lb) / (rs - rb), 0.2)
    lit_g = np.maximum((green - at(np.maximum(lb - gain * rb, 0))) / at(gain), 0.35 * rb)
    db, ds = bare["dark"][:, 1], snow["dark"][:, 1]
    beta = np.clip(np.log(rs / rb) / np.log(np.maximum(ds / db, 1.5)), 1.0, 1.7)
    dark_g = np.clip(rb * np.exp(at(beta) * np.log(green / at(db))), 0.30 * rb, 1.05)
    white = smooth((dark_g - 0.25) / 0.35)  # 0 rock, 1 snow
    white_in = smooth((green - at(db)) / np.maximum(at(ds - db), 0.03))
    out = np.empty_like(rgb)

    def band(b):
        x = rgb[..., b]
        # in light: the measured hue, freed from its drift with the sun angle
        lit = lit_g * x / green * (bare["ref"][b] / rb) / at(bare["lit"][:, b] / lb)
        hue = (1 - white) * (bare["ref"][b] / rb) + white * (snow["ref"][b] / rs)
        usual = (1 - white_in) * at(bare["dark"][:, b] / db) + white_in * at(snow["dark"][:, b] / ds)
        dark = dark_g * hue * np.clip(x / green / usual, 0.5, 2.0) ** 0.3
        r = mineral * (lit * (1 - s) + dark * s)
        for g in ("forest", "green"):
            f1 = np.clip(t[g]["ref"][b] / t[g]["lit"][:, b], 0.7, 1.6) ** 0.8  # shaded sides really carry other plants
            f2 = np.clip(t[g]["ref"][b] / t[g]["dark"][:, b], 0.55, 2.0)
            r += plant[g] * x * (at(f1) * (1 - s) + at(f2) * s)
        out[..., b] = np.where(water, x, r)

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(band, range(3)))
    # pixels clipped to nothing in the deepest shadow carry no information: take the colour of the de-lit surroundings
    dead = (rgb[..., 1] < 0.016) & (prior > 0.15) & ~water
    if dead.any():
        dead = nd.binary_dilation(dead, iterations=2) & ~water
        ok = (~dead & ~water).astype(np.float32)
        for sig in (5, 15, 45):
            d = blur(ok, sig)
            q = dead & (d > 0.02)
            if q.any():
                out[q] = each(lambda c: blur(c * ok, sig) / np.maximum(d, 1e-4), out)[q]
            dead &= ~q
    return out, s


def despeckle(rgb, w):
    """Sun glint on roofs and greenhouses, far brighter than anything around it."""
    m = each(lambda c: nd.maximum_filter(nd.minimum_filter(c, 5), 5), rgb)  # bright spots narrower than 40 m removed
    hot = (rgb > 2.2 * m + 0.08).any(-1) & (w["snow"] + w["bare"] < 0.3)
    hot = nd.binary_dilation(hot, iterations=1)
    return np.where(hot[..., None], np.minimum(rgb, 1.5 * m + 0.02), rgb)


def photo(raw, n, cell):
    """SWISSIMAGE averaged to the colour grid, 0..1 display values, and a soft mask of valid pixels inside Switzerland."""
    f = raw / "work/photo_L2.npz"
    if f.exists():
        z = np.load(f)
        return z["si"].astype(np.float32) / 255, z["ok"].astype(np.float32), z["soft"].astype(np.float32) / 255
    a = np.load(raw / "si21_L2.npy")
    T = Affine(*json.loads((raw / "si21_L2.json").read_text())["transform"])
    G = C.transform_lv95("L2", n)
    kw = dict(src_transform=T, src_crs="EPSG:2056", dst_transform=G, dst_crs="EPSG:2056", resampling=Resampling.average, num_threads=1)
    bad = nd.binary_opening((a.min(-1) >= 250) | (a.max(-1) == 0), np.ones((9, 9), bool)).astype(np.float32)
    si, b8 = np.zeros((n, n, 3), np.float32), np.zeros((n, n), np.float32)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda q: reproject(q[0], q[1], **kw), [(a[..., b].astype(np.float32), si[..., b]) for b in range(3)] + [(bad, b8)]))
    ok = rasterize([(json.loads((raw / "vec/ch.json").read_text()), 1)], out_shape=(n, n), transform=G, dtype=np.uint8) > 0
    ok &= b8 < 0.01
    d = nd.distance_transform_edt(ok[::4, ::4]) * 4 * cell
    soft = np.clip((np.kron(d, np.ones((4, 4))) - 60) / 240, 0, 1).astype(np.float32)
    np.savez(f, si=np.round(si).astype(np.uint8), ok=ok, soft=(soft * 255).astype(np.uint8))
    return si / 255, ok.astype(np.float32), soft


def fuse(rgb, si, ok, soft, shade, cell, pixel=20.0):
    """Sharpen the satellite base (pixel metres) with the aerial photo. A local colour regression predicts the satellite image from the photo.
    Its fine detail is added everywhere; where the photo explains the satellite image well, the prediction also replaces the
    satellite's own soft detail. The photo's shadows, seams and seasons do not fit, so they stay out."""
    sig = 0.52 * pixel / cell
    base = C.srgb_encode(np.clip(rgb, 0, 1.2) / 1.2).astype(np.float32)
    p = guided_predict(si, blur(si, sig), base, ok, 7, 0.016 ** 2)
    fit, p = p[..., 3], p[..., :3]
    p = np.where((fit < 0)[..., None], base, p)
    rest = base - blur(p, sig)
    wide = blur(rest, 45.0 / cell)
    # next to bright snow, shaded rock is veiled by scattered light in the satellite image: rely on the photo sooner there
    lo = 0.60 - 0.35 * shade
    trust = smooth((blur(np.maximum(fit, 0), 2.0) - lo) / 0.3)[..., None]
    det = p - base + wide + (rest - wide) * (1 - trust)
    lim = 0.12 + 0.35 * base
    det = lim * np.tanh(det / lim) * soft[..., None]
    if (soft < 1).any():  # no photo abroad: undo the softness of the satellite optics instead
        det += (1 - soft[..., None]) * 0.8 * (base - blur(base, sig))
    return (C.srgb_decode(np.clip(base + det, 0, 1)) * 1.2).astype(np.float32)


def lakes(rgb, water, cell):
    """Water keeps its broad colour (deltas, glacial milk) but loses glint, waves, boats and shore mixing."""
    if not water.any():
        return rgb
    q = 4 if cell < 20 else 2
    n = rgb.shape[0]
    red = lambda a: a.reshape(n // q, q, n // q, q).mean((1, 3))
    core = nd.binary_erosion(water, iterations=max(2, int(round(45 / cell)))).astype(np.float32)
    dc = red(core)

    def band(b):
        v = np.minimum(rgb[..., b], 0.25)
        num = red(v * core)
        a1, d1 = blur(num, 160 / cell / q), blur(dc, 160 / cell / q)
        a2, d2 = blur(num, 900 / cell / q), blur(dc, 900 / cell / q)
        med = float(np.median(v[water]))
        t = np.clip(d1 * 5, 0, 1)
        z = a1 / np.maximum(d1, 1e-4) * t + np.where(d2 > 1e-3, a2 / np.maximum(d2, 1e-3), med) * (1 - t)
        z = nd.zoom(z, q, order=1, grid_mode=True, mode="nearest")
        return (rgb[..., b] * (1 - inner) + z * inner).astype(np.float32)

    # keep the picture's own pixels along the shore, so that the shoreline is as fine as the photo and not a staircase
    inner = smooth((blur(water.astype(np.float32), 16 / cell) - 0.62) / 0.3) * water
    with ThreadPoolExecutor(3) as ex:
        return np.stack(list(ex.map(band, range(3))), -1)


def calibrate(x, water):
    """Nadir reflectance -> albedo as defined in the brief, checked against the de-lit aerial albedo of L1 (class medians
    of meadow, rock and town within 5 %). Plants and rough rock look darker from straight above than their albedo,
    because the camera sees shadow between leaves and stones; snow hardly does."""
    y = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    k = np.interp(y, [0.0, 0.03, 0.07, 0.11, 0.17, 0.28, 0.40, 0.70, 0.90, 1.10],
                  [1.40, 1.48, 1.68, 1.58, 1.40, 1.25, 1.14, 1.02, 0.97, 0.85]).astype(np.float32)
    x = x * np.where(water, 1.0, k)[..., None]
    x = np.where(x > 0.7, 0.7 + 0.2 * (1 - np.exp((0.7 - x) / 0.2)), x)  # shoulder: bright snow keeps its texture
    return np.maximum(x, 0.002)


def to_srgb(x, water):
    """Band colour to camera colour. Snow and ice are nearly grey in every band and stay as measured, so does water, where
    only the blue is lifted a little: band 2 (490 nm) misses the bluest light that clear lakes send back."""
    y = np.maximum(x @ M.T, 0.15 * x)
    lum = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    t = smooth((lum - 0.22) / 0.2)[..., None]
    y = y * (1 - t) + x * t
    y[water] = x[water] * np.array([0.8, 1.0, 1.3], np.float32)
    return y


def meet_l1(out, world, fade=5000.0):
    """Take over the tone of the L1 colour inside its square and let it fade outwards, separately for snow and for land."""
    from raycast import _tiles
    from PIL import Image
    lin = C.srgb_decode(np.arange(256) / 255.0).astype(np.float32)
    l1 = lin[_tiles(world, "color_L1_{}_{}.webp", 8192, np.uint8, lambda p: np.asarray(Image.open(p).convert("RGB")))]
    k, m, n = 8, 256, 1024  # work on 64 m cells
    i0 = (n - m) // 2
    a = l1.reshape(m, 32, m, 32, 3).mean((1, 3))
    b = out.reshape(n, k, n, k, 3).mean((1, 3))
    lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    snow = smooth((lum(b) - 0.30) / 0.2)
    d = np.zeros((n, n, 3), np.float32)
    d[i0:i0 + m, i0:i0 + m] = np.clip(np.log(np.maximum(a, 4e-3) / np.maximum(b[i0:i0 + m, i0:i0 + m], 4e-3)), -0.6, 0.6)
    inside = np.zeros((n, n), np.float32)
    inside[i0:i0 + m, i0:i0 + m] = 1
    q = np.maximum(np.maximum(i0 - np.arange(n), np.arange(n) - (i0 + m - 1)), 0) * 64.0 / fade
    w = smooth(1 - np.hypot(q[:, None], q[None, :]))
    gain = np.zeros((n, n, 3), np.float32)
    for cls in (snow, 1 - snow):
        v = inside * cls
        s = np.maximum(blur(v, 9), 1e-9)
        # far from any pixel of the same class the estimate fades to the mean of the class
        mean = (d * v[..., None]).sum((0, 1)) / max(v.sum(), 1)
        e = each(lambda c: (blur(c * v, 9)) / s, d)
        t = np.clip(s * 200, 0, 1)[..., None]
        gain += cls[..., None] * (e * t + mean * (1 - t))
        say("L1 tone against L2:", np.round(np.exp(mean), 3))
    gain = np.exp(gain * w[..., None])
    grow = lambda c: nd.zoom(c, k, order=1, grid_mode=True, mode="nearest")
    return out * np.stack([grow(gain[..., c]) for c in range(3)], -1)


def nest(l3, l2):
    """Inside L2 the far level shows the average of L2; what differs along the border fades out over 6 km."""
    k = 8
    inner = l2.reshape(1024, k, 1024, k, 3).mean((1, 3))
    i0, m, r = 1536, 1024, 94
    d = np.log(np.maximum(inner, 2e-3) / np.maximum(l3[i0:i0 + m, i0:i0 + m], 2e-3))
    edge = np.concatenate([d[0], d[-1], d[:, 0], d[:, -1]])
    say("L2 against L3 along the border, median ratio", np.round(np.exp(np.median(edge, 0)), 3), "inside", np.round(np.exp(np.median(d.reshape(-1, 3), 0)), 3))
    ds = blur(np.pad(np.clip(d, -0.5, 0.5), ((r, r), (r, r), (0, 0)), mode="edge").astype(np.float32), 8)
    q = np.maximum(np.maximum(-np.arange(-r, m + r), np.arange(-r, m + r) - (m - 1)), 0).astype(np.float32)
    w = smooth(1 - np.hypot(q[:, None], q[None, :]) / r)[..., None]
    a, b = i0 - r, i0 + m + r
    l3[a:b, a:b] *= np.exp(w * ds)
    l3[i0:i0 + m, i0:i0 + m] = inner
    return l3


def bilinear_fit(rgb):
    """Halve the resolution with a least-squares fit of what bilinear filtering will show, same as for the heights."""
    def band(e):
        h = hat_mean(e, 2).astype(np.float64)
        f = nd.spline_filter1d(nd.spline_filter1d(h, 3, 0, mode="nearest"), 3, 1, mode="nearest")
        lo, hi = nd.minimum_filter(h, 3), nd.maximum_filter(h, 3)  # keep the sharpening free of halos
        return np.clip(f, lo * 0.96, hi * 1.03)
    e = C.srgb_encode(np.clip(rgb, 0, 1.2) / 1.2).astype(np.float32)
    return (C.srgb_decode(np.stack([band(e[..., b]) for b in range(3)], -1)) * 1.2).astype(np.float32)


def main():
    raw, level = Path(sys.argv[1]), sys.argv[2]
    n = 8192
    cell = 2 * C.HALF[level] / n
    rgb = np.load(raw / f"work/refl_{level}.npy")
    hole = ~np.isfinite(rgb[..., 0])
    if hole.any():  # a handful of pixels without any clear view
        idx = nd.distance_transform_edt(hole, return_distances=False, return_indices=True)
        rgb = rgb[tuple(idx)]
    water = up2((np.load(raw / f"work/water_{level}.npy") > 0).astype(np.float32)) > 0.5
    w = cover(raw, level)
    ci, sh, slope = illumination(raw, level, cell)
    say("cover and illumination ready, shadow on", round(float((sh > 0.5).mean()) * 100, 2), "%")
    rgb = despeckle(rgb, w)
    tab = measure(rgb, ci, sh, w, water, level)
    (raw / f"work/shading_{level}.json").write_text(json.dumps(tab))
    rgb, shade = delight(rgb, ci, sh, slope, w, water, tab, cell)
    rgb = to_srgb(rgb, water)
    say("de-lit")
    if level == "L2":
        np.savez(raw / "work/delit_L2.npz", rgb=rgb.astype(np.float16), shade=(shade * 255).astype(np.uint8))  # for tuning fuse()
        si, ok, soft = photo(raw, n, cell)
        shade = blur(shade, 3)
        fine = np.load(raw / "work/fine_L2.npy").astype(np.float32) / 255
        out = fuse(rgb, si, ok, soft, shade, cell)
        r, c = np.nonzero(fine[::16, ::16])
        sl = (slice(max(r.min() * 16 - 32, 0), r.max() * 16 + 48), slice(max(c.min() * 16 - 32, 0), c.max() * 16 + 48))
        f = fine[sl][..., None]
        out[sl] = out[sl] * (1 - f) + fuse(rgb[sl], si[sl], ok[sl], soft[sl], shade[sl], cell, 10.0) * f
        rgb = out
        say("fused with the aerial photo")
    rgb = lakes(rgb, water, cell)
    if level == "L3":
        rgb = bilinear_fit(rgb)
        water = np.load(raw / f"work/water_{level}.npy") > 0
    out = calibrate(rgb, water).astype(np.float32)
    if level == "L2" and len(sys.argv) > 3 and Path(sys.argv[3], "color_L1_0_0.webp").exists():
        out = np.clip(meet_l1(out, Path(sys.argv[3])), 0.002, 0.9).astype(np.float32)
    if level == "L3":
        out = nest(out, np.load(raw / "work/albedo_L2.npy"))
    np.save(raw / f"work/albedo_{level}.npy", out)
    say("saved")


if __name__ == "__main__":
    main()
