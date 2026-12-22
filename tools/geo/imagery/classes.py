"""Surface class rasters surf_L0 (1 m) and surf_L1 (2 m).

usage: python -I classes.py <imagery_dir> <shared_dir> [procs]
Every class gets a score per cell from the fused reflectance (so shadows do not matter), slope, roughness, canopy height,
elevation and the land cover polygons of the base map (landcover.py). Scores are smoothed, not labels, which keeps real
borders sharp; islands of a few cells are then absorbed. Snow and rock follow the 2024 photo.
Writes L0_surf.npy and L1_surf.npy (u8, 8192x8192). Inside the corridor L1 is the majority of L0.
0 rock, 1 scree, 2 snow, 3 glacier ice, 4 grass, 5 forest floor, 6 track, 7 asphalt, 8 water, 9 building, 10 riverbed
"""
import sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import relief as R  # noqa: E402
from apply import settle  # noqa: E402

cv2.setNumThreads(1)
PAD, N = 64, 1024
LV = {"L0": dict(cell=1., x0=-4608, z0=-4096), "L1": dict(cell=2., x0=-8192, z0=-8192)}
_c = {}


def sg(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def load(src, shared):
    for lv, t in (("L0", "L0_1m"), ("L1", "L1_2m")):
        _c[lv] = dict(f=np.load(src / f"{lv}_fused.npy", mmap_mode="r"), aux=np.load(src / f"{lv}_aux.npy", mmap_mode="r"), dtm=np.load(shared / f"dtm_{t}.npy", mmap_mode="r"),
                      dsm=np.load(shared / f"dsm_{t}.npy", mmap_mode="r"), foot=np.load(shared / f"footprints_{lv}.npy", mmap_mode="r"))
    _c["thr"] = np.load(src / "snow_thr.npy")
    for k in ("ice_glacier", "wood_forest", "wood_loose_forest", "wood_scrub", "lake", "river"):
        _c[k] = np.load(src / "vt" / f"lc_{k}.npy", mmap_mode="r")


def cut(a, r, c, n):
    h, w = a.shape[:2]
    ri, ci = np.clip(np.arange(r, r + n), 0, h - 1), np.clip(np.arange(c, c + n), 0, w - 1)
    return np.asarray(a[ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1])[np.ix_(ri - ri[0], ci - ci[0])]


def G(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def tile(job):
    lv, r, c = job
    L = LV[lv]; cell = L["cell"]; n = N + 2 * PAD; d = _c[lv]; r0, c0 = r - PAD, c - PAD
    if lv == "L0":
        half = lambda a: cv2.resize(cut(a, r0 * 2, c0 * 2, n * 2).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
        ax = half(d["aux"]) / 255; f, conf = half(d["f"]), ax[..., 0]
    else:
        ax = cut(d["aux"], r0, c0, n).astype(np.float32) / 255; f, conf = cut(d["f"], r0, c0, n).astype(np.float32), ax[..., 0]
    f = settle(f, conf, cell)
    h = cut(d["dtm"], r0, c0, n).astype(np.float32); can = np.maximum(cut(d["dsm"], r0, c0, n) - h, 0).astype(np.float32)
    foot = cut(d["foot"], r0, c0, n) > 0
    can[cv2.dilate(foot.astype(np.uint8), np.ones((int(4 / cell) | 1,) * 2, np.uint8)) > 0] = 0     # houses are no trees

    def lc(k):                                                                    # 2 m polygons on this grid, soft edge
        if lv == "L1":
            m = cut(_c[k], r0, c0, n).astype(np.float32)
        else:
            a, b = (r0 + 4096) // 2, (c0 + 3584) // 2                             # L0 origin is 4096 m south and 3584 m east of L1
            m = cv2.resize(cut(_c[k], a, b, n // 2).astype(np.float32), (n, n), interpolation=cv2.INTER_LINEAR)
        return m

    Y = f @ np.array([.3, .6, .1], np.float32); Yb = G(Y, 1.5 / cell); s = f.sum(-1) + 1e-3
    fb = G(f, 1.2 / cell); sb = fb.sum(-1) + 1e-3
    ex = (2 * fb[..., 1] - fb[..., 0] - fb[..., 2]) / sb                          # green excess
    bl = (fb[..., 2] - fb[..., 0]) / sb                                           # blue against red
    hs = G(h, 2.0 / cell); gx = cv2.Sobel(hs, cv2.CV_32F, 1, 0, scale=.125 / cell); gy = cv2.Sobel(hs, cv2.CV_32F, 0, 1, scale=.125 / cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    hb = G(h, 5.0 / cell); gx = cv2.Sobel(hb, cv2.CV_32F, 1, 0, scale=.125 / cell); gy = cv2.Sobel(hb, cv2.CV_32F, 0, 1, scale=.125 / cell)
    sl5 = np.degrees(np.arctan(np.hypot(gx, gy)))
    lap = cv2.Laplacian(G(h, 1.0 / cell), cv2.CV_32F) / cell ** 2                 # curvature shows ledges and blocks
    rough = np.sqrt(G(lap * lap, 5 / cell))
    ly = np.log(np.maximum(Y, .01)); tex = np.sqrt(np.maximum(G(ly * ly, 2.5 / cell) - G(ly, 2.5 / cell) ** 2, 0))
    glac = G(cv2.dilate(lc("ice_glacier"), np.ones((9, 9), np.uint8)), 4 / cell)
    wood = np.maximum(np.maximum(lc("wood_forest"), lc("wood_loose_forest")), .6 * lc("wood_scrub"))
    share = cv2.blur((can > 2.5).astype(np.float32), (int(21 / cell) | 1,) * 2)

    # ---- plants, by colour; high up only where it is really green
    veg = sg((ex - (.125 + .03 * sg((h - 2550) / 120))) / .014) * (1 - sg((h - 2950) / 60)) * (1 - .97 * sg((glac - .5) / .08) * sg((h - 2000) / 100))
    # ---- snow: bright, colourless, smooth. Pale limestone is just as bright further down, so the bar rises there
    X = (np.arange(n) + c0 + .5) * cell + L["x0"]; Z = (np.arange(n) + r0 + .5) * cell + L["z0"]
    mx, mz = np.meshgrid(((X + 8192) / 16 - .5).astype(np.float32), ((Z + 8192) / 16 - .5).astype(np.float32))
    ts = cv2.remap(_c["thr"], mx, mz, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ts = ts + (np.log(.47 - .11 * sg((h - 3050) / 60)) - ts) * glac                 # on glaciers: snow or bare ice; firn lies above 3000 m
    up = sg((h - 2250) / 110) * (1 - glac) + glac; ts = ts * up + np.log(.84) * (1 - up)
    sat = np.abs(fb - Yb[..., None]).max(-1) / (Yb + .02)
    snow = sg((np.log(np.maximum(Yb, .02)) - ts) / .07) * (1 - .8 * sg((sat - .2) / .03)) * sg((h - 1950) / 60) * (1 - .6 * sg((sl5 - 66) / 4))
    dark = sg((.25 - Yb) / .025)                                                    # debris on the glacier
    ice = sg((glac - .5) / .06) * (1 - snow) * (1 - dark) * (1 - .8 * sg((sl5 - 58) / 4)) * (1 - veg)
    bare = np.clip(1 - snow - ice, 0, 1) * (1 - veg)
    # ---- scree lies at its angle of repose and is smooth at the scale of metres; rock is steep or broken
    steep = sg((sl5 - 39.5) / 2.2); brk = sg((rough - (.075 if lv == "L0" else .042)) / (.012 if lv == "L0" else .008))
    rock = bare * np.clip(steep + (1 - steep) * brk * sg((sl5 - 17) / 3), 0, 1)
    scree = bare - rock
    forest = np.clip(sg((share - (.42 - .22 * wood)) / .05), 0, 1) * (1 - .9 * sg((h - 2150) / 60)) * (1 - .8 * sg((Yb - .3) / .03) * (can < 2))
    # crowns and turf at the edge lean over the walls in the photo; the wall itself is rock
    h1 = G(h, 1.2 / cell); wall = sg((np.degrees(np.arctan(np.hypot(cv2.Sobel(h1, cv2.CV_32F, 1, 0, scale=.125 / cell), cv2.Sobel(h1, cv2.CV_32F, 0, 1, scale=.125 / cell)))) - 66) / 1.5)
    forest = forest * (1 - wall); veg = veg * (1 - .9 * wall); rock = np.maximum(rock, wall * (1 - snow - ice).clip(0, 1))
    grass = veg * (1 - forest)
    sc = np.zeros((11, n, n), np.float32)
    for k, v in ((0, rock), (1, scree), (2, snow), (3, ice), (4, grass)):
        sc[k] = v * (1 - forest)
    sc[5] = forest
    # ---- water and gravel bars (the overlay of the vector tools has the final say)
    lake, riv = lc("lake"), lc("river")
    near = G(cv2.dilate(riv, np.ones((int(24 / cell) | 1,) * 2, np.uint8)), 3 / cell)
    sc[8] = 1.4 * lake + 1.2 * riv * sg((.62 - Yb) / .05)
    bar = near * (1 - veg) * sg((14 - sl5) / 2) * (1 - forest)
    sc[10] = 1.3 * bar; sc[1] *= 1 - bar; sc[0] *= 1 - bar
    val = 1 - R.smooth(.12, .4, ax[..., 2])                                         # on old shadow borders the neighbours decide
    if val.min() < .9:
        w = val + 1e-4; g5 = 1 / G(w, 5 / cell); sc = np.stack([v * val + (1 - val) * G(v * w, 5 / cell) * g5 for v in sc])
    sc = np.stack([G(v, 1.3 if lv == "L0" else .9) for v in sc])
    lab = sc.argmax(0).astype(np.uint8); ic = (lab == 3).astype(np.uint8)
    if ic.any():                                                                    # no thin rims of ice between snow and rock
        op = cv2.morphologyEx(ic, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(7 / cell) | 1,) * 2))
        sc[3] = -1; lab = np.where((ic > 0) & (op == 0), sc.argmax(0), lab).astype(np.uint8)
    lab[foot] = 9
    k = slice(PAD, -PAD)
    return lv, r, c, lab[k, k]


def snow_threshold(src, shared):
    """Log reflectance that separates snow from rock, as a smooth field (16 m, L1 square). Two clusters are followed in
    windows of about 150 m, so an error in the light level moves both and the border stays between them. Rock varies about
    twice as much in brightness as snow, so the border sits at two thirds."""
    f = np.load(src / "L1_fused.npy", mmap_mode="r"); h = np.load(shared / "dtm_L1_2m.npy", mmap_mode="r"); n = 1024
    dn = lambda a: cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
    y = np.concatenate([np.log(np.maximum(np.asarray(f[r:r + 1024]).astype(np.float32) @ np.array([.3, .6, .1], np.float32), .02)) for r in range(0, 8192, 1024)])
    y = cv2.blur(y, (3, 3)); ok = ((np.asarray(h) > 1850) & (y > np.log(.12))).astype(np.float32)
    gap, lam = .95, .015; md, mb = np.full((n, n), np.log(.30), np.float32), np.full((n, n), np.log(.76), np.float32)
    for _ in range(7):
        T = cv2.resize(md + .66 * (mb - md), (8192, 8192), interpolation=cv2.INTER_LINEAR); hi = (y > T) * ok; lo = ok - hi
        nd, nb = G(dn(lo), 4.5), G(dn(hi), 4.5); a, b = G(dn(y * lo), 4.5), G(dn(y * hi), 4.5)
        md, mb = (a + lam * (mb - gap)) / (nd + lam), (b + lam * (md + gap)) / (nb + lam)
    T = np.clip(md + .66 * (mb - md), np.log(.42), np.log(.8)); np.save(src / "snow_thr.npy", T.astype(np.float32))
    print("snow threshold pct 5/50/95", np.round(np.exp(np.percentile(T, [5, 50, 95])), 2))


def absorb(lab, least):
    """Give islands of fewer than `least` cells to their surroundings."""
    from scipy.ndimage import distance_transform_edt
    small = np.zeros(lab.shape, bool)
    for k in range(9):
        n, cc, st, _ = cv2.connectedComponentsWithStats((lab == k).astype(np.uint8), connectivity=4)
        a = st[:, cv2.CC_STAT_AREA] < least; a[0] = False
        small |= a[cc]
    i = distance_transform_edt(small, return_distances=False, return_indices=True)
    return lab[tuple(i)]


def majority(a):
    """2x2 majority; ties go to the first cell."""
    q = np.stack([a[::2, ::2], a[1::2, ::2], a[::2, 1::2], a[1::2, 1::2]])
    cnt = np.stack([(q == q[i]).sum(0) for i in range(4)])
    return np.take_along_axis(q, cnt.argmax(0)[None], 0)[0]


def main():
    src, shared = Path(sys.argv[1]), Path(sys.argv[2]); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    t0 = time.time(); out = {k: np.zeros((8192, 8192), np.uint8) for k in LV}
    snow_threshold(src, shared)
    jobs = [(lv, r, c) for lv in LV for r in range(0, 8192, N) for c in range(0, 8192, N)]
    with get_context("spawn").Pool(procs, initializer=load, initargs=(src, shared)) as ex:
        for lv, r, c, a in ex.imap_unordered(tile, jobs):
            out[lv][r:r + N, c:c + N] = a
    print("scored", round(time.time() - t0, 1), "s", flush=True)
    out["L0"] = absorb(out["L0"], 24); out["L1"] = absorb(out["L1"], 10)
    out["L1"][2048:6144, 1792:5888] = majority(out["L0"])
    for lv, a in out.items():
        t = src / f"{lv}_surf.tmp.npy"; np.save(t, a); t.rename(src / f"{lv}_surf.npy")
        n = np.bincount(a.ravel(), minlength=11) / a.size
        print(lv, " ".join(f"{k}:{v:.3f}" for k, v in enumerate(n)))
    print(round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
