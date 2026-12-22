"""Measure what is left of the baked shadows, and check the published files.

usage: python -I verify.py <imagery_dir> <public_world_dir> shadows|tiles
shadows: across every cast shadow border of the 2024 photo, brightness 4 to 8 m inside against 4 to 8 m outside, same surface
         class on both sides. 1.00 means no trace. Printed for the raw photo and for our albedo.
tiles:   decodes every published tile, compares sizes with the manifest and colour with the raster it came from.
"""
import gzip, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2

cv2.setNumThreads(2)
NAMES = {0: "rock", 1: "scree", 2: "snow", 3: "ice", 4: "grass", 5: "forest"}


def lin(a):
    f = a.astype(np.float32) / 255
    return np.where(f <= .04045, f / 12.92, ((f + .055) / 1.055) ** 2.4)


def shadows(src):
    V = np.load(src / "l0" / "C_vis.npy"); surf = np.load(src / "L0_surf.npy")
    sun = cv2.resize(np.load(src / "fields.npz")["sun_C"][256:768, 224:736], (8192, 8192), interpolation=cv2.INTER_LINEAR)
    A, P = np.load(src / "L0_albedo.npy", mmap_mode="r"), np.load(src / "l0" / "C_rgb.npy", mmap_mode="r")
    w = np.array([.2126, .7152, .0722], np.float32)
    y = {}
    for k, a in (("raw", P), ("ours", A)):                      # 1 m means
        y[k] = np.concatenate([cv2.resize(lin(np.asarray(a[r:r + 2048])), (8192, 1024), interpolation=cv2.INTER_AREA) @ w for r in range(0, 16384, 2048)])
    lit, shd = (V > 250).astype(np.uint8), (V < 5).astype(np.uint8)
    di, do = cv2.distanceTransform(shd, cv2.DIST_L2, 5), cv2.distanceTransform(lit, cv2.DIST_L2, 5)
    big = cv2.blur(shd.astype(np.float32), (41, 41)); ok = (big > .25) & (big < .75) & (sun > .75)     # borders of large shadows in clear sun
    inn, out = (di > 4) & (di < 8) & ok, (do > 4) & (do < 8) & ok
    box = lambda m: cv2.blur(m.astype(np.float32), (33, 33))
    print("%-8s %9s   raw photo in/out        our albedo in/out       (median, 25 and 75 pct)" % ("class", "places"))
    for c, nm in NAMES.items():
        a, b = inn & (surf == c), out & (surf == c); na, nb = box(a), box(b)
        m = (na > .04) & (nb > .04); m[::] &= np.indices(m.shape).sum(0) % 16 == 0
        if m.sum() < 500:
            print("%-8s %9d   too few" % (nm, m.sum())); continue
        r = []
        for k in ("raw", "ours"):
            q = (box(np.where(a, y[k], 0)) / np.maximum(na, 1e-6))[m] / np.maximum((box(np.where(b, y[k], 0)) / np.maximum(nb, 1e-6))[m], 1e-4)
            r.append("%.2f  (%.2f %.2f)" % (np.median(q), *np.percentile(q, [25, 75])))
        print("%-8s %9d   %-22s  %-22s" % (nm, m.sum(), *r))


def tiles(src, out):
    from PIL import Image
    man = json.loads((out / "imagery.json").read_text())
    for lv, kinds in man["levels"].items():
        for kind in ("color", "surf"):
            k = kinds[kind]; ras = np.load(src / f"{lv}_{'albedo' if kind == 'color' else 'surf'}.npy", mmap_mode="r"); T = k["tile"]
            assert ras.shape[0] == k["size"] and len(k["tiles"]) == (k["size"] // T) ** 2

            def one(t):
                f = out / t["file"]; assert f.stat().st_size == t["bytes"], f
                r = np.asarray(ras[t["ty"] * T:(t["ty"] + 1) * T, t["tx"] * T:(t["tx"] + 1) * T])
                if kind == "surf":
                    assert (np.frombuffer(gzip.decompress(f.read_bytes()), np.uint8).reshape(T, T) == r).all(); return 0.
                a = np.asarray(Image.open(f).convert("RGB")); assert a.shape == (T, T, 3)
                return float(np.abs(a[::4, ::4].astype(int) - r[::4, ::4]).mean())
            with ThreadPoolExecutor(3) as ex:
                e = list(ex.map(one, k["tiles"]))
            assert sum(t["bytes"] for t in k["tiles"]) == k["bytes"]
            print(lv, kind, len(e), "tiles ok,", round(k["bytes"] / 1e6, 1), "MB, mean coding error %.2f grey levels" % np.mean(e))


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[3] == "shadows":
        shadows(Path(sys.argv[1]))
    else:
        tiles(Path(sys.argv[1]), Path(sys.argv[2]))
    print(round(time.time() - t0, 1), "s")
