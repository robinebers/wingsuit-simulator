"""Surface classes for L2 (16 m) and L3 (64 m) from land cover votes, terrain and the finished albedo.
usage: python -I build_surf.py <raw/far dir> [L2] [L3]   -> work/surf_<L>.npy (u8, class ids of the brief)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
from numba import njit, prange
from scipy import ndimage as nd
from landcover import NAMES


@njit(parallel=True, cache=True)
def majority(a, keep, need):
    """Replace cells whose eight neighbours mostly agree on another class. keep marks cells that may not change."""
    n = a.shape[0]
    out = a.copy()
    for r in prange(1, n - 1):
        for c in range(1, n - 1):
            if keep[r, c]:
                continue
            cnt = np.zeros(16, np.int64)
            for i in range(-1, 2):
                for j in range(-1, 2):
                    if (i or j) and not keep[r + i, c + j]:
                        cnt[a[r + i, c + j]] += 1
            k = np.argmax(cnt)
            if cnt[k] >= need and cnt[a[r, c]] <= 1:
                out[r, c] = k
    return out


def build(raw, lv):
    c = C.cell(lv)
    v = np.load(raw / f"work/votes_{lv}.npy", mmap_mode="r")
    q = lambda *k: sum(np.asarray(v[NAMES.index(i)], np.int16) for i in k)
    tree, green, built = q("tree"), q("shrub", "grass", "crop", "wetland"), q("built")
    bare, moss, snow = q("bare"), q("moss"), q("snow")
    h = np.load(raw / f"work/h{lv[1]}.npy")
    water = np.load(raw / f"work/water_{lv}.npy")
    a = np.load(raw / f"work/albedo_{lv}.npy")
    if a.shape[0] == 8192:
        a = a.reshape(4096, 2, 4096, 2, 3).mean((1, 3))
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    gr, br = a[..., 1] / np.maximum(a[..., 0], 1e-3), a[..., 2] / np.maximum(a[..., 0], 1e-3)
    g = nd.gaussian_filter(h, 0.8)
    slope = np.degrees(np.arctan(np.hypot(np.gradient(g, c, axis=0), np.gradient(g, c, axis=1))))
    if lv == "L3":
        slope *= 1.15  # a 64 m grid flattens walls

    is_plant = gr > 1.03
    out = np.full(h.shape, C.GRASS, np.uint8)
    # moss, lichen and thin alpine turf: the colour decides
    stone = bare + np.where(is_plant, 0, moss)
    green = green + np.where(is_plant, moss, 0)
    top = np.stack([tree, green, built, stone, snow])
    k = np.argmax(top, 0)
    out[k == 0] = C.FOREST
    out[k == 2] = C.BUILDING
    rock = np.where(slope > 37, C.ROCK, C.SCREE).astype(np.uint8)
    out[k == 3] = rock[k == 3]
    # snow and ice as they are on the day of the picture, which is also what the colour raster shows
    white = (lum > 0.50) & (br > 0.80) & (h > 2000) & (k != 0)
    cold = (k == 4) | white
    out[cold] = np.where(lum[cold] > 0.60, C.SNOW, np.where((lum[cold] > 0.21) & (br[cold] > 0.72), C.ICE, rock[cold]))
    out[cold & (slope > 58) & (lum < 0.45)] = C.ROCK
    # turf that is too steep and too grey is rock
    out[(k == 1) & (slope > 50) & ~is_plant] = C.ROCK
    # gravel along rivers and streams, bare flats elsewhere
    wet = nd.distance_transform_edt(water == 0) * c
    flat = (out == C.SCREE) & (slope < 5) & (h < 2100)
    out[flat & (wet < 260)] = C.RIVERBED
    out[flat & (wet >= 260) & (h < 1500)] = C.DIRT
    for need in (6, 5):
        out = majority(out, water > 0, need)
    out[water > 0] = C.WATER
    np.save(raw / f"work/surf_{lv}.npy", out)
    share = np.bincount(out.ravel(), minlength=11) / out.size * 100
    names = "rock scree snow ice grass forest dirt asphalt water town riverbed".split()
    return f"{lv} " + "  ".join(f"{n} {s:.2f}" for n, s in zip(names, share) if s > 0)


if __name__ == "__main__":
    for lv in sys.argv[2:] or ("L2", "L3"):
        print(build(Path(sys.argv[1]), lv), "%")
