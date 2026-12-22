"""Find lakes and big rivers on the L2 and L3 height grids and make every lake perfectly flat.
Lakes: areas of constant height in swissALTIRegio, joined with ESA WorldCover water and the Copernicus lake mask.
Rivers: Copernicus river mask joined with WorldCover water, closed into continuous lines, specks removed.
usage: python -I build_water.py <raw/far dir>   -> work/water_{L2,L3}.npy (0 land, 1 lake, 2 river), work/h2.npy, work/h3.npy
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
from scipy import ndimage as nd
from fetch_cog import load
from landcover import NAMES

EIGHT = np.ones((3, 3), bool)
CONF = {  # source DEM, smallest lake and smallest unconfirmed lake in square metres, river: votes, smallest piece in cells
    "L2": dict(stem="alti_L2_10m", lake=4000, alone=10000, votes=5, comp=60),
    "L3": dict(stem="alti_L3_40m", lake=40000, alone=1000000, votes=5, comp=45),
}


def flat_mask(a, eps=0.02):
    """Pixels on areas of constant height, including the last pixel before the shore."""
    f = np.zeros(a.shape, bool)
    m = a[1:-1, 1:-1]
    f[1:-1, 1:-1] = ((abs(m - a[1:-1, 2:]) < eps) & (abs(m - a[1:-1, :-2]) < eps)
                     & (abs(m - a[2:, 1:-1]) < eps) & (abs(m - a[:-2, 1:-1]) < eps))
    level = np.where(f, a, -1e9)
    near = nd.maximum_filter(level, 3)
    return f | (abs(a - near) < eps)


def to_grid(mask, T, level, k=4):
    """Share of every height cell covered by the mask, from k x k nearest samples."""
    n, h, c = C.N_HEIGHT[level], C.HALF[level], C.cell(level)
    s = 5.0 - T.a / 2  # sample position inside overview pixels, see build_height.py
    p = (np.arange(n * k) + 0.5) * c / k
    j = np.floor((C.E0 - h + p - (T.c + s)) / T.a).astype(int)
    i = np.floor((T.f - s - (C.N0 + h - p)) / T.a).astype(int)
    m = mask[np.clip(i, 0, mask.shape[0] - 1)[:, None], np.clip(j, 0, mask.shape[1] - 1)[None, :]]
    return m.reshape(n, k, n, k).mean((1, 3), dtype=np.float32)


def build(raw, lv):
    cf, n, c = CONF[lv], C.N_HEIGHT[lv], C.cell(lv)
    h = np.load(raw / f"work/h{lv[1]}_noflat.npy")
    v = np.load(raw / f"work/votes_{lv}.npy", mmap_mode="r")
    wc, wl, wr = (np.asarray(v[NAMES.index(k)]).astype(np.int16) for k in ("water", "wbm_lake", "wbm_river"))
    a, T, _ = load(raw / "dem" / cf["stem"], mmap=False)
    flat = to_grid(flat_mask(a), T, lv)
    # river cells first: a lake must not leak into its outflow
    river = (wr >= cf["votes"]) & (flat < 0.5)
    lake = (flat >= 0.5) | (((wl >= 8) | (wc >= 9)) & ~river)
    lab, k = nd.label(lake)
    ids = np.arange(1, k + 1)
    area = np.bincount(lab.ravel(), minlength=k + 1)[1:] * c * c
    keep = np.zeros(k + 1, bool)
    level = np.zeros(k + 1, np.float32)
    slices = nd.find_objects(lab)
    lakes = []
    fl_votes = nd.sum_labels(flat >= 0.5, lab, ids)
    wl_votes = nd.sum_labels(wl >= 8, lab, ids)
    for q in np.nonzero(area >= cf["lake"])[0]:
        sl = slices[q]
        m = lab[sl] == q + 1
        z = h[sl][m]
        f = flat[sl][m] >= 0.5
        lo, med, hi = np.percentile(z[f] if f.sum() >= 4 else z, [15, 50, 85])
        spread = hi - lo
        cells = m.sum()
        # WorldCover calls shaded cliffs and wet ice water now and then: those are not level
        if fl_votes[q] < 0.25 * cells and wl_votes[q] < 0.25 * cells and spread > 4:
            continue
        if spread > 25:
            continue
        # Without support from the DEM or the lake mask it is a stretch of stream (thin) or a flooded rice field (small).
        if fl_votes[q] < 0.25 * cells and wl_votes[q] < 0.25 * cells:
            thick = nd.distance_transform_cdt(np.pad(m, 1), "chessboard").max()
            if thick < 3 or cells * c * c < cf["alone"]:
                continue
        keep[q + 1], level[q + 1] = True, med
        lakes.append((float(area[q] / 1e6), float(med), float(spread), int(sl[1].start + sl[1].stop) / 2 * c - C.HALF[lv], int(sl[0].start + sl[0].stop) / 2 * c - C.HALF[lv]))
    lakemask = keep[lab]
    # holes of one or two cells inside lakes are boats, glint and jetties, not islands
    hol, hk = nd.label(~lakemask)
    hs = np.bincount(hol.ravel())
    small = (hs * c * c < 3 * c * c) & (np.arange(hk + 1) > 0)
    fill = small[hol]
    if fill.any():
        idx = nd.distance_transform_edt(~lakemask, return_distances=False, return_indices=True)
        lab = np.where(fill, lab[tuple(idx)], lab)
        lakemask |= fill
    # rivers
    rv = river | ((wc >= 7) & ~lakemask)
    rv = nd.binary_closing(np.pad(rv, 2), EIGHT, iterations=1)[2:-2, 2:-2] & ~lakemask
    joined, jk = nd.label(rv | lakemask, EIGHT)
    rl, rk = nd.label(rv, EIGHT)
    rs = np.bincount(rl.ravel(), minlength=rk + 1)
    support = nd.sum_labels(river, rl, np.arange(rk + 1))
    ok = (rs >= cf["comp"]) & (support >= 0.25 * rs)
    ok[0] = False
    rv = ok[rl]
    water = np.where(lakemask, 1, np.where(rv, 2, 0)).astype(np.uint8)
    # flatten
    lev = level[lab]
    out = h.copy()
    out[lakemask] = lev[lakemask]
    ring = nd.binary_dilation(lakemask, EIGHT, iterations=2) & ~lakemask
    idx = nd.distance_transform_edt(~lakemask, return_distances=False, return_indices=True)
    near = lev[tuple(idx)]
    low = ring & (out < near + 0.1) & (out > near - 4)  # a dam's dry side stays below the lake
    out[low] = near[low] + 0.1
    # rivers keep their fall but lose their noise, so that reflections stay calm
    m = rv.astype(np.float32)
    sm = nd.gaussian_filter(np.where(rv, out, 0), 3.0) / np.maximum(nd.gaussian_filter(m, 3.0), 1e-6)
    out[rv] = sm[rv]
    moved = abs(out - h)[lakemask]
    np.save(raw / f"work/water_{lv}.npy", water)
    np.save(raw / f"work/h{lv[1]}.npy", out)
    lakes.sort(reverse=True)
    (raw / f"work/lakes_{lv}.json").write_text(json.dumps(lakes))
    txt = [f"{lv}: {len(lakes)} lakes, {lakemask.mean() * 100:.2f} % of cells; rivers {rv.mean() * 100:.3f} %, {int(ok.sum())} pieces; "
           f"lake cells moved by p50 {np.median(moved):.2f} p99 {np.percentile(moved, 99):.2f} m"]
    txt += [f"   {s:7.2f} km2  level {l:8.2f}  spread {d:5.2f}  x {x:8.0f} z {z:8.0f}" for s, l, d, x, z in lakes[:16]]
    return "\n".join(txt)


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    with ThreadPoolExecutor(2) as ex:
        for t in ex.map(lambda q: build(raw, q), ("L2", "L3")):
            print(t)
