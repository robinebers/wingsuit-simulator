"""Turn detected crowns into the shipped tree list.

Joins the 1 m crowns inside L0 with the 2 m crowns outside, removes everything
that is not vegetation by colour and surface roughness, assigns a species, sorts
into 64 m cells and orders every cell so that any prefix is an evenly spread
subset with the tall plants first.

usage: python -I build_trees.py <shared_dir> <raw_heights_dir> <public_world_dir>
Also reads the road, water and building overlay rasters and the glacier outlines of the vectors area next to raw_heights_dir.
"""
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glaciers  # noqa: E402

nb.set_num_threads(3)
CELL, NC, X0, Z0 = 64.0, 256, -8192.0, -8192.0
L0_BOX = (-4608, -4096, 3584, 4096)
SPECIES = ["spruce", "larch", "broadleaf", "shrub"]


@nb.njit(parallel=True, nogil=True)
def crown_colour(rgb, u, v, r):
    """Mean colour of the lit half of every crown disc, and its overall brightness."""
    n = u.size
    H, W = rgb.shape[:2]
    out = np.zeros((n, 4), np.float32)
    for k in nb.prange(n):
        R = max(r[k], 1.0)
        g = int(np.ceil(R))
        i0, i1 = max(int(v[k]) - g, 0), min(int(v[k]) + g + 1, H)
        j0, j1 = max(int(u[k]) - g, 0), min(int(u[k]) + g + 1, W)
        mean, m = 0.0, 0
        for i in range(i0, i1):
            for j in range(j0, j1):
                if (i + .5 - v[k]) ** 2 + (j + .5 - u[k]) ** 2 <= R * R:
                    mean += float(rgb[i, j, 0]) + rgb[i, j, 1] + rgb[i, j, 2]
                    m += 1
        if m == 0:
            continue
        mean /= m
        a = b = c = 0.0
        t = 0
        for i in range(i0, i1):
            for j in range(j0, j1):
                if (i + .5 - v[k]) ** 2 + (j + .5 - u[k]) ** 2 <= R * R:
                    if float(rgb[i, j, 0]) + rgb[i, j, 1] + rgb[i, j, 2] >= mean:
                        a += rgb[i, j, 0]
                        b += rgb[i, j, 1]
                        c += rgb[i, j, 2]
                        t += 1
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = a / t, b / t, c / t, mean / 3
    return out


@nb.njit(parallel=True)
def progressive(x, z, h, start):
    """Order inside every cell: farthest-point sampling on the wrapped cell, weighted by height."""
    order = np.empty(x.size, np.int64)
    for c in nb.prange(start.size - 1):
        a, b = start[c], start[c + 1]
        n = b - a
        if n == 0:
            continue
        w = np.empty(n)
        for i in range(n):
            w[i] = (0.35 + min(h[a + i], 40.0) / 20.0) ** 2
        d = np.full(n, 1e9)
        used = np.zeros(n, np.uint8)
        pick = int(np.argmax(h[a:b]))
        for k in range(n):
            order[a + k] = a + pick
            used[pick] = 1
            px, pz = x[a + pick], z[a + pick]
            best, bs = -1, -1.0
            for i in range(n):
                if used[i]:
                    continue
                dx, dz = abs(x[a + i] - px), abs(z[a + i] - pz)
                dx, dz = min(dx, CELL - dx), min(dz, CELL - dz)
                q = dx * dx + dz * dz
                if q < d[i]:
                    d[i] = q
                s = d[i] * w[i]
                if s > bs:
                    bs, best = s, i
            pick = best
    return order


@nb.njit(parallel=True)
def clear_ground(x, z, h, over, x0, z0, cell):
    """Stems never stand on roads, water or buildings: move them to the nearest free cell, or mark them for removal."""
    n, m = over.shape
    ok = np.ones(x.size, np.uint8)
    for k in nb.prange(x.size):
        c, r = int((x[k] - x0) / cell), int((z[k] - z0) / cell)
        if not (0 <= c < m and 0 <= r < n):
            continue
        v = over[r, c]
        if v < 6 or v > 9:
            continue
        reach = (4.5 if h[k] > 6 else 2.5) if v != 6 else 3.0
        g = int(np.ceil(reach / cell))
        best, bx, bz = 1e9, 0.0, 0.0
        for i in range(max(r - g, 0), min(r + g + 1, n)):
            for j in range(max(c - g, 0), min(c + g + 1, m)):
                if 6 <= over[i, j] <= 9:
                    continue
                px, pz = x0 + (j + .5) * cell, z0 + (i + .5) * cell
                d = (px - x[k]) ** 2 + (pz - z[k]) ** 2
                if d < best:
                    best, bx, bz = d, px, pz
        if best <= reach * reach:
            x[k], z[k] = bx, bz
        else:
            ok[k] = 0
    return ok


def write_gz(path, raw):
    try:
        import imagecodecs
        data = imagecodecs.gzip_encode(raw, level=10)
    except Exception:
        data = gzip.compress(raw, 9, mtime=0)
    tmp = path.with_name("." + path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return len(data)


def main():
    shared, raw, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    t0 = time.time()
    a, b = dict(np.load(raw / "crowns_L0.npz")), dict(np.load(raw / "crowns_L1.npz"))
    with ThreadPoolExecutor(2) as ex:
        r0, r1 = ex.map(lambda p: np.load(p), (shared / "ortho_L0_rgb.npy", shared / "ortho_L1_rgb.npy"))
    f = np.float32
    col_a = crown_colour(r0, ((a["x"] + 4608) * 2).astype(f), ((a["z"] + 4096) * 2).astype(f), (a["r"] * 1.6).astype(f))
    col_b = crown_colour(r1, ((b["x"] + 8192) / 2).astype(f), ((b["z"] + 8192) / 2).astype(f), (b["r"] * 0.45).astype(f))
    del r0, r1

    # the coarse detector is calibrated on trees that both levels found
    inside = (b["x"] > L0_BOX[0]) & (b["x"] < L0_BOX[2]) & (b["z"] > L0_BOX[1]) & (b["z"] < L0_BOX[3])
    pa, pb = np.flatnonzero(~a["fill"] & (a["h"] > 8)), np.flatnonzero(~b["fill"] & inside & (b["h"] > 8))
    d, j = cKDTree(np.c_[a["x"], a["z"]][pa]).query(np.c_[b["x"], b["z"]][pb], distance_upper_bound=1.5)
    m = np.isfinite(d)
    ia, ib = pa[j[m]], pb[m]
    dh = float(np.median(a["h"][ia] - b["h"][ib]))
    kr = float(np.median(a["r"][ia] / b["r"][ib]))
    gain = np.median(col_a[ia] / np.maximum(col_b[ib], 1), 0)
    print("matched pairs", len(ia), "height offset %.2f m" % dh, "radius factor %.3f" % kr, "colour gain", gain.round(3), round(time.time() - t0, 1), "s", flush=True)
    b["h"] = b["h"] + dh * np.clip(b["h"] / 12, 0, 1)
    b["r"] = b["r"] * kr
    col_b = col_b * gain
    k = ~inside
    d = {q: np.concatenate([a[q], b[q][k]]) for q in a}
    c = np.concatenate([col_a, col_b[k]])
    fine = np.arange(len(d["x"])) < len(a["x"])
    # a laser rarely hits the very tip of a conifer
    d["h"] = d["h"] + 0.4 * np.clip(d["d2"] / 3, 0, 1)

    lum = c[:, :3].mean(1)
    s = np.maximum(c[:, :3].sum(1), 1)
    g, rb = c[:, 1] / s, (c[:, 0] - c[:, 2]) / s
    x, z, h, e, rough = d["x"], d["z"], d["h"], d["elev"], d["rough"]
    # not vegetation: decks and roofs are flat, rock, gravel, metal and snow are bright without being green
    flat = (rough < np.where(fine, 0.20, 0.30)) & (h > 2)
    grey = (lum > 70) & (g < 0.343)
    bright = lum > 135
    bluish = (lum > 80) & (rb < -0.075)  # glacier-fed water
    high = (e > 2050) & ((g < 0.345) | (h < 1.6) | (lum > 110)) | (e > 2130) & (h < 2.5) | (e > 2200)
    bad = flat | grey | bright | bluish | high
    print("rejected: flat", int(flat.sum()), "grey", int(grey.sum()), "bright", int(bright.sum()), "bluish", int(bluish.sum()), "high", int(high.sum()), "-> all", int(bad.sum()))
    keep = ~bad
    d = {q: v[keep] for q, v in d.items()}
    fine, lum, g, rb = fine[keep], lum[keep], g[keep], rb[keep]
    x, z, h, e, r = d["x"], d["z"], d["h"], d["elev"], d["r"]
    tree = cKDTree(np.c_[x, z])
    # a plant near the tree line needs company or real height, single bumps there are boulders
    lone = e > 1980
    nn = tree.query(np.c_[x, z][lone], k=5, workers=3)[0][:, 4]
    drop = np.zeros(len(x), bool)
    drop[np.flatnonzero(lone)[(nn > 35) & (h[lone] < 4)]] = True
    print("lone low bumps near the tree line removed", int(drop.sum()))

    # broadleaf against the colour of the spruce belt nearby, because flight strips differ in tint
    score = (g - 0.355) - 0.6 * (rb - 0.03)
    ref_cell = 256.0
    n = int(16384 / ref_cell)
    belt = (h > 12) & (e > 1250) & (e < 1850) & (lum > 25)
    iu, iv = (np.clip((q + 8192) / ref_cell, 0, n - 1).astype(int) for q in (x, z))
    num, den = np.zeros((n, n)), np.zeros((n, n))
    lsum = np.zeros((n, n))
    order = np.lexsort((score[belt], iv[belt] * n + iu[belt]))
    cells = (iv[belt] * n + iu[belt])[order]
    first = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    count = np.diff(np.r_[first, cells.size])
    med = score[belt][order][first + count // 2]
    lm = lum[belt][order][first + count // 2]
    w = np.minimum(count, 60).astype(float)
    num.ravel()[cells[first]], den.ravel()[cells[first]], lsum.ravel()[cells[first]] = med * w, w, lm * w
    sg = 700 / ref_cell
    smooth = lambda q: ndimage.gaussian_filter(q, sg, mode="constant")
    glob = float(np.average(med, weights=w))
    ref = (smooth(num) + glob * 0.05) / (smooth(den) + 0.05)
    lref = (smooth(lsum) + float(np.average(lm, weights=w)) * 0.05) / (smooth(den) + 0.05)
    rel = score - ref[iv, iu]
    lrel = lum / lref[iv, iu]
    prior = np.interp(e, [750, 1000, 1200, 1400, 1600, 1800, 2100], [1.2, 0.6, -0.6, -1.6, -2.6, -3.6, -5])
    dark = lum < 38  # in shadow the colour says little
    logit = np.where(dark, 0.35, 1.0) * (rel - 0.012) / 0.006 + prior
    species = np.where(logit > 0, 2, 0).astype(np.uint8)
    # low plants: green alder, hazel and dwarf pine unless they are pointed like a young spruce
    pointed = d["d2"] / np.maximum(h, 1) > 0.42
    species[(h < 5) & ~(pointed & (rel < 0.01) & (h > 2.2))] = 3
    species[(h < 2.2)] = 3
    # larch: bright yellowish crowns high up, rare here
    species[(species == 0) & (e > 1350) & (h > 7) & (lrel > 1.18) & (rb > 0.070) & (g > 0.362)] = 1
    # crowns of a species have a typical slenderness
    lim = np.select([species == 0, species == 1, species == 2], [0.9 + 0.125 * h, 1.0 + 0.135 * h, 1.4 + 0.19 * h], 1.2 + 0.45 * h)
    low = np.select([species == 0, species == 1, species == 2], [0.45 + 0.055 * h, 0.5 + 0.06 * h, 0.8 + 0.09 * h], 0.6 + 0.15 * h)
    r = np.clip(r, low, np.where(d["alone"], np.maximum(lim, 1.5 + 0.23 * h), lim))
    # a wide lone crown is no spruce
    species[d["alone"] & (species == 0) & (r > 1.6 + 0.16 * h) & (e < 1500)] = 2

    # stems off roads, water and buildings, on the positions as they are stored
    x, z = (np.clip(np.round(q * 16) / 16, -8192, 8191.9375).astype(np.float32) for q in (x, z))
    before = np.c_[x, z].copy()
    free = np.ones(len(x), bool)
    in0 = (x >= L0_BOX[0]) & (x < L0_BOX[2]) & (z >= L0_BOX[1]) & (z < L0_BOX[3])
    for mask, level, x0, z0, cell in ((in0, "L0", -4608., -4096., 1.), (~in0, "L1", X0, Z0, 2.)):
        over = np.load(raw.parent / "vectors" / f"overlay_{level}.npy")
        over[np.load(shared / f"footprints_{level}.npy", mmap_mode="r") > 0] = 9
        i = np.flatnonzero(mask)
        xx, zz = x[i].astype(np.float64), z[i].astype(np.float64)
        free[i] = clear_ground(xx, zz, h[i].astype(np.float64), over, x0, z0, cell) > 0
        x[i], z[i] = xx, zz
    print("stems moved off roads and water", int((np.hypot(*(np.c_[x, z] - before).T) > 0).sum()), "removed there", int((~free).sum()))
    drop |= ~free
    ice, _ = glaciers.mask(raw.parent / "vectors" / "osm" / "water.json")
    drop |= ice[((z + 8192) // 2).astype(int), ((x + 8192) // 2).astype(int)] > 0
    # low bumps that are not green next to houses and roads are cars, walls and wood piles
    drop |= (h < 3) & (lum > 45) & (g < 0.348) & (e < 1500)

    k = ~drop
    x, z, h, r, species, e = x[k], z[k], h[k], r[k], species[k], e[k]
    cell = ((z - Z0) // CELL).astype(np.int64) * NC + ((x - X0) // CELL).astype(np.int64)
    order = np.argsort(cell, kind="stable")
    start = np.zeros(NC * NC + 1, np.int64)
    np.cumsum(np.bincount(cell, minlength=NC * NC), out=start[1:])
    order = order[progressive(x[order].astype(np.float64), z[order].astype(np.float64), h[order].astype(np.float64), start)]
    rec = np.zeros(order.size, np.dtype([("x", "<f4"), ("z", "<f4"), ("h", "u1"), ("r", "u1"), ("s", "u1"), ("k", "u1")]))
    assert rec.itemsize == 12
    rec["x"], rec["z"] = x[order], z[order]
    rec["h"] = np.clip(np.rint(h[order] * 4), 1, 255)
    rec["r"] = np.clip(np.rint(r[order] * 10), 1, 255)
    rec["s"] = species[order]
    q = (np.frombuffer((x[order] * 16).astype("<i4").tobytes(), "<u4").astype(np.uint64) * 73856093 ^ np.frombuffer((z[order] * 16).astype("<i4").tobytes(), "<u4").astype(np.uint64) * 19349663)
    rec["k"] = (q >> np.uint64(7)) & np.uint64(255)
    out.mkdir(parents=True, exist_ok=True)
    nb1 = write_gz(out / "trees.bin.gz", rec.tobytes())
    nb2 = write_gz(out / "trees_cells.bin.gz", start.astype("<u4").tobytes())
    np.savez(raw / "trees_final.npz", x=rec["x"], z=rec["z"], h=rec["h"] / 4.0, r=rec["r"] / 10.0, species=rec["s"], elev=e[order].astype(f), start=start)
    per = np.diff(start)
    man = {
        "about": "Real trees detected in swisstopo swissSURFACE3D minus swissALTI3D. Format in docs/assets/heights.md.",
        "count": int(rec.size), "file": "trees.bin.gz", "bytes": nb1, "stride": 12,
        "fields": [{"name": "x", "type": "f32", "offset": 0}, {"name": "z", "type": "f32", "offset": 4},
                   {"name": "height", "type": "u8", "offset": 8, "scale": 0.25}, {"name": "radius", "type": "u8", "offset": 9, "scale": 0.1},
                   {"name": "species", "type": "u8", "offset": 10}, {"name": "seed", "type": "u8", "offset": 11}],
        "cells": {"file": "trees_cells.bin.gz", "bytes": nb2, "x0": X0, "z0": Z0, "size": CELL, "nx": NC, "nz": NC, "entries": NC * NC + 1,
                  "maxPerCell": int(per.max()), "used": int((per > 0).sum())},
        "species": [{"id": i, "name": n, "count": int((rec["s"] == i).sum())} for i, n in enumerate(SPECIES)],
        "height": {"min": float(rec["h"].min() / 4), "median": float(np.median(rec["h"]) / 4), "max": float(rec["h"].max() / 4)},
    }
    tmp = out / ".trees.json.part"
    tmp.write_text(json.dumps(man, indent=1))
    os.replace(tmp, out / "trees.json")
    print("trees", rec.size, "in L0", int(((rec["x"] > L0_BOX[0]) & (rec["x"] < L0_BOX[2]) & (rec["z"] > L0_BOX[1]) & (rec["z"] < L0_BOX[3])).sum()),
          "species", {s["name"]: s["count"] for s in man["species"]}, "MB", round(nb1 / 1e6, 1), round(nb2 / 1e6, 2), "max per cell", int(per.max()), round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
