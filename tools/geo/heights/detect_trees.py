"""Find individual tree crowns in canopy height = surface model minus terrain.

Crowns are the basins of a watershed on the lightly smoothed canopy. Neighbouring
basins are merged when the dip between them is too shallow to separate two trees.
How shallow depends on the shape of the lower top: a pointed top is a conifer of
its own, a blunt one is often just a bump of a broadleaf crown. Canopy that no crown
covers afterwards gets plants of the local height.

The grid is cut into overlapping strips that run on three threads.
usage: python -I detect_trees.py <shared_dir> <raw_heights_dir> <L0|L1>
writes <raw_heights_dir>/crowns_<level>.npz
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy import ndimage

GRID = {"L0": (-4608, -4096, 1), "L1": (-8192, -8192, 2)}
MAX_ELEV = 2300.0  # nothing taller than grass grows above this here
STRIPS, MARGIN = 16, 64


@nb.njit(nogil=True)
def find(p, i):
    r = i
    while p[r] != r:
        r = p[r]
    while p[i] != r:
        p[i], i = r, p[i]
    return r


@nb.njit(nogil=True)
def ring_drop(h, r, c, rows, cols, rad):
    """Height of a cell above the mean of a circle of rad cells around it."""
    s = 0.0
    for a in range(12):
        y = min(max(r + rad * np.sin(a * np.pi / 6), 0.0), rows - 1.001)
        x = min(max(c + rad * np.cos(a * np.pi / 6), 0.0), cols - 1.001)
        i, j = int(y), int(x)
        u, v = y - i, x - j
        k = i * cols + j
        s += (h[k] * (1 - v) + h[k + 1] * v) * (1 - u) + (h[k + cols] * (1 - v) + h[k + cols + 1] * v) * u
    return h[r * cols + c] - s / 12


@nb.njit(nogil=True)
def watershed(h, order, rows, cols, cell):
    """Grow basins from the highest cell down. Returns the peak cell of every canopy cell."""
    n = order.size
    parent = np.full(rows * cols, -1, np.int64)
    need = np.zeros(rows * cols, np.float32)  # rise above a saddle that keeps a peak separate
    reach = np.zeros(rows * cols, np.float32)  # peaks further apart than this are never merged
    roots = np.empty(8, np.int64)
    for k in range(n):
        i = order[k]
        r, c = i // cols, i % cols
        hi = h[i]
        m = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if rr < 0 or cc < 0 or rr >= rows or cc >= cols or (dr == 0 and dc == 0):
                    continue
                j = rr * cols + cc
                if parent[j] < 0:
                    continue
                q = find(parent, j)
                new = True
                for t in range(m):
                    if roots[t] == q:
                        new = False
                if new:
                    roots[m] = q
                    m += 1
        if m == 0:
            parent[i] = i
            blunt = min(max((1.9 - ring_drop(h, r, c, rows, cols, 2.0 / cell)) / 1.3, 0.0), 1.0)
            need[i] = 0.06 + blunt * (0.08 + 0.020 * hi) if cell < 1.5 else 0.04 + blunt * (0.04 + 0.013 * hi)
            reach[i] = 1.0 + 0.05 * hi + blunt * (0.9 + 0.07 * hi)
            continue
        best, bd = -1, 1e18
        for t in range(m):  # the cell joins the basin whose peak is closest for its height
            q = roots[t]
            d = np.hypot(q // cols - r, q % cols - c) * cell / (1.0 + 0.05 * h[q])
            if d < bd:
                bd, best = d, q
        parent[i] = best
        for t in range(m):
            q, b = find(parent, roots[t]), find(parent, best)
            if q == b:
                continue
            lo, up = (q, b) if h[q] <= h[b] else (b, q)
            dist = np.hypot(lo // cols - up // cols, lo % cols - up % cols) * cell
            if h[lo] - hi < need[lo] and dist < reach[lo]:
                parent[lo] = up
                best = up
    out = np.full(rows * cols, -1, np.int64)
    for k in range(n):
        out[order[k]] = find(parent, order[k])
    return out


@nb.njit(nogil=True)
def measure(label, h, order, size, cut):
    area, full = np.zeros(size, np.int32), np.zeros(size, np.int32)
    ratio = np.zeros(size, np.float32)
    for k in range(order.size):
        i = order[k]
        q = label[i]
        full[q] += 1
        f = h[i] / h[q]
        if f >= cut:
            area[q] += 1
            ratio[q] += f
    return area, full, ratio


@nb.njit(nogil=True)
def cover(h, order, peaks, radius, done, rows, cols, cell):
    """Extra plants wherever canopy is not under any crown yet: lower trees leaning on taller ones, and thickets.

    Cells are visited from the tallest down. A plant is set when most of the disc of
    its expected crown is canopy that nothing covers or explains so far. done marks
    cells that need nothing from the start.
    """
    def_r = np.empty(order.size, np.float32)
    out = np.empty(order.size, np.int64)
    m = 0
    for k in range(peaks.size + order.size):
        first = k < peaks.size
        i = peaks[k] if first else order[k - peaks.size]
        if not first and done[i]:
            continue
        hc = h[i]
        rad = radius[k] if first else 1.4 + 0.09 * hc
        r, c = i // cols, i % cols
        R = max(rad, 0.75 * cell) / cell
        g = int(np.ceil(R))
        if not first:
            free = tot = 0
            for rr in range(r - g, r + g + 1):
                for cc in range(c - g, c + g + 1):
                    if (rr - r) ** 2 + (cc - c) ** 2 <= R * R:
                        tot += 1
                        if 0 <= rr < rows and 0 <= cc < cols and not done[rr * cols + cc] and h[rr * cols + cc] > 0.6 * hc:
                            free += 1
            if free < 0.46 * tot:
                continue
            out[m], def_r[m] = i, rad
            m += 1
        # the crown itself, and around it the lower rim that its sloping sides explain
        E = 1.25 * R + 0.5
        g = int(np.ceil(E))
        for rr in range(max(0, r - g), min(rows, r + g + 1)):
            for cc in range(max(0, c - g), min(cols, c + g + 1)):
                d = np.sqrt((rr - r) ** 2 + (cc - c) ** 2)
                j = rr * cols + cc
                if d <= R or (d <= E and h[j] < hc * (0.80 - 0.45 * (d - R) / (E - R))):
                    done[j] = 1
    return out[:m].copy(), def_r[:m].copy()


@nb.njit(nogil=True)
def shape(h, raw, peaks, rows, cols, cell):
    """Per plant: drop to rings at 2 m and 4 m, and roughness (rms distance to a plane over 5x5 cells)."""
    n = peaks.size
    d2, d4, rough = np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32)
    for k in range(n):
        r, c = peaks[k] // cols, peaks[k] % cols
        d2[k] = ring_drop(h, r, c, rows, cols, 2.0 / cell)
        d4[k] = ring_drop(h, r, c, rows, cols, 4.0 / cell)
        r0, c0 = min(max(r, 2), rows - 3), min(max(c, 2), cols - 3)
        m = sx = sy = 0.0
        for i in range(-2, 3):
            for j in range(-2, 3):
                z = raw[(r0 + i) * cols + c0 + j]
                m += z
                sx += j * z
                sy += i * z
        m, sx, sy = m / 25, sx / 50, sy / 50
        e = 0.0
        for i in range(-2, 3):
            for j in range(-2, 3):
                e += (raw[(r0 + i) * cols + c0 + j] - m - sx * j - sy * i) ** 2
        rough[k] = np.sqrt(e / 25)
    return d2, d4, rough


def main():
    shared, raw, level = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    x0, z0, cell = GRID[level]
    t0 = time.time()
    dsm_f = np.load(raw / f"dsm_{level}_{cell}m.repaired.npy", mmap_mode="r")
    dtm_f = np.load(raw / "orig" / f"dtm_{level}_{cell}m.npy", mmap_mode="r")
    fp_f = np.load(shared / f"footprints_{level}.npy", mmap_mode="r")
    n = dsm_f.shape[0]
    fine = cell == 1
    half = 2 if fine else 1
    disk = np.hypot(*np.mgrid[-half:half + 1, -half:half + 1]) * cell <= 2.3
    hmin = 1.3 if fine else 1.8

    def strip(b):
        core0, core1 = b * n // STRIPS, (b + 1) * n // STRIPS
        r0, r1 = max(0, core0 - MARGIN), min(n, core1 + MARGIN)
        dsm, dtm = np.asarray(dsm_f[r0:r1]), np.asarray(dtm_f[r0:r1])
        chm = dsm - dtm
        # canopy has to stand above all ground within 2 m, which removes cliff edges and boulders
        above = dsm - ndimage.maximum_filter(dtm, footprint=disk)
        relief = ndimage.maximum_filter(dtm, 3) - ndimage.minimum_filter(dtm, 3)
        fp = ndimage.binary_dilation(np.asarray(fp_f[r0:r1]) > 0, iterations=half)
        ok = (chm > hmin) & (chm < 58) & (above > 0.35 * chm) & (relief < 5.5 * cell) & ~fp & (dtm < MAX_ELEV)
        c = np.where(ok, chm, 0).astype(np.float32)
        if fine:  # close single-cell pits between branches
            c = np.where(ok, np.maximum(c, ndimage.grey_closing(c, size=(3, 3))), 0).astype(np.float32)
        s = ndimage.gaussian_filter(c, 0.5 if fine else 0.35)
        s[~ok] = 0
        rows, cols = s.shape
        h, craw = s.ravel(), c.ravel()
        idx = np.flatnonzero(ok.ravel())
        if idx.size == 0:
            return None
        order = idx[np.argsort(-h[idx], kind="stable")]
        label = watershed(h, order, rows, cols, float(cell))
        peaks = idx[label[idx] == idx]
        area, full, ratio = measure(label, h, order, rows * cols, 0.45)
        # a patch of canopy no larger than one crown of its height is one tree
        patch, count = ndimage.label(ok, structure=np.ones((3, 3), int))
        patch = patch.ravel()
        size = np.bincount(patch, minlength=count + 1) * cell * cell
        tallest = np.zeros(count + 1, np.float32)
        np.maximum.at(tallest, patch[peaks], h[peaks])
        single = size < np.pi * (1.5 + 0.23 * tallest) ** 2
        single[0] = False
        alone = single[patch[peaks]]
        peaks = np.concatenate([peaks[~alone], peaks[alone][h[peaks[alone]] >= tallest[patch[peaks[alone]]]]])
        alone = single[patch[peaks]]
        done = single[patch].astype(np.uint8)
        hp = h[peaks]
        rp = np.sqrt(np.maximum(area[peaks], 1) * cell * cell / np.pi)
        rp = np.where(alone, 0.95 * np.sqrt(size[patch[peaks]] / np.pi), np.clip(rp, 0.5 * cell, 1.4 + 0.145 * hp)).astype(np.float32)
        extra, re = cover(h, order, peaks, rp, done, rows, cols, float(cell))
        allp, rad = np.concatenate([peaks, extra]), np.concatenate([rp, re])
        isfill = np.arange(allp.size) >= peaks.size
        keep = (allp // cols + r0 >= core0) & (allp // cols + r0 < core1)
        allp, isfill, rad = allp[keep], isfill[keep], rad[keep]
        lab = label[allp]
        rr, cc = allp // cols, allp % cols
        d2, d4, rough = shape(h, craw, allp, rows, cols, float(cell))

        def sub(m, p, mid):  # sub-cell top position from a parabola through the neighbours
            den = m + p - 2 * mid
            return np.clip(np.where(den < -1e-3, 0.5 * (m - p) / np.minimum(den, -1e-3), 0), -0.5, 0.5)

        r1c, c1c = np.clip(rr, 1, rows - 2), np.clip(cc, 1, cols - 2)
        rng = np.random.default_rng(500 + b)
        dx = np.where(isfill, rng.uniform(-.5, .5, allp.size), sub(s[r1c, c1c - 1], s[r1c, c1c + 1], s[r1c, c1c]))
        dz = np.where(isfill, rng.uniform(-.5, .5, allp.size), sub(s[r1c - 1, c1c], s[r1c + 1, c1c], s[r1c, c1c]))
        f4 = lambda v: v.astype(np.float32)
        return dict(x=f4(x0 + (cc + 0.5 + dx) * cell), z=f4(z0 + (rr + r0 + 0.5 + dz) * cell), h=f4(np.maximum(craw[allp], h[allp])),
                    r=f4(rad), fill=isfill, alone=single[patch[allp]], d2=d2, d4=d4, rough=rough,
                    ratio=f4(ratio[lab] / np.maximum(area[lab], 1)), elev=f4(dtm.ravel()[allp]))

    with ThreadPoolExecutor(3) as ex:
        parts = [p for p in ex.map(strip, range(STRIPS)) if p]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(raw / f"crowns_{level}.npz", **d)
    print(level, "plants", len(d["x"]), "peaks", int((~d["fill"]).sum()), "fill", int(d["fill"].sum()), "height p50/p95", np.percentile(d["h"], [50, 95]).round(1),
          "crown radius p50/p95", np.percentile(d["r"], [50, 95]).round(2), round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
