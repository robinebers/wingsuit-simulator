"""Repair steps shared by the terrain and surface mosaics.

heal_borders  removes the height step along km-square borders whose two sides
              were surveyed at different dates (mostly moving glaciers)
smooth_walls  removes raster striping on near-vertical walls by averaging along
              the contour lines only, so lips, ledges and gullies keep their shape
usage: python -I repair.py <shared_dir> <raw_dir>   (writes repaired arrays, keeps the originals in raw_dir)
"""
import os
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy import ndimage

nb.set_num_threads(3)
E0, N0 = 2638000, 1157000
GRID = {"L0": (-4608, -4096, 1), "L1": (-8192, -8192, 2)}
REACH = 60.0  # metres over which a border step is spread on each side


def heal_borders(a, level, min_step, log):
    """Spread the step along every km border over REACH metres on both sides."""
    x0, z0, cell = GRID[level]
    n = a.shape[0]
    reach = int(REACH / cell)
    d = np.arange(reach) + 0.5
    fall = 0.5 * (1 + np.cos(np.pi * d / reach))  # 1 at the border, 0 at REACH
    corr = np.zeros((n, n), np.float32)
    for axis, start in ((1, E0 + x0), (0, N0 - z0)):
        first = (1000 - start % 1000) % 1000 if axis == 1 else start % 1000
        for i in range(first // cell, n, 1000 // cell):
            if i < reach or i > n - reach:
                continue
            m = a if axis == 1 else a.T
            s = m[:, i - 4:i + 4].astype(np.float64)
            # both sides extrapolated linearly to the border line
            left = s[:, 3] + 0.5 * (s[:, 3] - s[:, 1]) / 2
            right = s[:, 4] - 0.5 * (s[:, 6] - s[:, 4]) / 2
            step = right - left
            slope = np.maximum(np.abs(s[:, 3] - s[:, 1]), np.abs(s[:, 6] - s[:, 4])) / 2
            rough = ndimage.median_filter(np.abs(s[:, 2] - 0.5 * (s[:, 1] + s[:, 3])) + np.abs(s[:, 5] - 0.5 * (s[:, 4] + s[:, 6])), 15)
            # only trust smooth ground, rocks give noisy extrapolations
            w = np.exp(-(slope / (0.7 * cell)) ** 2 - (rough / (0.12 * cell)) ** 2) + 1e-6
            size = int(50 / cell)
            med = ndimage.median_filter(step, 2 * (size // 2) + 1)
            keep = w * (np.abs(step - med) < 0.8)
            sg = 14 / cell
            num, den = ndimage.gaussian_filter1d(med * keep, sg), ndimage.gaussian_filter1d(keep, sg)
            smooth = num / np.maximum(den, 1e-9)
            conf = np.clip(den / 0.10, 0, 1)
            amp = np.clip((np.abs(smooth) - min_step) / min_step, 0, 1)
            fix = smooth * conf * ndimage.gaussian_filter1d(amp, sg)
            if np.abs(fix).max() < 0.02:
                continue
            c = corr if axis == 1 else corr.T
            c[:, i - reach:i] += (0.5 * fix)[:, None] * fall[::-1][None, :]
            c[:, i:i + reach] -= (0.5 * fix)[:, None] * fall[None, :]
            log.append((float(np.abs(fix).max()), "x" if axis == 1 else "z", (x0 if axis == 1 else z0) + i * cell, int((np.abs(fix) > 0.1).sum() * cell)))
    a += corr
    return a


@nb.njit(parallel=True, fastmath=True)
def max_step(h):
    n, m = h.shape
    out = np.empty((n, m), np.float32)
    for r in nb.prange(n):
        for c in range(m):
            v = 0.0
            if c > 0: v = max(v, abs(h[r, c] - h[r, c - 1]))
            if c < m - 1: v = max(v, abs(h[r, c] - h[r, c + 1]))
            if r > 0: v = max(v, abs(h[r, c] - h[r - 1, c]))
            if r < n - 1: v = max(v, abs(h[r, c] - h[r + 1, c]))
            out[r, c] = v
    return out


@nb.njit(fastmath=True)
def bil(h, u, v):
    n, m = h.shape
    u = min(max(u, 0.0), m - 1.001)
    v = min(max(v, 0.0), n - 1.001)
    i, j = int(u), int(v)
    a, b = u - i, v - j
    return (h[j, i] * (1 - a) + h[j, i + 1] * a) * (1 - b) + (h[j + 1, i] * (1 - a) + h[j + 1, i + 1] * a) * b


@nb.njit(parallel=True, fastmath=True)
def along_contour(h, w, gx, gz, half, sigma):
    """Gaussian mean along the contour line through every cell with w > 0."""
    n, m = h.shape
    out = h.copy()
    for r in nb.prange(n):
        for c in range(m):
            if w[r, c] <= 0:
                continue
            acc, tot = h[r, c], 1.0
            for sgn in (-1.0, 1.0):
                u, v = float(c), float(r)
                px, pz = 0.0, 0.0
                for k in range(1, 2 * half + 1):
                    tx, tz = -bil(gz, u, v), bil(gx, u, v)
                    l = np.sqrt(tx * tx + tz * tz)
                    if l < 1e-6:
                        break
                    tx, tz = tx / l * sgn, tz / l * sgn
                    if k > 1 and tx * px + tz * pz < 0:
                        tx, tz = -tx, -tz
                    px, pz = tx, tz
                    u += 0.5 * tx
                    v += 0.5 * tz
                    if u < 0 or v < 0 or u > m - 1 or v > n - 1:
                        break
                    g = np.exp(-0.5 * (0.5 * k / sigma) ** 2)
                    acc += g * bil(h, u, v)
                    tot += g
            out[r, c] = h[r, c] + w[r, c] * (acc / tot - h[r, c])
    return out


def smooth_walls(a, cell, lo, hi, sigma, passes=2):
    """lo..hi: neighbour step in metres where the treatment fades in."""
    for _ in range(passes):
        s = ndimage.maximum_filter(max_step(a), 3)
        w = np.clip((s - lo) / (hi - lo), 0, 1)
        w = (w * w * (3 - 2 * w)).astype(np.float32)
        g = ndimage.gaussian_filter(a, 1.6)
        gz, gx = np.gradient(g)
        a = along_contour(a, w, gx.astype(np.float32), gz.astype(np.float32), int(3 * sigma), sigma)
    return a


def save(path, a):
    tmp = path.with_name("." + path.stem + ".part.npy")
    np.save(tmp, a)
    os.replace(tmp, path)


if __name__ == "__main__":
    shared, raw = Path(sys.argv[1]), Path(sys.argv[2])
    names = sys.argv[3:] or ["dtm_L1_2m", "dtm_L0_1m", "dsm_L1_2m", "dsm_L0_1m"]
    (raw / "orig").mkdir(parents=True, exist_ok=True)
    for name in names:
        t = time.time()
        src = raw / "orig" / f"{name}.npy"
        if not src.exists():
            save(src, np.load(shared / f"{name}.npy"))
        a = np.load(src)
        level = "L0" if "L0" in name else "L1"
        cell = GRID[level][2]
        log = []
        for _ in range(3):  # each pass picks up what the smoothing of the step left over
            a = heal_borders(a, level, 0.10 if name.startswith("dtm") else 0.15, log)
        if name.startswith("dtm"):
            # full strength only where one cell drops by more than 14 cells (steeper than 86 degrees)
            a = smooth_walls(a, cell, 6.0 * cell, 14.0 * cell, 1.6 / cell ** .5)
        save(raw / f"{name}.repaired.npy", a.astype(np.float32))
        o = np.load(src, mmap_mode="r")
        d = np.abs(a - o)
        print(name, "changed >0.1 m:", round(100 * float((d > .1).mean()), 3), "% mean", round(float(d.mean()), 4), "max", round(float(d.max()), 1), round(time.time() - t, 1), "s")
        for l in sorted(log, reverse=True)[:8]:
            print("   healed border %s=%d: up to %.2f m over %d m" % (l[1], l[2], l[0], l[3]))
