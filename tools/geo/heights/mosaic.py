"""Mosaic cached swisstopo km squares into the shared arrays on the BRIEF grids.

usage: python -I mosaic.py <raw_heights_dir> <shared_dir> <dtm_L1_2m|dtm_L0_1m|dsm_L1_2m|dsm_L0_1m>
All source squares line up with the grids, so this is pure copying or box
averaging. Holes (nodata) are reported and filled from their surroundings.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

E0, N0 = 2638000, 1157000
GRID = {"L0": (-4608, -4096, 1), "L1": (-8192, -8192, 2)}  # x0, z0, cell
# name: grid, cache folder, tiff page, box-average factor to the grid cell
SOURCES = {
    "dtm_L1_2m": ("L1", "dtm2", 0, 1),
    "dtm_L0_1m": ("L0", "dtm05", 0, 2),
    "dsm_L1_2m": ("L1", "dsm", 2, 1),
    "dsm_L0_1m": ("L0", "dsm", 1, 1),
}


def place(out, x0, z0, cell, key, tile):
    """Copy one km square into the mosaic, clipped to its extent."""
    e, n = (int(v) * 1000 for v in key.split("-"))
    size = tile.shape[0]
    c0 = (e - E0 - x0) // cell
    r0 = (N0 - (n + 1000) - z0) // cell
    a, b = max(0, -r0), min(size, out.shape[0] - r0)
    c, d = max(0, -c0), min(size, out.shape[1] - c0)
    if a < b and c < d:
        out[r0 + a:r0 + b, c0 + c:c0 + d] = tile[a:b, c:d]


def main():
    raw, shared, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    level, folder, page, k = SOURCES[name]
    x0, z0, cell = GRID[level]
    n = 8192
    ext = n * cell
    e_lo, e_hi = (E0 + x0) // 1000, (E0 + x0 + ext - 1) // 1000
    n_hi, n_lo = (N0 - z0 - 1) // 1000, (N0 - z0 - ext) // 1000
    keys = [f"{e}-{r}" for r in range(n_lo, n_hi + 1) for e in range(e_lo, e_hi + 1)]
    t = time.time()
    out = np.full((n, n), np.nan, np.float32)

    def job(key):
        with tifffile.TiffFile(raw / folder / f"{key}.tif") as f:
            a = f.pages[page].asarray().astype(np.float32)
        a[(a < 0) | (a > 5000)] = np.nan
        if k > 1:
            m = a.shape[0] // k
            a = a.reshape(m, k, m, k).mean((1, 3))
        assert a.shape[0] == 1000 // cell, (key, a.shape)
        place(out, x0, z0, cell, key, a)

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(job, keys))
    holes = int(np.isnan(out).sum())
    if holes:
        from scipy import ndimage
        rr, cc = np.nonzero(np.isnan(out))
        print("holes", holes, "rows", rr.min(), rr.max(), "cols", cc.min(), cc.max())
        idx = ndimage.distance_transform_edt(np.isnan(out), return_distances=False, return_indices=True)
        out = out[tuple(idx)]
    tmp = shared / f".{name}.part.npy"
    np.save(tmp, out)
    os.replace(tmp, shared / f"{name}.npy")
    print(name, out.shape, out.dtype, "min", out.min(), "max", out.max(), "holes", holes, "squares", len(keys), round(time.time() - t, 1), "s")


main()
