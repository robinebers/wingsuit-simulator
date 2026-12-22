"""Count ESA WorldCover classes and Copernicus water body classes inside every height cell of L2 and L3.
usage: python -I landcover.py <raw/far dir>   -> work/votes_L2.npy, votes_L3.npy  (class, row, col), 16 votes per cell
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import zoom
from fetch_cog import load
from kernels import class_votes

#: order of the first axis of the vote arrays; the last two come from the Copernicus water body mask
NAMES = ["tree", "shrub", "grass", "crop", "built", "bare", "snow", "water", "wetland", "moss", "wbm_lake", "wbm_river"]
WC = {10: 0, 20: 1, 30: 2, 40: 3, 50: 4, 60: 5, 70: 6, 80: 7, 90: 8, 100: 9}


def lattice(level, n):
    """lon, lat of the cell corners, interpolated from an exact coarse lattice (error below 1 cm)."""
    s = n // 64
    e = np.linspace(C.E0 - C.HALF[level], C.E0 + C.HALF[level], s + 1)
    y = np.linspace(C.N0 + C.HALF[level], C.N0 - C.HALF[level], s + 1)
    lon, lat = Transformer.from_crs(2056, 4326, always_xy=True).transform(*np.meshgrid(e, y))
    f = (n + 1) / (s + 1)
    return tuple(zoom(a, f, order=3, mode="nearest", grid_mode=False) for a in (lon, lat))


def votes(raw, level):
    n = C.N_HEIGHT[level]
    lon, lat = lattice(level, n)
    out = np.zeros((len(NAMES), n, n), np.uint8)
    lut = np.full(256, 255, np.uint8)
    for k, v in WC.items():
        lut[k] = v
    for stem in (["wc_L2"] if level == "L2" else ["wc_L3", "wc_L3b"]):
        a, T, _ = load(raw / "wc" / stem, mmap=False)
        class_votes(a, (lon - T.c) / T.a, (lat - T.f) / T.e, 4, n, lut, len(NAMES), out)
    lut[:] = 255
    lut[2], lut[3] = 10, 11
    for f in sorted((raw / "wbm").glob("*.tif")):
        with rasterio.open(f) as d:
            b = d.bounds
            if b.right < lon.min() or b.left > lon.max() or b.top < lat.min() or b.bottom > lat.max():
                continue
            a, T = d.read(1), d.transform
        class_votes(a, (lon - T.c) / T.a, (lat - T.f) / T.e, 4, n, lut, len(NAMES), out)
    np.save(raw / f"work/votes_{level}.npy", out)
    return level, {k: round(float(out[i].mean()) / 16 * 100, 2) for i, k in enumerate(NAMES)}


if __name__ == "__main__":
    for lv in ("L2", "L3"):
        print(*votes(Path(sys.argv[1]), lv))
