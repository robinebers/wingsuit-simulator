"""Where does the height raster fail? Finds the walls that need a real solid and writes the blend mask.

A cell belongs to a wall when the raster drops steeply through it, or when the laser found ground there that lies far
from the raster surface (behind an overhang). Gaps are closed, scraps removed, and a soft overlap band is added.

usage: python -I cliff_zone.py <raw_heights_dir> <x0> <x1> <z0> <z1> <name> [west|east]
west and east keep one side of the Weisse Luetschine.
writes <raw>/cliffs/zone_<name>.npz with mask (u8, window), core, window
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_common as C  # noqa: E402

BAND = 7.0       # metres of overlap around the core
STEEP = 6.0      # metres of relief inside 3 x 3 cells: about 71 degrees
CLOSE = 8        # joins wall pieces and the hidden ground between lip and recess
SMALL = 1600.0   # square metres of wall below which a piece is left to the raster


# river bed of the Lauterbrunnen valley from the fact sheet: z, x
RIVER = np.array([(-4100, -1956), (-3500, -1914), (-3000, -1888), (-2500, -1728), (-2000, -1682), (-1000, -1746), (-250, -2060), (500, -2324), (1000, -2490),
                  (1500, -2614), (2000, -2682), (2250, -2514), (2500, -2150), (3000, -2132), (4100, -2132)], float)


def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def main():
    raw = Path(sys.argv[1])
    x0, x1, z0, z1 = (int(v) for v in sys.argv[2:6])
    h = C.window(C.raster(raw), x0, x1, z0, z1).astype(np.float32)
    lo, hi = ndimage.minimum_filter(h, 3), ndimage.maximum_filter(h, 3)
    curtain = hi - lo > STEEP
    P, _, missing = C.points(raw, x0, x1, z0, z1)
    c, r = np.floor(P[:, 0] - x0).astype(int), np.floor(P[:, 2] - z0).astype(int)
    lo5, hi5 = ndimage.minimum_filter(h, 5), ndimage.maximum_filter(h, 5)
    # ground outside the height range of the raster within two metres
    off = (P[:, 1] < lo5[r, c] - 0.9) | (P[:, 1] > hi5[r, c] + 0.9)
    n = np.zeros(h.shape, np.int32)
    np.add.at(n, (r[off], c[off]), 1)
    hidden = ndimage.uniform_filter(n.astype(np.float32), 3) * 9 >= 3
    hidden &= n > 0
    core = curtain | hidden
    core = ndimage.binary_closing(np.pad(core, CLOSE + 2), disk(CLOSE))[CLOSE + 2:-CLOSE - 2, CLOSE + 2:-CLOSE - 2]
    if len(sys.argv) > 7:
        zz, xx = np.mgrid[z0:z1, x0:x1]
        bank = xx < np.interp(zz, RIVER[:, 0], RIVER[:, 1])
        core &= bank if sys.argv[7] == "west" else ~bank
    # nothing to rebuild from where the laser squares are missing
    for key in missing:
        e, m = (int(v) for v in key.split("-"))
        a, b = (e * 1000 - 2638000) - x0, 1157000 - (m + 1) * 1000 - z0
        core[max(b - 12, 0):max(b + 1012, 0), max(a - 12, 0):max(a + 1012, 0)] = False
    # plateaus and ledges enclosed by wall
    holes, k = ndimage.label(~core)
    size = np.bincount(holes.ravel())
    core |= (size < 2500)[holes] & (holes > 0)
    # leave small steps to the raster
    lab, k = ndimage.label(core, structure=np.ones((3, 3)))
    drop = np.maximum(np.abs(np.diff(h, axis=1, append=h[:, -1:])), np.abs(np.diff(h, axis=0, append=h[-1:])))
    area = ndimage.sum(np.where(drop > 2.5, drop, 0), lab, range(k + 1)) + 6 * ndimage.sum(n > 0, lab, range(k + 1))
    keep = area > SMALL
    keep[0] = False
    core = keep[lab]
    core = ndimage.binary_dilation(core, disk(4))
    # the mask has to be zero at the window border, or the solid would be cut open there
    rim = int(BAND) + 2
    core[:rim] = core[-rim:] = False
    core[:, :rim] = core[:, -rim:] = False
    d = ndimage.distance_transform_edt(~core)
    t = np.clip(1 - d / BAND, 0, 1)
    mask = np.rint(255 * t * t * (3 - 2 * t)).astype(np.uint8)
    mask[core] = 255
    out = raw / "cliffs"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"zone_{sys.argv[6]}.npz", mask=mask, core=core, window=np.array([x0, x1, z0, z1]))
    wall = np.where((drop > 2.5) & core, drop, 0).sum()
    print(f"{sys.argv[6]}: core {core.sum() / 1e4:.1f} ha, with band {(mask > 0).sum() / 1e4:.1f} ha, raster wall inside {wall / 1e6:.2f} M m2, "
          f"hidden ground points {off.sum()}, missing squares {missing}")


if __name__ == "__main__":
    main()
