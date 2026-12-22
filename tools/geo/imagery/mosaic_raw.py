"""Mosaic raw orthophotos on the project grids.

usage: python -I mosaic_raw.py l1 <imagery_dir> <out.npy>                 newest epoch at 2 m, 8192x8192x3
       python -I mosaic_raw.py l0 <imagery_dir> <epoch> <out.npy>         one epoch at 0.5 m, 16384x16384x3
Rows run north to south, columns west to east. Written under a temporary name, then renamed.
"""
import sys
from pathlib import Path
import numpy as np


def save(p, a):
    p = Path(p); t = p.with_suffix(".tmp.npy"); np.save(t, a); t.rename(p)


def l1(src, out):
    a = np.load(src / "m2_2024.npy")
    for y in ("2023", "2021", "2020", "2018"):
        hole = a.max(2) == 0
        if not hole.any():
            break
        a[hole] = np.load(src / f"m2_{y}.npy", mmap_mode="r")[hole]
    print("L1 empty", float((a.max(2) == 0).mean()))
    save(out, a)


def l0(src, ep, out):
    W, N, S = 2633392, 1161096, 16384                  # west edge, north edge, size at 0.5 m
    a = np.zeros((S, S, 3), np.uint8)
    n = 0
    for f in sorted((src / f"l0_{ep}").glob("????-????.npy")):
        e, no = map(int, f.stem.split("-"))
        c0, r0 = (e * 1000 - W) * 2, (N - (no + 1) * 1000) * 2
        y0, y1, x0, x1 = max(r0, 0), min(r0 + 2000, S), max(c0, 0), min(c0 + 2000, S)
        if y0 < y1 and x0 < x1:
            t = np.load(f, mmap_mode="r")
            a[y0:y1, x0:x1] = t[y0 - r0:y1 - r0, x0 - c0:x1 - c0]; n += 1
    print("L0", ep, n, "tiles, empty", float((a[::4, ::4].max(2) == 0).mean()))
    save(out, a)


if __name__ == "__main__":
    if sys.argv[1] == "l1":
        l1(Path(sys.argv[2]), sys.argv[3])
    else:
        l0(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
