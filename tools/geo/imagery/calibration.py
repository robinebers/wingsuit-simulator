"""Albedo of the L0 raster per surface, on the yardstick of docs/LOOK.md.

usage: python -I calibration.py <imagery_dir> <shared_dir>
Prints linear albedo (Rec. 709 luminance), hue and the light ratio against the limestone walls for each surface. For the
valley walls also the share of blue-grey ((R - B) / max < 0 in sRGB) and cream (> 0.08) rock, next to the same number
in the raw photos where the wall was in the sun.
"""
import colorsys, sys, time
from pathlib import Path
import numpy as np
import cv2

cv2.setNumThreads(2)


def lin(a):
    f = a.astype(np.float32) / 255
    return np.where(f <= .04045, f / 12.92, ((f + .055) / 1.055) ** 2.4)


def srgb(a):
    return np.where(a <= .0031308, a * 12.92, 1.055 * np.power(np.maximum(a, 1e-9), 1 / 2.4) - .055)


def half(a):
    """0.5 m sRGB raster to 1 m linear."""
    return np.concatenate([cv2.resize(lin(np.asarray(a[r:r + 2048])), (8192, 1024), interpolation=cv2.INTER_AREA) for r in range(0, 16384, 2048)])


def main():
    src, shared = Path(sys.argv[1]), Path(sys.argv[2]); t0 = time.time()
    s = np.load(src / "L0_surf.npy"); h = np.load(shared / "dtm_L0_1m.npy"); b = cv2.GaussianBlur(h, (0, 0), 2.5)
    slope = np.degrees(np.arctan(np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(b, cv2.CV_32F, 0, 1, scale=.125))))
    x = np.arange(8192)[None] - 4608; z = np.arange(8192)[:, None] - 4096
    a = half(np.load(src / "L0_albedo.npy", mmap_mode="r")); Y = a @ np.array([.2126, .7152, .0722], np.float32)
    foot = cv2.dilate((s == 9).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    wall = (s == 0) & (slope > 55) & (h < 2000)
    west = wall & (x < -1900) & (z < 1900)
    sets = {"valley meadow": (s == 4) & (slope < 12) & (h < 1000) & ~foot, "alp 1500 to 2100 m": (s == 4) & (slope < 30) & (h > 1500) & (h < 2100) & ~foot,
            "limestone walls": wall, "west wall": west, "rock 2400 to 3000 m": (s == 0) & (h > 2400) & (h < 3000), "gneiss above 3500 m": (s == 0) & (h > 3500),
            "scree": s == 1, "snow": s == 2, "glacier ice": s == 3, "forest": s == 5}
    ref = np.median(Y[wall])
    print("%-20s %9s  albedo median (10 and 90 pct)   sRGB             hue  sat   against walls" % ("surface", "m2"))
    for k, m in sets.items():
        q = Y[m]; md = np.clip(srgb(np.median(a[m], 0)), 0, 1); hu, sa, _ = colorsys.rgb_to_hsv(*md)
        print("%-20s %9d  %.3f (%.3f %.3f)            %3d %3d %3d     %4.0f  %.2f   %.2f" % (k, m.sum(), np.median(q), *np.percentile(q, [10, 90]), *(md * 255), hu * 360, sa, np.median(q) / ref))

    def tint(v, m):
        q = srgb(np.stack([cv2.GaussianBlur(v[..., c], (0, 0), 1.0) for c in range(3)], -1)[m]); d = (q[:, 0] - q[:, 2]) / q.max(-1)
        return "blue-grey %3.0f %%  cream %3.0f %%  (R-B)/max 10/50/90 pct %+.2f %+.2f %+.2f" % (100 * (d < 0).mean(), 100 * (d > .08).mean(), *np.percentile(d, [10, 50, 90]))
    print("tint of the walls"); print("  ours, all walls         ", tint(a, wall)); print("  ours, west wall         ", tint(a, west))
    for e, nm in (("A", "2018"), ("B", "2021"), ("C", "2024")):
        lit = west & (np.load(src / "l0" / f"{e}_vis.npy") > 250) & (np.load(src / "l0" / f"{e}_nl.npy") > 50)
        if lit.sum() > 20000:
            print("  photo %s, west wall lit" % nm, tint(half(np.load(src / "l0" / f"{e}_rgb.npy", mmap_mode="r")), lit), lit.sum())
    print(round(time.time() - t0, 1), "s")


main()
