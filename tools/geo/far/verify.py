"""Check the shipped far terrain: files and checksums, summits, flat lakes, steps between levels, skyline, albedo by class.
usage: python -I verify.py <public/world> [<raw/far dir>]      (the raw dir adds the skyline test and the official summit list)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
import raycast as R
from numba import njit, prange
from scipy import ndimage as nd
from pack import checksum

SUMMITS = [("Jungfrau", 2640192, 1154077, 4158), ("Mönch", 2642835, 1156513, 4110), ("Eiger", 2643436, 1158638, 3967),
           ("Finsteraarhorn", 2652735, 1154237, 4274), ("Aletschhorn", 2642627, 1146132, 4194), ("Matterhorn", 2617049, 1091673, 4478),
           ("Dufourspitze", 2633206, 1087350, 4634), ("Mont Blanc", 2555436, 1075825, 4806), ("Schreckhorn", 2652075, 1160072, 4078),
           ("Blüemlisalphorn", 2625579, 1148661, 3660), ("Niesen", 2616363, 1166131, 2362), ("Säntis", 2744171, 1234917, 2502)]


@njit(parallel=True, fastmath=True)
def horizon(h1, h2, h3, e1, e2, e3, px, py, pz, az, start):
    """Tangent of the highest elevation angle per azimuth, and its distance."""
    out = np.zeros((az.size, 2))
    for k in prange(az.size):
        sx, sz = np.sin(az[k]), -np.cos(az[k])
        d, best, at = start, -1e9, 0.0
        while True:
            x, z = px + sx * d, pz + sz * d
            if max(abs(x), abs(z)) >= e3:
                break
            t = (R._h(h1, h2, h3, e1, e2, e3, x, z) - d * d / (2 * R.R_EFF) - py) / d
            if t > best:
                best, at = t, d
            d += max(2.0, d * 0.0003)
        out[k, 0], out[k, 1] = best, at
    return out


@njit(parallel=True)
def along(a, half, x, z):
    out = np.empty(x.size)
    for k in prange(x.size):
        out[k] = R._bil(a, half, x[k], z[k])
    return out


def main():
    world = Path(sys.argv[1])
    man = json.loads((world / "far.json").read_text())
    bad = 0
    lv = {}
    for name in ("L2", "L3"):
        e = man["levels"][name]
        for kind in ("height", "color", "surf"):
            for t in e[kind]["tiles"]:
                f = world / t["file"]
                ok = f.stat().st_size == t["bytes"]
                if kind == "height":
                    ok &= checksum(C.hz_decode(f.read_bytes())) == (t["sum"], t["wsum"])
                bad += not ok
        lv[name] = R.load_level(world, name, 4096, C.N_COLOR[name])
    l1 = R.load_level(world, "L1", 8192, 8192)
    print("files:", bad, "mismatches")

    print("\nsummits (highest cell within one cell of the official position)")
    for n, E, N, Z in SUMMITS:
        x, z = E - C.E0, C.N0 - N
        txt = f"  {n:16s} official {Z}"
        for name in ("L2", "L3"):
            c, h = C.cell(name), C.HALF[name]
            i, j = int((z + h) // c), int((x + h) // c)
            if 1 <= i < 4095 and 1 <= j < 4095:
                txt += f"   {name} {lv[name][0][i - 1:i + 2, j - 1:j + 2].max():7.1f}"
        print(txt)

    print("\nlakes")
    for name in ("L2", "L3"):
        h, _, s = lv[name]
        c, half = C.cell(name), C.HALF[name]
        share, worst = [], 0
        for q in man["levels"][name]["lakes"]:
            r = int(np.sqrt(q["km2"] * 1e6) / c * 3) + 3
            i, j = int((q["z"] + half) // c), int((q["x"] + half) // c)
            w = (slice(max(i - r, 0), i + r), slice(max(j - r, 0), j + r))
            lab, k = nd.label((s[w] == C.WATER) & (abs(h[w] - q["level"]) < 0.1))
            big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
            v, n = np.unique(h[w][lab == big], return_counts=True)
            share.append(n.max() / n.sum())
            worst = max(worst, abs(v[np.argmax(n)] - q["level"]))
        print(f"  {name}: {len(share)} largest lakes, share of cells on one single value: min {min(share) * 100:.1f} %, median {np.median(share) * 100:.1f} % "
              f"(the rest are river mouths); level error up to {worst:.3f} m; class 8 covers {(s == 8).mean() * 100:.2f} %")

    print("\nsteps between levels, bilinear surfaces compared along the border")
    t = np.linspace(-1, 1, 20001)[:-1]
    for (a, half_a), (b, half_b), d, n in ((((l1 or (None,))[0], 8192.0), (lv["L2"][0], 32768.0), 8190.0, "L1 | L2"), ((lv["L2"][0], 32768.0), (lv["L3"][0], 131072.0), 32750.0, "L2 | L3")):
        if a is None:
            continue
        v = []
        for x, z in ((t * d, 0 * t - d), (t * d, 0 * t + d), (0 * t - d, t * d), (0 * t + d, t * d)):
            v.append(along(a, half_a, x, z) - along(b, half_b, x, z))
        v = np.concatenate(v)
        print(f"  {n}: median {np.median(v):+.3f} m, rms {v.std():.2f} m, p99 {np.percentile(abs(v), 99):.2f} m")

    print("\nalbedo by class, linear luminance p5 / median / p95")
    names = "rock scree snow ice grass forest dirt asphalt water town riverbed".split()
    for name in ("L2", "L3"):
        c = C.srgb_decode(lv[name][1].astype(np.float32) / 255)
        k = c.shape[0] // 4096
        y = (c.reshape(4096, k, 4096, k, 3).mean((1, 3)) if k > 1 else c) @ np.array([0.2126, 0.7152, 0.0722])
        print("  " + name + "  " + "   ".join(f"{names[i]} {'/'.join(f'{q:.3f}' for q in np.percentile(y[lv[name][2] == i], [5, 50, 95]))}"
                                              for i in range(11) if (lv[name][2] == i).sum() > 2000))

    if len(sys.argv) > 2:
        raw = Path(sys.argv[2])
        t2, t3 = np.load(raw / "work/dem_L2_8m.npy"), np.load(raw / "work/dem_L3_32m.npy")
        d = R.DUMMY[0]
        az = np.radians(np.arange(0, 360, 0.03))
        print("\nskyline beyond 8.2 km, 16 m and 64 m rasters against the 8 m and 32 m source grids")
        for n, p in (("Jungfrau 4180 m", (2100.0, 4180.0, 3100.0)), ("over Lauterbrunnen 2500 m", (-2000.0, 2500.0, -2000.0))):
            a = horizon(d, lv["L2"][0], lv["L3"][0], 0.0, 32768.0, 131072.0, *p, az, 8200.0)
            b = horizon(d, t2, t3, 0.0, 32768.0, 131072.0, *p, az, 8200.0)
            e = (a[:, 0] - b[:, 0]) * 1000
            m = (a[:, 0] - b[:, 0]) * b[:, 1]
            print(f"  {n}: bias {e.mean():+.3f} mrad, rms {e.std():.3f}, p99 {np.percentile(abs(e), 99):.3f} mrad  = {m.std():.1f} m rms at the skyline "
                  f"(one pixel of a 3456 px wide 90 degree view is {1000 * 2 / 3456:.2f} mrad)")


if __name__ == "__main__":
    main()
