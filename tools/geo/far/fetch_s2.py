"""Fetch Sentinel-2 L2A reflectance windows (B04, B03, B02 and the scene classification) from COG overviews.
usage: python -I fetch_s2.py <raw/far dir> <L3|L2|corner|alpine|fill|patch> [plan]
"plan" only prints the windows and their raw size. "fill" fetches the clouded regions of the main date from other days,
"patch" single clouds that are still open after s2mosaic.py has run once.
"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
from pyproj import Transformer
from fetch_cog import fetch_window

BASE = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/{}/{}/{}/{}/{}/{}/{}.tif"
STAC = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/"
# All of L3 is clear on 2025-08-08 except the southern edge (two passes ten minutes apart).
SCENES = {
    "main": ["S2A_31TGL_20250808_0_L2A", "S2A_31TGM_20250808_0_L2A", "S2A_31TGN_20250808_0_L2A",
             "S2A_32TLR_20250808_1_L2A", "S2A_32TLS_20250808_1_L2A", "S2A_32TLT_20250808_0_L2A",
             "S2A_32TMR_20250808_1_L2A", "S2A_32TMS_20250808_1_L2A", "S2A_32TMT_20250808_1_L2A",
             "S2B_32TMR_20250808_0_L2A", "S2B_32TMS_20250808_0_L2A", "S2B_32TMT_20250808_0_L2A",
             "S2B_32TNR_20250808_0_L2A", "S2B_32TNS_20250808_0_L2A", "S2B_32TNT_20250808_1_L2A"],
    # other clear days for what is clouded on the main date
    "fill": ["S2A_32TLR_20260724_1_L2A", "S2B_32TMR_20260724_0_L2A", "S2B_32TMS_20260724_0_L2A",
             "S2A_32TNR_20230824_0_L2A", "S2B_32TNS_20260724_0_L2A"],
    # small windows around single clouds elsewhere
    "patch": ["S2A_31TGL_20260724_0_L2A", "S2B_31TGM_20250811_0_L2A", "S2B_31TGN_20250811_0_L2A",
              "S2B_32TLT_20250811_0_L2A", "S2B_32TMT_20250811_0_L2A", "S2B_32TNT_20250811_0_L2A",
              "S2A_32TLS_20260724_1_L2A", "S2A_32TLR_20260724_1_L2A", "S2B_32TMR_20260724_0_L2A",
              "S2B_32TMS_20260724_0_L2A", "S2A_32TNR_20230824_0_L2A", "S2B_32TNS_20260724_0_L2A"],
}
# MGRS 100 km square -> UTM (left, bottom) of its 109.8 km Sentinel-2 tile, zone
MGRS = {"31TGL": (699960, 4990200), "31TGM": (699960, 5090220), "31TGN": (699960, 5190240),
        "32TLR": (300000, 4990200), "32TLS": (300000, 5090220), "32TLT": (300000, 5190240),
        "32TMR": (399960, 4990200), "32TMS": (399960, 5090220), "32TMT": (399960, 5190240),
        "32TNR": (499980, 4990200), "32TNS": (499980, 5090220), "32TNT": (499980, 5190240)}
SPAN = 109800
KM = 1000.0


def url(scene, band):
    sat, tile, date, _, _ = scene.split("_")
    return BASE.format(int(tile[:2]), tile[2], tile[3:], date[:4], int(date[4:6]), scene, band)


def sun_angles(path, scenes):
    """Keep the mean sun azimuth and elevation of every scene from the public STAC catalogue."""
    known = json.loads(path.read_text()) if path.exists() else {}

    def one(s):
        r = urllib.request.Request(STAC + s, headers={"User-Agent": "geodata-client/1.0"})
        p = json.load(urllib.request.urlopen(r, timeout=30))["properties"]
        return s, [p["view:sun_azimuth"], p["view:sun_elevation"]]

    with ThreadPoolExecutor(6) as ex:
        known.update(ex.map(one, [s for s in scenes if s not in known]))
    path.write_text(json.dumps(known, indent=1))


def windows(level, scenes, margin):
    """Bounding box in UTM per scene of the ground closest to that scene's centre, plus a margin for blending."""
    l, b, r, t = level if isinstance(level, tuple) else C.bounds_lv95(level, 2 * KM)
    step = 1000.0 if r - l > 100000 else 250.0
    X, Y = np.meshgrid(np.arange(l, r + step, step), np.arange(b, t + step, step))
    out = {}
    for sat in sorted({s[:3] for s in scenes}):
        ss = [s for s in scenes if s.startswith(sat)]
        best, D = np.full(X.shape, -1), np.full(X.shape, 1e12)
        uv = []
        for k, s in enumerate(ss):
            tile = s.split("_")[1]
            tr = Transformer.from_crs(2056, 32600 + int(tile[:2]), always_xy=True)
            u, v = tr.transform(X, Y)
            uv.append((u, v))
            x0, y0 = MGRS[tile]
            inside = (u > x0) & (u < x0 + SPAN) & (v > y0) & (v < y0 + SPAN)
            d = np.where(inside, np.maximum(abs(u - x0 - SPAN / 2), abs(v - y0 - SPAN / 2)), 1e12)
            m = d < D
            best[m], D[m] = k, d[m]
        for k, s in enumerate(ss):
            m = best == k
            if m.sum() < 4:
                continue
            x0, y0 = MGRS[s.split("_")[1]]
            u, v = uv[k][0][m], uv[k][1][m]
            out[s] = (max(u.min() - margin, x0), max(v.min() - margin, y0),
                      min(u.max() + margin, x0 + SPAN), min(v.max() + margin, y0 + SPAN))
    return out


def cloud_windows(raw, scenes):
    """Bounding boxes of the cloud mask of the main mosaic (work/cloud_L3.npy, u8, any square size) in each scene."""
    from scipy.ndimage import binary_dilation, label
    m = np.load(raw / "work/cloud_L3.npy") > 0
    n = m.shape[0]
    c = 2 * C.HALF["L3"] / n
    m = binary_dilation(m, iterations=int(np.ceil(600 / c)))
    lab, k = label(m)
    size = np.bincount(lab.ravel())
    r, q = np.nonzero(m & (size[lab] * c * c > 1.0e6))
    X, Y = C.E0 - C.HALF["L3"] + (q + 0.5) * c, C.N0 + C.HALF["L3"] - (r + 0.5) * c
    out, D = {}, {}
    for s in scenes:
        tile = s.split("_")[1]
        u, v = Transformer.from_crs(2056, 32600 + int(tile[:2]), always_xy=True).transform(X, Y)
        x0, y0 = MGRS[tile]
        d = np.maximum(abs(u - x0 - SPAN / 2), abs(v - y0 - SPAN / 2))
        D[s] = (np.where(d < SPAN / 2, d, 1e12), u, v)
    best = np.argmin(np.stack([D[s][0] for s in scenes]), 0)
    for k, s in enumerate(scenes):
        d, u, v = D[s]
        i = (best == k) & (d < 1e12)
        if i.sum() > 20:
            x0, y0 = MGRS[s.split("_")[1]]
            out[s] = (max(u[i].min() - KM, x0), max(v[i].min() - KM, y0),
                      min(u[i].max() + KM, x0 + SPAN), min(v[i].max() + KM, y0 + SPAN))
    return out


def patch_windows(raw, scenes):
    """One small window per group of open pixels, from the scene whose centre is nearest."""
    from scipy.ndimage import binary_dilation, find_objects, label
    m = np.load(raw / "work/open_L3.npy")[::4, ::4] | np.load(raw / "work/open_L3.npy")[2::4, 2::4]
    c = 2 * C.HALF["L3"] / m.shape[0]
    lab, _ = label(binary_dilation(m, iterations=int(800 / c)))
    out = []
    for i, sl in enumerate(find_objects(lab)):
        r, q = np.nonzero((lab[sl] == i + 1) & m[sl])
        if r.size == 0:
            continue
        X, Y = C.E0 - C.HALF["L3"] + (q + sl[1].start + 0.5) * c, C.N0 + C.HALF["L3"] - (r + sl[0].start + 0.5) * c
        best = (1e12, None, None)
        for s in scenes:
            tile = s.split("_")[1]
            u, v = Transformer.from_crs(2056, 32600 + int(tile[:2]), always_xy=True).transform(X, Y)
            x0, y0 = MGRS[tile]
            d = max(abs(u - x0 - SPAN / 2).max(), abs(v - y0 - SPAN / 2).max())
            if d < min(best[0], SPAN / 2 - 200):
                w = (max(u.min() - 1200, x0), max(v.min() - 1200, y0), min(u.max() + 1200, x0 + SPAN), min(v.max() + 1200, y0 + SPAN))
                best = (d, s, w)
        if best[1]:
            out.append(best[1:])
    return out


def main():
    raw, what = Path(sys.argv[1]), sys.argv[2]
    plan = len(sys.argv) > 3
    if what == "patch":
        jobs = [(s, b, w) for s, w in patch_windows(raw, SCENES["patch"]) for b in ("B04", "B03", "B02", "SCL")]
        print(len(jobs) // 4, "patches, raw", round(sum((w[2] - w[0]) * (w[3] - w[1]) for _, b, w in jobs if b != "SCL") / 1600 * 2 / 1e6, 1), "MB")
        if not plan:
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(lambda j: fetch_window(url(j[0], j[1]), raw / "s2" / f"patch_{j[0]}@{j[2][0]:.0f}_{j[2][1]:.0f}_{j[1]}",
                                                   j[2], 0 if j[1] == "SCL" else 1, None, 1), jobs))
        return
    scenes = SCENES["fill" if what == "fill" else "main"]
    if what == "L3":
        win, lev, res, scl = windows("L3", scenes, 5 * KM), 1, 40, 0
    elif what == "fill":
        win, lev, res, scl = cloud_windows(raw, scenes), 1, 40, 0
    elif what == "L2":
        win, lev, res, scl = windows("L2", scenes, 2 * KM), 0, 20, None
    else:  # full 10 m only where it matters: the Italian corner of L2 and the high Alps, whose snow differs from the photo's
        box = (2653000, 1123200, 2671800, 1152000) if what == "corner" else (2611000, 1131000, 2671800, 1168500)
        win, lev, res, scl = windows(box, scenes, 0.5 * KM), None, 10, None
    if what in ("L2", "corner", "alpine"):
        win = {s: w for s, w in win.items() if s[:3] == "S2A"}  # one pass is enough here
    raw_mb = 0
    for s, (l, b, r, t) in win.items():
        mb = (r - l) * (t - b) / res ** 2 * 6 / 1e6
        raw_mb += mb
        print(f"{s} {l:.0f} {b:.0f} {r:.0f} {t:.0f}  {(r - l) / 1e3:.0f} x {(t - b) / 1e3:.0f} km  raw {mb:.0f} MB")
    print("raw total", round(raw_mb), "MB")
    if plan:
        return
    (raw / "s2").mkdir(exist_ok=True)
    sun_angles(raw / "s2/sun.json", list(win))
    jobs = [(s, band, w) for s, w in win.items() for band in ("B04", "B03", "B02", "SCL")]
    with ThreadPoolExecutor(5) as ex:
        def one(j):
            s, band, w = j
            l = scl if band == "SCL" else lev
            fetch_window(url(s, band), raw / "s2" / f"{what}_{s}_{band}", w, l, None, 2)
            print("ok", s, band, flush=True)
        list(ex.map(one, jobs))


if __name__ == "__main__":
    main()
