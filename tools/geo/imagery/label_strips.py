"""Assign every pixel of an orthophoto mosaic to the flight strip it was taken from.

usage: python -I label_strips.py <imagery_dir> <shared_dir> <A|B|C>
Exposure time = strip start + distance from the strip start / 130 m/s (checked by strip_times.py). For each strip the
shading and shadows it must show are computed at 4 m, compared with the photo in a window, and the window is narrowed
from 160 m to 12 m while only labels already present nearby stay allowed. A = 2018 + 2017, B = 2021 + 2020, C = 2024 + 2023: tiles filed under one year can hold strips of the other at their
edges, so both years compete everywhere. Writes <imagery_dir>/labels_<epoch>.npz:
  label u8 4096x4096 at 4 m (255 = no data), suns [[az, el], ...], ids
"""
import json, os, sys, time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
import numpy as np
import numba
sys.path.insert(0, str(Path(__file__).resolve().parent))
numba.set_num_threads(int(os.environ.get("NT", "2")))
import cv2  # noqa: E402
from scipy.ndimage import distance_transform_edt, label as cc  # noqa: E402
import relief as R  # noqa: E402
from sunpos import sun, to_wgs  # noqa: E402

SPEED = 130.0
EPOCHS = {"A": ("2018", "2017"), "B": ("2021", "2020"), "C": ("2024", "2023")}
MIN_BLOCKS = 2500          # strips that explain less than this many 16 m blocks are not in the mosaic


def combined(src, ep):
    a = np.load(src / f"m2_{EPOCHS[ep][0]}.npy"); b = np.load(src / f"m2_{EPOCHS[ep][1]}.npy", mmap_mode="r")
    h = a.max(2) == 0; a[h] = b[h]
    return a


@lru_cache(1)
def year_map(src, ep):
    a = np.load(src / f"m2_{EPOCHS[ep][0]}.npy", mmap_mode="r")
    return np.where(np.asarray(a[..., 1]) > 0, int(EPOCHS[ep][0]), int(EPOCHS[ep][1])).astype(np.int32)


def blur(a, s):
    k = 1
    while s / k > 6:
        k *= 2
    h, w = a.shape
    r = cv2.resize(a, (w // k, h // k), interpolation=cv2.INTER_AREA) if k > 1 else a
    r = cv2.GaussianBlur(r, (0, 0), s / k)
    return cv2.resize(r, (w, h), interpolation=cv2.INTER_LINEAR) if k > 1 else r


def rasterize(geom, n, x0, y0, cell):
    from rasterio.features import rasterize as rz
    from rasterio.transform import Affine
    return rz([geom], (n, n), transform=Affine(cell, 0, x0, 0, -cell, y0)).astype(bool)


def absorb_islands(lab, n, area=60000):
    """A strip is one long band: hand every patch under about 1 km2 to the strip around it."""
    for _ in range(3):
        for k in range(n):
            c, m = cc(lab == k)
            if m == 0:
                continue
            sz = np.bincount(c.ravel()); sz[0] = 0
            small = ((sz < area) & (sz < sz.max()))[c] & (c > 0)
            if sz.max() < area // 4:
                small = c > 0
            if small.any():
                out = distance_transform_edt(small | (lab == 255), return_distances=False, return_indices=True)
                lab[small] = lab[tuple(out)][small]
    return lab


def main():
    src, shared, ep = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    t0 = time.time()
    strips = {s["id"]: s for s in json.loads((src / "index" / "strips.json").read_text())}
    times = [t for y in EPOCHS[ep] for t in json.loads((src / f"times_{y}.json").read_text()) if t["blocks"] >= MIN_BLOCKS]
    lon, lat = to_wgs(2638000, 1157000)
    a = combined(src, ep)
    f = a.astype(np.float32) @ np.array([.3, .6, .1], np.float32)
    small = lambda v: cv2.resize(v, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    img = np.sqrt(small(f) / 255)
    valid = np.ones(img.shape, bool)
    dsm = small(np.load(shared / "dsm_L1_2m.npy")); rel = R.Relief(dsm, 4.0); nrm = R.normals(dsm, 4.0)

    def znorm(v, floor):
        m = cv2.GaussianBlur(v, (0, 0), 10); s = np.sqrt(np.maximum(cv2.GaussianBlur(v * v, (0, 0), 10) - m * m, 0))
        return np.clip((v - m) / np.maximum(s, floor), -2.5, 2.5).astype(np.float32)

    zi = znorm(img, 0.02)
    suns, ids, agree, poly = [], [], [], []
    for t in times:
        s = strips[t["id"]]
        x0, y0, x1, y1 = s["bbox"]
        ew = (x1 - x0) > (y1 - y0)
        d = abs(2638000 - s["start"][0]) if ew else abs(1157000 - s["start"][1])
        m = int(s["utc"][:2]) * 60 + int(s["utc"][2:]) + d / SPEED / 60
        az, el = sun(datetime.strptime(s["date"], "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(minutes=m), lon, lat)
        pm = rasterize(s["geometry"], 4096, 2629808, 1165192, 4.0)
        if pm.sum() < 40000:
            continue
        mdl = np.sqrt(0.12 + 0.88 * rel.sun(az, el) * R.ndotl(nrm, R.sun_vec(az, el))).astype(np.float32)
        ag = zi * znorm(mdl, 0.03); ag[~pm] = -1.5
        # a strip of the other year than the tile is filed under needs better evidence
        own = small((year_map(src, ep) == int(s["date"][:4])).astype(np.float32))
        suns.append((az, el)); ids.append(s["id"]); agree.append(ag + .04 * own); poly.append(pm)
    n = len(ids)
    lab = None
    for sig in (40.0, 20.0, 10.0, 5.0, 3.0):
        bel = np.stack([blur(g, sig) for g in agree])
        for k in range(n):
            bel[k][~poly[k]] = -9
        if lab is not None:
            r = int(sig * 2.5) | 1
            for k in range(n):
                near = cv2.dilate((lab == k).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
                bel[k][~near] = -9
                bel[k][lab == k] += 0.10                       # keep the coarser answer unless there is evidence
        lab = bel.argmax(0).astype(np.uint8)
    lab = absorb_islands(lab, n)
    np.savez_compressed(src / f"labels_{ep}.npz", label=lab, suns=np.array(suns), ids=np.array(ids))
    print(ep, round(time.time() - t0, 1), "s")
    for k in range(n):
        print("  ", ids[k], "az %.1f el %.1f" % suns[k], "share %.3f" % float((lab == k).mean()))


main()
