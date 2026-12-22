"""Download swissSURFACE3D laser point squares and keep what the cliff builder needs.

usage: python -I fetch_lidar.py <out_dir> <key> [key ...]      key = 2635-1159 (km east - km north)
Each zip goes into its own new directory and is reduced to <out_dir>/<key>.npz with the ground points in the world
frame: p (x, y, z as f32) and s (direction from the point to the aircraft, i8 x 127, from scan angle and flight line).
Three squares at a time, four byte ranges each: at most 12 connections.
Runs in the environment that has laspy.
"""
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np

API = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d/items/{}"
UA = {"User-Agent": "geodata-client/1.0"}
E0, N0 = 2638000, 1157000


def find(key):
    """Newest edition of a square."""
    for year in range(2025, 2016, -1):
        try:
            with urllib.request.urlopen(urllib.request.Request(API.format(f"swisssurface3d_{year}_{key}"), headers=UA), timeout=30) as r:
                d = json.load(r)
            return year, next(a["href"] for a in d["assets"].values() if a["href"].endswith(".las.zip"))
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    raise RuntimeError(f"no laser data for {key}")


def ranged(url, dst, parts=4):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA, method="HEAD"), timeout=30) as r:
        size = int(r.headers["Content-Length"])
    tmp = dst.with_suffix(".part")
    with open(tmp, "wb") as f:
        f.truncate(size)
    edges = np.linspace(0, size, parts + 1).astype(int)

    def piece(k):
        a, b = int(edges[k]), int(edges[k + 1])
        for t in range(6):
            try:
                q = urllib.request.Request(url, headers={**UA, "Range": f"bytes={a}-{b - 1}"})
                with urllib.request.urlopen(q, timeout=60) as r, open(tmp, "r+b") as f:
                    f.seek(a)
                    while True:
                        c = r.read(1 << 20)
                        if not c:
                            break
                        f.write(c)
                        a += len(c)
                if a == b:
                    return
            except Exception:
                if t == 5:
                    raise
                time.sleep(1 + t)

    with ThreadPoolExecutor(parts) as ex:
        list(ex.map(piece, range(parts)))
    os.replace(tmp, dst)
    return size


def job(out, key):
    done = out / f"{key}.npz"
    if done.exists():
        return
    t = time.time()
    year, url = find(key)
    box = out / f"dl_{key}"
    box.mkdir(exist_ok=True)
    z = box / "tile.las.zip"
    size = z.stat().st_size if z.exists() else ranged(url, z)
    t1 = time.time()
    with zipfile.ZipFile(z) as a:
        name = next(n for n in a.namelist() if n.lower().endswith(".las"))
        las = laspy.read(io.BytesIO(a.read(name)))
    g = np.flatnonzero(np.asarray(las.classification) == 2)
    x, y, zz = np.asarray(las.x)[g] - E0, np.asarray(las.z)[g], N0 - np.asarray(las.y)[g]
    line, ang, clock = np.asarray(las.point_source_id)[g], np.asarray(las.scan_angle_rank)[g].astype(np.float32), np.asarray(las.gps_time)[g]
    s = np.zeros((g.size, 3), np.float32)
    s[:, 1] = 1
    for i in np.unique(line):
        m = np.flatnonzero(line == i)
        # points of one scan angle move along with the aircraft: their drift over time is the flight direction
        v = np.zeros(2)
        for a0 in np.unique(ang[m]):
            q = m[ang[m] == a0]
            if q.size > 300 and np.ptp(clock[q]) > 1:
                t0 = clock[q] - clock[q].mean()
                v += q.size * np.array([(t0 * x[q]).sum(), (t0 * zz[q]).sum()]) / (t0 * t0).sum()
        if not v.any():
            continue
        v /= np.hypot(*v)
        r = np.radians(ang[m])  # positive to the right of the flight direction
        s[m] = np.c_[v[1] * np.sin(r), np.cos(r), -v[0] * np.sin(r)]
    tmp = out / f".{key}.npz"
    with open(tmp, "wb") as f:
        np.savez(f, p=np.c_[x, y, zz].astype(np.float32), s=np.round(s * 127).astype(np.int8))
    os.replace(tmp, done)
    print(f"{key} edition {year}: {size / 1e6:.0f} MB in {t1 - t:.0f} s, {len(las.x) / 1e6:.1f} M points, {g.size / 1e6:.1f} M on the ground, {np.unique(line).size} flight lines, reduced in {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda k: job(out, k), sys.argv[2:]))
