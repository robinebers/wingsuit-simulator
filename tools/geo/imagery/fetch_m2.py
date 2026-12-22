"""Download the 2 m SWISSIMAGE GeoTIFFs of every epoch and mosaic them on the L1 grid.

usage: python -I fetch_m2.py <index_dir> <out_dir>
Writes <out_dir>/m2/<year>/<key>.tif and <out_dir>/m2_<year>.npy (uint8 8192x8192x3, 0 where the epoch has no tile).
L1 grid: row 0 = N 1165192, col 0 = E 2629808, 2 m cells, so source pixels map 1:1 without resampling.
"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")
import rasterio  # noqa: E402

UA = {"User-Agent": "geodata-client/1.0"}
E_W, N_N, CELL, SZ = 2629808, 1165192, 2, 8192


def fetch(job):
    url, dst = job
    if dst.exists():
        return 0
    for i in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                b = r.read()
            tmp = dst.with_suffix(".part"); tmp.write_bytes(b); tmp.rename(dst)
            return len(b)
        except Exception as e:
            if i == 5:
                print("FAILED", url, e); return 0
            time.sleep(0.7 * (i + 1))


def main():
    idx, out = Path(sys.argv[1]), Path(sys.argv[2])
    years = json.loads((idx / "years.json").read_text())
    jobs = []
    for k, ys in years.items():
        for y, u in ys.items():
            d = out / "m2" / y; d.mkdir(parents=True, exist_ok=True)
            if u["m2"]:
                jobs.append((u["m2"], d / f"{k}.tif"))
    t = time.time()
    with ThreadPoolExecutor(12) as ex:
        n = sum(ex.map(fetch, jobs))
    print(f"{len(jobs)} files, {n/1e6:.1f} MB in {time.time()-t:.1f} s")
    for y in sorted({j[1].parent.name for j in jobs}):
        mos = np.zeros((SZ, SZ, 3), np.uint8)
        cnt = 0
        for f in sorted((out / "m2" / y).glob("*.tif")):
            e, no = map(int, f.stem.split("-"))
            with rasterio.open(f) as s:
                a = s.read().transpose(1, 2, 0)
            c0 = (e * 1000 - E_W) // CELL; r0 = (N_N - (no + 1) * 1000) // CELL
            y0, y1, x0, x1 = max(r0, 0), min(r0 + 500, SZ), max(c0, 0), min(c0 + 500, SZ)
            if y0 < y1 and x0 < x1:
                mos[y0:y1, x0:x1] = a[y0 - r0:y1 - r0, x0 - c0:x1 - c0]; cnt += 1
        tmp = out / f"m2_{y}.tmp.npy"; np.save(tmp, mos); tmp.rename(out / f"m2_{y}.npy")
        print(y, cnt, "tiles, filled", round(float((mos.max(2) > 0).mean()), 4))


main()
