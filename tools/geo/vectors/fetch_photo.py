"""Fetch SWISSIMAGE at 0.2 m (first overview of the 0.1 m files) for the km squares with many buildings.

usage: python -I fetch_photo.py <dop10 index.json> <buildings.pkl> <out_dir>
"""
import collections, json, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_USERAGENT="geodata-client/1.0",
                  GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1", VSI_CACHE="FALSE", GDAL_CACHEMAX="256")
import numpy as np, rasterio


def main():
    idx = json.load(open(sys.argv[1])); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    c = collections.Counter()
    for r in pickle.load(open(sys.argv[2], "rb")):
        c[(int((r["b"]["cx"] + 2638000) // 1000), int((1157000 - r["b"]["cz"]) // 1000))] += 1
    keys = [f"{e}-{n}" for (e, n), k in c.items() if k >= 6 and e * 1000 - 2638000 < 2600 and 1157000 - n * 1000 > -7600 and f"{e}-{n}" in idx]

    def one(k):
        f = out / f"{k}.npy"
        if f.exists():
            return k, 0
        t0 = time.time()
        url = next(a for a in idx[k]["assets"] if "_0.1_" in a)
        with rasterio.open(url, overview_level=0) as d:
            a = d.read([1, 2, 3])
        tmp = f.with_suffix(".part.npy"); np.save(tmp, a.transpose(1, 2, 0)); tmp.rename(f)
        return k, a.shape, round(time.time() - t0, 1)
    t0 = time.time()
    with ThreadPoolExecutor(10) as ex:
        r = list(ex.map(one, keys))
    print("tiles", len(r), r[:3], round(time.time() - t0, 1), "s")


main()
