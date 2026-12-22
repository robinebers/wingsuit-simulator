"""Read a window of a remote cloud-optimised GeoTIFF in parallel strips and cache it as .npy + .json.

usage (module): fetch_window(url, out_stem, bounds_in_dataset_crs, level, threads)
level None is full resolution, 0 the first overview, 1 the second, and so on.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

_tl = threading.local()


def _open(url, level):
    key = (url, level)
    cache = getattr(_tl, "c", None)
    if cache is None:
        cache = _tl.c = {}
    if key not in cache:
        for d in cache.values():
            d.close()
        cache.clear()
        cache[key] = rasterio.open(url, **({} if level is None else {"overview_level": level}))
    return cache[key]


def fetch_window(url, stem, bounds, level=None, pool=None, threads=8, strip=None):
    stem = Path(stem)
    npy, meta = stem.with_suffix(".npy"), stem.with_suffix(".json")
    if npy.exists() and meta.exists():
        return npy
    src = url if url.startswith("/") else "/vsicurl/" + url
    for attempt in range(5):
        try:
            d = _open(src, level)
            break
        except Exception:
            _tl.c = {}
            time.sleep(1 + attempt)
    T, bh = d.transform, d.block_shapes[0][0]
    l, b, r, t = bounds
    c0, c1 = int(np.floor((l - T.c) / T.a)), int(np.ceil((r - T.c) / T.a))
    r0, r1 = int(np.floor((t - T.f) / T.e)), int(np.ceil((b - T.f) / T.e))
    c0, c1, r0, r1 = max(c0, 0), min(c1, d.width), max(r0, 0), min(r1, d.height)
    if c1 <= c0 or r1 <= r0:
        return None
    out = np.empty((r1 - r0, c1 - c0), d.dtypes[0])
    step = strip or bh
    edges = [r0] + [e for e in range((r0 // step + 1) * step, r1, step)] + [r1]

    def job(ab):
        a, e = ab
        for k in range(6):
            try:
                out[a - r0: e - r0] = _open(src, level).read(1, window=Window(c0, a, c1 - c0, e - a))
                return
            except Exception:
                if k == 5:
                    raise
                _tl.c = {}
                time.sleep(0.7 * (k + 1))

    own = pool is None
    ex = pool or ThreadPoolExecutor(threads)
    try:
        list(ex.map(job, zip(edges[:-1], edges[1:])))
    finally:
        if own:
            ex.shutdown()
    tmp = npy.with_suffix(".tmp.npy")
    np.save(tmp, out)
    info = dict(url=url, level=level, crs=str(d.crs.to_epsg() or d.crs.to_wkt()), nodata=d.nodata,
                transform=[T.a, 0, T.c + c0 * T.a, 0, T.e, T.f + r0 * T.e], shape=list(out.shape), dtype=str(out.dtype))
    meta.write_text(json.dumps(info, indent=1, default=str))
    tmp.rename(npy)
    return npy


def load(stem, mmap=True):
    from rasterio.transform import Affine

    stem = Path(stem)
    m = json.loads(stem.with_suffix(".json").read_text())
    return np.load(stem.with_suffix(".npy"), mmap_mode="r" if mmap else None), Affine(*m["transform"]), m
