"""Fetch only chosen resolution levels of remote cloud-optimised GeoTIFFs.

Reads the TIFF header, finds the byte range of the wanted levels, downloads that
range and stores it at its original offset in a sparse local file, so any TIFF
reader can open the wanted page afterwards. Unwanted levels stay holes.
usage: python -I fetch_cog.py <index.json> <suffix> <out_dir> <L0|L1|L1only> <page,page> [threads]
Page 0 is full resolution, page 1 the first overview and so on.
"""
import io
import http.client
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import tifffile

L1 = [f"{e}-{n}" for n in range(1148, 1166) for e in range(2629, 2647)]
L0 = [f"{e}-{n}" for n in range(1152, 1162) for e in range(2633, 2642)]
HEAD = 16384
local = threading.local()


def get_range(url, a, b, tries=6):
    """Bytes a..b-1 of url over a kept-alive connection."""
    u = urlparse(url)
    for i in range(tries):
        try:
            c = getattr(local, "conn", None)
            if c is None:
                c = local.conn = http.client.HTTPSConnection(u.netloc, timeout=60)
            c.request("GET", u.path, headers={"User-Agent": "geodata-client/1.0", "Range": f"bytes={a}-{b - 1}"})
            r = c.getresponse()
            data = r.read()
            if r.status != 206:
                raise IOError(f"status {r.status}")
            total = int(r.headers["Content-Range"].split("/")[1])
            if len(data) != min(b, total) - a:
                raise IOError("short read")
            return data, total
        except Exception as e:
            try:
                local.conn.close()
            except Exception:
                pass
            local.conn = None
            if i == tries - 1:
                raise RuntimeError(f"{url}: {e}")
            time.sleep(1 + i)


def main():
    index = json.load(open(sys.argv[1]))
    suffix, out = sys.argv[2], Path(sys.argv[3])
    keys = {"L0": L0, "L1": L1, "L1only": [k for k in L1 if k not in set(L0)]}[sys.argv[4]]
    pages = [int(v) for v in sys.argv[5].split(",")]
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    out.mkdir(parents=True, exist_ok=True)

    def job(key):
        dst = out / f"{key}.tif"
        if dst.exists():
            return 0
        url = next(a for a in index[key]["assets"] if a.endswith(suffix))
        head, total = get_range(url, 0, HEAD)
        with tifffile.TiffFile(io.BytesIO(head + bytes(65536))) as t:
            lo = min(min(t.pages[p].dataoffsets) for p in pages)
            hi = max(max(o + c for o, c in zip(t.pages[p].dataoffsets, t.pages[p].databytecounts)) for p in pages)
        a = max(lo, HEAD)
        body, _ = get_range(url, a, hi) if hi > a else (b"", 0)
        tmp = out / f".{key}.part"
        with open(tmp, "wb") as f:
            f.truncate(total)
            f.write(head)
            f.seek(a)
            f.write(body)
        os.replace(tmp, dst)
        return len(head) + len(body)

    t = time.time()
    n = done = 0
    with ThreadPoolExecutor(threads) as ex:
        for b in ex.map(job, keys):
            n += b
            done += 1
            if done % 10 == 0 or done == len(keys):
                dt = time.time() - t
                print(done, "of", len(keys), round(n / 1e6, 1), "MB", round(dt, 1), "s", round(n / 1e6 / max(dt, .1), 1), "MB/s", flush=True)


main()
