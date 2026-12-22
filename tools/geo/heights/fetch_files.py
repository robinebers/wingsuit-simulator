"""Download whole small source files (the 2 m swissALTI3D GeoTIFFs) for a km-square range.

usage: python -I fetch_files.py <index.json> <suffix> <out_dir> [threads]
Only squares inside L1 are fetched. Files are written to a temporary name and renamed.
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NEED = [f"{e}-{n}" for n in range(1148, 1166) for e in range(2629, 2647)]


def main():
    index = json.load(open(sys.argv[1]))
    suffix, out = sys.argv[2], Path(sys.argv[3])
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    out.mkdir(parents=True, exist_ok=True)

    def job(key):
        dst = out / f"{key}.tif"
        if dst.exists():
            return 0
        url = next(a for a in index[key]["assets"] if a.endswith(suffix))
        for i in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "geodata-client/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                    want = int(r.headers.get("Content-Length", len(data)))
                if len(data) != want:
                    raise IOError("short read")
                tmp = out / f".{key}.part"
                tmp.write_bytes(data)
                os.replace(tmp, dst)
                return len(data)
            except Exception as e:
                if i == 5:
                    raise RuntimeError(f"{key}: {e}")
                time.sleep(1 + i)

    t = time.time()
    n = done = 0
    with ThreadPoolExecutor(threads) as ex:
        for b in ex.map(job, NEED):
            n += b
            done += 1
            if done % 54 == 0:
                print(done, "files", round(n / 1e6, 1), "MB", round(time.time() - t, 1), "s", flush=True)


main()
