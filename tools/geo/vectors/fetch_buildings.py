"""Download the swissBUILDINGS3D 3.0 sheets that touch L1 (GDB and CityGML) and unpack each into its own directory.

usage: python -I fetch_buildings.py <index.json> <out_dir>
"""
import json, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

E0, N0 = 2638000, 1157000
UA = {"User-Agent": "geodata-client/1.0"}


def fetch(url, dst, tries=4):
    if dst.exists():
        return dst.stat().st_size
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(dst)
            return len(data)
        except Exception as e:
            if i == tries - 1:
                return repr(e)
            time.sleep(1 + i)


def safe_extract(zp, dst):
    if dst.exists():
        return
    dst.mkdir(parents=True)
    with zipfile.ZipFile(zp) as z:
        for m in z.infolist():
            target = (dst / m.filename).resolve()
            if not str(target).startswith(str(dst.resolve())):
                raise SystemExit(f"unsafe path {m.filename}")
        z.extractall(dst)


def main():
    from pyproj import Transformer
    t = Transformer.from_crs(4326, 2056, always_xy=True)
    idx = json.load(open(sys.argv[1]))
    out = Path(sys.argv[2])
    jobs = []
    for k, v in idx.items():
        b = v["bbox"]
        e0, n0 = t.transform(b[0], b[1])
        e1, n1 = t.transform(b[2], b[3])
        if not (e1 - E0 > -8192 and e0 - E0 < 8192 and N0 - n0 > -8192 and N0 - n1 < 8192):
            continue
        for a in v["assets"]:
            for kind in ("gdb", "citygml"):
                if a.endswith(f".{kind}.zip"):
                    jobs.append((k, kind, a))

    def run(j):
        k, kind, a = j
        zp = out / "zips" / f"{k}.{kind}.zip"
        t0 = time.time()
        r = fetch(a, zp)
        if isinstance(r, int):
            safe_extract(zp, out / kind / k)
        return k, kind, r, round(time.time() - t0, 1)

    with ThreadPoolExecutor(10) as ex:
        for r in ex.map(run, jobs):
            print(*r, flush=True)


main()
