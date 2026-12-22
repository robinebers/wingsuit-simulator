"""Index the newest swissALTI3D and swissSURFACE3D tiles over all of L1.

Asks the public STAC API in small bbox cells at once, keeps the newest item per
km square and writes {key: {id, year, bbox, assets}} per collection.
usage: python -I fetch_index.py <out_dir>
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://data.geo.admin.ch/api/stac/v0.9/collections/{}/items?{}"
COLLECTIONS = ["ch.swisstopo.swissalti3d", "ch.swisstopo.swisssurface3d-raster"]
BBOX = (7.800, 46.470, 8.070, 46.655)  # lon0, lat0, lon1, lat1: covers km squares 2629..2646 x 1148..1165
SPLIT = 5
NEED = [f"{e}-{n}" for n in range(1148, 1166) for e in range(2629, 2647)]


def get(url, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "geodata-client/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(0.5 * (i + 1))


def cell(args):
    coll, bb = args
    url = API.format(coll, urllib.parse.urlencode({"bbox": ",".join(f"{v:.5f}" for v in bb), "limit": 100}))
    out = []
    while url:
        d = get(url)
        out += d.get("features", [])
        url = next((l["href"] for l in d.get("links", []) if l.get("rel") == "next"), None)
    return coll, out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = BBOX
    jobs = [(c, (x0 + (x1 - x0) * i / SPLIT, y0 + (y1 - y0) * j / SPLIT,
                 x0 + (x1 - x0) * (i + 1) / SPLIT, y0 + (y1 - y0) * (j + 1) / SPLIT))
            for c in COLLECTIONS for i in range(SPLIT) for j in range(SPLIT)]
    newest = {c: {} for c in COLLECTIONS}
    with ThreadPoolExecutor(10) as ex:
        for coll, feats in ex.map(cell, jobs):
            for f in feats:
                m = re.search(r"_(\d{4})_(\d{4}-\d{4})$", f["id"])
                if not m:
                    continue
                year, key = int(m[1]), m[2]
                if key not in newest[coll] or year > newest[coll][key]["year"]:
                    newest[coll][key] = {"id": f["id"], "year": year, "bbox": f["bbox"],
                                         "assets": [a["href"] for a in f["assets"].values()]}
    for c, d in newest.items():
        (out / f"{c}.json").write_text(json.dumps(d, indent=1))
        years = {}
        for k in NEED:
            if k in d:
                years[d[k]["year"]] = years.get(d[k]["year"], 0) + 1
        print(c, "tiles", len(d), "missing in L1:", [k for k in NEED if k not in d], "years in L1", dict(sorted(years.items())))


main()
