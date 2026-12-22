"""Index swisstopo open-data tiles over the play area.

Queries every collection and bbox cell concurrently, keeps the newest tile per
km square, and writes one JSON file per collection.
usage: python -I stac_index.py <out_dir>
"""
import json, re, sys, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://data.geo.admin.ch/api/stac/v0.9/collections/{}/items?{}"
COLLECTIONS = [
    "ch.swisstopo.swissalti3d",
    "ch.swisstopo.swissimage-dop10",
    "ch.swisstopo.swisssurface3d-raster",
    "ch.swisstopo.swissbuildings3d_3_0",
]
# lon0, lat0, lon1, lat1: Lauterbrunnen valley, Jungfrau, Moench, Eiger
BBOX = (7.812, 46.478, 8.068, 46.652)
SPLIT = 5


def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "geodata-client/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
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
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = BBOX
    jobs = []
    for c in COLLECTIONS:
        for i in range(SPLIT):
            for j in range(SPLIT):
                jobs.append((c, (x0 + (x1 - x0) * i / SPLIT, y0 + (y1 - y0) * j / SPLIT,
                                 x0 + (x1 - x0) * (i + 1) / SPLIT, y0 + (y1 - y0) * (j + 1) / SPLIT)))
    feats = {c: {} for c in COLLECTIONS}
    with ThreadPoolExecutor(24) as ex:
        for coll, fs in ex.map(cell, jobs):
            for f in fs:
                feats[coll][f["id"]] = {"id": f["id"], "bbox": f["bbox"], "assets": [a["href"] for a in f["assets"].values()]}
    for c, d in feats.items():
        newest = {}
        for f in d.values():
            m = re.search(r"_(\d{4})(?:-\d\d)?_(\d{4}-\d{4}|\d{4}-\d\d)$", f["id"])
            if not m:
                continue
            year, key = int(m[1]), m[2]
            if key not in newest or year > newest[key]["year"]:
                newest[key] = {**f, "year": year, "key": key}
        (out / f"{c}.json").write_text(json.dumps(newest, indent=1))
        years = {}
        for f in newest.values():
            years[f["year"]] = years.get(f["year"], 0) + 1
        keys = sorted(newest)
        print(c, "items", len(d), "newest tiles", len(newest), "years", dict(sorted(years.items())), keys[:1], keys[-1:])


main()
