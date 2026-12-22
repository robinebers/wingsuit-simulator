"""Index every SWISSIMAGE dop10 epoch and every flight strip over the L1 square.

usage: python -I index_years.py <out_dir>
Writes <out_dir>/years.json  {"2635-1155": {"2018": {"cm10": url, "m2": url}, ...}, ...}
       <out_dir>/strips.json [{id, date, utc, sensor, goal, gsd, polygon, sun: {az, el}}, ...]
Strip ids carry the UTC start time of the pass, which gives the sun direction.
"""
import json, re, sys, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sunpos import sun, to_wgs  # noqa: E402

UA = {"User-Agent": "geodata-client/1.0"}
STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissimage-dop10/items?"
IDENT = "https://api3.geo.admin.ch/rest/services/api/MapServer/identify?"
E0, E1, N0, N1 = 2629, 2647, 1148, 1166          # km squares, half open


def get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(0.6 * (i + 1))


def stac_cell(bb):
    url = STAC + urllib.parse.urlencode({"bbox": ",".join(f"{v:.5f}" for v in bb), "limit": 100})
    out = []
    while url:
        d = get(url)
        out += d.get("features", [])
        url = next((l["href"] for l in d.get("links", []) if l.get("rel") == "next"), None)
    return out


def strips_cell(c):
    e, n = c
    q = {"geometryType": "esriGeometryEnvelope", "geometry": f"{e*1000},{n*1000},{e*1000+3000},{n*1000+3000}",
         "layers": "all:ch.swisstopo.lubis-bildstreifen", "returnGeometry": "true", "geometryFormat": "geojson",
         "tolerance": 0, "sr": 2056, "mapExtent": "2629000,1148000,2647000,1166000",
         "imageDisplay": "1000,1000,96", "limit": 200, "lang": "en"}
    out, off = [], 0
    while True:
        r = get(IDENT + urllib.parse.urlencode({**q, "offset": off})).get("results", [])
        out += r
        if len(r) < 200:
            return out
        off += 200


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    cells = []
    for e in range(E0, E1, 3):
        for n in range(N0, N1, 3):
            a, b = to_wgs(e * 1000 - 100, n * 1000 - 100), to_wgs(e * 1000 + 3100, n * 1000 + 3100)
            cells.append((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
    years, strips = {}, {}
    with ThreadPoolExecutor(10) as ex:
        a = ex.map(stac_cell, cells)
        b = ex.map(strips_cell, [(e, n) for e in range(E0, E1, 3) for n in range(N0, N1, 3)])
        for fs in a:
            for f in fs:
                m = re.fullmatch(r"swissimage-dop10_(\d{4})_(\d{4}-\d{4})", f["id"])
                e, n = map(int, m[2].split("-"))
                if not (E0 <= e < E1 and N0 <= n < N1):
                    continue
                hr = [x["href"] for x in f["assets"].values()]
                years.setdefault(m[2], {})[m[1]] = {
                    "cm10": next((h for h in hr if "_0.1_" in h), None), "m2": next((h for h in hr if "_2_2056" in h), None)}
        for fs in b:
            for f in fs:
                strips[f["id"]] = f
    lon, lat = to_wgs(2638000, 1157000)
    rows = []
    for k, f in sorted(strips.items()):
        m = re.match(r"(\d{8})_(\d{4})_(\d+)", k)
        if not m:
            continue
        t = datetime.strptime(m[1] + m[2], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        az, el = sun(t, lon, lat)
        p = f["properties"]
        rows.append({"id": k, "date": m[1], "utc": m[2], "sensor": m[3], "goal": p.get("goal"), "gsd": p.get("gsd"),
                     "az": round(az, 2), "el": round(el, 2), "start": [p.get("toposhop_start_x"), p.get("toposhop_start_y")],
                     "length_km": p.get("toposhop_length"), "bbox": f["bbox"], "geometry": f["geometry"]})
    (out / "years.json").write_text(json.dumps(years, indent=1, sort_keys=True))
    (out / "strips.json").write_text(json.dumps(rows))
    print("km squares", len(years), "of", (E1 - E0) * (N1 - N0))
    cnt = {}
    for v in years.values():
        cnt[tuple(sorted(v))] = cnt.get(tuple(sorted(v)), 0) + 1
    for k, v in sorted(cnt.items()):
        print(v, k)
    print("strips", len(rows))
    for r in rows:
        if r["date"] >= "2017":
            print(r["id"], r["goal"], r["gsd"], "az", r["az"], "el", r["el"], "start", r["start"], "km", r["length_km"], "x", int(r["bbox"][0]), int(r["bbox"][2]), "y", int(r["bbox"][1]), int(r["bbox"][3]))


main()
