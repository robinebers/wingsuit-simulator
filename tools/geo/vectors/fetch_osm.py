"""Fetch the OpenStreetMap features inside L1 from Overpass and cache the raw JSON.

Two parts run at the same time. Every request fails fast and moves to the next host, so a dead mirror costs seconds.
usage: python -I fetch_osm.py <out_dir>
"""
import sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BBOX = "46.4850,7.8210,46.6412,8.0475"  # L1 plus 400 m
HOSTS = ["https://overpass.osm.ch/api/interpreter",
         "https://overpass.private.coffee/api/interpreter",
         "https://overpass-api.de/api/interpreter",
         "https://lz4.overpass-api.de/api/interpreter",
         "https://overpass.kumi.systems/api/interpreter"]
HEAD = f"[out:json][timeout:50][bbox:{BBOX}];"
Q = {
    "water": HEAD + """(
  nwr["waterway"];
  nwr["natural"~"^(water|spring|waterfall|cliff|glacier)$"];
  nwr["water"];
);
out body geom;""",
    "infra": HEAD + """(
  way["highway"];
  nwr["railway"];
  nwr["aerialway"];
  nwr["power"];
  nwr["man_made"];
  nwr["aeroway"];
  nwr["amenity"="parking"];
);
out body geom;""",
    "buildings": HEAD + """(
  way["building"]; relation["building"];
  way["building:part"];
  nwr["tourism"];
  nwr["amenity"];
  nwr["place"];
);
out body geom;""",
}


def run(item):
    name, q = item
    dst = Path(sys.argv[1]) / f"{name}.json"
    if dst.exists():
        return name, "cached", dst.stat().st_size
    body = urllib.parse.urlencode({"data": q}).encode()
    for host in HOSTS:
        t0 = time.time()
        try:
            req = urllib.request.Request(host, data=body, headers={"User-Agent": "geodata-client/1.0"})
            data = urllib.request.urlopen(req, timeout=55).read()
            if not data.lstrip().startswith(b"{") or b'"remark"' in data[-400:]:
                raise RuntimeError(data[-160:])
            dst.write_bytes(data)
            return name, host, len(data), round(time.time() - t0, 1)
        except Exception as e:
            print(name, host, round(time.time() - t0, 1), repr(e)[:200], flush=True)
            time.sleep(1)
    return name, "FAILED"


with ThreadPoolExecutor(3) as ex:
    for r in ex.map(run, Q.items()):
        print(*r, flush=True)
