"""Fetch SWISSIMAGE WMTS tiles (EPSG:2056) that touch Switzerland, below 10 requests per second, and mosaic them.
Tiles abroad are skipped: there the service shows commercial SPOT 5 images, which are not open data.
usage: python -I fetch_wmts.py <raw/far dir> <level L2|L3> <zoom> <rate per second>
"""
import http.client, io, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import fiona
import numpy as np
from PIL import Image
from shapely.geometry import box, shape
from shapely.ops import unary_union
from shapely.prepared import prep

RES = {17: 100.0, 18: 50.0, 19: 20.0, 20: 10.0, 21: 5.0, 22: 2.5}
X0, Y0 = 2420000.0, 1350000.0
raw, level, z, rate = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
res, span = RES[z], RES[z] * 256
out = raw / f"si{z}"
out.mkdir(exist_ok=True)


def country():
    f = raw / "vec/ch.json"
    if not f.exists():
        with fiona.open(f"zip://{raw}/vec/boundaries/swissboundaries3d.gdb.zip", layer="TLM_LANDESGEBIET") as d:
            g = [shape(r["geometry"]) for r in d if str(r["properties"].get("ICC", "")).upper() in ("CH", "LI")]
        g = unary_union([x.buffer(0) for x in g])
        f.write_text(json.dumps(dict(g.simplify(5).__geo_interface__)))
    return shape(json.loads(f.read_text()))


l, b, r, t = C.bounds_lv95(level)
c0, c1 = int((l - X0) // span), int(np.ceil((r - X0) / span))
r0, r1 = int((Y0 - t) // span), int(np.ceil((Y0 - b) / span))
ch = prep(country().buffer(res * 2))
todo = [(c, w) for w in range(r0, r1) for c in range(c0, c1)
        if ch.intersects(box(X0 + c * span, Y0 - (w + 1) * span, X0 + (c + 1) * span, Y0 - w * span))]
print("tiles", len(todo), "of", (c1 - c0) * (r1 - r0), flush=True)

lock, tl, clock = threading.Lock(), threading.local(), [time.monotonic()]


def wait():
    with lock:
        now = time.monotonic()
        at = clock[0] = max(clock[0] + 1.0 / rate, now)
    time.sleep(max(0, at - now))


def fetch(cw):
    c, w = cw
    f = out / f"{c}_{w}.jpg"
    if f.exists():
        return 0
    for k in range(6):
        wait()
        try:
            if getattr(tl, "h", None) is None:
                tl.h = http.client.HTTPSConnection("wmts.geo.admin.ch", timeout=30)
            tl.h.request("GET", f"/1.0.0/ch.swisstopo.swissimage/default/current/2056/{z}/{c}/{w}.jpeg",
                         headers={"User-Agent": "geodata-client/1.0"})
            q = tl.h.getresponse()
            d = q.read()
            if q.status == 200 and d[:2] == b"\xff\xd8":
                tmp = f.with_suffix(".part")
                tmp.write_bytes(d)
                tmp.rename(f)
                return len(d)
            raise RuntimeError(f"status {q.status}")
        except Exception as e:
            tl.h = None
            if k == 5:
                print("FAILED", c, w, e, flush=True)
                return 0
            time.sleep(1 + k)


t0, total = time.time(), 0
with ThreadPoolExecutor(8) as ex:
    for i, n in enumerate(ex.map(fetch, todo)):
        total += n
        if i % 250 == 0:
            print(i, round(total / 1e6, 1), "MB", round(time.time() - t0), "s", flush=True)

img = np.zeros(((r1 - r0) * 256, (c1 - c0) * 256, 3), np.uint8)


def paste(cw):
    c, w = cw
    a = np.asarray(Image.open(out / f"{c}_{w}.jpg").convert("RGB"))
    img[(w - r0) * 256:(w - r0 + 1) * 256, (c - c0) * 256:(c - c0 + 1) * 256] = a


with ThreadPoolExecutor(3) as ex:
    list(ex.map(paste, todo))
stem = raw / f"si{z}_{level}"
np.save(stem.with_suffix(".npy"), img)
stem.with_suffix(".json").write_text(json.dumps(dict(
    transform=[res, 0, X0 + c0 * span, 0, -res, Y0 - r0 * span], shape=list(img.shape), crs="2056", nodata=0)))
print("mosaic", img.shape, round(total / 1e6, 1), "MB", round(time.time() - t0), "s", flush=True)
