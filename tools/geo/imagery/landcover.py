"""Land cover polygons of the swisstopo base map (open data) as rasters on the L1 grid, a prior for the classes.

usage: python -I landcover.py <out_dir>
Fetches the zoom 14 vector tiles of ch.swisstopo.base.vt over the L1 square, decodes the land cover and water layers with
a small protobuf reader and rasterises each class. Writes <out_dir>/lc_<class>.npy (bool, 8192x8192, 2 m) and lc_names.json.
"""
import gzip, json, math, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

UA = {"User-Agent": "geodata-client/1.0", "Accept-Encoding": "gzip"}
URL = "https://vectortiles.geo.admin.ch/tiles/ch.swisstopo.base.vt/v1.0.0/{}/{}/{}.pbf"
Z = 14
E_W, N_N = 2629808, 1165192


def get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                b = r.read()
            return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
        except Exception as e:
            if getattr(e, "code", 0) in (204, 404):
                return b""
            if i == tries - 1:
                raise
            time.sleep(.6 * (i + 1))


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 127) << s; s += 7
        if c < 128:
            return r, i


def fields(b):
    i = 0
    while i < len(b):
        k, i = varint(b, i); f, t = k >> 3, k & 7
        if t == 0:
            v, i = varint(b, i)
        elif t == 2:
            n, i = varint(b, i); v = b[i:i + n]; i += n
        elif t == 5:
            v = b[i:i + 4]; i += 4
        elif t == 1:
            v = b[i:i + 8]; i += 8
        else:
            raise ValueError(t)
        yield f, v


def packed(b):
    i, out = 0, []
    while i < len(b):
        v, i = varint(b, i); out.append(v)
    return out


def rings(cmd):
    i = 0; x = y = 0; out, cur = [], []
    while i < len(cmd):
        c, n = cmd[i] & 7, cmd[i] >> 3; i += 1
        if c == 7:
            if cur:
                out.append(cur); cur = []
            continue
        for _ in range(n):
            dx, dy = cmd[i], cmd[i + 1]; i += 2
            x += (dx >> 1) ^ -(dx & 1); y += (dy >> 1) ^ -(dy & 1)
            if c == 1:
                cur = []
            cur.append((x, y))
    return out


def lv95(lon, lat):
    p, l = (lat * 3600 - 169028.66) / 10000, (lon * 3600 - 26782.5) / 10000
    e = 2600072.37 + 211455.93 * l - 10938.51 * l * p - .36 * l * p * p - 44.54 * l ** 3
    n = 1200147.07 + 308807.95 * p + 3745.25 * l * l + 76.63 * p * p - 194.56 * l * l * p + 119.79 * p ** 3
    return e, n


def main():
    import cv2
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); n = 2 ** Z
    X = lambda lon: (lon + 180) / 360 * n
    Y = lambda lat: (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    x0, x1, y0, y1 = int(X(7.815)), int(X(8.045)), int(Y(46.645)), int(Y(46.483))
    jobs = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    with ThreadPoolExecutor(10) as ex:
        data = list(ex.map(lambda j: get(URL.format(Z, *j)), jobs))
    print(len(jobs), "tiles", round(sum(map(len, data)) / 1e6, 1), "MB")
    masks, layers = {}, {}
    for (tx, ty), b in zip(jobs, data):
        for f, lay in fields(b):
            if f != 3:
                continue
            name, keys, vals, feats, ext = "", [], [], [], 4096
            for g, v in fields(lay):
                if g == 1: name = v.decode()
                elif g == 2: feats.append(v)
                elif g == 3: keys.append(v.decode())
                elif g == 4:
                    vals.append(next(((w.decode() if k == 1 else w) for k, w in fields(v)), None))
                elif g == 5: ext = v
            layers[name] = layers.get(name, 0) + len(feats)
            if not any(k in name for k in ("landcover", "landuse", "water", "park")) or "name" in name or "label" in name:
                continue
            for ft in feats:
                tags, typ, geo = [], 0, b""
                for g, v in fields(ft):
                    if g == 2: tags = packed(v)
                    elif g == 3: typ = v
                    elif g == 4: geo = v
                if typ != 3:
                    continue
                pr = {keys[tags[i]]: vals[tags[i + 1]] for i in range(0, len(tags), 2)}
                key = "_".join(str(pr[k]) for k in ("class", "subclass") if pr.get(k)) or name
                m = masks.setdefault(key, np.zeros((8192, 8192), np.uint8))
                pts = []
                for r in rings(packed(geo)):
                    a = np.array(r, float)
                    lon = (tx + a[:, 0] / ext) / n * 360 - 180
                    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (ty + a[:, 1] / ext) / n))))
                    e, no = lv95(lon, lat)
                    pts.append(np.round(np.stack([(e - E_W) / 2 - .5, (N_N - no) / 2 - .5], 1) * 16).astype(np.int32))
                lo = np.min([p.min(0) for p in pts], 0) >> 4; hi = np.max([p.max(0) for p in pts], 0) >> 4
                c0, r0 = np.clip(lo - 2, 0, 8191); c1, r1 = np.clip(hi + 3, 0, 8192)
                if c1 <= c0 or r1 <= r0:
                    continue
                t = np.zeros((r1 - r0, c1 - c0), np.uint8)
                cv2.fillPoly(t, [p - np.array([c0, r0]) * 16 for p in pts], 1, shift=4)      # even-odd: holes stay open
                m[r0:r1, c0:c1] |= t
    print("layers", dict(sorted(layers.items())))
    names = {}
    for k, m in sorted(masks.items()):
        names[k] = float(m.mean())
        np.save(out / f"lc_{k}.npy", m.astype(bool)); print("  %-40s %.4f" % (k, names[k]))
    (out / "lc_names.json").write_text(json.dumps(names, indent=1))


main()
