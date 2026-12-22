"""Shared helpers for the vector pipeline: world frame, OSM access, terrain sampling and check images."""
import json
from pathlib import Path
import numpy as np
from numba import njit

E0, N0 = 2638000.0, 1157000.0
GRID = {"L0": (-4608.0, -4096.0, 1.0, 8192), "L1": (-8192.0, -8192.0, 2.0, 8192)}
_tf = None


def ll_to_world(lon, lat):
    global _tf
    if _tf is None:
        from pyproj import Transformer
        _tf = Transformer.from_crs(4326, 2056, always_xy=True)
    e, n = _tf.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.stack([np.asarray(e) - E0, N0 - np.asarray(n)], -1)


def parts(geometry, ids=None):
    """World polylines of an Overpass geometry. Vertices outside the query box are null and split the line."""
    out, cur, cid = [], [], []
    for k, p in enumerate(geometry):
        if p is None:
            if len(cur) > 1:
                out.append((cur, cid))
            cur, cid = [], []
        else:
            cur.append((p["lon"], p["lat"])); cid.append(ids[k] if ids else None)
    if len(cur) > 1:
        out.append((cur, cid))
    return [(ll_to_world(*np.array(c).T), i) for c, i in out]


class Osm:
    def __init__(self, root):
        self.root = Path(root)
        self.els = {}
        self.nodes = {}
        for n in ("water", "infra", "buildings"):
            es = json.loads((self.root / f"{n}.json").read_text())["elements"]
            self.els[n] = es
            for e in es:
                if e["type"] == "node":
                    self.nodes[e["id"]] = e

    def ways(self, name, key, values=None):
        for e in self.els[name]:
            v = e.get("tags", {}).get(key)
            if e["type"] == "way" and v and (values is None or v in values):
                for g, ids in parts(e["geometry"], e["nodes"]):
                    yield e, e["tags"], g, ids

    def pts(self, name, key, values=None):
        for e in self.els[name]:
            v = e.get("tags", {}).get(key)
            if e["type"] == "node" and v and (values is None or v in values):
                yield e, e["tags"], ll_to_world(e["lon"], e["lat"])


@njit(cache=True, fastmath=True)
def _bil(a, x, z, x0, z0, c, n, out):
    for k in range(x.size):
        fj = (x[k] - x0) / c - 0.5
        fi = (z[k] - z0) / c - 0.5
        fj = min(max(fj, 0.0), n - 1.001)
        fi = min(max(fi, 0.0), n - 1.001)
        j = int(fj); i = int(fi)
        u = fj - j; v = fi - i
        out[k] = (a[i, j] * (1 - u) + a[i, j + 1] * u) * (1 - v) + (a[i + 1, j] * (1 - u) + a[i + 1, j + 1] * u) * v


class Terrain:
    """Bilinear elevation: L0 (1 m) where it exists, L1 (2 m) elsewhere."""

    def __init__(self, shared, dsm=False):
        s = Path(shared)
        self.l1 = np.load(s / "dtm_L1_2m.npy", mmap_mode="r")
        f = s / ("dsm_L0_1m.npy" if dsm else "dtm_L0_1m.npy")
        self.l0 = np.load(f, mmap_mode="r") if f.exists() else None

    def h(self, x, z):
        x = np.asarray(x, np.float64); z = np.asarray(z, np.float64)
        shp = np.broadcast(x, z).shape
        xf = np.broadcast_to(x, shp).ravel().copy(); zf = np.broadcast_to(z, shp).ravel().copy()
        out = np.empty(xf.size)
        _bil(self.l1, xf, zf, *GRID["L1"], out)
        if self.l0 is not None:
            x0, z0, c, n = GRID["L0"]
            m = (xf > x0 + 1) & (xf < x0 + n * c - 1) & (zf > z0 + 1) & (zf < z0 + n * c - 1)
            if m.any():
                o = np.empty(int(m.sum())); _bil(self.l0, xf[m], zf[m], x0, z0, c, n, o); out[m] = o
        return out.reshape(shp)

    def patch(self, x0, z0, x1, z1, step):
        xs = np.arange(x0 + step / 2, x1, step); zs = np.arange(z0 + step / 2, z1, step)
        X, Z = np.meshgrid(xs, zs)
        return self.h(X, Z)


def hillshade(h, step, az=315, el=40, vert=1.0):
    gz, gx = np.gradient(h, step)
    gx, gz = gx * vert, gz * vert
    a, e = np.radians(az), np.radians(el)
    s = np.array([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
    return np.clip((-gx * s[0] + s[1] - gz * s[2]) / np.sqrt(gx * gx + gz * gz + 1), 0, 1)


class Map:
    """Small map canvas for looking at results: hillshade or aerial photo with vector overlays."""

    def __init__(self, ter, x0, z0, x1, z1, step, ortho=None):
        from PIL import Image, ImageDraw
        self.b = (x0, z0, step)
        if ortho is not None:
            o, ox, oz, oc = ortho
            xs = ((np.arange(x0 + step / 2, x1, step) - ox) / oc).astype(int).clip(0, o.shape[1] - 1)
            zs = ((np.arange(z0 + step / 2, z1, step) - oz) / oc).astype(int).clip(0, o.shape[0] - 1)
            im = np.asarray(o[zs[0]:zs[-1] + 1, xs[0]:xs[-1] + 1])[zs - zs[0]][:, xs - xs[0]][..., :3].astype(np.uint8)
        else:
            s = hillshade(ter.patch(x0, z0, x1, z1, step), step)
            im = np.repeat((60 + 170 * s)[..., None], 3, 2).astype(np.uint8)
        self.im = Image.fromarray(im); self.d = ImageDraw.Draw(self.im)

    def p(self, xz):
        x0, z0, s = self.b
        return [((x - x0) / s, (z - z0) / s) for x, z in np.asarray(xz)[:, :2]]

    def line(self, xz, col, w=1):
        self.d.line(self.p(xz), fill=col, width=w)

    def poly(self, xz, col):
        self.d.polygon(self.p(xz), outline=col)

    def dot(self, x, z, col, r=3, label=None):
        (a, b), = self.p([(x, z)])
        self.d.ellipse((a - r, b - r, a + r, b + r), outline=col, width=2)
        if label:
            self.d.text((a + r + 2, b - 6), label, fill=col)

    def save(self, f):
        self.im.save(f)


def gzip_blocks(raw, level=9, block=1 << 20, workers=3):
    """One ordinary gzip stream, compressed in parallel blocks that share a 32 KB dictionary with the block before."""
    import struct, zlib
    from concurrent.futures import ThreadPoolExecutor
    raw = memoryview(raw)
    n = max((len(raw) + block - 1) // block, 1)

    def one(i):
        a = i * block
        extra = (bytes(raw[max(a - 32768, 0):a]),) if a else ()
        c = zlib.compressobj(level, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY, *extra)
        return c.compress(raw[a:a + block]) + c.flush(zlib.Z_FINISH if i == n - 1 else zlib.Z_SYNC_FLUSH)
    with ThreadPoolExecutor(workers) as ex:
        body = b"".join(ex.map(one, range(n)))
    return b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff" + body + struct.pack("<II", zlib.crc32(raw), len(raw) & 0xFFFFFFFF)
