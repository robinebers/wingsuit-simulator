"""Render what the shipped world rasters (L1, L2, L3) look like: earth curvature, sun shadows, haze, optional summit labels.
usage: python -I raycast.py <public/world> out.jpg --pos x z [y] --look azimuth pitch --fov 90 --sun azimuth elevation [--pano] [--peaks peaks.json]
Angles in degrees, azimuth clockwise from north; without y the eye is 60 m above ground. Takes about 5 s. More switches: --help.
"""
import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
R_EFF = 6371000.0 / (1 - 0.13)  # standard refraction bends light along with the ground

# ---- numba core. Each level is (heights, colours u8 sRGB, classes, half extent); L1 may be a 2 x 2 dummy with half 0. ---


@njit(inline="always")
def _bil(a, half, x, z):
    n = a.shape[0]
    c = 2.0 * half / n
    u, v = (x + half) / c - 0.5, (z + half) / c - 0.5
    j, i = int(np.floor(u)), int(np.floor(v))
    j, i = min(max(j, 0), n - 2), min(max(i, 0), n - 2)
    s, t = min(max(u - j, 0.0), 1.0), min(max(v - i, 0.0), 1.0)
    return (a[i, j] * (1 - s) + a[i, j + 1] * s) * (1 - t) + (a[i + 1, j] * (1 - s) + a[i + 1, j + 1] * s) * t


@njit(inline="always")
def _h(h1, h2, h3, e1, e2, e3, x, z):
    m = max(abs(x), abs(z))
    if m < e1:
        return _bil(h1, e1, x, z)
    if m < e2:
        return _bil(h2, e2, x, z)
    if m < e3:
        return _bil(h3, e3, x, z)
    return -1e5


@njit(parallel=True, fastmath=True, cache=True)
def march(h1, h2, h3, e1, e2, e3, px, py, pz, az, tan_el, quality):
    """Distance of the first hit per (row, column); row r looks along tan_el[r], decreasing. 0 is sky."""
    W, H = az.size, tan_el.size
    out = np.zeros((H, W), np.float32)
    far = 1.5 * e3
    for c in prange(W):
        sx, sz = np.sin(az[c]), -np.cos(az[c])
        d, row, pd, pt = 2.0, H - 1, 2.0, -1e9
        while d < far and row >= 0:
            x, z = px + sx * d, pz + sz * d
            if max(abs(x), abs(z)) >= e3:
                break
            t = (_h(h1, h2, h3, e1, e2, e3, x, z) - d * d / (2 * R_EFF) - py) / d
            while row >= 0 and tan_el[row] <= t:
                f = 1.0 if t <= pt or pt < -1e8 else min(max((tan_el[row] - pt) / (t - pt), 0.0), 1.0)
                out[row, c] = pd + (d - pd) * f
                row -= 1
            pd, pt = d, t
            d += max(0.6, d * quality)
    return out


@njit(parallel=True, fastmath=True, cache=True)
def shade(h1, h2, h3, c1, c2, c3, s1, s2, s3, e1, e2, e3, px, py, pz, az, tan_el, dist, sun_az, sun_el, sun, sky, mie, lin):
    H, W = dist.shape
    out = np.zeros((H, W, 3), np.float32)
    lx, ly, lz = np.sin(sun_az) * np.cos(sun_el), np.sin(sun_el), -np.cos(sun_az) * np.cos(sun_el)
    tl = np.tan(sun_el)
    br = np.array([5.8e-6, 13.5e-6, 33.1e-6])
    bm = mie
    HR, HM = 8000.0, 1400.0
    for r in prange(H):
        for c in range(W):
            d = dist[r, c]
            ce = 1.0 / np.sqrt(1 + tan_el[r] ** 2)
            vx, vy, vz = np.sin(az[c]) * ce, tan_el[r] * ce, -np.cos(az[c]) * ce
            mu = vx * lx + vy * ly + vz * lz
            pr = 0.0597 * (1 + mu * mu)
            g = 0.76
            pm = 0.1194 * (1 - g * g) * (1 + mu * mu) / ((2 + g * g) * (1 + g * g - 2 * g * mu) ** 1.5)
            col = np.zeros(3)
            length = 0.0
            if d > 0:
                x, z = px + np.sin(az[c]) * d, pz - np.cos(az[c]) * d
                m = max(abs(x), abs(z))
                y = _h(h1, h2, h3, e1, e2, e3, x, z)
                if m < e1:
                    cell, kc, half, n = 2 * e1 / h1.shape[0], c1, e1, c1.shape[0]
                elif m < e2:
                    cell, kc, half, n = 2 * e2 / h2.shape[0], c2, e2, c2.shape[0]
                else:
                    cell, kc, half, n = 2 * e3 / h3.shape[0], c3, e3, c3.shape[0]
                u, v = (x + half) / (2 * half / n) - 0.5, (z + half) / (2 * half / n) - 0.5
                j, i = min(max(int(np.floor(u)), 0), n - 2), min(max(int(np.floor(v)), 0), n - 2)
                s, t = min(max(u - j, 0.0), 1.0), min(max(v - i, 0.0), 1.0)
                alb = np.zeros(3)
                for k in range(3):
                    alb[k] = ((lin[kc[i, j, k]] * (1 - s) + lin[kc[i, j + 1, k]] * s) * (1 - t)
                              + (lin[kc[i + 1, j, k]] * (1 - s) + lin[kc[i + 1, j + 1, k]] * s) * t)
                if m < e1:
                    w = s1[int((z + half) / (2 * half) * s1.shape[0]), int((x + half) / (2 * half) * s1.shape[0])]
                elif m < e2:
                    w = s2[int((z + half) / (2 * half) * s2.shape[0]), int((x + half) / (2 * half) * s2.shape[0])]
                else:
                    w = s3[int((z + half) / (2 * half) * s3.shape[0]), int((x + half) / (2 * half) * s3.shape[0])]
                q = max(cell * 0.75, d * 0.0004)
                gx = (_h(h1, h2, h3, e1, e2, e3, x + q, z) - _h(h1, h2, h3, e1, e2, e3, x - q, z)) / (2 * q)
                gz = (_h(h1, h2, h3, e1, e2, e3, x, z + q) - _h(h1, h2, h3, e1, e2, e3, x, z - q)) / (2 * q)
                nl = 1 / np.sqrt(1 + gx * gx + gz * gz)
                nx, ny, nz = -gx * nl, nl, -gz * nl
                nd = max(0.0, nx * lx + ny * ly + nz * lz)
                if nd > 0:
                    # shadow ray over the same heightfields
                    q, vis = max(cell, d * 0.0005) * 1.5, 1.0
                    y0 = y + max(0.5, cell * 0.12) + d * 0.0003
                    while q < 60000:
                        yy = y0 + q * tl + q * q / (2 * R_EFF)
                        if yy > 4850:
                            break
                        b = _h(h1, h2, h3, e1, e2, e3, x + np.sin(sun_az) * q, z - np.cos(sun_az) * q) - yy
                        if b > 0:
                            vis = 0.0
                            break
                        vis = min(vis, 1.0 + b / (q * 0.0093 + 1.0) if b > -(q * 0.0093 + 1.0) else 1.0)
                        q += max(cell * 0.7, q * 0.02)
                    nd *= max(0.0, min(1.0, vis))
                open_ = 0.55 + 0.45 * ny
                if w == 8:
                    f = 0.02 + 0.98 * (1 - min(1.0, max(0.0, -vy))) ** 5
                    hx = np.array([vx, max(0.0, -vy), vz])
                    spec = max(0.0, hx[0] * lx + hx[1] * ly + hx[2] * lz) ** 900 * 60
                    for k in range(3):
                        col[k] = alb[k] * (sun[k] * ly + sky[k]) * (1 - f) + f * (sky[k] * 1.1 + sun[k] * spec)
                else:
                    for k in range(3):
                        col[k] = alb[k] * (sun[k] * nd + sky[k] * open_ + 0.10 * sun[k] * ly * (1 - ny) * 0.5 + 0.02 * sun[k] * ly)
                length = d / ce
                y1 = y
            else:
                length = 400000.0 if vy > -0.02 else 250000.0
            # single scattering along the ray, twelve steps denser near the eye
            T = np.ones(3)
            acc = np.zeros(3)
            prev = 0.0
            for k in range(12):
                f = ((k + 1) / 12.0) ** 2 * length
                mid, ds = 0.5 * (prev + f), f - prev
                prev = f
                hh = max(0.0, py + vy * mid + (mid * ce) ** 2 / (2 * R_EFF))
                if hh > 60000:
                    continue
                dr, dm = np.exp(-hh / HR), np.exp(-hh / HM)
                am = 1.0 / max(ly, 0.05)
                for b in range(3):
                    ext = (br[b] * dr + bm * 1.1 * dm) * ds
                    ts = np.exp(-(br[b] * HR * dr + bm * 1.1 * HM * dm) * am)
                    src = sun[b] * 3.14159 * ts * (br[b] * dr * pr + bm * dm * pm) + sky[b] * 0.35 * (br[b] * dr + bm * dm)
                    a = np.exp(-ext)
                    acc[b] += T[b] * src * ds * (0.5 + 0.5 * a)
                    T[b] *= a
            for k in range(3):
                out[r, c, k] = col[k] * T[k] + acc[k]
    return out


# ---- loading ---------------------------------------------------------------------------------------------------------

def _tiles(world, pattern, n, dtype, reader):
    k = n // C.TILE
    out = None

    def one(t):
        return t, reader(world / pattern.format(*t))

    with ThreadPoolExecutor(3) as ex:
        for (tx, ty), a in ex.map(one, [(x, y) for y in range(k) for x in range(k)]):
            if out is None:
                out = np.empty((n, n) + a.shape[2:], dtype)
            out[ty * C.TILE:(ty + 1) * C.TILE, tx * C.TILE:(tx + 1) * C.TILE] = a
    return out


def manifest_level(world, lv):
    """Height range of a level from whichever manifest describes it."""
    for f in sorted(world.glob("*.json")):
        try:
            q = (json.loads(f.read_text()).get("levels") or {}).get(lv)
        except (ValueError, AttributeError):
            continue
        for d in ((q or {}).get("height"), q):
            if d and "min" in d and "tiles" in d:
                return d
    return None


def load_level(world, lv, nh, nc, color=None):
    m = manifest_level(world, lv)
    if m is None or not (world / f"height_{lv}_0_0.hz").exists():
        return None
    v = _tiles(world, "height_%s_{}_{}.hz" % lv, nh, np.float32, lambda p: C.hz_decode(p.read_bytes()))
    h = m["min"] + v * np.float32((m["max"] - m["min"]) / 65535)
    if (world / f"color_{lv}_0_0.webp").exists():
        c = _tiles(world, "color_%s_{}_{}.webp" % lv, nc, np.uint8, lambda p: np.asarray(Image.open(p).convert("RGB")))
    else:
        c = np.ascontiguousarray(np.load(color)) if color else np.full((2, 2, 3), 120, np.uint8)
    if (world / f"surf_{lv}_0_0.gz").exists():
        s = _tiles(world, "surf_%s_{}_{}.gz" % lv, nh, np.uint8,
                   lambda p: np.frombuffer(gzip.decompress(p.read_bytes()), np.uint8).reshape(C.TILE, C.TILE))
    else:
        s = np.zeros((2, 2), np.uint8)
    return h.astype(np.float32), c, s


DUMMY = (np.zeros((2, 2), np.float32), np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), np.uint8))


class World:
    """Levels as tuples (height f32, colour u8 sRGB, class u8). L1 is optional."""

    def __init__(self, l1, l2, l3):
        self.l = [l1 or DUMMY, l2, l3]
        self.e = [float(C.HALF["L1"]) if l1 else 0.0, float(C.HALF["L2"]), float(C.HALF["L3"])]

    @classmethod
    def load(cls, world, l1=True, l1_color=None):
        world = Path(world)
        return cls(load_level(world, "L1", 8192, 8192, l1_color) if l1 else None, load_level(world, "L2", 4096, 8192), load_level(world, "L3", 4096, 4096))

    def height(self, x, z):
        return float(_h(self.l[0][0], self.l[1][0], self.l[2][0], *self.e, float(x), float(z)))

    def spherical(self, pos, az, tan_el, sun=(255.0, 32.0), haze=1.0, quality=0.0004):
        x, y, z = pos
        h, c, s = zip(*self.l)
        sa, se = np.radians(sun[0]), np.radians(sun[1])
        lin = C.srgb_decode(np.arange(256) / 255.0).astype(np.float64)
        air = 1 / max(np.sin(se), 0.05)
        light = 3.0 * np.exp(-np.array([5.8, 13.5, 33.1]) * 1e-6 * 8000 * 0.62 * air) * np.array([1.0, 0.98, 0.95])
        sky = np.array([0.20, 0.33, 0.62]) * (0.55 + 0.45 * np.sin(se))
        dist = march(*h, *self.e, x, y, z, az, tan_el, quality)
        img = shade(*h, *c, *s, *self.e, x, y, z, az, tan_el, dist, sa, se, light, sky, 6e-6 * haze, lin)
        return img, dist


def tonemap(x, exposure=0.85):
    x = np.maximum(x * exposure, 0)
    y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)  # filmic curve
    return (C.srgb_encode(np.clip(y, 0, 1)) * 255 + 0.5).astype(np.uint8)


def labels(img, world, pos, peaks, to_px, dmin, limit):
    """Mark every listed summit that is really visible. Returns the names."""
    x, y, z = pos
    dr = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except OSError:
        font = ImageFont.load_default()
    done, seen = [], []
    for name, E, N, Z in peaks:
        px, pz = E - C.E0, C.N0 - N
        d = float(np.hypot(px - x, pz - z))
        if d < dmin or max(abs(px), abs(pz)) > C.HALF["L3"] - 500:
            continue
        a, t = np.arctan2(px - x, -(pz - z)), (Z - d * d / (2 * R_EFF) - y) / d
        q = to_px(a, t)
        if q is None or any(abs(q[0] - o) < 17 for o in seen):
            continue
        # visible when nothing in front rises more than a hair above the line of sight
        k = np.linspace(200, d - max(150, d * 0.006), 1500)
        hs = np.array([world.height(x + np.sin(a) * i, z - np.cos(a) * i) for i in k])
        if ((hs - k * k / (2 * R_EFF) - y) / k).max() > t + 0.0006:
            continue
        seen.append(q[0])
        done.append((name, round(d / 1000, 1), Z))
        u, v = q
        dr.line([(u, v - 6), (u, v - 40)], fill=(255, 255, 255), width=1)
        w = Image.new("RGBA", (230, 20), (0, 0, 0, 0))
        ImageDraw.Draw(w).text((0, 1), f"{name} {Z:.0f}", font=font, fill=(255, 255, 255, 255))
        w = w.rotate(60, expand=True, resample=Image.BICUBIC)
        img.paste(w, (int(u) - 8, int(v) - 40 - w.height), w)
        if len(done) >= limit:
            break
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("out")
    ap.add_argument("--pos", type=float, nargs="+", default=[2100, 3100, 4100])
    ap.add_argument("--look", type=float, nargs=2, default=[0, -4])
    ap.add_argument("--fov", type=float, default=90)
    ap.add_argument("--sun", type=float, nargs=2, default=[255, 32])
    ap.add_argument("--haze", type=float, default=1.0)
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--pano", action="store_true", help="cylindrical strip: --fov is its width in degrees")
    ap.add_argument("--peaks")
    ap.add_argument("--exposure", type=float, default=0.85)
    ap.add_argument("--l1-color", help="8192 x 8192 x 3 u8 .npy to use while color_L1 is not there")
    ap.add_argument("--no-l1", action="store_true", help="show L2 inside L1 too")
    a = ap.parse_args()
    t0 = time.time()
    w = World.load(a.world, not a.no_l1, a.l1_color)
    x, z = a.pos[0], a.pos[1]
    y = a.pos[2] if len(a.pos) > 2 else w.height(x, z) + 60
    img, names = render(w, (x, y, z), a.look, a.fov, a.sun, a.haze, a.size, a.pano, a.peaks and json.loads(Path(a.peaks).read_text()), a.exposure)
    img.save(a.out, quality=92)
    print(a.out, img.size, round(time.time() - t0, 1), "s", names)


def render(w, pos, look, fov, sun, haze=1.0, size=(1920, 1080), pano=False, peaks=None, exposure=0.85, limit=60):
    W, H = size
    az0, el0, f = np.radians(look[0]), np.radians(look[1]), np.radians(fov)
    if pano:
        ss = 2
        az = az0 + (np.arange(W * ss) + 0.5) / (W * ss) * f - f / 2
        px = W / f  # pixels per radian; rows are equally spaced in tan(elevation)
        te = np.tan(el0) - ((np.arange(H * ss) + 0.5) / ss - H / 2) / px
        img, dist = w.spherical(pos, az, te, sun, haze)
        img = tonemap(img, exposure).astype(np.float32).reshape(H, ss, W, ss, 3).mean((1, 3))
        out = Image.fromarray(img.astype(np.uint8))

        def to_px(a, t):
            d = (a - az0 + np.pi) % (2 * np.pi) - np.pi
            u, v = (d + f / 2) * px, H / 2 - (t - np.tan(el0)) * px
            return (u, v) if 4 < u < W - 90 and 0 < v < H else None
    else:
        # perspective view through a spherical buffer, one and a half samples per pixel
        fx = W / 2 / np.tan(f / 2)
        u, v = np.meshgrid(np.arange(W) + 0.5 - W / 2, H / 2 - np.arange(H) - 0.5)
        ce, se = np.cos(el0), np.sin(el0)
        fwd, up = fx * ce - v * se, fx * se + v * ce
        A, T = np.arctan2(u, fwd), up / np.hypot(u, fwd)
        if fwd.min() <= 0:
            raise SystemExit("the view may not include the zenith or nadir")
        da, dt = 1 / fx / 1.6, 1 / fx / 1.6
        az = np.arange(A.min() - da, A.max() + 2 * da, da)
        te = np.arange(T.max() + dt, T.min() - 2 * dt, -dt)
        img, dist = w.spherical(pos, az + az0, te, sun, haze)
        img = tonemap(img, exposure).astype(np.float32)
        from scipy.ndimage import map_coordinates, uniform_filter1d
        img = uniform_filter1d(uniform_filter1d(img, 2, 0), 2, 1)
        q = [(te[0] - T) / dt + 0.5, (A - az[0]) / da + 0.5]
        out = Image.fromarray(np.stack([map_coordinates(img[..., k], q, order=1, mode="nearest") for k in range(3)], -1).astype(np.uint8))

        def to_px(a, t):
            d = (a - az0 + np.pi) % (2 * np.pi) - np.pi
            if abs(d) > 1.4:
                return None
            r = np.array([np.sin(d), t, np.cos(d)])
            fw, uu = r[2] * ce + r[1] * se, r[1] * ce - r[2] * se
            if fw <= 0:
                return None
            p, q = W / 2 + r[0] / fw * fx, H / 2 - uu / fw * fx
            return (p, q) if 4 < p < W - 90 and 0 < q < H else None
    names = labels(out, w, pos, peaks, to_px, 3000, limit) if peaks else []
    return out, names


if __name__ == "__main__":
    main()
