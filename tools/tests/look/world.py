"""Survey terrain, sun and camera geometry for the look measurements. World frame as in docs/BRIEF.md.

World(S)            loads the height rasters (L0 1 m, L1 2 m, L2 16 m, L3 64 m; surface model where there is one)
w.pano(cam, ...)    depth panorama: true distance for every azimuth / elevation seen from a point
w.lit(...)          terrain shadow test towards the sun
sun(lat, lon, utc)  azimuth, elevation in degrees (refraction included)
Camera              pinhole camera with yaw clockwise from north, pitch up, roll clockwise, focal in pixels
"""
import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
from numba import njit, prange
from pyproj import Transformer

E0, N0 = 2638000.0, 1157000.0
_t = Transformer.from_crs(4326, 2056, always_xy=True)
_ti = Transformer.from_crs(2056, 4326, always_xy=True)
R_EFF = 6371000.0 / (1 - 0.13)  # refraction bends light a little around the earth


def to_world(lat, lon):
    e, n = _t.transform(lon, lat)
    return e - E0, N0 - n


def to_wgs(x, z):
    lon, lat = _ti.transform(x + E0, N0 - z)
    return lat, lon


def sun(lat, lon, utc):
    """Meeus low precision, good to about 0.01 degrees. Returns azimuth clockwise from north, elevation."""
    jd = utc.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0
    l0 = (280.46646 + t * (36000.76983 + 0.0003032 * t)) % 360
    m = math.radians(357.52911 + t * (35999.05029 - 0.0001537 * t))
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    c = math.sin(m) * (1.914602 - t * (0.004817 + 0.000014 * t)) + math.sin(2 * m) * (0.019993 - 0.000101 * t) + math.sin(3 * m) * 0.000289
    om = math.radians(125.04 - 1934.136 * t)
    lam = math.radians(l0 + c - 0.00569 - 0.00478 * math.sin(om))
    eps = math.radians(23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60 + 0.00256 * math.cos(om))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * t * t) % 360
    ha = math.radians((gmst + lon) % 360) - ra
    la = math.radians(lat)
    el = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.sin(ha), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(ha))
    eld = math.degrees(el)
    if eld > -1:
        eld += 1.02 / math.tan(math.radians(eld + 10.3 / (eld + 5.11))) / 60
    return math.degrees(az) % 360, eld


def swiss(s):
    """'2009-07-29 15:53:13' Swiss clock time -> aware UTC datetime."""
    return datetime.fromisoformat(s).replace(tzinfo=ZoneInfo('Europe/Zurich')).astimezone(timezone.utc)


@njit(cache=False, inline='always')
def _bil(a, x0, z0, c, x, z):
    u = (x - x0) / c - 0.5
    v = (z - z0) / c - 0.5
    i = int(math.floor(u)); j = int(math.floor(v))
    n = a.shape[0]
    if i < 0 or j < 0 or i >= n - 1 or j >= n - 1:
        return -1e9
    fu = u - i; fv = v - j
    return (a[j, i] * (1 - fu) + a[j, i + 1] * fu) * (1 - fv) + (a[j + 1, i] * (1 - fu) + a[j + 1, i + 1] * fu) * fv


@njit(cache=False, inline='always')
def _h(l0, l1, l2, l3, x, z):
    if -4606 < x < 3582 and -4094 < z < 4094:
        return _bil(l0, -4608.0, -4096.0, 1.0, x, z)
    if -8188 < x < 8188 and -8188 < z < 8188:
        return _bil(l1, -8192.0, -8192.0, 2.0, x, z)
    if -32740 < x < 32740 and -32740 < z < 32740:
        return _bil(l2, -32768.0, -32768.0, 16.0, x, z)
    return _bil(l3, -131072.0, -131072.0, 64.0, x, z)


@njit(parallel=True)
def _pano(l0, l1, l2, l3, cx, cy, cz, az0, daz, naz, el0, de, nel, dmin, dmax, k, reff):
    dist = np.full((nel, naz), np.inf, dtype=np.float32)
    sky = np.full(naz, -90.0, dtype=np.float32)
    for a in prange(naz):
        az = math.radians(az0 + (a + 0.5) * daz)
        sx = math.sin(az); sz = -math.cos(az)
        d = dmin; best = -90.0; row = 0
        while d < dmax:
            h = _h(l0, l1, l2, l3, cx + sx * d, cz + sz * d)
            if h < -1e8:
                break
            el = math.degrees(math.atan2(h - cy - d * d / (2 * reff), d))
            if el > best:
                top = int((el - el0) / de)
                if top > nel:
                    top = nel
                for r in range(row, top):
                    dist[r, a] = d
                if top > row:
                    row = top
                best = el
            d += max(0.7, d * k)
        sky[a] = best
    return dist, sky


@njit(parallel=True)
def _lit(l0, l1, l2, l3, xs, ys, zs, sx, sy, sz, off, reff):
    out = np.zeros(xs.shape[0], dtype=np.uint8)
    for i in prange(xs.shape[0]):
        x = xs[i]; y = ys[i] + off; z = zs[i]
        if not np.isfinite(x):
            continue
        d = 6.0; ok = 1
        while d < 30000.0:
            yy = y + sy * d + d * d / (2 * reff)
            if yy > 4500:
                break
            h = _h(l0, l1, l2, l3, x + sx * d, z + sz * d)
            if h > yy:
                ok = 0
                break
            d += max(1.5, d * 0.004)
        out[i] = ok
    return out


class World:
    def __init__(self, S, surface=True):
        k = 'dsm' if surface else 'dtm'
        self.l = (np.load(f'{S}/raw/shared/{k}_L0_1m.npy'), np.load(f'{S}/raw/shared/{k}_L1_2m.npy'),
                  np.load(f'{S}/raw/far/work/h2.npy').astype(np.float32), np.load(f'{S}/raw/far/work/h3.npy').astype(np.float32))

    def height(self, x, z):
        return _h(*self.l, float(x), float(z))

    def heights(self, xs, zs):
        return _many(*self.l, xs.astype(np.float64), zs.astype(np.float64))

    def pano(self, cam, az0=0.0, daz=0.05, naz=7200, el0=-60.0, de=0.05, nel=2400, dmin=30.0, dmax=130000.0, k=0.0012):
        return _pano(*self.l, *map(float, cam), az0, daz, naz, el0, de, nel, dmin, dmax, k, R_EFF)

    def lit(self, xs, ys, zs, az, el, off=1.5):
        a, e = math.radians(az), math.radians(el)
        s = (math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e))
        return _lit(*self.l, xs.astype(np.float64), ys.astype(np.float64), zs.astype(np.float64), *s, off, R_EFF)

    def normal(self, xs, zs, r=6.0):
        gx = (self.heights(xs + r, zs) - self.heights(xs - r, zs)) / (2 * r)
        gz = (self.heights(xs, zs + r) - self.heights(xs, zs - r)) / (2 * r)
        n = np.stack([-gx, np.ones_like(gx), -gz], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


@njit(parallel=True)
def _many(l0, l1, l2, l3, xs, zs):
    o = np.empty(xs.shape[0], dtype=np.float64)
    for i in prange(xs.shape[0]):
        o[i] = _h(l0, l1, l2, l3, xs[i], zs[i]) if np.isfinite(xs[i]) else np.nan
    return o


class Camera:
    def __init__(self, pos, yaw, pitch, roll, f, w, h):
        self.pos, self.yaw, self.pitch, self.roll, self.f, self.w, self.h = pos, yaw, pitch, roll, f, w, h

    def basis(self):
        y, p, r = map(math.radians, (self.yaw, self.pitch, self.roll))
        fwd = np.array([math.sin(y) * math.cos(p), math.sin(p), -math.cos(y) * math.cos(p)])
        rt = np.array([math.cos(y), 0.0, math.sin(y)])
        up = np.cross(rt, fwd)
        return fwd, rt * math.cos(r) - up * math.sin(r), up * math.cos(r) + rt * math.sin(r)

    def rays(self, step=1):
        """azimuth, elevation in degrees for every step-th pixel, shape (h, w)."""
        f, r, u = self.basis()
        px = np.arange(0, self.w, step) + 0.5 - self.w / 2
        py = np.arange(0, self.h, step) + 0.5 - self.h / 2
        d = f[None, None] * self.f + px[None, :, None] * r - py[:, None, None] * u
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return np.degrees(np.arctan2(d[..., 0], -d[..., 2])) % 360, np.degrees(np.arcsin(d[..., 1]))

    def project(self, az, el):
        a, e = np.radians(az), np.radians(el)
        d = np.stack([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)], -1)
        f, r, u = self.basis()
        z = d @ f
        z = np.where(z > 0.05, z, np.nan)
        return self.w / 2 + self.f * (d @ r) / z, self.h / 2 - self.f * (d @ u) / z


if __name__ == '__main__':
    import sys
    a, e = sun(46.5935, 7.909, swiss('2009-07-29 15:53:13'))
    print('sun Lauterbrunnen 2009-07-29 15:53:13 az %.2f el %.2f' % (a, e))
    print('Jungfrau summit', to_world(46.53678, 7.96258), 'expect about (2193, 2924)')
    if len(sys.argv) > 1:
        import time
        w = World(sys.argv[1])
        t = time.time()
        d, s = w.pano((-3250.0, 1660.0, 550.0))
        print('pano', round(time.time() - t, 2), 's', d.shape, 'horizon min/max', s.min(), s.max())
        t = time.time()
        d, s = w.pano((-3250.0, 1660.0, 550.0))
        print('again', round(time.time() - t, 2), 's')
