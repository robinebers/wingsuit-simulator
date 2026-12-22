"""Perspective view of a height array, to judge cliffs the way the player sees them.

usage: python -I view.py <array.npy> <x0> <z0> <cell> <out.png> <cam x,y,z> <look x,y,z> [fov=60] [w=1600] [h=900]
       [sun=az,alt] [rgb=array.npy,x0,z0,cell] [far=12000]
cam and look y may be "+30", meaning metres above the ground.
"""
import sys
import time

import numba as nb
import numpy as np
from PIL import Image

nb.set_num_threads(3)


@nb.njit(fastmath=True, cache=False)
def height(h, u, v):
    n, m = h.shape
    u = min(max(u, 0.0), m - 1.001)
    v = min(max(v, 0.0), n - 1.001)
    i, j = int(u), int(v)
    a, b = u - i, v - j
    return (h[j, i] * (1 - a) + h[j, i + 1] * a) * (1 - b) + (h[j + 1, i] * (1 - a) + h[j + 1, i + 1] * a) * b


@nb.njit(fastmath=True)
def pyramid(h, k):
    n, m = h.shape[0] // k, h.shape[1] // k
    out = np.empty((n, m), np.float32)
    for r in range(n):
        for c in range(m):
            v = -1e9
            for i in range(r * k, min(r * k + k + 1, h.shape[0])):
                for j in range(c * k, min(c * k + k + 1, h.shape[1])):
                    if h[i, j] > v:
                        v = h[i, j]
            out[r, c] = v
    return out


@nb.njit(fastmath=True)
def cast(h, p1, p2, k1, k2, ox, oy, oz, dx, dy, dz, tmax, step0):
    """All coordinates in cells horizontally, metres vertically. Returns hit distance or -1."""
    n, m = h.shape
    t = 0.0
    lens = max(np.sqrt(dx * dx + dz * dz), 1e-6)
    while t < tmax:
        x, y, z = ox + dx * t, oy + dy * t, oz + dz * t
        if x < 0 or z < 0 or x >= m - 1 or z >= n - 1:
            if (x < 0 and dx <= 0) or (z < 0 and dz <= 0) or (x >= m - 1 and dx >= 0) or (z >= n - 1 and dz >= 0):
                return -1.0
            t += 8.0 / lens
            continue
        done = False
        for p, k in ((p2, k2), (p1, k1)):
            c, r = int(x) // k, int(z) // k
            if r < p.shape[0] and c < p.shape[1]:
                tx = ((c + 1) * k - x) / dx if dx > 1e-9 else ((c * k - x) / dx if dx < -1e-9 else 1e9)
                tz = ((r + 1) * k - z) / dz if dz > 1e-9 else ((r * k - z) / dz if dz < -1e-9 else 1e9)
                s = min(tx, tz) + 1e-3 / lens
                if min(y, y + dy * s) > p[r, c]:
                    t += s
                    done = True
                    break
        if done:
            continue
        if y <= height(h, x, z):
            lo, hi = max(t - step0 * (1 + t * 0.0003) / lens, 0.0), t
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if oy + dy * mid <= height(h, ox + dx * mid, oz + dz * mid):
                    hi = mid
                else:
                    lo = mid
            return hi
        t += step0 * (1 + t * 0.0003) / lens
    return -1.0


@nb.njit(parallel=True, fastmath=True)
def render(h, p1, p2, cell, cam, right, up, fwd, tanx, tany, W, H, sun, tmax, rgb, rx, rz, rs, use_rgb):
    img = np.empty((H, W, 3), np.float32)
    n, m = h.shape
    for py in nb.prange(H):
        for px in range(W):
            a = (2 * (px + .5) / W - 1) * tanx
            b = (1 - 2 * (py + .5) / H) * tany
            dx = fwd[0] + right[0] * a + up[0] * b
            dy = fwd[1] + right[1] * a + up[1] * b
            dz = fwd[2] + right[2] * a + up[2] * b
            l = np.sqrt(dx * dx + dy * dy + dz * dz)
            dx, dy, dz = dx / l, dy / l, dz / l
            t = cast(h, p1, p2, 8, 64, cam[0], cam[1], cam[2], dx / cell, dy, dz / cell, tmax, 0.35)
            sky = .55 + .35 * (1 - max(dy, 0.0))
            if t < 0:
                img[py, px, 0], img[py, px, 1], img[py, px, 2] = sky * .72, sky * .85, sky * 1.02
                continue
            x, y, z = cam[0] + dx / cell * t, cam[1] + dy * t, cam[2] + dz / cell * t
            e = max(0.5, t * 0.0004 / cell)
            gx = (height(h, x + e, z) - height(h, x - e, z)) / (2 * e * cell)
            gz = (height(h, x, z + e) - height(h, x, z - e)) / (2 * e * cell)
            inv = 1 / np.sqrt(gx * gx + gz * gz + 1)
            nx, ny, nz = -gx * inv, inv, -gz * inv
            lit = max(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.0)
            if lit > 0 and cast(h, p1, p2, 8, 64, x + nx * 2 / cell, y + ny * 2 + .3, z + nz * 2 / cell, sun[0] / cell, sun[1], sun[2] / cell, 6000.0, 0.7) > 0:
                lit = 0.0
            amb = .28 + .22 * ny + .1 * max(-(nx * sun[0] + nz * sun[2]), 0.0)
            cr, cg, cb = .55, .53, .50
            if use_rgb:
                i, j = int((x * cell - rx) / rs), int((z * cell - rz) / rs)
                if 0 <= i < rgb.shape[1] and 0 <= j < rgb.shape[0]:
                    cr, cg, cb = (rgb[j, i, 0] / 255.) ** 2.2, (rgb[j, i, 1] / 255.) ** 2.2, (rgb[j, i, 2] / 255.) ** 2.2
            f = 1 - np.exp(-t / 26000.0)
            img[py, px, 0] = cr * (lit * 1.55 + amb * .8) * (1 - f) + .62 * f
            img[py, px, 1] = cg * (lit * 1.48 + amb * .9) * (1 - f) + .74 * f
            img[py, px, 2] = cb * (lit * 1.35 + amb * 1.1) * (1 - f) + .90 * f
    return img


def main():
    a = np.load(sys.argv[1], mmap_mode="r")
    x0, z0, cell = (float(v) for v in sys.argv[2:5])
    out = sys.argv[5]
    opt = dict(s.split("=", 1) for s in sys.argv[8:])
    far = float(opt.get("far", 12000))

    def pt(s):
        x, y, z = s.split(",")
        x, z = float(x), float(z)
        if y.startswith("+"):
            c, r = int((x - x0) / cell), int((z - z0) / cell)
            y = float(a[r, c]) + float(y)
        return np.array([x, float(y), z])

    cam, look = pt(sys.argv[6]), pt(sys.argv[7])
    # work on a window around the camera only
    c0, r0 = max(int((cam[0] - far - x0) / cell), 0), max(int((cam[2] - far - z0) / cell), 0)
    c1, r1 = min(int((cam[0] + far - x0) / cell), a.shape[1]), min(int((cam[2] + far - z0) / cell), a.shape[0])
    h = np.ascontiguousarray(a[r0:r1, c0:c1]).astype(np.float32)
    ox, oz = x0 + (c0 + .5) * cell, z0 + (r0 + .5) * cell
    t = time.time()
    p1, p2 = pyramid(h, 8), pyramid(h, 64)
    f = look - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    W, H = int(opt.get("w", 1600)), int(opt.get("h", 900))
    ty = np.tan(np.radians(float(opt.get("fov", 60))) / 2)
    az, alt = (np.radians(float(v)) for v in opt.get("sun", "150,42").split(","))
    sun = np.array([np.sin(az) * np.cos(alt), np.sin(alt), -np.cos(az) * np.cos(alt)])
    rgb, rx, rz, rs, use = np.zeros((1, 1, 3), np.uint8), 0., 0., 1., False
    if "rgb" in opt:
        q = opt["rgb"].split(",")
        rgb, use = np.load(q[0], mmap_mode="r"), True
        rgb = np.asarray(rgb)
        rx, rz, rs = float(q[1]) - ox, float(q[2]) - oz, float(q[3])
    img = render(h, p1, p2, cell, np.array([(cam[0] - ox) / cell, cam[1], (cam[2] - oz) / cell]), r, u, f, ty * W / H, ty, W, H, sun, far, rgb, rx, rz, rs, use)
    Image.fromarray((np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(out)
    print(out, "cam", cam.round(1), "look", look.round(1), round(time.time() - t, 1), "s")


main()
