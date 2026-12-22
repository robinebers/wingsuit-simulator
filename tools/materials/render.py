"""Offline lit preview of tiled height-field materials.

Primary rays are marched against the real height field (so silhouettes and parallax are true), the sun casts height
based soft shadows, the sky is occluded by the AO map and the specular lobe is GGX. Everything is in the tangent frame:
+X right, +Y up in the image, +Z out of the surface, metres.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matlib import *  # noqa: E402,F403


def pyramid(a):
    """Box mips flattened into one array. a: (n, n, c). Returns (flat (texels, c), offsets, sizes)."""
    levels, off, sizes = [a.reshape(-1, a.shape[-1])], [0], [a.shape[0]]
    while a.shape[0] > 1:
        a = block_mean(a, 2)
        off.append(off[-1] + levels[-1].shape[0])
        sizes.append(a.shape[0])
        levels.append(a.reshape(-1, a.shape[-1]))
    return np.concatenate(levels).astype(F), np.array(off, np.int64), np.array(sizes, np.int64)


@njit(fastmath=True, inline="always")
def _tex1(flat, off, sz, l, u, v, ch):
    n = sz[l]
    x = u * n - 0.5
    y = v * n - 0.5
    ix = int(np.floor(x)); iy = int(np.floor(y))
    fx = x - ix; fy = y - iy
    x0 = ix % n; x1 = (ix + 1) % n; y0 = iy % n; y1 = (iy + 1) % n
    o = off[l]
    return ((flat[o + y0 * n + x0, ch] * (1 - fx) + flat[o + y0 * n + x1, ch] * fx) * (1 - fy)
            + (flat[o + y1 * n + x0, ch] * (1 - fx) + flat[o + y1 * n + x1, ch] * fx) * fy)


@njit(fastmath=True, inline="always")
def _texl(flat, off, sz, lod, u, v, ch):
    m = sz.shape[0] - 1
    if lod <= 0:
        return _tex1(flat, off, sz, 0, u, v, ch)
    if lod >= m:
        return _tex1(flat, off, sz, m, u, v, ch)
    l = int(lod)
    f = lod - l
    return _tex1(flat, off, sz, l, u, v, ch) * (1 - f) + _tex1(flat, off, sz, l + 1, u, v, ch) * f


@njit(parallel=True, fastmath=True, cache=True)
def _render(H, WW, spp, cam, right, up, fwd, tanf, sun, sun_col, sky_col, gnd_col, size, hmin, hmax,
            hf, ho, hs, tf, to, ts, base, photo, photo_size, use_photo, wrap, limit):
    n = hs[0]
    px = size / n
    out = np.zeros((H, WW, 3), np.float32)
    for y in prange(H):
        for x in range(WW):
            acc0 = 0.0; acc1 = 0.0; acc2 = 0.0
            for s in range(spp):
                jx = ((s * 0.754877666 + (x * 0.1031 + y * 0.317) % 1.0) % 1.0)
                jy = ((s * 0.569840296 + (x * 0.2971 + y * 0.113) % 1.0) % 1.0)
                sx = (2 * (x + jx) / WW - 1) * tanf * WW / H
                sy = (1 - 2 * (y + jy) / H) * tanf
                d0 = fwd[0] + right[0] * sx + up[0] * sy
                d1 = fwd[1] + right[1] * sx + up[1] * sy
                d2 = fwd[2] + right[2] * sx + up[2] * sy
                il = 1 / np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                d0 *= il; d1 *= il; d2 *= il
                if d2 > -1e-3:
                    # sky
                    t = max(d2, 0.0)
                    acc0 += sky_col[0] * 0.6 * (1 - 0.4 * t); acc1 += sky_col[1] * 0.6 * (1 - 0.3 * t); acc2 += sky_col[2] * 0.6 * (1 - 0.1 * t)
                    continue
                t = max((hmax - cam[2]) / d2, 0.0)
                tend = (hmin - cam[2]) / d2
                if limit > 0 and (abs(cam[0] + d0 * tend) > limit or abs(cam[1] + d1 * tend) > limit):
                    acc0 += sky_col[0] * 0.6; acc1 += sky_col[1] * 0.6; acc2 += sky_col[2] * 0.6
                    continue
                foot = 2 * tanf / H
                lod = max(0.0, np.log2(max(t, 0.05) * foot / px) - 0.25)
                hl = np.sqrt(d0 * d0 + d1 * d1)
                st = max(px * 2 ** max(lod, 0) * 0.75, 1e-4) / max(hl, 0.15)
                st = max(st, (tend - t) / 700)
                tp = t                      # bracket from the slab entry, or a first step below the surface is never refined
                t += st * jx
                hit = False
                while t < tend + st:
                    u = (cam[0] + d0 * t) / size
                    v = -(cam[1] + d1 * t) / size
                    z = cam[2] + d2 * t
                    if z <= _texl(hf, ho, hs, lod, u, v, 0):
                        hit = True
                        break
                    tp = t
                    t += st
                if hit:
                    a = tp; b = t
                    for _ in range(9):
                        m = 0.5 * (a + b)
                        if cam[2] + d2 * m <= _texl(hf, ho, hs, lod, (cam[0] + d0 * m) / size, -(cam[1] + d1 * m) / size, 0):
                            b = m
                        else:
                            a = m
                    t = b
                else:
                    t = tend
                p0 = cam[0] + d0 * t; p1 = cam[1] + d1 * t; p2 = cam[2] + d2 * t
                u = p0 / size; v = -p1 / size
                lodt = max(0.0, np.log2(t * foot / px / max(-d2, 0.25) ** 0.5))
                c0 = 2 * _texl(tf, to, ts, lodt, u, v, 0) * base[0]
                c1 = 2 * _texl(tf, to, ts, lodt, u, v, 1) * base[1]
                c2 = 2 * _texl(tf, to, ts, lodt, u, v, 2) * base[2]
                if use_photo:
                    pn = photo.shape[0]
                    q = min(max((p0 / photo_size + 0.5) * pn - 0.5, 0.0), pn - 1.001)
                    r = min(max((0.5 - p1 / photo_size) * pn - 0.5, 0.0), pn - 1.001)
                    iq = int(q); ir = int(r); fq = q - iq; fr = r - ir
                    w00 = (1 - fq) * (1 - fr); w10 = fq * (1 - fr); w01 = (1 - fq) * fr; w11 = fq * fr
                    c0 *= photo[ir, iq, 0] * w00 + photo[ir, iq + 1, 0] * w10 + photo[ir + 1, iq, 0] * w01 + photo[ir + 1, iq + 1, 0] * w11
                    c1 *= photo[ir, iq, 1] * w00 + photo[ir, iq + 1, 1] * w10 + photo[ir + 1, iq, 1] * w01 + photo[ir + 1, iq + 1, 1] * w11
                    c2 *= photo[ir, iq, 2] * w00 + photo[ir, iq + 1, 2] * w10 + photo[ir + 1, iq, 2] * w01 + photo[ir + 1, iq + 1, 2] * w11
                nx = _texl(tf, to, ts, lodt, u, v, 3)
                ny = _texl(tf, to, ts, lodt, u, v, 4)
                rough = _texl(tf, to, ts, lodt, u, v, 5)
                ao = _texl(tf, to, ts, lodt, u, v, 6)
                nz = np.sqrt(max(1 - nx * nx - ny * ny, 0.01))
                il = 1 / np.sqrt(nx * nx + ny * ny + nz * nz)
                nx *= il; ny *= il; nz *= il
                # sun visibility
                nl = nx * sun[0] + ny * sun[1] + nz * sun[2]
                vis = 1.0
                if nl > -0.2 and sun[2] > 0.01:
                    slod = max(lod, 1.0)  # relief finer than two texels never casts shadows, at any distance
                    pl = px * 2.0 ** slod
                    ts_ = pl * (2.0 + jy)
                    k = 1.0
                    while True:
                        z = p2 + sun[2] * ts_ + pl * 0.6
                        if z > hmax:
                            break
                        hh = _texl(hf, ho, hs, slod, (p0 + sun[0] * ts_) / size, -(p1 + sun[1] * ts_) / size, 0)
                        k = min(k, 0.5 + (z - hh) / (0.02 * ts_ + pl * 1.2))
                        if k <= 0:
                            k = 0.0
                            break
                        ts_ = ts_ * 1.035 + pl * 0.35
                    vis = min(max(k, 0.0), 1.0)
                nlw = max((nl + wrap) / (1 + wrap), 0.0)
                nv = max(-(nx * d0 + ny * d1 + nz * d2), 0.03)
                # multi-bounce occlusion (Jimenez 2016), per channel
                sky = 0.5 + 0.5 * nz
                f0 = 0.04
                h0 = sun[0] - d0; h1 = sun[1] - d1; h2 = sun[2] - d2
                il = 1 / np.sqrt(h0 * h0 + h1 * h1 + h2 * h2)
                nh = max((nx * h0 + ny * h1 + nz * h2) * il, 0.0)
                vh = max(-(d0 * h0 + d1 * h1 + d2 * h2) * il, 0.0)
                al = max(rough * rough, 0.01); a2 = al * al
                dd = (nh * a2 - nh) * nh + 1
                D = a2 / (np.pi * dd * dd)
                nlp = max(nl, 0.0)
                V = 0.5 / (nlp * np.sqrt(nv * nv * (1 - a2) + a2) + nv * np.sqrt(nlp * nlp * (1 - a2) + a2) + 1e-5)
                fr = f0 + (1 - f0) * (1 - vh) ** 5
                sp = D * V * nlp * fr * vis
                env_ = (f0 + (max(1 - rough, f0) - f0) * (1 - nv) ** 5) * (0.35 + 0.65 * ao) * ao
                for c in range(3):
                    alb = c0 if c == 0 else (c1 if c == 1 else c2)
                    a_ = 2.0404 * alb - 0.3324; b_ = -4.7951 * alb + 0.6417; c_ = 2.7552 * alb + 0.6903
                    aom = max(ao, ((ao * a_ + b_) * ao + c_) * ao)
                    amb = (sky_col[c] * sky + gnd_col[c] * (1 - sky)) * aom
                    val = alb * (sun_col[c] * nlw * vis + amb) + sp * np.pi * sun_col[c] + env_ * sky_col[c]
                    if c == 0: acc0 += val
                    elif c == 1: acc1 += val
                    else: acc2 += val
            out[y, x, 0] = acc0 / spp; out[y, x, 1] = acc1 / spp; out[y, x, 2] = acc2 / spp
    return out


def tonemap(x, exposure):
    """Neutral filmic curve (Hable-like shoulder on luminance-preserving mix), then sRGB."""
    x = x * exposure
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    y = np.clip(x * 0.8 * (a * x * 0.8 + b) / (x * 0.8 * (c * x * 0.8 + d) + e), 0, 1)
    return to_srgb(y)


class Material:
    """What the GPU sees: decoded detail (mean 0.5), height in metres, normal xy, roughness, ao."""

    def __init__(self, detail, h, nx, ny, rough, ao, size, mean_albedo):
        self.size = size
        self.mean = np.asarray(mean_albedo, F)
        self.h = pyramid(h[..., None].astype(F))
        self.t = pyramid(np.concatenate([detail, nx[..., None], ny[..., None], rough[..., None], ao[..., None]], -1).astype(F))
        self.hmin, self.hmax = float(h.min()), float(h.max())


def look(mat, cam, target, up=(0, 0, 1), fov=60, sun_az=30, sun_el=18, width=1280, height=720, spp=4, exposure=None,
         photo=None, photo_size=1.0, wrap=0.0, sun=(10.0, 9.1, 7.7), sky=(1.35, 1.65, 2.1), base=None, limit=0.0, raw=False):
    """sun_az is measured in the tangent plane from +X towards +Y, sun_el above the plane, degrees."""
    cam, target, up = [np.array(v, np.float64) for v in (cam, target, up)]
    f = target - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    a, e = np.radians(sun_az), np.radians(sun_el)
    sd = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    b = np.ones(3, F) if photo is not None else (mat.mean if base is None else np.asarray(base, F))
    gnd = tuple(0.25 * float(np.mean(mat.mean)) * (s * np.sin(e) + k) for s, k in zip(sun, sky))
    img = _render(height, width, spp, cam, r, u, f, np.tan(np.radians(fov) / 2), sd, np.array(sun), np.array(sky), np.array(gnd),
                  mat.size, mat.hmin, mat.hmax, *mat.h, *mat.t, b, photo if photo is not None else np.zeros((2, 2, 3), F),
                  photo_size, photo is not None, wrap, limit)
    if raw:
        return img
    # fixed exposure like a camera metered on an 18 % grey card lying in the surface plane, times `exposure` stops factor
    key = float(lum(np.array(sun, F))) * np.sin(e) + float(lum(np.array(sky, F)))
    exposure = (1.0 if exposure is None else exposure) * 1.05 / key
    return tonemap(img, exposure)
