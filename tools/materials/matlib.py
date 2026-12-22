"""Shared helpers for the surface material pipeline.

Conventions used everywhere in tools/materials:
  * arrays are row-major, row 0 is the TOP of the image. On a wall the top of the image is up.
  * tangent frame: +X right (increasing column), +Y up (DEcreasing row), +Z out of the surface. Normals are OpenGL style.
  * heights are metres along +Z, albedo is linear Rec.709, `px` is metres per texel, every array is periodic.
"""
import json
import os
import sys

os.environ.setdefault("NUMBA_NUM_THREADS", "3")
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")

import numpy as np
import scipy.fft as sfft
from numba import njit, prange
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
W = int(os.environ.get("MAT_THREADS", "3"))  # FFT worker threads
N = 2048
F = np.float32


# ---------------------------------------------------------------- colour
def to_linear(s):
    s = np.asarray(s, F)
    return np.where(s <= 0.04045, s / 12.92, ((np.maximum(s, 0) + 0.055) / 1.055) ** 2.4).astype(F)


def to_srgb(x):
    x = np.clip(np.asarray(x, F), 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(F)


LUM = np.array([0.2126, 0.7152, 0.0722], F)


def lum(a):
    return a @ LUM


def hexlin(h):
    h = h.lstrip("#")
    return to_linear(np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], F) / 255)


# ---------------------------------------------------------------- io
def block_mean(a, k):
    if k == 1:
        return a
    h, w = a.shape[0] // k, a.shape[1] // k
    return a[:h * k, :w * k].reshape(h, k, w, k, *a.shape[2:]).mean((1, 3), dtype=np.float32)


def resize_periodic(a, n):
    """Periodic square resize through the FFT (band-limited, sinc-windowed when shrinking)."""
    if a.ndim == 3:
        return np.stack([resize_periodic(a[..., c], n) for c in range(a.shape[2])], -1)
    h = a.shape[0]
    if h == n:
        return a.astype(F)
    s = sfft.rfft2(a.astype(F), workers=W)
    k = min(h, n) // 2
    out = np.zeros((n, n // 2 + 1), np.complex64)
    win = np.sinc(np.arange(k) / (2 * k)) if n < h else np.ones(k)
    wy = np.concatenate([win, win[::-1]])[:, None]
    out[:k, :k] = s[:k, :k] * wy[:k] * win
    out[-k:, :k] = s[-k:, :k] * wy[-k:] * win
    return sfft.irfft2(out * (n / h) ** 2, s=(n, n), workers=W).astype(F)


def load_rgb(path, n):
    """8 bit sRGB file -> linear float at n x n, box filtered in linear light."""
    im = Image.open(path)
    if im.mode not in ("RGB",):
        im = im.convert("RGB")
    a = np.asarray(im)
    lut = to_linear(np.arange(256) / 255.0)
    k = max(1, a.shape[1] // n)
    a = block_mean(lut[a], k)
    return a


def load_gray(path, n):
    """8 or 16 bit single channel file -> float 0..1, box filtered."""
    if path.endswith(".exr"):
        import imagecodecs
        a = imagecodecs.exr_decode(open(path, "rb").read())
        a = a[..., 0] if a.ndim == 3 else a
        return block_mean(a.astype(F), max(1, a.shape[1] // n))
    if path.endswith(".png"):
        import imagecodecs
        a = imagecodecs.png_decode(open(path, "rb").read())
    else:
        a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., 0]
    a = a.astype(F) / (65535.0 if a.dtype == np.uint16 else 255.0)
    return block_mean(a, max(1, a.shape[1] // n))


def load_normal(path, n):
    """OpenGL normal map -> slopes (dh/dx, dh/dy_up), averaged as slopes with a limit."""
    if path.endswith(".exr"):
        import imagecodecs
        a = imagecodecs.exr_decode(open(path, "rb").read())[..., :3].astype(F)
    else:
        import imagecodecs
        a = imagecodecs.png_decode(open(path, "rb").read()) if path.endswith(".png") else np.asarray(Image.open(path))
        a = a[..., :3].astype(F) / (65535.0 if a.dtype == np.uint16 else 255.0)
    v = a * 2 - 1
    z = np.maximum(v[..., 2], 0.08)
    p = np.clip(-v[..., 0] / z, -8, 8)
    q = np.clip(-v[..., 1] / z, -8, 8)
    k = max(1, a.shape[1] // n)
    return block_mean(p, k), block_mean(q, k)


def save_png(path, a):
    a = np.asarray(a)
    if a.dtype != np.uint8:
        a = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(a).save(path)


# ---------------------------------------------------------------- periodic filters
def _freq(h, w):
    return sfft.fftfreq(h).astype(F)[:, None], sfft.rfftfreq(w).astype(F)[None]


def gauss(a, sx, sy=None):
    """Periodic Gaussian blur. sx, sy are standard deviations in texels."""
    sy = sx if sy is None else sy
    if a.ndim == 3:
        return np.stack([gauss(a[..., c], sx, sy) for c in range(a.shape[2])], -1)
    fy, fx = _freq(*a.shape)
    g = np.exp(-2 * np.pi ** 2 * ((fx * sx) ** 2 + (fy * sy) ** 2)).astype(F)
    return sfft.irfft2(sfft.rfft2(a.astype(F), workers=W) * g, s=a.shape, workers=W).astype(F)


def noise(n, lam_lo, lam_hi, beta=1.0, seed=0, aniso=(1.0, 1.0), angle=0.0, m=None):
    """Periodic Gaussian noise. Wavelengths lam_lo..lam_hi in texels, amplitude spectrum ~ f^-beta, unit variance.
    aniso stretches the features along the rotated x and y axes."""
    m = m or n
    rng = np.random.default_rng(seed)
    s = sfft.rfft2(rng.standard_normal((n, m), dtype=F), workers=W)
    fy, fx = _freq(n, m)
    c, d = np.cos(angle), np.sin(angle)
    u = (fx * c - fy * d) * aniso[0]
    v = (fx * d + fy * c) * aniso[1]
    f = np.sqrt(u * u + v * v)
    f[0, 0] = 1
    amp = f ** (-beta) / (1 + (f * lam_lo) ** 8) / (1 + (1 / (f * lam_hi)) ** 8)
    amp[0, 0] = 0
    a = sfft.irfft2(s * amp, s=(n, m), workers=W)
    return (a / a.std()).astype(F)


def ridged(n, lam, octaves=5, gain=0.5, seed=0, aniso=(1, 1), angle=0.0):
    out = np.zeros((n, n), F)
    a, w = 1.0, np.ones((n, n), F)
    for o in range(octaves):
        l = lam / 2 ** o
        if l < 3:
            break
        r = 1 - np.minimum(np.abs(noise(n, l * 0.8, l * 1.6, 1.0, seed + 31 * o, aniso, angle)) * 0.9, 1)
        r = r * r * w
        out += a * r
        w = np.clip(r * 1.6, 0, 1)
        a *= gain
    return out


def warp(a, dx, dy):
    """Sample periodic a at (col + dx, row + dy), bilinear. dx, dy in texels."""
    return _warp3(a, dx, dy) if a.ndim == 3 else _warp2(a, dx, dy)


@njit(parallel=True, fastmath=True, cache=True)
def _warp2(a, dx, dy):
    h, w = a.shape
    H, WW = dx.shape
    o = np.empty((H, WW), np.float32)
    for y in prange(H):
        for x in range(WW):
            u = x + dx[y, x]
            v = y + dy[y, x]
            iu = int(np.floor(u)); iv = int(np.floor(v))
            fu = u - iu; fv = v - iv
            x0 = iu % w; x1 = (iu + 1) % w; y0 = iv % h; y1 = (iv + 1) % h
            o[y, x] = (a[y0, x0] * (1 - fu) + a[y0, x1] * fu) * (1 - fv) + (a[y1, x0] * (1 - fu) + a[y1, x1] * fu) * fv
    return o


@njit(parallel=True, fastmath=True, cache=True)
def _warp3(a, dx, dy):
    h, w, c = a.shape
    H, WW = dx.shape
    o = np.empty((H, WW, c), np.float32)
    for y in prange(H):
        for x in range(WW):
            u = x + dx[y, x]
            v = y + dy[y, x]
            iu = int(np.floor(u)); iv = int(np.floor(v))
            fu = u - iu; fv = v - iv
            x0 = iu % w; x1 = (iu + 1) % w; y0 = iv % h; y1 = (iv + 1) % h
            for k in range(c):
                o[y, x, k] = (a[y0, x0, k] * (1 - fu) + a[y0, x1, k] * fu) * (1 - fv) + (a[y1, x0, k] * (1 - fu) + a[y1, x1, k] * fu) * fv
    return o


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return (t * t * (3 - 2 * t)).astype(F)


def norm01(a, lo=0.0, hi=100.0):
    p, q = np.percentile(a[::4, ::4], [lo, hi])
    return np.clip((a - p) / max(q - p, 1e-9), 0, 1).astype(F)


# ---------------------------------------------------------------- normals <-> height
def slopes(h, px):
    """Pixel-average slopes (dh/dx, dh/dy_up) of the periodic height field, unitless.
    The sinc window makes this the exact mean slope over one texel and removes ringing at steps."""
    fy, fx = _freq(*h.shape)
    s = sfft.rfft2(h.astype(F), workers=W)
    win = (np.sinc(fx) * np.sinc(fy)).astype(F)
    p = sfft.irfft2(s * (2j * np.pi * fx * win).astype(np.complex64), s=h.shape, workers=W) / px
    q = -sfft.irfft2(s * (2j * np.pi * fy * win).astype(np.complex64), s=h.shape, workers=W) / px
    return p.astype(F), q.astype(F)


def integrate(p, q, px):
    """Least-squares periodic height field (metres, zero mean) whose slopes are closest to p, q."""
    fy, fx = _freq(*p.shape)
    P, Q = sfft.rfft2(p.astype(F), workers=W), sfft.rfft2(q.astype(F), workers=W)
    dx, dy = 2j * np.pi * fx, -2j * np.pi * fy
    den = np.abs(dx) ** 2 + np.abs(dy) ** 2
    den[0, 0] = 1
    H = (np.conj(dx) * P + np.conj(dy) * Q) / den
    H[0, 0] = 0
    return (sfft.irfft2(H, s=p.shape, workers=W) * px).astype(F)


def normal_from_slopes(p, q):
    z = 1 / np.sqrt(1 + p * p + q * q)
    return (-p * z).astype(F), (-q * z).astype(F), z.astype(F)


def fuse_height(p, q, disp, px, lam_split):
    """Height from scan normals, with wavelengths longer than lam_split (texels) taken from the displacement map after
    fitting its unknown metric scale to the normals. Returns (height_m, metres per displacement unit, correlation)."""
    hn = integrate(p, q, px)
    if disp is None:
        return hn, None, None
    d = disp - disp.mean()
    lo, hi = max(4.0, lam_split / 24), lam_split
    band = lambda a: gauss(a, lo / 5.3) - gauss(a, hi / 5.3)
    a, b = band(hn), band(d)
    k = float((a * b).sum() / (b * b).sum())
    r = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    s = lam_split / 5.3
    return hn - gauss(hn, s) + gauss(d * k, s), k, r


# ---------------------------------------------------------------- occlusion
@njit(parallel=True, fastmath=True, cache=True)
def _visibility(h, px, dirs, radii):
    """Cosine-weighted sky visibility of the height field from horizons (macro plane as reference)."""
    n, m = h.shape
    out = np.empty((n, m), np.float32)
    nd = dirs.shape[0]
    for y in prange(n):
        for x in range(m):
            h0 = h[y, x]
            acc = 0.0
            for d in range(nd):
                best = 0.0
                for r in radii:
                    xx = (x + int(np.round(dirs[d, 0] * r))) % m
                    yy = (y - int(np.round(dirs[d, 1] * r))) % n
                    t = (h[yy, xx] - h0) / (r * px) * (1.0 - 0.6 * r / radii[-1])
                    if t > best:
                        best = t
                acc += 1.0 / (1.0 + best * best)  # 1 - sin^2(horizon)
            out[y, x] = acc / nd
    return out


def ao_from_height(h, px, radius_m, ndirs=16, nsteps=12):
    """Ambient occlusion 0..1 (1 = open) of a periodic height field, all scales up to radius_m."""
    rmax = max(3.0, radius_m / px)
    radii = np.unique(np.round(np.geomspace(1, rmax, nsteps), 2)).astype(F)
    a = (np.arange(ndirs) + 0.37) * 2 * np.pi / ndirs
    dirs = np.stack([np.cos(a), np.sin(a)], 1).astype(F)
    return _visibility(h.astype(F), F(px), dirs, radii)


# ---------------------------------------------------------------- compositing
@njit(parallel=True, fastmath=True, cache=True)
def sample_affine(a, cx, cy, u0, v0, c, s, scale, flip, n):
    """n x n patch from periodic a (H, W, C): output texel offset (i, j) from its centre maps to a rotated, scaled source."""
    H, WW, C = a.shape
    o = np.empty((n, n, C), np.float32)
    for y in prange(n):
        for x in range(n):
            dx = (x - n / 2 + 0.5) * scale * flip
            dy = (y - n / 2 + 0.5) * scale
            u = u0 + dx * c - dy * s
            v = v0 + dx * s + dy * c
            iu = int(np.floor(u)); iv = int(np.floor(v))
            fu = u - iu; fv = v - iv
            x0 = iu % WW; x1 = (iu + 1) % WW; y0 = iv % H; y1 = (iv + 1) % H
            for k in range(C):
                o[y, x, k] = (a[y0, x0, k] * (1 - fu) + a[y0, x1, k] * fu) * (1 - fv) + (a[y1, x0, k] * (1 - fu) + a[y1, x1, k] * fu) * fv
    return o


# ---------------------------------------------------------------- misc
def env(name, default=None):
    v = os.environ.get(name, default)
    if v is None:
        sys.exit(f"set {name}")
    return v


def read_json(p):
    with open(p) as f:
        return json.load(f)
