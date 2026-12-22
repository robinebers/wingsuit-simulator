"""Structured surface patches with metric height-map sculpting and an exact tangent-space bake.

A patch is a dense position grid P(v, u). Its texture covers the same grid, so low mesh, high surface and texture share one
parametrisation: the normal map is the exact difference between the sculpted surface and what the GPU interpolates.
Conventions: texture x = u to the right, y = v downwards. Tangent T = dP/du, bitangent = w * cross(N, T) = direction of +v.
Heights are metres along the outward normal. Colours are linear.
"""
import numpy as np
from numba import njit, prange
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d

BLACK = np.array([0.0165, 0.0170, 0.0185]); ORANGE = np.array([0.85, 0.16, 0.03]); WHITE = np.array([0.70, 0.685, 0.64])
GREY = np.array([0.055, 0.057, 0.062]); RUBBER = np.array([0.020, 0.020, 0.021]); STEEL = np.array([0.56, 0.55, 0.53])


def nrm(a, ax=-1): return a / (np.linalg.norm(a, axis=ax, keepdims=True) + 1e-12)
def sstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(a) > np.ndim(t) or np.ndim(b) > np.ndim(t) or np.ndim(a) == 1 else t
    return a * (1 - t) + b * t


def resample_arc(P, n, axis, closed=False):
    """Resample every grid line along `axis` to n points equally spaced by arc length."""
    P = np.moveaxis(P, axis, 0)
    if closed: P = np.concatenate([P, P[:1]], 0)
    d = np.linalg.norm(np.diff(P, axis=0), axis=-1); s = np.concatenate([np.zeros_like(d[:1]), np.cumsum(d, 0)], 0); s /= s[-1:]
    t = np.linspace(0, 1, n + 1)[:-1] if closed else np.linspace(0, 1, n)
    out = np.empty((n,) + P.shape[1:])
    for j in np.ndindex(P.shape[1:-1]):
        for k in range(P.shape[-1]): out[(slice(None),) + j + (k,)] = np.interp(t, s[(slice(None),) + j], P[(slice(None),) + j + (k,)])
    return np.moveaxis(out, 0, axis)


@njit(cache=True)
def _seg(D, S, pts, arc, band):
    H, W = D.shape
    for k in range(len(pts) - 1):
        ax, ay = pts[k]; bx, by = pts[k + 1]; vx, vy = bx - ax, by - ay; L2 = vx * vx + vy * vy + 1e-12
        x0 = max(0, int(min(ax, bx) - band)); x1 = min(W - 1, int(max(ax, bx) + band) + 1)
        y0 = max(0, int(min(ay, by) - band)); y1 = min(H - 1, int(max(ay, by) + band) + 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                t = ((x - ax) * vx + (y - ay) * vy) / L2; t = 0.0 if t < 0 else 1.0 if t > 1 else t
                dx = x - ax - t * vx; dy = y - ay - t * vy; d = np.sqrt(dx * dx + dy * dy)
                if d < abs(D[y, x]):
                    D[y, x] = d if vx * dy - vy * dx >= 0 else -d
                    S[y, x] = arc[k] + t * (arc[k + 1] - arc[k])


def line(shape, pts, band):
    """Signed distance (px, positive on the right-hand side when looking along the line with y down) and arc length (px)."""
    pts = np.asarray(pts, float); arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    D = np.full(shape, float(band) * 1.0 + 1); S = np.zeros(shape); _seg(D, S, pts, arc, float(band)); return D, S


def line_win(shape, pts, band):
    """Like line(), but only the window that the line touches: (slices, D, S) or None."""
    pts = np.asarray(pts, float); x0, y0 = np.floor(pts.min(0) - band - 2).astype(int); x1, y1 = np.ceil(pts.max(0) + band + 2).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, shape[1]), min(y1, shape[0])
    if x1 <= x0 or y1 <= y0: return None
    D, S = line((y1 - y0, x1 - x0), pts - [x0, y0], band); return (slice(y0, y1), slice(x0, x1)), D, S


def fill(shape, pts):
    """Anti-aliased polygon mask, pts in pixels (x, y)."""
    import cv2
    m = np.zeros(shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(pts) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); return m / 255.0


def smooth_line(pts, n=160, closed=False):
    from scipy.interpolate import CubicSpline
    pts = np.asarray(pts, float)
    if closed: pts = np.concatenate([pts, pts[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return CubicSpline(s, pts, bc_type='periodic' if closed else 'natural')(np.linspace(0, s[-1], n))


class Canvas:
    """Texture-space sculpt layers of one patch. px = pixels per metre."""

    def __init__(self, H, W, px, seed=0):
        self.H, self.W, self.px = H, W, px
        self.h = np.zeros((H, W)); self.col = np.tile(BLACK, (H, W, 1)); self.rough = np.full((H, W), .62)
        self.metal = np.zeros((H, W)); self.sheen = np.full((H, W), .35); self.rng = np.random.default_rng(seed)
        self.V, self.U = np.mgrid[0:H, 0:W] / px                      # metres

    def noise(self, size, seed=None, stretch=(1, 1)):
        """Smooth noise, unit variance, feature size in metres (y, x stretch)."""
        r = self.rng if seed is None else np.random.default_rng(seed)
        s = np.maximum(np.array(stretch) * size * self.px, .3)
        k = max(1, int(min(s) / 3)); a = r.normal(size=(self.H // k + 8, self.W // k + 8)); a = gaussian_filter(a, s / k)
        a /= a.std() + 1e-9
        if k == 1: return a[:self.H, :self.W]
        yy = np.arange(self.H) / k + 2; xx = np.arange(self.W) / k + 2
        return map_coordinates(a, np.stack(np.meshgrid(yy, xx, indexing='ij')), order=3)

    def fabric(self, amp=2.5e-5, scale=.0011):
        self.h += amp * self.noise(scale)

    def paint(self, mask, col=None, rough=None, metal=None, sheen=None):
        m = np.clip(mask, 0, 1)
        if col is not None: self.col += (np.asarray(col) - self.col) * m[..., None]
        for n, v in (('rough', rough), ('metal', metal), ('sheen', sheen)):
            if v is not None: a = getattr(self, n); a += (v - a) * m

    def _blend(self, w, mask, col=None, rough=None, metal=None, sheen=None):
        m = np.clip(mask, 0, 1)
        if col is not None: self.col[w] += (np.asarray(col) - self.col[w]) * m[..., None]
        for n, v in (('rough', rough), ('metal', metal), ('sheen', sheen)):
            if v is not None: a = getattr(self, n); a[w] += (v - a[w]) * m

    def stitch(self, pts_m, offset=0.0, col=None, length=.0032, gap=.0013, width=.0007, depth=.00035, band=.006, thread=.00028):
        """Row of stitches along a line given in metres (x, y)."""
        q = line_win((self.H, self.W), np.asarray(pts_m) * self.px, max(band, abs(offset) + .004) * self.px)
        if q is None: return
        w, D, S = q; d = D / self.px - offset; s = S / self.px
        ph = (s % (length + gap)) / (length + gap); on = sstep(ph, 0, .10) * (1 - sstep(ph, length / (length + gap), length / (length + gap) + .10))
        t = np.exp(-(d / (width * .62)) ** 2) * on
        self.h[w] += (thread + depth * .7) * t - depth * np.exp(-(d / (width * 1.6)) ** 2) - .00018 * np.exp(-(d / width) ** 2) * (1 - on)
        if col is not None: self._blend(w, t, col, .55)

    def tape(self, pts_m, width=.009, height=.0011, col=None, rough=.7, offset=0.0, rib=.0011, stitches=True, scol=None):
        """Binding tape sewn over an edge."""
        q = line_win((self.H, self.W), np.asarray(pts_m) * self.px, (width * 2 + abs(offset)) * self.px)
        if q is None: return
        w, D, S = q; d = np.abs(D / self.px - offset); s = S / self.px
        m = 1 - sstep(d, width / 2 - .0009, width / 2 + .0005); prof = np.sqrt(np.clip(1 - (d / (width / 2 + .0004)) ** 4, 0, 1))
        self.h[w] += height * prof * m + 5e-5 * np.sin(2 * np.pi * s / rib) * m - .0005 * np.exp(-((d - width / 2 - .0006) / .0009) ** 2)
        self._blend(w, m, BLACK * 1.2 if col is None else col, rough, 0, .3)
        if stitches: self.stitch(pts_m, offset=offset, col=scol)

    def seam(self, pts_m, width=.007, height=.0006, twin=True, col=None):
        """Flat-felled seam: raised band with two rows of stitches."""
        q = line_win((self.H, self.W), np.asarray(pts_m) * self.px, (width * 2) * self.px)
        if q is None: return
        w, D, S = q; d = np.abs(D / self.px)
        self.h[w] += height * (1 - sstep(d, width / 2 - .001, width / 2 + .0008)) - .0004 * np.exp(-((d - width / 2 - .0004) / .0008) ** 2)
        for o in ((-width * .32, width * .32) if twin else (0,)): self.stitch(pts_m, offset=o, col=col)


# ------------------------------------------------------------------------------------------------------- bake
def surf_eval(P, H, W, wrap=False):
    """Positions of the dense grid P at texel centres."""
    R, C = P.shape[:2]
    y = (np.arange(H) + .5) / H * (R - 1)
    x = (np.arange(W) + .5) / W * (C if wrap else C - 1)
    g = np.stack(np.meshgrid(y, x, indexing='ij'))
    if wrap: P = np.concatenate([P[:, -4:], P, P[:, :5]], 1); g = g + np.array([0, 4])[:, None, None]
    return np.stack([map_coordinates(P[..., k], g, order=3, mode='nearest') for k in range(3)], -1)


def grid_normals(P, wrap=False):
    if wrap: Q = np.concatenate([P[:, -1:], P, P[:, :1]], 1); du = (Q[:, 2:] - Q[:, :-2])
    else: du = np.gradient(P, axis=1)
    dv = np.gradient(P, axis=0)
    return du, dv, nrm(np.cross(du, dv))


def bake(P, cv, strides, wrap=False, flip=False, disp=1.0, smooth_px=None, close_pole=(False, False), vrows=None):
    """P dense grid (R,C,3), cv Canvas with the texture size, strides = low grid (rows, cols) counts.
    Returns dict with low mesh arrays and texture layers."""
    H, W = cv.H, cv.W; R, C = P.shape[:2]
    # orientation: closed shapes know their outside from their own centre line, open ones from the caller
    if wrap and flip is None:
        du_, dv_, n_ = grid_normals(P, True); flip = float((n_ * (P - P.mean(1, keepdims=True))).sum()) < 0
    sgn = -1.0 if flip else 1.0                        # outward normal = sgn * cross(du, dv)
    Q = surf_eval(P, H, W, wrap)
    pad = lambda a: np.concatenate([a[:, -1:], a, a[:, :1]], 1) if wrap else a
    q = pad(Q); hh = pad(cv.h)
    du = np.gradient(q, axis=1); dv = np.gradient(q, axis=0); hu = np.gradient(hh, axis=1); hv = np.gradient(hh, axis=0)
    if wrap: du, dv, hu, hv = [a[:, 1:-1] for a in (du, dv, hu, hv)]
    N0 = nrm(np.cross(du, dv)) * sgn
    Nh = nrm(np.cross(du + hu[..., None] * N0, dv + hv[..., None] * N0)) * sgn
    # low mesh: displaced by the smoothed sculpt so silhouettes keep straps and flaps
    nr, nc = strides
    if vrows is not None: nr = len(vrows) - 1
    sm = (H / nr / 2.2, W / nc / 2.2) if smooth_px is None else smooth_px
    hs = gaussian_filter(cv.h, sm, mode=('nearest', 'wrap' if wrap else 'nearest')) * disp
    vy = np.linspace(0, 1, nr + 1) if vrows is None else np.asarray(vrows, float); nr = len(vy) - 1; vx = np.linspace(0, 1, nc + 1)
    ty = vy * H - .5; tx = vx * W - .5
    gy, gx = np.meshgrid(vy * (R - 1), vx * (C if wrap else C - 1), indexing='ij')
    PP = np.concatenate([P[:, -4:], P, P[:, :5]], 1) if wrap else P
    g = np.stack([gy, gx + (4 if wrap else 0)])
    lp = np.stack([map_coordinates(PP[..., k], g, order=3, mode='nearest') for k in range(3)], -1)
    eps = 0.35
    def ev(a, b): return np.stack([map_coordinates(PP[..., k], np.stack([a, b + (4 if wrap else 0)]), order=3, mode='nearest') for k in range(3)], -1)
    pu = ev(gy, gx + eps) - ev(gy, gx - eps); pv = ev(np.minimum(gy + eps, R - 1), gx) - ev(np.maximum(gy - eps, 0), gx)
    ln = nrm(np.cross(pu, pv)) * sgn
    bad = ~np.isfinite(ln).all(-1) | (np.linalg.norm(np.cross(pu, pv), axis=-1) < 1e-10)
    if bad.any():
        for r in range(nr + 1):
            if bad[r].any(): ln[r] = ln[min(max(r, 1), nr - 1)]
    hy, hx = np.meshgrid(ty, tx, indexing='ij')
    lh = map_coordinates(hs, np.stack([hy, hx]), order=1, mode='grid-wrap' if wrap else 'nearest') if wrap else map_coordinates(hs, np.stack([hy, hx]), order=1, mode='nearest')
    if wrap: lh[:, -1] = lh[:, 0]
    lp = lp + ln * lh[..., None]
    if wrap: lp[:, -1] = lp[:, 0]
    for e in (0, -1):
        if np.ptp(P[e], axis=0).max() < 1e-4: lp[e] = lp[e].mean(0)
    # normals of the displaced low mesh, smooth
    a = np.concatenate([lp[:, -2:-1], lp, lp[:, 1:2]], 1) if wrap else lp
    lu = np.gradient(a, axis=1); lv = np.gradient(a, vy, axis=0)                   # rows may be spaced unevenly
    if wrap: lu, lv = lu[:, 1:-1], lv[:, 1:-1]
    ln2 = nrm(np.cross(lu, lv)) * sgn; ok = np.linalg.norm(np.cross(lu, lv), axis=-1) > 1e-12
    ln = np.where(ok[..., None], ln2, ln)
    for k, e in zip(close_pole, (0, -1)):
        if k: ln[e] = nrm(ln[1 if e == 0 else -2].mean(0))
    if wrap: ln[:, -1] = ln[:, 0]
    lt = nrm(lu - ln * (lu * ln).sum(-1, keepdims=True))
    w = np.sign((np.cross(ln, lt) * lv).sum(-1)); w = np.full_like(w, np.sign(np.median(w)))
    # tangent-space normal against the interpolated low frame (quads split along the same diagonal as the index buffer)
    ty_ = (np.arange(H) + .5) / H; iy = np.clip(np.searchsorted(vy, ty_, side='right') - 1, 0, nr - 1); fy = iy + (ty_ - vy[iy]) / (vy[iy + 1] - vy[iy]); fx = (np.arange(W) + .5) / W * nc
    ix = np.minimum(fx.astype(int), nc - 1)
    ay = (fy - iy)[:, None]; ax = (fx - ix)[None, :]
    def tri(v):
        a = v[iy][:, ix]; b = v[iy][:, ix + 1]; c = v[iy + 1][:, ix + 1]; d = v[iy + 1][:, ix]
        up = (ax >= ay)[..., None]                       # triangles (a,b,c) and (a,c,d)
        return np.where(up, a * (1 - ax)[..., None] + b * (ax - ay)[..., None] + c * ay[..., None],
                        a * (1 - ay)[..., None] + c * ax[..., None] + d * (ay - ax)[..., None])
    Ni, Ti = tri(ln), tri(lt); Bi = np.cross(Ni, Ti) * np.median(w)
    M = np.stack([Ti, Bi, Ni], -1)
    det = np.linalg.det(M); M[np.abs(det) < 1e-6] = np.eye(3)
    ts = nrm(np.linalg.solve(M, Nh[..., None])[..., 0]); ts[..., 2] = np.maximum(ts[..., 2], .05)
    wd = np.linalg.norm(du, axis=-1); wd = wd / (np.median(wd) + 1e-12); ts[..., :2] *= sstep(wd, .04, .16)[..., None]; ts = nrm(ts)      # texels squeezed at a pole stay flat
    # fine occlusion from the sculpt
    ao = np.ones((H, W)); md = ('nearest', 'wrap' if wrap else 'nearest')
    for r, k in ((.0012, .5), (.004, .6), (.012, .5)):
        ao -= k * np.clip((gaussian_filter(cv.h, r * cv.px, mode=md) - cv.h) / r, 0, .6)
    uv = np.stack(np.meshgrid(vx, vy), -1)
    i = np.arange((nr + 1) * (nc + 1)).reshape(nr + 1, nc + 1)
    A, B, C_, D = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    f = np.concatenate([np.stack([A, B, C_], 1), np.stack([A, C_, D], 1)])
    # drop degenerate triangles at poles
    q = lp.reshape(-1, 3)[f]; ar = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1); f = f[ar > 1e-10]
    if not flip: pass
    g = np.cross(q[ar > 1e-10][:, 1] - q[ar > 1e-10][:, 0], q[ar > 1e-10][:, 2] - q[ar > 1e-10][:, 0])
    if (g * ln.reshape(-1, 3)[f[:, 0]]).sum(1).mean() < 0: f = f[:, ::-1]
    return dict(v=lp.reshape(-1, 3), n=ln.reshape(-1, 3), t=np.concatenate([lt, np.full(lt.shape[:2] + (1,), np.median(w))], -1).reshape(-1, 4),
                uv=uv.reshape(-1, 2), f=f, grid=(nr, nc), ts=ts.astype(np.float32), ao=np.clip(ao, .25, 1).astype(np.float32),
                col=cv.col.astype(np.float32), rough=cv.rough.astype(np.float32), metal=cv.metal.astype(np.float32), sheen=cv.sheen.astype(np.float32))


def pack_rects(sizes, W):
    """Shelf packing, tallest first. sizes: list of (h, w). Returns positions (y, x) and the used height."""
    o = sorted(range(len(sizes)), key=lambda i: -sizes[i][0]); pos = [None] * len(sizes); shelves = []; y = 0
    for i in o:
        h, w = sizes[i]
        for s in shelves:
            if s[2] + w <= W and h <= s[1]: pos[i] = (s[0], s[2]); s[2] += w; break
        else:
            pos[i] = (y, 0); shelves.append([y, h, w]); y += h
    return pos, y


def srgb(x):
    x = np.clip(x, 0, 1); return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)
