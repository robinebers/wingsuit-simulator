"""Periodic multi-scan texture quilting with graph-cut seams, composited in the gradient domain.

Patches from several physically scaled scans are placed on a torus. Every patch is joined along a minimum-cost seam
that prefers cracks and gaps between stones. What is composited are the surface SLOPES, log albedo and roughness; the
height field is integrated once at the end, so there are no steps at seams and height and normals agree by construction.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matlib import *  # noqa: E402,F403
from scans import scan  # noqa: E402

Q = 4  # seams are found at 1/4 resolution


def delight(alb, h, px, keep=0.35, rad=(0.06, 0.5)):
    """Remove shading that is still in a scan's albedo: regress log luminance on occlusion at two scales and on the
    normal direction, subtract the fit, keep a fraction for real dirt in crevices. Returns log albedo ratio (H, W, 3)
    with the tile mean removed."""
    p, q = slopes(h, px)
    nx, ny, _ = normal_from_slopes(p, q)
    l = np.log(np.maximum(alb, 2e-3))
    y = l @ LUM
    s = max(4.0, min(h.shape) / 12)
    hp = lambda a: a - gauss(a, s)
    X = [hp(np.log(np.maximum(ao_from_height(h, px, r, 8, 7), 0.02))) for r in rad] + [hp(nx), hp(ny)]
    Y = hp(y)
    A = np.stack([x[::3, ::3].ravel() for x in X], 1)
    c = np.linalg.lstsq(A, Y[::3, ::3].ravel(), rcond=None)[0]
    c[:2] = np.clip(c[:2], 0, 1.5)
    fit = sum(k * x for k, x in zip(c, X))
    before, after = Y.std(), (Y - fit).std()
    l = l - ((1 - keep) * fit)[..., None]
    return l - l.mean((0, 1)), dict(coef=[round(float(v), 3) for v in c], std_before=float(before), std_after=float(after))


class Source:
    def __init__(self, raw, name, tpx, weight=1.0, stretch=1.0, slope=1.0, contrast=None, chroma=1.0, hp_m=1.6, keep=0.35,
                 rough=None, vflip=False):
        """tpx: target metres per texel. stretch: treat the scan as this much larger (all three axes).
        contrast: target std of log luminance after high-pass hp_m (metres), None keeps the scan's own."""
        s = scan(raw, name)
        size = s["size"] * stretch
        n = int(round(size / tpx / Q)) * Q
        self.name, self.weight, self.n = name, weight, n
        h = resize_periodic(s["h"] * stretch, n) if n < s["h"].shape[0] else upsample(s["h"] * stretch, n)
        alb = np.maximum(resize_periodic(s["alb"], n) if n < s["h"].shape[0] else upsample(s["alb"], n), 1e-3)
        r = np.clip(resize_periodic(s["rough"], n) if n < s["h"].shape[0] else upsample(s["rough"], n), 0, 1)
        self.mean = s["alb"].mean((0, 1))
        l, info = delight(alb, h, tpx, keep)
        l = l - gauss(l, hp_m / tpx / 5.3 * 2)
        y = l @ LUM
        c = l - y[..., None]
        k = 1.0 if contrast is None else contrast / max(y.std(), 1e-4)
        l = soft(y * k, 0.95, 0.6)[..., None] + c * chroma
        r = r - gauss(r, hp_m / tpx / 5.3 * 2) if rough is None else (r - r.mean()) * rough
        p, q = slopes(h, tpx)
        hh = h - gauss(h, 0.5 / tpx)
        self.full = np.concatenate([(p * slope)[..., None], (q * slope)[..., None], l, r[..., None]], -1).astype(F)
        self.crack = np.clip(-hh / (np.abs(hh).mean() * 2.5), 0, 1).astype(F)
        self.use = np.zeros((n // Q, n // Q), F)
        self.info = info
        self.vflip = vflip
        ft = np.concatenate([np.tanh(self.full[..., :2] * 0.8), l @ LUM[:, None] * 1.4, self.crack[..., None]], -1)
        self.low = block_mean(ft, Q)
        self.idx = np.arange(self.use.size).reshape(self.use.shape)

    def variants(self, rot):
        """Rotated and mirrored copies: list of (full, low, mirrored, index image into the usage map)."""
        out = [(self.full, self.low, self.idx)]
        for k in range(1, 4) if rot else ():
            f = np.rot90(self.full, k).copy()
            p, q = f[..., 0].copy(), f[..., 1].copy()
            for _ in range(k):  # rot90 is counter-clockwise in the image: x' = -y ... rotate the gradient the same way
                p, q = -q, p
            f[..., 0], f[..., 1] = p, q
            l = np.rot90(self.low, k).copy()
            lp, lq = l[..., 0].copy(), l[..., 1].copy()
            for _ in range(k):
                lp, lq = -lq, lp
            l[..., 0], l[..., 1] = lp, lq
            out.append((f, l, np.rot90(self.idx, k).copy()))
        m = []
        for f, l, k in out:
            f2, l2 = f[:, ::-1].copy(), l[:, ::-1].copy()
            f2[..., 0] *= -1
            l2[..., 0] *= -1
            m.append((f2, l2, True, k[:, ::-1].copy()))
        return [(f, l, False, k) for f, l, k in out] + m


def upsample(a, n):
    """Periodic bilinear-in-frequency enlargement."""
    return resize_periodic(a, n)


def soft(x, limit, knee):
    """Identity for |x| < knee*limit, smoothly saturating at +-limit."""
    a = np.abs(x)
    k = limit * knee
    return np.where(a <= k, x, np.sign(x) * (k + (limit - k) * np.tanh((a - k) / (limit - k)))).astype(F)


def _win(arr, y, x, n, m):
    r = np.arange(y, y + n) % arr.shape[0]
    c = np.arange(x, x + m) % arr.shape[1]
    return arr[r[:, None], c[None]]


def _put(arr, y, x, v):
    r = np.arange(y, y + v.shape[0]) % arr.shape[0]
    c = np.arange(x, x + v.shape[1]) % arr.shape[1]
    arr[r[:, None], c[None]] = v


def _cut(old, new, filled, core):
    """Boolean mask at low resolution, True = take the new patch."""
    import maxflow
    n, m = filled.shape
    w = np.array([1.0, 1.0, 1.0, 0.5], F)
    d = np.sqrt((((old - new) * w) ** 2).sum(-1)) + 0.01
    d *= 1 - 0.75 * np.minimum(old[..., 3], new[..., 3])  # seams like to run through cracks and gaps
    med = np.median(d[filled]) if filled.any() else 1.0
    d = np.where(filled, (d / med) ** 2.5 + 0.03, 0)      # strong contrast: a detour along a good path beats a straight cut
    g = maxflow.Graph[float](n * m, 4 * n * m)
    ids = g.add_grid_nodes((n, m))
    wx = np.zeros((n, m))
    wy = np.zeros((n, m))
    wx[:, :-1] = d[:, :-1] + d[:, 1:]
    wy[:-1] = d[:-1] + d[1:]
    g.add_grid_edges(ids, wx, structure=np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]]), symmetric=True)
    g.add_grid_edges(ids, wy, structure=np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]]), symmetric=True)
    border = np.zeros((n, m), bool)
    border[[0, -1]] = True
    border[:, [0, -1]] = True
    keep_old = border & filled
    take_new = (~filled) | core
    g.add_grid_tedges(ids, np.where(keep_old, 1e9, 0), np.where(take_new & ~keep_old, 1e9, 0))
    flow = g.maxflow()
    seg = g.get_grid_segments(ids)  # True = sink side = new
    return seg, flow


def quilt(sources, n, patch, seed=1, cands=70, refine=24, rot=False, reuse=0.35, log=None, hflip=True, strata=None):
    """sources: list of Source. n: canvas texels. patch: (h, w) texels of a patch. Returns full canvas (n, n, 6).
    strata: optional list of (source index, thickness fraction) from top to bottom. A patch only draws from the bed its
    centre lies in, so unlike rocks meet along bedding planes and never along a vertical line."""
    rng = np.random.default_rng(seed)
    ph, pw = [int(round(v / Q)) * Q for v in patch]
    C = sources[0].full.shape[-1]
    full = np.zeros((n, n, C), F)
    low = np.zeros((n // Q, n // Q, 4), F)
    filled = np.zeros((n // Q, n // Q), bool)
    seam = np.zeros((n // Q, n // Q), F)
    var = [s.variants(rot) for s in sources]
    if not hflip:
        var = [[v for v in vs if not v[2]] for vs in var]
    w = np.array([s.weight for s in sources], float)
    w /= w.sum()
    hq, wq = ph // Q, pw // Q
    yy, xx = np.mgrid[0:hq, 0:wq]
    rad = np.hypot((yy - hq / 2 + 0.5) / hq, (xx - wq / 2 + 0.5) / wq)
    core = rad < 0.16
    count = {s.name: 0 for s in sources}
    edges = np.cumsum([t for _, t in strata]) / sum(t for _, t in strata) if strata else None

    def place(y, x, first):
        """y, x in low-res units."""
        o = _win(low, y, x, hq, wq)
        fm = _win(filled, y, x, hq, wq)
        # candidates are ranked on every third low-res texel, the seam itself is solved on all of them
        ry, rx = np.arange(0, hq, 3), np.arange(0, wq, 3)
        os_, fs = o[ry[:, None], rx[None]], fm[ry[:, None], rx[None]]
        fsum = max(fs.sum(), 1)
        best = None
        bed = None
        if strata is not None:
            f = ((y + hq / 2) % (n // Q)) / (n // Q)
            bed = strata[min(int(np.searchsorted(edges, f, side="right")), len(strata) - 1)][0]
        for _ in range(cands):
            i = rng.choice(len(sources), p=w) if bed is None else bed
            v = var[i][rng.integers(len(var[i]))]
            lo = v[1]
            sy, sx = rng.integers(lo.shape[0]), rng.integers(lo.shape[1])
            iy, ix = ((ry + sy) % lo.shape[0])[:, None], ((rx + sx) % lo.shape[1])[None]
            c = lo[iy, ix]
            e = (((os_ - c) ** 2).sum(-1) * fs).sum() / fsum
            u = sources[i].use.ravel()[v[3][iy[::2], ix[:, ::2]]].mean()
            e = e + reuse * u + rng.random() * 0.02
            if best is None or e < best[0]:
                best = (e, i, v, sy, sx)
        e, i, v, sy, sx = best
        c = _win(v[1], sy, sx, hq, wq)
        m, flow = _cut(o, c, fm, core if not first else np.zeros_like(core))
        if fm.all() and m.mean() < 0.02:
            return
        _put(low, y, x, np.where(m[..., None], c, o))
        # upsampled, slightly feathered mask
        a = np.kron(m.astype(F), np.ones((Q, Q), F))
        pad = 8
        a = np.pad(a, pad, mode="edge")
        a = gauss_np(a, 2.2)[pad:-pad, pad:-pad]
        fo = _win(full, y * Q, x * Q, ph, pw)
        fn = _win(v[0], sy * Q, sx * Q, ph, pw)
        nf = np.kron(~fm, np.ones((Q, Q), bool))
        a = np.where(nf, 1.0, a)[..., None].astype(F)
        _put(full, y * Q, x * Q, fo * (1 - a) + fn * a)
        s = _win(seam, y, x, hq, wq)
        s = np.where(m, 0, s)
        ed = np.zeros_like(m)
        ed[:, 1:] |= m[:, 1:] != m[:, :-1]
        ed[1:] |= m[1:] != m[:-1]
        d = np.sqrt(((o - c) ** 2).sum(-1))
        s = np.where(ed & fm, d, s)
        _put(seam, y, x, s.astype(F))
        _put(filled, y, x, np.ones_like(fm))
        np.add.at(sources[i].use.ravel(), _win(v[3], sy, sx, hq, wq)[m], 1.0)
        count[sources[i].name] += int(m.sum())

    # fill: jittered rows, half-step overlap
    step_y, step_x = int(hq * 0.62), int(wq * 0.62)
    ny, nx = int(np.ceil(n / Q / step_y)), int(np.ceil(n / Q / step_x))
    for j in range(ny):
        for i in range(nx):
            y = int(j * n / Q / ny + rng.integers(-hq // 12, hq // 12 + 1))
            x = int((i + 0.5 * (j % 2)) * n / Q / nx + rng.integers(-wq // 12, wq // 12 + 1))
            place(y % (n // Q), x % (n // Q), True)
    while not filled.all():
        y, x = np.argwhere(~filled)[0]
        place(int(y) - hq // 2, int(x) - wq // 2, True)
    # refine: put new patches over the worst seams
    for _ in range(refine):
        e = gauss(seam ** 2, min(hq, wq) / 5)
        y, x = np.unravel_index(np.argmax(e + rng.random(e.shape) * e.max() * 0.15), e.shape)
        place(int(y) - hq // 2, int(x) - wq // 2, False)
    if log is not None:
        t = sum(count.values())
        log.append("quilt mix: " + ", ".join(f"{k} {v/t:.0%}" for k, v in count.items()) + f"; mean seam cost {seam[seam>0].mean():.3f}")
    return full


def gauss_np(a, s):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, s, mode="nearest")


def equalise(full, px, scale_m, strength=0.6, amount=(0.55, 1.6)):
    """Even out how busy the relief and the albedo are, so that no single spot becomes a repeating landmark."""
    s = scale_m / px
    for ch in ((0, 1), (2, 3, 4)):
        e = np.sqrt(gauss(sum(full[..., c] ** 2 for c in ch), s))
        k = np.clip((np.median(e) / np.maximum(e, 1e-5)) ** strength, *amount)
        for c in ch:
            full[..., c] *= k
    return full


def tame_holes(h, px, scale_m=0.6, limit=2.2):
    """Compress hollows that are much deeper than the rest of the tile. One black slot is what gives a repeat away."""
    lo = gauss(h, scale_m / px)
    d = h - lo
    s = limit * d.std()
    return lo + np.where(d < 0, soft(d, s, 0.55), d)


def finish_canvas(full, px, max_wave_m=None, limit=None):
    """Integrate the slopes, optionally removing wavelengths longer than max_wave_m. Returns h, log ratio, rough.
    limit: soft limit of the height in standard deviations, which tames single deep holes."""
    h = integrate(full[..., 0], full[..., 1], px)
    if max_wave_m:
        h = h - gauss(h, max_wave_m / px / 5.3)
    if limit:
        h = soft(h, limit * h.std(), 0.5)
    return h, full[..., 2:5], full[..., 5]
