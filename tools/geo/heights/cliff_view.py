"""Look at a cliff field the way the game uses it: mix(raster, field, mask), zero surface, lit by the default sun.

usage: python -I cliff_view.py <raw_heights_dir> <zone[,zone]> <out.png> <view> [<view> ...] [size=960x600] [cols=2] [fill=1] [cell=1] [raster=1]
view = x,y,z:x,y,z:fov   (camera : look-at point : vertical field of view)
fill=1 tints rock that was filled in, raster=1 puts the old height raster next to every view
"""
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_common as C  # noqa: E402
import cliff_field as F  # noqa: E402

SUN = np.array([np.sin(np.radians(128)) * np.cos(np.radians(36)), np.sin(np.radians(36)), -np.cos(np.radians(128)) * np.cos(np.radians(36))])


def full_mask(raw, zones):
    """Masks of several zones on the whole L0 grid."""
    m = np.zeros((C.N, C.N), np.uint8)
    for z in zones:
        a, w = F.load_mask(raw, z)
        s = m[w[2] - C.Z0:w[3] - C.Z0, w[0] - C.X0:w[1] - C.X0]
        np.maximum(s, a, out=s)
    return m


def load(raw, zone, tag=""):
    """Field of a zone, with structure in the filled parts when cliff_fill.py has run."""
    f = raw / "cliffs" / f"field_{zone}{tag}_s.npz"
    if not f.exists():
        f = raw / "cliffs" / f"field_{zone}{tag}.npz"
    with np.load(f) as q:
        return q["ijk"].astype(np.int64), q["d"], q["fill"]


def composite(raw, zones, cell=1.0, box=None, parts=None):
    """Bricks of mix(raster, field, mask). Returns ijk, values, fill."""
    H = C.raster(raw)
    tag = "" if cell == 1 else f"_{float(cell)}"
    if parts is None:
        ijk, d, fill = [], [], []
        for z in zones:
            q, v, w = load(raw, z, tag)
            if box is not None:
                p = q * C.BRICK * cell
                k = (p[:, 0] > box[0]) & (p[:, 0] < box[1]) & (p[:, 2] > box[2]) & (p[:, 2] < box[3])
                q, v, w = q[k], v[k], w[k]
            ijk.append(q), d.append(v), fill.append(w)
        parts = np.concatenate(ijk), np.concatenate(d), np.concatenate(fill)
    ijk, d, fill = parts
    key, first = np.unique(C.pack(*ijk.T), return_index=True)
    ijk, d, fill = ijk[first], np.rint(np.clip(d[first] / 3, -1, 1) * 127).astype(np.float32) * 3 / 127, fill[first]
    m = full_mask(raw, zones).astype(np.float32) / 255
    L = np.arange(5)
    x = ((ijk[:, 0, None] * 4 + np.tile(L, 25)) * cell).ravel().astype(np.float64)
    y = ((ijk[:, 1, None] * 4 + np.tile(np.repeat(L, 5), 5)) * cell).ravel().astype(np.float64)
    z = ((ijk[:, 2, None] * 4 + np.repeat(L, 25)) * cell).ravel().astype(np.float64)
    w = C.bilinear(m, x, z)
    b = np.flatnonzero(w < 1)
    v = d.ravel().copy()
    v[b] = np.clip(F.raster_field(H, x[b], y[b], z[b]), -3, 3) * (1 - w[b]) + v[b] * w[b]
    return ijk, v.reshape(-1, 5, 5, 5), fill, m


def raster_mesh(H, m, box, all_=False):
    """Triangles of the height raster, without the part that the field replaces completely."""
    x0, x1, z0, z1 = (int(v) for v in box)
    h = C.window(H, x0, x1, z0, z1)
    n, k = h.shape
    zz, xx = np.mgrid[z0:z1, x0:x1]
    v = np.c_[(xx + .5).ravel(), h.ravel(), (zz + .5).ravel()].astype(np.float32)
    i = (np.arange(n - 1)[:, None] * k + np.arange(k - 1)).ravel()
    t = np.r_[np.c_[i, i + k, i + 1], np.c_[i + 1, i + k, i + k + 1]].astype(np.uint32)
    if not all_:
        s = (C.window(m, x0, x1, z0, z1) > 0).ravel()
        t = t[~s[t].all(1)]
    return v, t


def normals(v, t):
    n = np.zeros(v.shape, np.float64)
    c = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for a in range(3):
        np.add.at(n, t[:, a], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


class Scene:
    def __init__(self, parts):
        """parts: list of (vertices, triangles, colour per vertex or None)."""
        self.sc = o3d.t.geometry.RaycastingScene(nthreads=3)
        self.p = []
        for v, t, c in parts:
            self.sc.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(t.astype(np.uint32)))
            self.p.append((normals(v, t), t, c))

    def cast(self, o, d):
        return self.sc.cast_rays(o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)), nthreads=3)

    def view(self, cam, look, fov, W, H, sun=SUN):
        f = look - cam
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1, 0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        ty = np.tan(np.radians(fov) / 2)
        px, py = np.meshgrid((2 * (np.arange(W) + .5) / W - 1) * ty * W / H, (1 - 2 * (np.arange(H) + .5) / H) * ty)
        D = f + px[..., None] * r + py[..., None] * u
        D /= np.linalg.norm(D, axis=2, keepdims=True)
        q = self.cast(np.broadcast_to(cam, D.shape), D)
        th, g, pr, uv = q["t_hit"].numpy(), q["geometry_ids"].numpy(), q["primitive_ids"].numpy(), q["primitive_uvs"].numpy()
        hit = np.isfinite(th)
        N, A = np.zeros(D.shape), np.ones(D.shape) * np.array([.50, .47, .42])
        back = np.zeros(hit.shape, bool)
        for k, (nn, t, c) in enumerate(self.p):
            s = hit & (g == k)
            if not s.any():
                continue
            tt = t[pr[s]].astype(np.int64)
            a, b = uv[s][:, :1], uv[s][:, 1:]
            N[s] = nn[tt[:, 0]] * (1 - a - b) + nn[tt[:, 1]] * a + nn[tt[:, 2]] * b
            if c is not None:
                A[s] = c[tt[:, 0]] * (1 - a - b) + c[tt[:, 1]] * a + c[tt[:, 2]] * b
        N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
        flip = (N * D).sum(2) > 0.05
        back = hit & flip
        N[flip] *= -1
        P = cam + D * np.where(hit, th, 0)[..., None]
        lit = np.clip((N * sun).sum(2), 0, 1) * ~np.isfinite(self.cast(P + N * .25, np.broadcast_to(sun, D.shape))["t_hit"].numpy())
        rng = np.random.default_rng(0)
        ao = np.zeros(hit.shape)
        for _ in range(10):
            e = rng.normal(size=D.shape)
            e = e / np.linalg.norm(e, axis=2, keepdims=True) + N
            e /= np.linalg.norm(e, axis=2, keepdims=True)
            w = self.cast(P + N * .25, e)["t_hit"].numpy()
            ao += np.clip(w / 60, 0, 1) * (.35 + .65 * np.clip(e[..., 1] + .35, 0, 1))
        ao /= 10
        c = A * (lit[..., None] * 1.55 * np.array([1, .95, .86]) + ao[..., None] * .55 * np.array([.82, .93, 1.15]))
        c[~hit] = np.array([.42, .58, .85])
        im = (np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        return im, th, back


def main():
    raw, zones, out = Path(sys.argv[1]).resolve(), sys.argv[2].split(","), sys.argv[3]
    opt = dict(a.split("=") for a in sys.argv[4:] if "=" in a)
    views = [a for a in sys.argv[4:] if "=" not in a]
    W, Hh = (int(v) for v in opt.get("size", "960x600").split("x"))
    t0 = time.time()
    cams = []
    for v in views:
        a, b, f = v.split(":")
        cams.append((np.array([float(q) for q in a.split(",")]), np.array([float(q) for q in b.split(",")]), float(f)))
    c = np.array([q for a, b, _ in cams for q in (a, b)])
    far = float(opt.get("far", 700))
    box = [max(c[:, 0].min() - far, C.X0 + 4), min(c[:, 0].max() + far, C.X0 + C.N - 4), max(c[:, 2].min() - far, C.Z0 + 4), min(c[:, 2].max() + far, C.Z0 + C.N - 4)]
    H = C.raster(raw)
    ijk, val, fill, m = composite(raw, zones, float(opt.get("cell", 1)), box)
    v, t, src = C.surface(ijk, val, float(opt.get("cell", 1)))
    col = None
    if opt.get("fill"):
        k = (fill[src] / 255.0)[:, None]
        col = np.array([.50, .47, .42]) * (1 - k) + np.array([.75, .25, .12]) * k
    rv, rt = raster_mesh(H, m, box)
    sc = Scene([(v, t, col), (rv, rt, None)])
    old = Scene([(*raster_mesh(H, m, box, True), None)]) if opt.get("raster") else None
    ims = []
    for (cam, look, fov), name in zip(cams, views):
        for s in ([old] if old else []) + [sc]:
            im, th, back = s.view(cam, look, fov, W, Hh)
            im = Image.fromarray(im)
            ImageDraw.Draw(im).text((6, 6), f"{name}  nearest {np.nanmin(np.where(np.isfinite(th), th, np.nan)):.0f} m, seen from behind {100 * back.mean():.2f} %", fill="white")
            ims.append(im)
    cols = int(opt.get("cols", 2))
    rows = (len(ims) + cols - 1) // cols
    o = Image.new("RGB", (cols * (W + 4) - 4, rows * (Hh + 4) - 4), "white")
    for i, im in enumerate(ims):
        o.paste(im, ((i % cols) * (W + 4), (i // cols) * (Hh + 4)))
    o.save(out)
    print(out, o.size, f"{len(t)} triangles from {len(ijk)} bricks, {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
