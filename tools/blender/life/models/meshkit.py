"""Small mesh toolbox for the life models: parts with colours, materials and bone weights, primitives, smoothing, levels of
detail, occlusion, and saving in the layout that pack.py reads. Game coordinates: -Z forward, +Y up, +X right, metres."""
import json

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

# Surface numbers, see fs() in src/render/life/solid.wgsl.
PLAIN, CLOTH, SKIN, HAIR, PLASTIC, PAINT, GLASS, METAL, COAT, FEATHER, RUBBER, SHADE = range(12)


class Part:
    """Triangles with per-vertex colour (linear 0..1), tint slot (0 none, 1..4), surface, pattern, parameter and weights."""

    def __init__(self, p, f, color=(1, 1, 1), slot=0, surface=PLAIN, pattern=0, param=0, w=None, bone=None, nb=1, n=None, crease=None):
        self.p = np.asarray(p, float); f = np.asarray(f, np.int64)
        if f.shape[1] == 4:
            tri = f[:, 3] < 0
            f = np.concatenate([f[:, [0, 1, 2]], f[~tri][:, [0, 2, 3]]])
        self.f = f
        k = len(self.p)
        self.c = np.ones((k, 4)); self.c[:, :3] = np.broadcast_to(np.asarray(color, float), (k, 3))
        self.m = np.zeros((k, 4), np.uint8)
        for i, a in enumerate((slot, surface, pattern, param)): self.m[:, i] = a
        if w is None:
            w = np.zeros((k, nb)); w[:, 0 if bone is None else bone] = 1
        self.w = np.asarray(w, float)
        self.n = n if n is not None else normals(self.p, self.f)
        if crease is not None: self.split(crease)

    def split(self, deg):
        """Hard edges where faces meet at more than `deg`."""
        fn = face_normals(self.p, self.f); area = np.linalg.norm(np.cross(self.p[self.f[:, 1]] - self.p[self.f[:, 0]], self.p[self.f[:, 2]] - self.p[self.f[:, 0]]), axis=1)
        k = len(self.p); lim = np.cos(np.radians(deg))
        corner_v = self.f.ravel(); corner_f = np.repeat(np.arange(len(self.f)), 3)
        order = np.argsort(corner_v, kind='stable'); start = np.searchsorted(corner_v[order], np.arange(k + 1))
        P, N, src, F = [], [], [], np.empty(len(corner_v), np.int64); at = 0
        for v in range(k):
            c = order[start[v]:start[v + 1]]
            if not len(c): continue
            fs = corner_f[c]; groups = []
            for ci, fi in zip(c, fs):
                for g in groups:
                    if fn[fi] @ g[0] > lim * np.linalg.norm(g[0]): g[0] += fn[fi] * area[fi]; g[1].append(ci); break
                else: groups.append([fn[fi] * area[fi], [ci]])
            for g in groups:
                F[g[1]] = at; src.append(v); N.append(g[0] / max(np.linalg.norm(g[0]), 1e-12)); at += 1
        src = np.array(src)
        self.p, self.c, self.m, self.w = self.p[src], self.c[src], self.m[src], self.w[src]
        self.n = np.array(N); self.f = F.reshape(-1, 3)
        return self

    def move(self, R=np.eye(3), t=(0, 0, 0)):
        self.p = self.p @ np.asarray(R).T + np.asarray(t); self.n = self.n @ np.asarray(R).T
        return self

    def mirror(self):
        q = Part.__new__(Part)
        q.p = self.p * (-1, 1, 1); q.n = self.n * (-1, 1, 1); q.f = self.f[:, ::-1].copy(); q.c = self.c.copy(); q.m = self.m.copy(); q.w = self.w.copy()
        return q


def join(parts):
    out = Part.__new__(Part); base = 0; F = []
    for q in parts: F.append(q.f + base); base += len(q.p)
    out.f = np.concatenate(F)
    for k in 'pncmw': setattr(out, k, np.concatenate([getattr(q, k) for q in parts]))
    return out


def face_normals(p, f):
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def normals(p, f):
    n = np.zeros_like(p); fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def edges(f):
    if f.shape[1] == 4:
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], np.where(f[:, 3:4] >= 0, f[:, [2, 3]], f[:, [2, 0]]), np.where(f[:, 3:4] >= 0, f[:, [3, 0]], f[:, [2, 0]])])
    else: e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def smooth(p, e, amount, rounds, keep=None):
    """Laplacian smoothing; `amount` per vertex 0..1."""
    n = len(p); A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1); a = np.broadcast_to(amount, n)[:, None]
    for _ in range(rounds): p = p + a * ((A @ p) / d[:, None] - p)
    return p


# Primitives -------------------------------------------------------------------------------------------------------------

def loft(rings, cap=True, close=True):
    """Quads between rings of equal length: array (rings, points, 3). Ends are closed with a fan. Rings run counter-clockwise
    seen from the end they start at... the winding is fixed afterwards by orient()."""
    R = np.asarray(rings, float); a, b = R.shape[:2]
    p = R.reshape(-1, 3); q = []
    nb = b if close else b - 1
    for i in range(a - 1):
        j = np.arange(nb); k = (j + 1) % b
        q.append(np.stack([i * b + j, i * b + k, (i + 1) * b + k, (i + 1) * b + j], 1))
    f = np.concatenate(q); f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    if cap:
        c0, c1 = len(p), len(p) + 1
        p = np.concatenate([p, R[0].mean(0)[None], R[-1].mean(0)[None]])
        j = np.arange(b); k = (j + 1) % b
        f = np.concatenate([f, np.stack([np.full(b, c0), k, j], 1), np.stack([np.full(b, c1), (a - 1) * b + j, (a - 1) * b + k], 1)])
    return p, orient(p, f)


def orient(p, f):
    """Flips everything when the enclosed volume comes out negative."""
    v = np.einsum('ij,ij->', p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]]))
    return f if v > 0 else f[:, ::-1].copy()


def superring(center, ax, ay, rx, ry, n, power=2.0, flat=0.0):
    """Rounded cross-section. power 2 is an ellipse, 4 a rounded box. flat 0..1 flattens the lower half."""
    t = np.arange(n) / n * 2 * np.pi
    c, s = np.cos(t), np.sin(t)
    x = np.sign(c) * np.abs(c) ** (2 / power) * rx; y = np.sign(s) * np.abs(s) ** (2 / power) * ry
    y = np.where(y < 0, y * (1 - flat), y)
    return np.asarray(center) + x[:, None] * np.asarray(ax) + y[:, None] * np.asarray(ay)


def tube(path, radius, n=6, cap=True):
    """Round bar along a path, radius per point or constant."""
    P = np.asarray(path, float); r = np.broadcast_to(radius, len(P))
    t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    ref = np.array([0, 1, 0.0]) if abs(t[0][1]) < 0.9 else np.array([1, 0, 0.0])
    R = []
    for q, d, k in zip(P, t, r):
        a = np.cross(d, ref); a /= np.linalg.norm(a); b = np.cross(d, a); ref = np.cross(a, d)
        R.append(superring(q, a, b, k, k, n))
    return loft(R, cap)


def ellipsoid(center, radii, nu=16, nv=10, R=np.eye(3)):
    v = np.linspace(0, np.pi, nv + 1)[1:-1]; u = np.arange(nu) / nu * 2 * np.pi
    g = np.stack([np.outer(np.sin(v), np.cos(u)), np.outer(np.cos(v), np.ones(nu)), np.outer(np.sin(v), np.sin(u))], -1)
    p, f = loft(g); p[-2] = (0, 1, 0); p[-1] = (0, -1, 0)
    return (p * np.asarray(radii)) @ np.asarray(R).T + np.asarray(center), f


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    p = np.array([[(lo, hi)[(i >> k) & 1][k] for k in range(3)] for i in range(8)])
    f = np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])
    f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    return p, orient(p - p.mean(0), f)


# Occlusion --------------------------------------------------------------------------------------------------------------

def occlusion(solid, p, n, cell=0.015, reach=0.35, floor=None, strength=1.0):
    """Openness 0..1 of points from a voxel distance field of `solid` (p, f)."""
    sp, sf = solid
    lo = sp.min(0) - 0.4; hi = sp.max(0) + 0.4
    if floor is not None: lo[1] = min(lo[1], floor)
    dim = np.ceil((hi - lo) / cell).astype(int)
    grid = np.zeros(dim, bool)
    # Sample the surface densely, then fill the inside.
    a, b, c = sp[sf[:, 0]], sp[sf[:, 1]], sp[sf[:, 2]]
    size = np.maximum(np.linalg.norm(b - a, axis=1), np.maximum(np.linalg.norm(c - a, axis=1), np.linalg.norm(c - b, axis=1)))
    k = np.clip(np.ceil(size / cell * 1.3).astype(int), 1, 400)
    for m in np.unique(k):
        s = k == m; u, v = np.meshgrid(np.arange(m + 1), np.arange(m + 1)); ok = u + v <= m; u, v = u[ok] / m, v[ok] / m
        q = a[s][:, None] * (1 - u - v)[None, :, None] + b[s][:, None] * u[None, :, None] + c[s][:, None] * v[None, :, None]
        i = ((q.reshape(-1, 3) - lo) / cell).astype(int); grid[i[:, 0], i[:, 1], i[:, 2]] = True
    from scipy.ndimage import binary_fill_holes
    grid = binary_fill_holes(grid)
    if floor is not None: grid[:, :max(int((floor - lo[1]) / cell), 0) + 1] = True
    d = distance_transform_edt(~grid) * cell
    occ = np.zeros(len(p)); tot = 0.0
    for i, h in enumerate((0.03, 0.07, 0.13, 0.22, reach)):
        q = ((p + n * h - lo) / cell - 0.5).T
        s = map_coordinates(d, q, order=1, mode='nearest'); w = 0.72 ** i
        occ += w * np.clip((h - s) / h, 0, 1); tot += w
    return np.clip(1 - strength * 1.05 * occ / tot, 0.12, 1)


# Levels of detail and output --------------------------------------------------------------------------------------------

def simplify(q, target, border=False):
    """Quadric decimation; colours, materials and weights come from the nearest original surface vertex."""
    import pyfqmr
    if len(q.f) <= target: return q
    # Weld first, so that hard edges and colour seams do not tear.
    key = np.round(q.p * 1e5).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[q.f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    s = pyfqmr.Simplify(); s.setMesh(q.p[first], f)
    s.simplify_mesh(target_count=int(target), aggressiveness=5, preserve_border=border, verbose=False)
    v, f, _ = s.getMesh(); v = np.asarray(v, float); f = np.asarray(f, np.int64)
    # Attributes per face corner from the nearest original face of the same orientation.
    fc = q.p[q.f].mean(1); fn = face_normals(q.p, q.f); tree = cKDTree(np.c_[fc, fn * 0.03])
    nn = face_normals(v, f); cc = v[f].mean(1)
    src = tree.query(np.c_[cc, nn * 0.03])[1]
    mat = q.m[q.f[src, 0]]
    # Split vertices where materials change.
    code = mat.astype(np.int64) @ np.array([1, 256, 65536, 1 << 24]); _, code = np.unique(code, return_inverse=True)
    corner = np.stack([f.ravel(), np.repeat(code.ravel(), 3)], 1); u, inv = np.unique(corner, axis=0, return_inverse=True)
    out = Part.__new__(Part); out.p = v[u[:, 0]]; out.f = inv.reshape(-1, 3)
    out.m = np.zeros((len(u), 4), np.uint8); out.m[inv.ravel()] = np.repeat(mat, 3, axis=0)
    vt = cKDTree(q.p); d, i = vt.query(out.p, k=6)
    ok = (q.m[i] == out.m[:, None]).all(2); wt = np.where(ok, 1 / (d + 1e-4), 1e-9); wt /= wt.sum(1, keepdims=True)
    out.c = (q.c[i] * wt[..., None]).sum(1); out.w = (q.w[i] * wt[..., None]).sum(1)
    out.n = normals(v, f)[u[:, 0]]
    return out


def four(w):
    """The four strongest bones, normalised."""
    if w.shape[1] < 4: w = np.pad(w, ((0, 0), (0, 4 - w.shape[1])))
    j = np.argsort(-w, axis=1)[:, :4]; x = np.take_along_axis(w, j, 1); x[x < 0.02] = 0
    return j.astype(np.uint8), x / np.maximum(x.sum(1, keepdims=True), 1e-9)


def save(path, lods, clips=None, extra=None, rest=None):
    """clips: {name: (fps, q (frames, bones, 4), t (frames, bones, 3))}. Loops repeat their first frame at the end.
    rest: joint of every bone in the bind pose, the point around which poses are blended."""
    out = dict(lods=len(lods))
    for i, q in enumerate(lods):
        out[f'p{i}'] = q.p.astype(np.float32); out[f'n{i}'] = q.n.astype(np.float32); out[f'm{i}'] = q.m; out[f'f{i}'] = q.f.astype(np.uint32)
        c = q.c.copy()
        coat = q.m[:, 1] == COAT
        c[~coat, :3] = np.sqrt(np.clip(c[~coat, :3], 0, 1))                 # gamma 2; the masks of coats stay linear
        out[f'c{i}'] = c.astype(np.float32)
        if clips: out[f'j{i}'], out[f'w{i}'] = four(q.w)
    if clips:
        info, Q, T, at = {}, [], [], 0
        for name, (fps, q, t) in clips.items():
            info[name] = dict(start=at, frames=len(q), fps=fps); Q.append(q); T.append(t); at += len(q)
        out.update(clips=json.dumps(info), q=np.concatenate(Q).astype(np.float32), t=np.concatenate(T).astype(np.float32), rest=np.asarray(rest, np.float32))
        assert out['rest'].shape == (out['q'].shape[1], 3)
    if extra: out['extra'] = json.dumps(extra)
    np.savez_compressed(path, **out)
    print(f"{str(path).split('/')[-1]}: " + ', '.join(f'{len(q.f)} tris / {len(q.p)} verts' for q in lods) + (f", {sum(len(c[1]) for c in clips.values())} frames" if clips else ''))
