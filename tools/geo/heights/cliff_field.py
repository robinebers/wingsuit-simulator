"""Block surfaces -> one signed distance field on the 1 m lattice, in bricks of 4 cells.

At every lattice point the distances to the surfaces of up to four overlapping blocks are mixed, so there are no block
seams. In the overlap band the field turns into the height raster. Bricks are kept where the surface is near or where
the raster is wrong about inside and outside.

usage: python -I cliff_field.py <raw_heights_dir> <zone name> [workers] [cell]
writes <raw>/cliffs/field_<name>.npz: ijk (brick corners in bricks), d [n,5,5,5] (z,y,x, metres), fill (u8), all bricks
within 3 m of the surface. cliff_fill.py adds structure, cliff_pack.py selects what is published.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_common as C  # noqa: E402
from cliff_common import nb  # noqa: E402

RANGE, NEAR = 3.0, 1.5


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def load_mask(raw, zone):
    with np.load(raw / "cliffs" / f"zone_{zone}.npz") as f:
        return f["mask"], f["window"]


@nb.njit(cache=True)
def raster_field(h, x, y, z):
    """Signed distance to the raster surface, good to about 3 m. A curtain ends at its lip: above it the distance is at least
    the gap to the highest ground within 3 m, below its foot the gap to the lowest."""
    out = np.empty(x.size, np.float32)
    n, m = h.shape
    for q in range(x.size):
        u, v = x[q] - C.X0 - 0.5, z[q] - C.Z0 - 0.5
        i, j = int(np.floor(u)), int(np.floor(v))
        a, b = u - i, v - j
        i, j = min(max(i, 1), m - 3), min(max(j, 1), n - 3)
        g = (h[j, i] * (1 - a) + h[j, i + 1] * a) * (1 - b) + (h[j + 1, i] * (1 - a) + h[j + 1, i + 1] * a) * b
        sx = (h[j, i + 2] + h[j + 1, i + 2] - h[j, i - 1] - h[j + 1, i - 1]) / 6
        sz = (h[j + 2, i] + h[j + 2, i + 1] - h[j - 1, i] - h[j - 1, i + 1]) / 6
        e = (y[q] - g) / np.sqrt(1 + sx * sx + sz * sz)
        if abs(e) < 3 and sx * sx + sz * sz > 1:
            up, dn = -1e9, 1e9
            for jj in range(max(j - 2, 0), min(j + 4, n)):
                for ii in range(max(i - 2, 0), min(i + 4, m)):
                    up, dn = max(up, h[jj, ii]), min(dn, h[jj, ii])
            if y[q] > up:
                e = max(e, min(y[q] - up, 3.0))
            elif y[q] < dn:
                e = min(e, -min(dn - y[q], 3.0))
        out[q] = e
    return out


def one_side(key, D):
    """A distance changes by at most 1 m per metre, so connected samples far from the surface lie on the same side of it.
    The nearest surface point can be a sharp edge whose normal says nothing about the side; the majority of the patch does."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    far = np.flatnonzero(np.abs(D) >= 1.2)
    k = key[far]
    a, b = [], []
    for step in (1, 1 << 16, 1 << 32):
        p = np.searchsorted(k, k + step)
        ok = p < k.size
        ok[ok] = k[p[ok]] == k[ok] + step
        a.append(np.flatnonzero(ok))
        b.append(p[ok])
    a, b = np.concatenate(a), np.concatenate(b)
    n, lab = connected_components(coo_matrix((np.ones(a.size, np.int8), (a, b)), shape=(k.size, k.size)), directed=False)
    side = np.bincount(lab, np.sign(D[far]), n) >= 0
    out = D.copy()
    out[far] = np.where(side[lab], np.abs(D[far]), -np.abs(D[far]))
    return out


def tile(raw, zone, i, k, cell):
    """All bricks whose corner lies in block (i, k)."""
    import open3d as o3d
    from scipy.spatial import cKDTree
    t = time.time()
    mask, w = load_mask(raw, zone)
    H = C.raster(raw)
    B = C.BRICK * cell
    x0, z0 = i * C.BLOCK, k * C.BLOCK
    pad = 8
    # mask with a border around this tile
    m = np.zeros((C.BLOCK + 2 * pad, C.BLOCK + 2 * pad), np.uint8)
    a, b, c, d = x0 - pad, x0 + C.BLOCK + pad, z0 - pad, z0 + C.BLOCK + pad
    e0, e1, f0, f1 = max(a, w[0]), min(b, w[1]), max(c, w[2]), min(d, w[3])
    if e0 >= e1 or f0 >= f1:
        return
    m[f0 - c:f1 - c, e0 - a:e1 - a] = mask[f0 - w[2]:f1 - w[2], e0 - w[0]:e1 - w[0]]
    nb_ = int(round(C.BLOCK / B))
    # brick columns that touch the mask (with one metre around, because the renderer interpolates)
    grown = ndimage.maximum_filter(m, 3) > 0
    s = int(round(B)) if B >= 1 else 1
    cols = np.zeros((nb_, nb_), bool)
    for kk in range(nb_):
        for ii in range(nb_):
            u, v = int(np.floor(ii * B)) + pad, int(np.floor(kk * B)) + pad
            cols[kk, ii] = grown[v:v + s + 1, u:u + s + 1].any()
    if not cols.any():
        return
    scenes, near, meas = [], [], []
    for di in (-1, 0, 1):
        for dk in (-1, 0, 1):
            f = raw / "cliffs" / "mesh" / f"{i + di}_{k + dk}.npz"
            if not f.exists():
                continue
            with np.load(f) as q:
                V, T, Nn, P = q["v"], q["t"], q["n"], q["p"]
            cx, cz = (i + di + .5) * C.BLOCK, (k + dk + .5) * C.BLOCK
            g = C.CARE  # samples of a brick can lie this far from the surface
            box = (V[:, 0] > x0 - g) & (V[:, 0] < x0 + C.BLOCK + g) & (V[:, 2] > z0 - g) & (V[:, 2] < z0 + C.BLOCK + g)
            use = box[T].any(1)
            if not use.any():
                continue
            sc = o3d.t.geometry.RaycastingScene(nthreads=1)
            sc.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(T[use].astype(np.uint32)))
            scenes.append((sc, V, T[use], Nn, cx, cz))
            near.append(V[box])
            meas.append(P[(P[:, 0] > x0 - 6) & (P[:, 0] < x0 + C.BLOCK + 6) & (P[:, 2] > z0 - 6) & (P[:, 2] < z0 + C.BLOCK + 6)])
    if not scenes:
        return
    # candidate bricks: everything within RANGE of a vertex
    V = np.concatenate(near)
    keys = []
    far = RANGE + 0.7  # vertices are up to half a metre apart
    for ox in (-far, 0, far):
        for oy in (-far, 0, far):
            for oz in (-far, 0, far):
                q = np.floor((V + np.array([ox, oy, oz], np.float32)) / B).astype(np.int64)
                keys.append(np.unique(C.pack(q[:, 0], q[:, 1], q[:, 2])))
    # In the overlap band the surface moves from the wall to the raster. Take every brick between the two.
    top, low = np.full((nb_, nb_), -1e9), np.full((nb_, nb_), 1e9)
    ci, ck = np.floor((V[:, 0] - x0) / B).astype(int), np.floor((V[:, 2] - z0) / B).astype(int)
    q = (ci >= 0) & (ck >= 0) & (ci < nb_) & (ck < nb_)
    np.maximum.at(top, (ck[q], ci[q]), V[q, 1])
    np.minimum.at(low, (ck[q], ci[q]), V[q, 1])
    hh = C.window(H, a, b, c, d)
    add = []
    for kk in range(nb_):
        for ii in range(nb_):
            if not cols[kk, ii]:
                continue
            u, v = int(np.floor(ii * B)) + pad, int(np.floor(kk * B)) + pad
            if m[v - 1:v + s + 2, u - 1:u + s + 2].min() >= 160:
                continue
            g = hh[v - 6:v + s + 7, u - 6:u + s + 7]
            j0 = int(np.floor(min(g.min(), low[max(kk - 1, 0):kk + 2, max(ii - 1, 0):ii + 2].min()) / B)) - 1
            j1 = int(np.floor(max(g.max(), top[max(kk - 1, 0):kk + 2, max(ii - 1, 0):ii + 2].max()) / B)) + 1
            js = np.arange(j0, j1 + 1)
            add.append(C.pack(np.full(js.size, ii + int(round(x0 / B))), js, np.full(js.size, kk + int(round(z0 / B)))))
    keys = np.unique(np.concatenate(keys + add))
    bi, bj, bk = C.unpack(keys)
    ii, kk = bi - int(round(x0 / B)), bk - int(round(z0 / B))
    ok = (ii >= 0) & (kk >= 0) & (ii < nb_) & (kk < nb_)
    ok[ok] = cols[kk[ok], ii[ok]]
    bi, bj, bk = bi[ok], bj[ok], bk[ok]
    n = bi.size
    # unique lattice points of all candidates
    L = np.arange(5)
    gx = (bi[:, None] * 4 + np.tile(L, 25)[None]).ravel()
    gy = (bj[:, None] * 4 + np.tile(np.repeat(L, 5), 5)[None]).ravel()
    gz = (bk[:, None] * 4 + np.repeat(L, 25)[None]).ravel()
    pk, back = np.unique(C.pack(gx, gy, gz), return_inverse=True)
    lx, ly, lz = C.unpack(pk)
    Q = np.c_[lx, ly, lz].astype(np.float32) * np.float32(cell)
    num, den = np.zeros(len(Q)), np.zeros(len(Q))
    for sc, V, T, Nn, cx, cz in scenes:
        ww = smooth((C.BLOCK / 2 + C.BLEND - np.abs(Q[:, 0] - cx)) / (2 * C.BLEND)) * smooth((C.BLOCK / 2 + C.BLEND - np.abs(Q[:, 2] - cz)) / (2 * C.BLEND))
        g = np.flatnonzero(ww > 1e-4)
        if not g.size:
            continue
        r = sc.compute_closest_points(o3d.core.Tensor(Q[g]), nthreads=1)
        cp, pid, uv = r["points"].numpy(), r["primitive_ids"].numpy(), r["primitive_uvs"].numpy()
        tt = T[pid]
        nn = Nn[tt[:, 0]] * (1 - uv[:, :1] - uv[:, 1:]) + Nn[tt[:, 1]] * uv[:, :1] + Nn[tt[:, 2]] * uv[:, 1:]
        v = Q[g] - cp
        dist = np.linalg.norm(v, axis=1)
        sd = np.where((v * nn).sum(1) < 0, -dist, dist)
        num[g] += ww[g] * np.clip(sd, -RANGE, RANGE)
        den[g] += ww[g]
    D = np.where(den > 1e-6, num / np.maximum(den, 1e-6), RANGE).astype(np.float32)
    D = one_side(pk, D)
    # overlap band: turn into the raster towards the outside
    mm = ndimage.map_coordinates(m.astype(np.float32), [Q[:, 2] - c - .5, Q[:, 0] - a - .5], order=1, mode="nearest") / 255
    band = mm < 0.6
    rf = raster_field(H, Q[band, 0].astype(np.float64), Q[band, 1].astype(np.float64), Q[band, 2].astype(np.float64))
    s_ = smooth(mm[band] / 0.55).astype(np.float32)
    D[band] = np.clip(rf, -RANGE, RANGE) * (1 - s_) + D[band] * s_
    # how far is the nearest measured point, seen along the surface
    M = np.concatenate(meas)
    close = np.flatnonzero(np.abs(D) < 1.0)
    dist = cKDTree(M).query(Q[close], distance_upper_bound=12)[0] if len(M) else np.full(close.size, 12.)
    dist = np.sqrt(np.maximum(np.minimum(dist, 12.) ** 2 - D[close] ** 2, 0))
    f = smooth((dist - 1.7) / 1.8)
    # gentle raster ground counts as measured (forest floor, talus)
    rc = raster_field(H, Q[close, 0].astype(np.float64), Q[close, 1].astype(np.float64), Q[close, 2].astype(np.float64))
    hw = C.window(H, a, b, c, d)
    rel = ndimage.maximum_filter(hw, 3) - ndimage.minimum_filter(hw, 3)
    steep = rel[np.clip(np.floor(Q[close, 2] - c).astype(int), 0, rel.shape[0] - 1), np.clip(np.floor(Q[close, 0] - a).astype(int), 0, rel.shape[1] - 1)]
    f[(np.abs(rc - D[close]) < 1.0) & (steep < 4.5)] = 0
    F, W = np.zeros(len(Q), np.float32), np.zeros(len(Q), np.float32)
    F[close], W[close] = f, 1
    d5 = D[back].reshape(n, 5, 5, 5)
    fill = F[back].reshape(n, -1).sum(1) / np.maximum(W[back].reshape(n, -1).sum(1), 1)
    use = (np.abs(d5) < RANGE).reshape(n, -1).any(1)
    ijk, vals, fl = np.c_[bi, bj, bk][use], d5[use], np.rint(fill[use] * 255).astype(np.uint8)
    dst = raw / "cliffs" / "tiles"
    dst.mkdir(exist_ok=True)
    tag = "" if cell == 1 else f"_{cell}"
    tmp = dst / f".{zone}{tag}_{i}_{k}.npz"
    with open(tmp, "wb") as o:
        np.savez(o, ijk=ijk.astype(np.int16), d=vals.astype(np.float32), fill=fl)
    os.replace(tmp, dst / f"{zone}{tag}_{i}_{k}.npz")
    print(f"tile {i}_{k}: {len(ijk)} bricks within {RANGE:.0f} m, filled {100 * np.mean(fl > 127):.1f} %, {time.time() - t:.1f} s", flush=True)


@nb.njit(cache=True)
def _select(ci, ck, start, cj, d, near, inside, h, cell, keep, ex, ev):
    """Bricks sorted by column and from the top down. Marks bricks to keep and lists constant ones for the raster's mistakes."""
    m = 0
    B = 4 * cell
    g = np.empty((5, 5))
    for c in range(ci.size):
        if not inside[c]:
            continue
        lo, hi = 1e9, -1e9
        for z in range(5):
            for x in range(5):
                u, v = ci[c] * B + x * cell - C.X0 - 0.5, ck[c] * B + z * cell - C.Z0 - 0.5
                i, j = int(np.floor(u)), int(np.floor(v))
                a, b = u - i, v - j
                g[z, x] = (h[j, i] * (1 - a) + h[j, i + 1] * a) * (1 - b) + (h[j + 1, i] * (1 - a) + h[j + 1, i + 1] * a) * b
                lo, hi = min(lo, g[z, x]), max(hi, g[z, x])
        q, e = start[c], start[c + 1]
        top = max(cj[q], int(np.floor(hi / B)))
        low = min(cj[e - 1], int(np.floor(lo / B)))
        sign = 1.0
        for j in range(top, low - 1, -1):
            have = q < e and cj[q] == j
            wrong = False
            for z in range(5):
                for x in range(5):
                    for y in range(5):
                        air = (j * 4 + y) * cell > g[z, x]
                        s = d[q, z, y, x] >= 0 if have else sign > 0
                        if s != air:
                            wrong = True
            if have:
                if near[q] or wrong:
                    keep[q] = True
                t = 0.0
                for z in range(5):
                    for x in range(5):
                        t += d[q, z, 0, x]
                sign = 1.0 if t >= 0 else -1.0
                q += 1
            elif wrong:
                ex[m, 0], ex[m, 1], ex[m, 2], ev[m] = ci[c], j, ck[c], sign * 3.0
                m += 1
    return m


def select(H, mask, ijk, d, fill, cell=1.0):
    """Bricks to publish: near the surface, or where the raster is wrong about inside and outside (docs/assets/cliffs.md).
    mask: u8 on the whole L0 grid. Bricks in columns the mask does not touch are dropped."""
    ijk = ijk.astype(np.int64)
    o = np.lexsort((-ijk[:, 1], ijk[:, 0], ijk[:, 2]))
    ijk, d, fill = ijk[o], d[o], fill[o]
    s = np.flatnonzero(np.r_[True, (np.diff(ijk[:, 0]) != 0) | (np.diff(ijk[:, 2]) != 0)])
    ci, ck = ijk[s, 0], ijk[s, 2]
    grown = ndimage.maximum_filter(mask, 3) > 0
    B = C.BRICK * cell
    inside = np.zeros(len(s), bool)
    for a in np.arange(0, B + 0.5, 1.0):
        for b in np.arange(0, B + 0.5, 1.0):
            inside |= grown[np.clip(np.floor(ck * B + a).astype(int) - C.Z0, 0, C.N - 1), np.clip(np.floor(ci * B + b).astype(int) - C.X0, 0, C.N - 1)]
    near = (np.abs(d) < NEAR).reshape(len(d), -1).any(1)
    keep = np.zeros(len(d), bool)
    ex, ev = np.empty((len(s) * 130, 3), np.int64), np.empty(len(s) * 130)
    m = _select(ci, ck, np.r_[s, len(ijk)], ijk[:, 1], d, near, inside, H, float(cell), keep, ex, ev)
    d2 = np.broadcast_to(ev[:m, None, None, None], (m, 5, 5, 5)).astype(np.float32)
    return np.concatenate([ijk[keep], ex[:m]]), np.concatenate([d[keep], d2]), np.concatenate([fill[keep], np.zeros(m, np.uint8)]), int((keep & near).sum())


def main():
    raw, zone = Path(sys.argv[1]).resolve(), sys.argv[2]
    if len(sys.argv) > 5:
        tile(raw, zone, int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]) if float(sys.argv[5]) != 1 else 1)
        return
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    cell = sys.argv[4] if len(sys.argv) > 4 else "1"
    t = time.time()
    mask, w = load_mask(raw, zone)
    z, x = np.nonzero(mask)
    # the renderer interpolates the mask, so it reaches one metre further than its last cell
    todo = sorted({(int(i), int(k)) for a in (-2, 2) for b in (-2, 2) for i, k in np.unique(np.c_[(x + w[0] + a) // C.BLOCK, (z + w[2] + b) // C.BLOCK], axis=0)})
    tag = "" if float(cell) == 1 else f"_{float(cell)}"
    for f in (raw / "cliffs" / "tiles").glob(f"{zone}{tag}_*_*.npz") if (raw / "cliffs" / "tiles").exists() else []:
        if f.stem.count("_") == zone.count("_") + 2 + (1 if tag else 0):
            f.unlink()
    run, failed, done = {}, [], []
    while todo or run:
        while todo and len(run) < workers:
            q = todo.pop(0)
            env = {**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
            run[q] = subprocess.Popen([sys.executable, "-I", __file__, str(raw), zone, str(q[0]), str(q[1]), cell], env=env)
        for q, p in list(run.items()):
            if p.poll() is not None:
                del run[q]
                (failed if p.returncode else done).append(q)
        time.sleep(0.1)
    parts = [raw / "cliffs" / "tiles" / f"{zone}{tag}_{i}_{k}.npz" for i, k in sorted(done)]
    parts = [np.load(f) for f in parts if f.exists()]
    out = {n: np.concatenate([q[n] for q in parts]) for n in ("ijk", "d", "fill")}
    tmp = raw / "cliffs" / f".field_{zone}{tag}.npz"
    with open(tmp, "wb") as o:
        np.savez(o, cell=float(cell), **out)
    os.replace(tmp, raw / "cliffs" / f"field_{zone}{tag}.npz")
    print(f"{zone}: {len(out['ijk'])} bricks, failed {failed}, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
