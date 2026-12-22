"""Give the filled parts of the walls believable structure.

Where the laser saw nothing the solver closes the wall with a smooth surface. Real limestone has relief that follows its
beds. For every gap this script unrolls the wall around it, measures the relief of the scanned rock against a smooth
wall, finds the dip of the beds, and copies pieces of that relief sideways along the beds into the gap. Where the closed
surface leans out, it also breaks into plates and roofs, as overhanging walls do. The scanned rock itself is not touched,
and the relief fades in over the first metres of a gap.

usage: python -I cliff_fill.py <raw_heights_dir> <zone name> [list]
reads field_<name>.npz, writes field_<name>_s.npz. "list" only reports the gaps.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_common as C  # noqa: E402
import cliff_field as F  # noqa: E402
from cliff_common import nb  # noqa: E402

SMALL = 50.0        # square metres below which a gap stays smooth
AROUND = 95         # metres of wall on both sides that lend their relief
BASE = 5.0          # smoothing that separates the relief from the shape of the wall


@nb.njit(parallel=True, cache=True)
def sample(P, key, val):
    """Trilinear field value at any point, NaN outside the bricks."""
    out = np.empty(len(P), np.float32)
    for q in nb.prange(len(P)):
        i, j, k = np.floor(P[q, 0] / 4), np.floor(P[q, 1] / 4), np.floor(P[q, 2] / 4)
        kk = ((np.int64(k) + 32768) << 32) | ((np.int64(j) + 32768) << 16) | (np.int64(i) + 32768)
        b = np.searchsorted(key, kk)
        if b >= key.size or key[b] != kk:
            out[q] = np.nan
            continue
        u, v, w = P[q, 0] - i * 4, P[q, 1] - j * 4, P[q, 2] - k * 4
        a, e, f = min(int(u), 3), min(int(v), 3), min(int(w), 3)
        u, v, w = u - a, v - e, w - f
        s = 0.0
        for c in range(8):
            x, y, z = c & 1, (c >> 1) & 1, c >> 2
            s += val[b, f + z, e + y, a + x] * (u if x else 1 - u) * (v if y else 1 - v) * (w if z else 1 - w)
        out[q] = s
    return out


def measured_points(raw, zone):
    mask, w = F.load_mask(raw, zone)
    z, x = np.nonzero(mask[::4, ::4])
    todo = {(int(i), int(k)) for i, k in np.unique(np.c_[(x * 4 + w[0]) // C.BLOCK, (z * 4 + w[2]) // C.BLOCK], axis=0)}
    out = []
    for i, k in sorted(todo):
        f = raw / "cliffs" / "mesh" / f"{i}_{k}.npz"
        if f.exists():
            with np.load(f) as q:
                p = q["p"]
            m = (p[:, 0] >= i * C.BLOCK) & (p[:, 0] < (i + 1) * C.BLOCK) & (p[:, 2] >= k * C.BLOCK) & (p[:, 2] < (k + 1) * C.BLOCK)
            out.append(p[m])
    return np.concatenate(out)


def gaps(ijk, fill):
    """Connected groups of filled bricks."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    q = np.flatnonzero(fill > 80)
    key = C.pack(*ijk[q].T)
    o = np.argsort(key)
    q, key = q[o], key[o]
    a, b = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (0, 1):
                s = dx + (dy << 16) + (dz << 32)
                if s <= 0:
                    continue
                p = np.searchsorted(key, key + s)
                ok = p < key.size
                ok[ok] = key[p[ok]] == key[ok] + s
                a.append(np.flatnonzero(ok))
                b.append(p[ok])
    a, b = np.concatenate(a), np.concatenate(b)
    n, lab = connected_components(coo_matrix((np.ones(a.size, np.int8), (a, b)), shape=(key.size, key.size)), directed=False)
    return q, lab, n


def blur(a, w, s):
    """Gaussian mean of a over cells with weight w."""
    n, d = ndimage.gaussian_filter(np.where(w > 0, a, 0) * w, s), ndimage.gaussian_filter(w, s)
    return n / np.maximum(d, 1e-6), d


def dip_of(r, ok):
    """Slope of the beds in the unrolled wall: the shear that makes distant columns agree best."""
    best = (0.02, 0.0)
    z = np.where(ok, r, 0)
    for dip in np.arange(-0.36, 0.361, 0.03):
        num = den = 0.0
        for lag in (8, 14, 22, 32):
            a, b = z[:, :-lag], ndimage.shift(z[:, lag:], (-dip * lag, 0), order=1, prefilter=False)
            wa, wb = ok[:, :-lag], ndimage.shift(ok[:, lag:].astype(np.float32), (-dip * lag, 0), order=1, prefilter=False) > .9
            w = wa & wb
            num += (a * b)[w].sum()
            den += 0.5 * ((a * a)[w].sum() + (b * b)[w].sum())
        c = num / max(den, 1e-6)
        if c > best[0]:
            best = (c, dip)
    return best[1], best[0]


def relief(W, meas, rng):
    """Displacement in metres (outwards positive) for every cell of the unrolled wall. meas: 1 scanned .. 0 filled."""
    H, L = W.shape
    have = np.isfinite(W)
    base, _ = blur(np.nan_to_num(W), have.astype(np.float32), BASE)
    ok = have & (meas > 0.75)
    r = np.where(ok, np.clip(W - base, -2.5, 2.5), 0)
    # the mean of the scanned relief is not part of the structure
    lo, d = blur(r, ok.astype(np.float32), 9)
    r = np.where(ok, r - lo, 0)
    dip, coherence = dip_of(r, ok)
    std = float(r[ok].std()) if ok.any() else 0.3
    # irregular pieces of scanned wall, moved along the beds into the gap
    gy, gx = np.mgrid[4:H + 9:9, 6:L + 14:14]
    cy = (gy + rng.uniform(-3.5, 3.5, gy.shape)).ravel()
    cx = (gx + rng.uniform(-5, 5, gx.shape)).ravel()
    out, wsum, w2 = np.zeros((H, L), np.float32), np.zeros((H, L), np.float32), np.zeros((H, L), np.float32)
    okf = ok.astype(np.float32)
    for py, px in zip(cy, cx):
        y0, y1, x0, x1 = int(max(py - 14, 0)), int(min(py + 15, H)), int(max(px - 20, 0)), int(min(px + 21, L))
        if y0 >= y1 or x0 >= x1 or (meas[y0:y1, x0:x1] > 0.9).all():
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        best = None
        for _ in range(24):
            sx = rng.uniform(14, AROUND + 40) * rng.choice((-1, 1))
            sy = dip * sx + rng.uniform(-1.5, 1.5)
            c = ndimage.map_coordinates(okf, [yy + sy, xx + sx], order=0, cval=0).mean()
            if best is None or c > best[0]:
                best = (c, sx, sy)
            if c > 0.96:
                break
        c, sx, sy = best
        if c < 0.55:
            continue
        s = ndimage.map_coordinates(r, [yy + sy, xx + sx], order=1, cval=0)
        so = ndimage.map_coordinates(okf, [yy + sy, xx + sx], order=1, cval=0)
        w = np.exp(-(((yy - py) / 7.0) ** 2 + ((xx - px) / 11.0) ** 2) ** 2) * so
        out[y0:y1, x0:x1] += w * s
        wsum[y0:y1, x0:x1] += w
        w2[y0:y1, x0:x1] += w * w
    syn = out / np.maximum(np.sqrt(w2), 0.25)          # keeps the variance of the scanned rock
    # plates and roofs where the closed surface leans out
    lean = np.gradient(ndimage.gaussian_filter(base, 3), axis=0)     # rows go up, so positive = overhanging
    n1 = ndimage.gaussian_filter(rng.normal(size=(H, L)), (5, 16)) * 9 * 5
    n2 = ndimage.gaussian_filter(rng.normal(size=(H, L)), (3, 5)) * 5 * 3
    y, x = np.mgrid[0:H, 0:L]
    period = 8.5
    phase = (y - dip * x + n1 * 2.2 + n2 * 0.9) / period
    saw = phase - np.floor(phase) - 0.5
    saw = -saw * np.clip(1 - (np.abs(saw) - 0.38) / 0.12, 0, 1)       # quick but finite return
    plates = np.clip(lean, 0, 0.6) * period * 0.9 * saw
    return (syn + plates).astype(np.float32), dip, coherence, std


def main():
    raw, zone = Path(sys.argv[1]).resolve(), sys.argv[2]
    only = len(sys.argv) > 3 and sys.argv[3] == "list"
    t0 = time.time()
    with np.load(raw / "cliffs" / f"field_{zone}.npz") as f:
        ijk, d, fill = f["ijk"].astype(np.int64), f["d"], f["fill"]
    q, lab, n = gaps(ijk, fill)
    count = np.bincount(lab, minlength=n)
    # a brick covers about 9 square metres of wall
    order = [g for g in np.argsort(-count) if count[g] * 9 >= SMALL]
    print(f"{zone}: {len(ijk)} bricks, {len(q)} filled in {n} gaps, {len(order)} of them larger than {SMALL:.0f} m2 ({count[order].sum() * 9:.0f} m2)", flush=True)
    if only:
        for g in order[:25]:
            b = ijk[q[lab == g]] * 4
            print(f"   {count[g] * 9:6d} m2  x {b[:, 0].min()}..{b[:, 0].max() + 4}  y {b[:, 1].min()}..{b[:, 1].max() + 4}  z {b[:, 2].min()}..{b[:, 2].max() + 4}")
        return
    from scipy.spatial import cKDTree
    M = measured_points(raw, zone)
    print(f"{len(M)} laser points, {time.time() - t0:.0f} s", flush=True)
    key = C.pack(*ijk.T)
    o = np.argsort(key)
    ijk, d, fill, key = ijk[o], d[o].copy(), fill[o], key[o]
    v, tri, src = C.surface(ijk, d)
    nor = np.zeros(v.shape)
    cr = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    for a in range(3):
        for b in range(3):
            nor[:, b] += np.bincount(tri[:, a], cr[:, b], len(v))
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
    print(f"surface of {len(v)} vertices, {time.time() - t0:.0f} s", flush=True)
    vt = cKDTree(v[:, [0, 2]])
    q, lab, n = gaps(ijk, fill)
    count = np.bincount(lab, minlength=n)
    L5 = np.arange(5)
    sx, sy, sz = np.tile(L5, 25), np.tile(np.repeat(L5, 5), 5), np.repeat(L5, 25)
    new = {}
    for num, g in enumerate([g for g in np.argsort(-count) if count[g] * 9 >= SMALL]):
        bricks = ijk[q[lab == g]]
        # long gaps are done in pieces, because a wall bends
        span = np.ptp(bricks[:, [0, 2]] * 4, axis=0)
        parts = max(1, int(np.ceil(np.hypot(*span) / 110)))
        ax = 0 if span[0] > span[1] else 2
        edge = np.linspace(bricks[:, ax].min(), bricks[:, ax].max() + 1, parts + 1)
        for p in range(parts):
            own = bricks[(bricks[:, ax] >= edge[p]) & (bricks[:, ax] < edge[p + 1])]
            if len(own) < 4:
                continue
            c0, c1 = own.min(0) * 4.0, own.max(0) * 4.0 + 4
            near = np.array(vt.query_ball_point((c0 + c1)[[0, 2]] / 2, np.hypot(*(c1 - c0)[[0, 2]]) / 2 + AROUND))
            near = near[(v[near, 1] > c0[1] - 25) & (v[near, 1] < c1[1] + 25)]
            hole = near[np.isin(src[near], np.flatnonzero(fill > 80))]
            hole = hole[(v[hole] >= c0 - 1).all(1) & (v[hole] <= c1 + 1).all(1)]
            if len(hole) < 30:
                continue
            nh = nor[hole][:, [0, 2]].sum(0)
            if np.hypot(*nh) < 0.25 * len(hole):
                continue  # a floor or a roof, not a wall
            nh /= np.hypot(*nh)
            ta = np.array([-nh[1], nh[0]])
            U, Wc = v[near][:, [0, 2]] @ ta, v[near][:, [0, 2]] @ nh
            hu, hw = v[hole][:, [0, 2]] @ ta, v[hole][:, [0, 2]] @ nh
            face = nor[near][:, [0, 2]] @ nh
            use = (U > hu.min() - AROUND) & (U < hu.max() + AROUND) & (Wc > hw.min() - 22) & (Wc < hw.max() + 22) & (face > 0.15)
            near, U, Wc = near[use], U[use], Wc[use]
            dist = cKDTree(M[(M[:, 0] > v[near, 0].min() - 5) & (M[:, 0] < v[near, 0].max() + 5) & (M[:, 2] > v[near, 2].min() - 5) & (M[:, 2] < v[near, 2].max() + 5)]).query(v[near], distance_upper_bound=8)[0]
            u0, y0 = np.floor(U.min()), np.floor(v[near, 1].min())
            shape = (int(v[near, 1].max() - y0) + 2, int(U.max() - u0) + 2)
            r, c = (v[near, 1] - y0).astype(int), (U - u0).astype(int)
            # outermost surface per cell
            W = np.full(shape, -1e9)
            np.maximum.at(W, (r, c), Wc)
            W[W < -1e8] = np.nan
            ms, cn = np.zeros(shape), np.zeros(shape)
            np.add.at(ms, (r, c), 1 - F.smooth((np.minimum(dist, 8) - 1.7) / 1.8))
            np.add.at(cn, (r, c), 1)
            ms = np.where(cn > 0, ms / np.maximum(cn, 1), 0)
            rng = np.random.default_rng([int(abs(c0[0])), int(abs(c0[1])), int(abs(c0[2])), p])
            R, dip, coh, std = relief(W, ms, rng)
            # move the field: value at p comes from where the undisplaced wall was
            B = np.unique(np.concatenate([C.pack(*(own + np.array([a, b, e])).T) for a in (-1, 0, 1) for b in (-1, 0, 1) for e in (-1, 0, 1)]))
            idx = np.searchsorted(key, B)
            idx = idx[(idx < len(key))]
            idx = idx[np.isin(key[idx], B)]
            P = np.stack([(ijk[idx, 0, None] * 4 + sx).ravel(), (ijk[idx, 1, None] * 4 + sy).ravel(), (ijk[idx, 2, None] * 4 + sz).ravel()], 1).astype(np.float64)
            near_m = M[(M > P.min(0) - 6).all(1) & (M < P.max(0) + 6).all(1)]
            dm = cKDTree(near_m).query(P, distance_upper_bound=8, workers=2)[0] if len(near_m) else np.full(len(P), 8.0)
            off = np.abs(d[idx].ravel())
            a = F.smooth((np.sqrt(np.maximum(np.minimum(dm, 8) ** 2 - off ** 2, 0)) - 1.9) / 3.2)
            if parts > 1:  # neighbouring pieces fade into each other
                s = P[:, ax] / 4
                e0, e1 = edge[p], edge[p + 1]
                a = a * (F.smooth((s - e0 + 1.5) / 3) if p else 1) * (F.smooth((e1 - s + 1.5) / 3) if p < parts - 1 else 1)
            disp = ndimage.map_coordinates(R, [P[:, 1] - y0 - .5, P[:, [0, 2]] @ ta - u0 - .5], order=1, mode="nearest") * a
            m = np.abs(disp) > 0.02
            Q = P[m].copy()
            Q[:, 0] -= disp[m] * nh[0]
            Q[:, 2] -= disp[m] * nh[1]
            val = sample(Q, key, d)
            flat = d[idx].ravel()
            good = np.isfinite(val)
            t = np.flatnonzero(m)[good]
            flat[t] = val[good]
            for b, w in zip(idx, flat.reshape(-1, 5, 5, 5)):
                if b in new:  # two pieces touched this brick: keep what each of them changed
                    ch = np.abs(w - d[b]) > np.abs(new[b] - d[b])
                    new[b] = np.where(ch, w, new[b])
                else:
                    new[b] = w
            if num < 14:
                print(f"   gap of {len(own) * 9} m2 at x {c0[0]:.0f} y {c0[1]:.0f}..{c1[1]:.0f} z {c0[2]:.0f}..{c1[2]:.0f}: beds dip {100 * dip:.0f} %, coherence {coh:.2f}, scanned relief {std:.2f} m, "
                      f"added {disp[a > .5].std() if (a > .5).any() else 0:.2f} m rms, max {np.abs(disp).max():.1f} m", flush=True)
    for b, w in new.items():
        d[b] = w
    tmp = raw / "cliffs" / f".field_{zone}_s.npz"
    with open(tmp, "wb") as f:
        np.savez(f, cell=1.0, ijk=ijk.astype(np.int16), d=d, fill=fill)
    os.replace(tmp, raw / "cliffs" / f"field_{zone}_s.npz")
    print(f"{len(new)} bricks changed, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
