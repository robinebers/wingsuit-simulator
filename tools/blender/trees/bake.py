"""Impostors: many orthographic pictures of the reference tree with everything needed to light them again.

Views are a grid of azimuths (columns) and elevations (rows). A frame covers +-half metres around the middle of the tree, with
a half size per row, so narrow trees use all their texels. Texture 0 holds albedo and coverage, texture 1 the direction to
open sky (octahedral, tree space), the open fraction of the sphere and the depth towards the viewer.
"""
import math
import numpy as np
from core import raster_views, resolve, view_basis
import mesh as M

# degrees; the pilot looks up at trees on the cliffs and down on whole forests
ELEV = [-28.0, 0.0, 24.0, 48.0, 78.0]
AZIM = 8
CELL_W, CELL_H = 96, 192
SS = 5


def oct_encode(n):
    p = n[..., :2] / (np.abs(n).sum(-1, keepdims=True) + 1e-9)
    s = np.where(p >= 0, 1.0, -1.0)
    return np.where(n[..., 2:3] >= 0, p, (1 - np.abs(p[..., ::-1])) * s)


def frames(P, H):
    """Half extents per row, the same for all azimuths."""
    c = np.array([0, H * .5, 0], np.float32)
    out = []
    for e in ELEV:
        hx = hy = 0
        for k in range(AZIM):
            R = view_basis(2 * math.pi * k / AZIM, math.radians(e))
            q = (P - c) @ R[:2].T
            hx = max(hx, np.percentile(np.abs(q[:, 0]), 99.95))
            hy = max(hy, np.abs(q[:, 1]).max())
        out.append((hx * 1.03, hy * 1.015))
    return c, np.array(out, np.float32)


def push_pull(rgb, a):
    """Fills transparent texels with nearby colour, so that filtering never pulls in black."""
    h, w = a.shape
    if min(h, w) <= 1:
        return np.where(a[..., None] > 1e-4, rgb / np.maximum(a, 1e-4)[..., None], .1)
    H2, W2 = (h + 1) // 2, (w + 1) // 2
    pa = np.pad(a, ((0, H2 * 2 - h), (0, W2 * 2 - w)))
    pr = np.pad(rgb, ((0, H2 * 2 - h), (0, W2 * 2 - w), (0, 0)))
    a2 = pa.reshape(H2, 2, W2, 2).mean((1, 3))
    r2 = pr.reshape(H2, 2, W2, 2, -1).mean((1, 3))
    low = push_pull(r2, a2)
    up = np.repeat(np.repeat(low, 2, 0), 2, 1)[:h, :w]
    k = np.clip(a * 1.6, 0, 1)[..., None]
    return np.where(a[..., None] > 1e-4, rgb / np.maximum(a, 1e-4)[..., None], up) * k + up * (1 - k)


def bake(m, alb, H, log=print):
    """Returns two float atlases (rows * CELL_H, AZIM * CELL_W, 4) in 0..1, and the frame table."""
    P, T = m['P'], m['T']
    # the stem goes on below the ground for steep slopes, the picture does not need that part
    P = np.stack([P[:, 0], np.maximum(P[:, 1], -.25), P[:, 2]], 1)
    c, half = frames(P, H)
    attr = np.concatenate([alb, m['S'], m['A'][:, None]], 1).astype(np.float32)
    depth_r = float(np.linalg.norm(P - c, axis=1).max())
    A = np.zeros((len(ELEV) * CELL_H, AZIM * CELL_W, 4), np.float32)
    B = np.zeros_like(A)
    for r, e in enumerate(ELEV):
        R = np.stack([view_basis(2 * math.pi * k / AZIM, math.radians(e)) for k in range(AZIM)])
        hf = np.tile(half[r], (AZIM, 1)).astype(np.float32)
        ids, b1, b2, z = raster_views(P, T, R, c, hf, CELL_W * SS, CELL_H * SS)
        at = resolve(ids, b1, b2, T, attr)
        hit = (ids >= 0).astype(np.float32)
        zz = np.where(ids >= 0, z, 0)

        def down(x):
            s = x.shape
            return x.reshape(AZIM, CELL_H, SS, CELL_W, SS, *s[3:]).mean((2, 4))
        a = down(hit)
        rgb, n, ao, dz = down(at[..., :3]), down(at[..., 3:6]), down(at[..., 6]), down(zz)
        for k in range(AZIM):
            ys, xs = slice(r * CELL_H, (r + 1) * CELL_H), slice(k * CELL_W, (k + 1) * CELL_W)
            f = push_pull(np.concatenate([rgb[k], n[k], ao[k][..., None], dz[k][..., None]], -1), a[k])
            A[ys, xs, :3] = f[..., :3]
            A[ys, xs, 3] = a[k]
            B[ys, xs, :2] = oct_encode(M.unit(f[..., 3:6])) * .5 + .5
            B[ys, xs, 2] = f[..., 6]
            B[ys, xs, 3] = np.clip(f[..., 7] / depth_r * .5 + .5, 0, 1)
    log(f'  impostor frames {np.round(half, 2).tolist()} mean coverage {A[..., 3].mean():.2f}')
    return A, B, dict(half=np.round(half, 4).tolist(), centre=H * .5, depth=round(depth_r, 4))


def mips(A, B, levels=5):
    """Mip chain per cell. Alpha is rescaled so that the share of texels above one half stays what it is in level 0."""
    out = []
    cw, ch = CELL_W, CELL_H
    a0, b0 = A.copy(), B.copy()
    n0 = oct_decode(b0[..., :2] * 2 - 1)
    pre = np.concatenate([a0[..., :3] * a0[..., 3:], n0 * a0[..., 3:], b0[..., 2:3] * a0[..., 3:], b0[..., 3:] * a0[..., 3:], a0[..., 3:]], -1)
    full = np.concatenate([a0[..., :3], n0, b0[..., 2:3], b0[..., 3:]], -1)
    rows, cols = A.shape[0] // ch, A.shape[1] // cw
    base = np.array([[(A[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw, 3] > .5).mean() for c in range(cols)] for r in range(rows)])
    for l in range(levels):
        if l:
            h, w = pre.shape[0] // 2, pre.shape[1] // 2
            pre = pre.reshape(h, 2, w, 2, -1).mean((1, 3))
            full = full.reshape(h, 2, w, 2, -1).mean((1, 3))
            cw //= 2
            ch //= 2
        al = pre[..., 8]
        k = np.clip(al * 4, 0, 1)[..., None]
        v = pre[..., :8] / np.maximum(al, 1e-4)[..., None] * k + full * (1 - k)
        alpha = al.copy()
        if l:
            for r in range(rows):
                for c in range(cols):
                    s = (slice(r * ch, (r + 1) * ch), slice(c * cw, (c + 1) * cw))
                    q = np.sort(al[s].ravel())
                    i = int(np.clip(round((1 - base[r, c]) * len(q)), 0, len(q) - 1))
                    alpha[s] = np.clip(al[s] * .5 / max(q[i], .06), 0, 1)
        out.append((np.concatenate([v[..., :3], alpha[..., None]], -1),
                    np.concatenate([oct_encode(M.unit(v[..., 3:6])) * .5 + .5, v[..., 6:8]], -1)))
    return out


def oct_decode(e):
    n = np.concatenate([e, 1 - np.abs(e).sum(-1, keepdims=True)], -1)
    t = np.maximum(-n[..., 2:3], 0)
    n[..., :2] += np.where(n[..., :2] >= 0, -t, t)
    return M.unit(n)
