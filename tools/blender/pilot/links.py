"""Neighbour table of the suit mesh. Normals and tangents come from the deformed neighbours, in the bake and on the GPU:
   dc = p[R] - p[L], dr = p[D] - p[U], N = s * normalize(cross(dr, dc)), T = normalize(a * dc + b * dr), bitangent sign = -s"""
import numpy as np
import suit
from suit import NZ, NK, NX, NU, CX, RING


def build(offs, uvp, ntop):
    n = len(uvp); L = np.arange(n); R = L.copy(); U = L.copy(); D = L.copy(); s = np.where(np.arange(n) < ntop, 1.0, -1.0)
    # own-skin neighbours for the UV derivative
    def put(A, i, j): A[np.ravel(i)] = np.ravel(j)
    for t in 'TB':
        for S in 'RL':
            a = offs[S + t]; out, inn = (R, L) if S == 'R' else (L, R)
            put(out, a[:, :-1], a[:, 1:]); put(inn, a[:, 1:], a[:, :-1]); put(U, a[1:], a[:-1]); put(D, a[:-1], a[1:])
        b = offs['B' + t]; put(L, b[:, 1:], b[:, :-1]); put(R, b[:, :-1], b[:, 1:]); put(U, b[1:], b[:-1]); put(D, b[:-1], b[1:])
        put(R, b[:NK, -1], offs['R' + t][:NK, 1]); put(L, b[:NK, 0], offs['L' + t][:NK, 1])
    oL, oR, oU, oD = L.copy(), R.copy(), U.copy(), D.copy()
    i = np.arange(n); nc = (L != i).astype(float) + (R != i); nr = (U != i).astype(float) + (D != i)
    uvc = (uvp[R] - uvp[L]) / np.maximum(nc, 1)[:, None]; uvr = (uvp[D] - uvp[U]) / np.maximum(nr, 1)[:, None]
    # smooth outlines continue on the other skin
    for t, q in (('T', 'B'), ('B', 'T')):
        for S in 'RL': a, o = offs[S + t], offs[S + q]; put(U, a[0, 1:-1], o[1, 1:-1])
        b, o = offs['B' + t], offs['B' + q]
        c = np.r_[0:2 * CX, 5 * CX + 1:NX + 1]; put(U, b[0, c], o[1, c])
        r = np.arange(NK + 1, NZ - 1); put(R, b[r, -1], o[r, -2]); put(L, b[r, 0], o[r, 1])
    nc = (L != i).astype(float) + (R != i); nr = (U != i).astype(float) + (D != i)
    det = uvc[:, 0] * uvr[:, 1] - uvr[:, 0] * uvc[:, 1]; det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    a = uvr[:, 1] / det / np.maximum(nc, 1); b = -uvc[:, 1] / det / np.maximum(nr, 1)
    k = np.maximum(np.abs(a), np.abs(b)); return np.stack([L, R, U, D], 1), np.stack([a / k, b / k, s], 1)


def frames(p, nb, ab):
    dc = p[nb[:, 1]] - p[nb[:, 0]]; dr = p[nb[:, 3]] - p[nb[:, 2]]
    n = np.cross(dr, dc) * ab[:, 2:3]; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-20
    t = dc * ab[:, :1] + dr * ab[:, 1:2]; t -= n * (t * n).sum(1)[:, None]; t /= np.linalg.norm(t, axis=1)[:, None] + 1e-20
    return n, t
