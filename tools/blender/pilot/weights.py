"""Skin weights of the suit: body heat weights near the skin, harmonic interpolation across the wings."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import rig, suit
from suit import NZ, NK, NX, NU, CX, RING


def suit_weights(X, data, P0):
    """X: suit vertices (k=1 global ids) in the neutral pose P0. Returns (n, bones)."""
    I, n = suit.index_maps(1); nb = len(rig.BONES); bi = rig.BINDEX
    W1 = data['W1']; vb, _ = rig.skin(data['v1'], W1, P0.mats())
    S = np.zeros((len(vb), nb)); S[:, :W1.shape[1]] = W1
    keep = np.ones(len(vb), bool)
    for s in 'LR':
        arm = [bi[f'forearm_{s}'], bi[f'hand_{s}']] + [bi[f'{f}{k}_{s}'] for f in rig.FINGERS for k in (1, 2, 3) if f'{f}{k}_{s}' in bi]
        hand = S[:, arm[1:]].sum(1); keep &= hand < 0.5
        S[:, bi[f'sleeve_{s}']] = S[:, arm].sum(1); S[:, arm] = 0
        S[:, bi[f'foot_{s}']] += S[:, bi[f'toe_{s}']]; S[:, bi[f'toe_{s}']] = 0
    keep &= S[:, bi['head']] < 0.5
    S[:, bi['spine2']] += S[:, bi['head']] * 0.5; S[:, bi['neck']] += S[:, bi['head']] * 0.5; S[:, bi['head']] = 0
    t = cKDTree(vb[keep]); d, j = t.query(X, k=6, workers=4)
    w = 1 / (d + 1e-3) ** 2; w /= w.sum(1)[:, None]
    Wb = (S[keep][j] * w[..., None]).sum(1)
    c = 4.0 * np.exp(-(np.maximum(d[:, 0] - 0.008, 0) / 0.016) ** 2)
    T = Wb.copy()
    def pin(ids, bone, v=1e4):
        ids = np.ravel(ids); c[ids] = v; T[ids] = 0; T[ids, bi[bone]] = 1
    # wing regions must not stick to the thigh or ribs more than the seam does
    for s in 'RL':
        for q in 'TB':
            a = I[s + q]
            pin(a[:RING + 1, -1], f'sleeve_{s}'); pin(a[RING + 14:, -1], f'grip_{s}')
    for q in 'TB':
        b = I['B' + q]
        for s, cols in (('R', slice(6 * CX, None)), ('L', slice(None, CX + 1))):
            ids = b[-1, cols]; c[ids] = 200
    e = []
    for g, i in I.items():
        e += [np.stack([i[1:].ravel(), i[:-1].ravel()], 1), np.stack([i[:, 1:].ravel(), i[:, :-1].ravel()], 1)]
    # ribs tie the skins together
    for q, w_ in ((('BT', 'BB'), None), (('RT', 'RB'), None), (('LT', 'LB'), None)):
        a, b = I[q[0]].ravel(), I[q[1]].ravel(); m = a != b; e.append(np.stack([a[m], b[m]], 1))
    e = np.concatenate(e)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = A + A.T
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    M = (L + sp.diags(c)).tocsc()
    W = splu(M).solve(c[:, None] * T)
    W = np.maximum(W, 0); o = np.argsort(-W, 1); m = np.zeros_like(W, bool); np.put_along_axis(m, o[:, :4], True, 1)
    W = np.where(m, W, 0); W /= W.sum(1)[:, None]
    return W


def up(W, k):
    """Weights for refinement k (bilinear)."""
    if k == 1: return W
    I1, _ = suit.index_maps(1); Ik, n = suit.index_maps(k)
    out = np.zeros((n, W.shape[1]))
    for g in I1:
        w = W[I1[g]]; R, C = I1[g].shape
        r = np.arange((R - 1) * k + 1) / k; c = np.arange((C - 1) * k + 1) / k
        r0 = np.minimum(r.astype(int), R - 2); c0 = np.minimum(c.astype(int), C - 2)
        fr = (r - r0)[:, None, None]; fc = (c - c0)[None, :, None]
        w = (w[r0][:, c0] * (1 - fr) + w[r0 + 1][:, c0] * fr) * (1 - fc) + (w[r0][:, c0 + 1] * (1 - fr) + w[r0 + 1][:, c0 + 1] * fr) * fc
        out[Ik[g].ravel()] = w.reshape(-1, W.shape[1])
    return out
