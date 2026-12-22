"""Turns skeletons into triangle meshes with the per-vertex data the renderer needs.

A mesh is a dict of arrays: P positions, N shading normals, A occlusion 0..1, C colour ramp 0..1, K material
(0 foliage, 1 wood, 2 cone, 3 dead twig), B branch phase 0..1, F flex 0..1 (distance along the branch) and T triangles.
"""
import math
import numpy as np
from numba import njit, prange
from core import tube, sphere_dirs, Volume
import conifer

FOLIAGE, WOOD, CONE, TWIG = 0, 1, 2, 3


def empty():
    return dict(P=[], N=[], A=[], C=[], K=[], B=[], F=[], T=[], n=0)


def add(m, P, T, N=None, C=0.5, K=0, B=0.0, F=0.0, A=1.0):
    n = len(P)

    def full(x):
        x = np.asarray(x, np.float32)
        return np.full(n, x, np.float32) if x.ndim == 0 else x.astype(np.float32)
    m['P'].append(np.asarray(P, np.float32))
    m['N'].append(np.zeros((n, 3), np.float32) if N is None else np.asarray(N, np.float32))
    m['C'].append(full(C))
    m['K'].append(full(K))
    m['B'].append(full(B))
    m['F'].append(full(F))
    m['A'].append(full(A))
    m['T'].append(np.asarray(T, np.int32) + m['n'])
    m['n'] += n


def done(m):
    r = {k: np.concatenate(v) for k, v in m.items() if k != 'n'}
    r['K'] = r['K'].astype(np.int32)
    return r


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- shoots as crossed kites (reference mesh)
def shoot_kites(a, b, w, face, planes=2, belly=0.38):
    """Each shoot becomes `planes` crossed kites. face is the preferred normal of the first one."""
    ax = unit(b - a)
    side = unit(np.cross(ax, face))
    up = np.cross(side, ax)
    mid = a + (b - a) * belly
    V, T = [], []
    n = len(a)
    for k in range(planes):
        ang = math.pi * k / planes
        d = (side * math.cos(ang) + up * math.sin(ang)) * (w * 0.5)[:, None]
        V.append(np.stack([a, mid + d, b, mid - d], 1).reshape(-1, 3))
        i = np.arange(n)[:, None] * 4 + 4 * n * k
        T.append(np.concatenate([i + [0, 1, 2], i + [0, 2, 3]], 1).reshape(-1, 3))
    return np.concatenate(V), np.concatenate(T)


def branch_ids(sk):
    """Primary index of every shoot, -1 for the leader."""
    ph, prP, prR, prL, prT, prK, seP, seL, seI, seS, a, b, w, c, s, k = sk
    pid = np.where(s >= 0, seI[np.maximum(s, 0)] if len(seI) else -1, -s - 2)
    return pid


def crown_volume(sk, cell=0.25, k=0.5):
    a, b, w, kind = sk[10], sk[11], sk[12], sk[15]
    lo = np.minimum(a.min(0), b.min(0))
    hi = np.maximum(a.max(0), b.max(0))
    vol = Volume(lo, hi, cell)
    l = np.linalg.norm(b - a, axis=1)
    f = kind != 1
    for u in (0.25, 0.75):
        vol.splat((a + (b - a) * u)[f], (l * w * 0.5)[f])
    return vol.finish(k)


DIRS = sphere_dirs(96)
# the sky dome counts fully, light bounced from below a little
SKY = np.clip(DIRS[:, 1] * 1.4 + 0.35, 0.10, 1.0).astype(np.float32)


def light(vol, P):
    """Occlusion (mean open fraction of the sphere) and the mean open direction."""
    ao, bent = vol.visibility(P, DIRS, np.ones(len(DIRS), np.float32))
    sky, _ = vol.visibility(P, DIRS, SKY)
    return ao, sky, bent


def branch_flex(sk, P, pid):
    """0 at the trunk, 1 at the tip of a 4 m branch. Used for wind."""
    prP = sk[1]
    out = np.zeros(len(P), np.float32)
    m = pid >= 0
    d = np.linalg.norm(P[m] - prP[pid[m], 0], axis=1)
    out[m] = np.clip(d / 4.0, 0, 1)
    return out


def phases(n, seed=7):
    r = np.random.default_rng(seed)
    return r.random(n + 1).astype(np.float32)


def hero(sk, p, vol, trunk_sides=14):
    """The dense reference tree every other level is measured against and the impostors are baked from."""
    ph, prP, prR, prL, prT, prK, seP, seL, seI, seS, a, b, w, c, s, k = sk
    m = empty()
    ys = np.concatenate([[-1.2, -0.4], np.linspace(0, 1.2, 6), np.linspace(1.8, p.H, 46)])
    c3 = np.array([conifer.trunk_at(max(y, 0.0), p.H, p.sway, ph) for y in ys])
    pts = np.stack([c3[:, 0], ys, c3[:, 1]], 1)
    r = np.array([conifer.trunk_radius(y, p.H, p.r0) for y in ys])
    V, N, T, S = tube(pts, r, trunk_sides)
    add(m, V, T, N, 0.5, WOOD)
    rng = phases(len(prP))
    for i in range(len(prP)):
        rr = prR[i] * np.linspace(1, 0.12, conifer.PP) ** 0.9
        V, N, T, S = tube(prP[i], rr, 5)
        add(m, V, T, N, 0.35 if prK[i] == 0 else 0.7, WOOD, rng[i], S * min(1, prL[i] / 4))
    pid = branch_ids(sk)
    for kind, mat, planes, belly in ((0, FOLIAGE, 2, 0.4), (1, TWIG, 2, 0.1), (2, CONE, 3, 0.45)):
        f = np.nonzero(k == kind)[0]
        if not len(f):
            continue
        face = np.tile([0.3, 0.9, 0.2], (len(f), 1)).astype(np.float32)
        V, T = shoot_kites(a[f], b[f], w[f], face, planes, belly)
        cc = np.tile(np.stack([c[f, 0], (c[f, 0] + c[f, 1]) * 0.5, c[f, 1], (c[f, 0] + c[f, 1]) * 0.5], 1).reshape(-1), planes)
        pv = np.tile(np.repeat(pid[f], 4), planes)
        axis = np.tile(np.repeat(unit(b[f] - a[f]), 4, 0), (planes, 1))
        centre = np.tile(np.repeat((a[f] + b[f]) * 0.5, 4, 0), (planes, 1))
        rad = V - centre
        rad -= axis * (rad * axis).sum(1, keepdims=True)
        add(m, V, T, rad, cc, mat, rng[np.maximum(pv, -1)], branch_flex(sk, V, pv))
    m = done(m)
    shade(m, vol)
    return m


def shade(m, vol, soft=0.62):
    """Fills in occlusion and blends the local normal with the direction towards open sky."""
    ao, sky, bent = light(vol, m['P'])
    fol = m['K'] != WOOD
    g = unit(m['N'])
    s = unit(bent + np.array([0, 0.02, 0], np.float32))
    n = np.where(fol[:, None], unit(g * (1 - soft) + s * soft), g)
    m['N'] = n.astype(np.float32)
    m['A'] = ao.astype(np.float32)
    m['Y'] = sky.astype(np.float32)
    m['S'] = s.astype(np.float32)
    m['BENT'] = bent.astype(np.float32)
    return m


# ---------------------------------------------------------------- colours, linear albedo
def ramp(x, a, b):
    return a + (b - a) * x[:, None]


# Reflectance plus transmittance of old and fresh needles or leaves. Red is 0.7 to 0.8 of green and blue 0.35 to 0.5, both in
# leaf spectra and in the swisstopo aerial photo of the real crowns; more colourful looks like plastic.
PAL = {
    'spruce': (np.array([.056, .072, .037]), np.array([.118, .148, .064])),
    'larch': (np.array([.100, .135, .054]), np.array([.170, .225, .085])),
    'pine': (np.array([.060, .078, .040]), np.array([.120, .150, .066])),
    'maple': (np.array([.088, .122, .046]), np.array([.155, .205, .074])),
    'beech': (np.array([.092, .130, .046]), np.array([.162, .215, .074])),
    'alder': (np.array([.085, .118, .046]), np.array([.145, .190, .070])),
}
BARK = {
    'spruce': np.array([.118, .096, .082]), 'larch': np.array([.138, .100, .078]), 'pine': np.array([.120, .092, .074]),
    'maple': np.array([.122, .108, .088]), 'beech': np.array([.158, .152, .136]), 'alder': np.array([.115, .102, .084]),
}


def albedo(m, sp):
    lo, hi = PAL[sp]
    out = ramp(m['C'], lo, hi)
    k = m['K']
    bark = BARK[sp]
    out[k == WOOD] = bark * (0.55 + 0.9 * m['C'][k == WOOD, None])
    out[k == TWIG] = np.array([.125, .100, .080]) * (0.6 + 0.8 * m['C'][k == TWIG, None])
    out[k == CONE] = np.array([.165, .092, .045]) * (0.65 + 0.7 * m['C'][k == CONE, None])
    return out.astype(np.float32)
