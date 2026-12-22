"""Dairy cow, sculpted as a distance field from measured proportions of Simmental and Brown Swiss cows (withers 1.42 m, body
1.65 m from shoulder to pin bone, 700 kg), meshed, skinned and animated. The coat itself is painted in the shader from the masks
in the vertex colour: r light parts (face, lower legs, belly, tail switch), g dark bare skin (muzzle, eyes, hooves, horn tips),
b along the back.

Rest pose: standing, head carried level in front, -Z forward. Clips: graze (long, with looks up), alert, walk.

usage: python -I cow.py <out dir>
"""
import os
import sys

import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicSpline
from skimage.measure import marching_cubes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from human import continuous, mat_quat, rot, rx, ry, rz
from meshkit import CLOTH, COAT, METAL, PLASTIC, SKIN, Part, edges, join, loft, normals, occlusion, save, simplify, smooth, superring, tube

# Sculpting: every blob is a tapered capsule with an elliptic section, blended with its neighbours. ------------------------
# ax ay az ar, bx by bz br, sx sy (scale of the section across x and along y), blend, part
BLOBS = []


def cone(a, b, ra, rb, sx=1.0, sy=1.0, k=0.05, mirror=False):
    BLOBS.append((*a, ra, *b, rb, sx, sy, k))
    if mirror: BLOBS.append((-a[0], a[1], a[2], ra, -b[0], b[1], b[2], rb, sx, sy, k))


def sculpt():
    # Barrel: chest, ribs, a deep belly that hangs in the middle, loin and rump.
    cone((0, 1.02, -0.52), (0, 0.99, -0.20), 0.285, 0.350, 0.80, 1.06, 0.10)
    cone((0, 0.985, -0.20), (0, 0.965, 0.22), 0.350, 0.375, 0.98, 1.02, 0.10)
    cone((0, 0.965, 0.18), (0, 1.075, 0.62), 0.372, 0.275, 0.95, 1.02, 0.10)
    cone((0, 1.10, 0.60), (0, 1.17, 0.90), 0.265, 0.190, 0.98, 1.05, 0.10)
    # Top line: withers, straight back, square rump with the tail head on top.
    cone((0, 1.300, -0.50), (0, 1.335, -0.36), 0.075, 0.075, 0.75, 1.0, 0.09); cone((0, 1.325, -0.36), (0, 1.315, 0.45), 0.062, 0.062, 1.1, 1.0, 0.10)
    cone((0, 1.325, 0.45), (0, 1.365, 0.78), 0.060, 0.055, 1.2, 1.0, 0.09); cone((0, 1.360, 0.78), (0, 1.345, 0.93), 0.045, 0.035, 1.0, 1.0, 0.05)
    # Hip bones, pin bones, thurl.
    cone((0.235, 1.285, 0.50), (0.120, 1.315, 0.50), 0.042, 0.060, 1, 1, 0.075, True); cone((0.125, 1.225, 0.945), (0.09, 1.24, 0.80), 0.040, 0.075, 1, 1, 0.06, True)
    cone((0.225, 1.27, 0.51), (0.135, 1.21, 0.92), 0.035, 0.045, 1, 1, 0.09, True)
    # Shoulder blade and point, brisket.
    cone((0.165, 1.24, -0.46), (0.215, 0.93, -0.60), 0.080, 0.105, 0.80, 1.0, 0.085, True); cone((0.150, 0.84, -0.66), (0.175, 0.80, -0.50), 0.090, 0.105, 1, 1, 0.08, True)
    cone((0, 0.72, -0.72), (0, 0.63, -0.42), 0.085, 0.090, 1.1, 1.0, 0.10)
    # Neck: deep and flat, with the dewlap hanging from the throat to the brisket.
    cone((0, 1.185, -0.60), (0, 1.255, -0.86), 0.205, 0.150, 0.66, 1.12, 0.11); cone((0, 1.255, -0.86), (0, 1.310, -1.08), 0.150, 0.118, 0.72, 1.12, 0.08)
    cone((0, 1.02, -0.72), (0, 1.12, -0.98), 0.085, 0.055, 0.36, 1.5, 0.08); cone((0, 0.80, -0.72), (0, 1.00, -0.86), 0.060, 0.050, 0.40, 1.3, 0.08)
    # Head: broad forehead, straight nose, square muzzle, strong jaw.
    cone((0, 1.375, -1.13), (0, 1.325, -1.27), 0.112, 0.103, 0.98, 1.0, 0.05); cone((0, 1.320, -1.25), (0, 1.195, -1.50), 0.098, 0.073, 0.90, 0.95, 0.05)
    cone((0, 1.195, -1.50), (0, 1.160, -1.575), 0.076, 0.074, 1.12, 0.92, 0.035); cone((0.060, 1.245, -1.16), (0.030, 1.160, -1.46), 0.062, 0.036, 0.8, 1.0, 0.05, True)
    cone((0.082, 1.375, -1.215), (0.070, 1.360, -1.27), 0.034, 0.030, 1, 1, 0.035, True)                                          # brow over the eye
    cone((0.042, 1.200, -1.625), (0.040, 1.185, -1.60), 0.028, 0.034, 1, 1, 0.025, True)                                          # nostrils
    cone((0, 1.130, -1.590), (0, 1.125, -1.50), 0.036, 0.040, 1.2, 0.9, 0.03)                                                     # lower lip
    cone((0, 1.462, -1.115), (0, 1.440, -1.17), 0.052, 0.050, 1.15, 1, 0.05)                                                       # poll
    # Fore legs: straight pillars with a flat knee.
    x = 0.150
    cone((0.185, 0.86, -0.50), (0.165, 0.66, -0.455), 0.110, 0.074, 0.86, 1, 0.07, True); cone((0.165, 0.66, -0.455), (x, 0.43, -0.455), 0.070, 0.050, 0.95, 1, 0.045, True)
    cone((x, 0.445, -0.462), (x, 0.375, -0.458), 0.055, 0.048, 1, 1, 0.03, True); cone((x, 0.375, -0.452), (x, 0.160, -0.452), 0.037, 0.034, 1, 1, 0.03, True)
    cone((x, 0.158, -0.458), (x, 0.130, -0.462), 0.046, 0.043, 1.05, 1, 0.025, True); cone((x, 0.125, -0.468), (x + 0.003, 0.062, -0.500), 0.038, 0.047, 1.05, 1, 0.022, True)
    cone((x + 0.004, 0.050, -0.502), (x + 0.005, 0.036, -0.512), 0.055, 0.061, 0.98, 0.62, 0.012, True)
    # Hind legs: thigh, stifle, the angled hock, cannon.
    x = 0.165
    cone((0.155, 1.12, 0.70), (0.195, 0.86, 0.58), 0.160, 0.130, 0.74, 1, 0.09, True); cone((0.125, 1.08, 0.87), (0.150, 0.80, 0.86), 0.112, 0.100, 0.72, 1, 0.09, True)
    cone((0.155, 0.82, 0.83), (x, 0.60, 0.865), 0.098, 0.052, 0.66, 1, 0.07, True)
    cone((0.195, 0.84, 0.57), (0.175, 0.64, 0.74), 0.110, 0.078, 0.78, 1, 0.07, True); cone((0.175, 0.65, 0.72), (x, 0.505, 0.835), 0.066, 0.046, 0.85, 1, 0.05, True)
    cone((x, 0.575, 0.888), (x, 0.480, 0.862), 0.030, 0.040, 0.9, 1, 0.035, True); cone((x, 0.490, 0.845), (x, 0.170, 0.800), 0.046, 0.037, 0.92, 1, 0.03, True)
    cone((x, 0.165, 0.795), (x, 0.135, 0.786), 0.048, 0.045, 1.05, 1, 0.025, True); cone((x, 0.128, 0.778), (x + 0.004, 0.062, 0.742), 0.039, 0.047, 1.05, 1, 0.022, True)
    cone((x + 0.005, 0.050, 0.738), (x + 0.006, 0.036, 0.728), 0.055, 0.061, 0.98, 0.62, 0.012, True)
    # Flank fold, udder with teats, milk vein.
    cone((0.20, 0.80, 0.42), (0.19, 0.90, 0.56), 0.060, 0.080, 0.6, 1, 0.09, True)
    cone((0.060, 0.690, 0.50), (0.066, 0.655, 0.70), 0.120, 0.148, 0.90, 1.0, 0.05, True); cone((0.0, 0.74, 0.80), (0.0, 0.95, 0.90), 0.130, 0.085, 1.0, 1, 0.08)
    for z in (0.530, 0.690): cone((0.080, 0.555, z), (0.086, 0.470, z - 0.006), 0.018, 0.012, 1, 1, 0.018, True)


@njit(cache=True, parallel=True, fastmath=True)
def field(B, xs, ys, zs):
    """Signed distance (roughly) of the blended blobs on a grid; also which blob is nearest."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    D = np.empty((nx, ny, nz), np.float32)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                d = 1e3
                for b in range(len(B)):
                    ax, ay, az, ra, bx, by, bz, rb, sx, sy, kk = B[b]
                    px, py, pz = xs[i] - ax, ys[j] - ay, zs[k] - az
                    ux, uy, uz = bx - ax, by - ay, bz - az
                    L = ux * ux + uy * uy + uz * uz
                    h = min(max((px * ux + py * uy + pz * uz) / L, 0.0), 1.0)
                    qx, qy, qz = (px - h * ux) / sx, (py - h * uy) / sy, pz - h * uz
                    e = (np.sqrt(qx * qx + qy * qy + qz * qz) - (ra + (rb - ra) * h)) * min(sx, 1.0)
                    if e > d + kk: continue
                    m = max(kk - abs(d - e), 0.0) / kk
                    d = min(d, e) - m * m * kk * 0.25
                D[i, j, k] = d
    return D


BONES = ['hips', 'loin', 'chest', 'neck1', 'neck2', 'head', 'jaw', 'ear_L', 'ear_R', 'tail1', 'tail2', 'tail3',
         'fore_L', 'foreshin_L', 'forefoot_L', 'fore_R', 'foreshin_R', 'forefoot_R', 'hind_L', 'hindshin_L', 'hindcannon_L', 'hind_R', 'hindshin_R', 'hindcannon_R']
PARENT = dict(hips=None, loin='hips', chest='loin', neck1='chest', neck2='neck1', head='neck2', jaw='head', ear_L='head', ear_R='head', tail1='hips', tail2='tail1', tail3='tail2')
JOINT = dict(hips=(0, 1.12, 0.62), loin=(0, 1.12, 0.35), chest=(0, 1.12, -0.10), neck1=(0, 1.225, -0.50), neck2=(0, 1.285, -0.84), head=(0, 1.375, -1.10), jaw=(0, 1.27, -1.20),
             ear_L=(-0.10, 1.40, -1.12), ear_R=(0.10, 1.40, -1.12), tail1=(0, 1.345, 0.94), tail2=(0, 1.02, 1.03), tail3=(0, 0.72, 1.035))
TIP = dict(hips=(0, 1.12, 0.95), loin=(0, 1.12, 0.62), chest=(0, 1.12, -0.55), neck1=(0, 1.285, -0.84), neck2=(0, 1.375, -1.10), head=(0, 1.17, -1.58), jaw=(0, 1.13, -1.56), ear_L=(-0.30, 1.38, -1.09), ear_R=(0.30, 1.38, -1.09), tail1=(0, 1.02, 1.03), tail2=(0, 0.72, 1.035), tail3=(0, 0.42, 1.02))
for sd, x in (('L', -1), ('R', 1)):
    PARENT.update({f'fore_{sd}': 'chest', f'foreshin_{sd}': f'fore_{sd}', f'forefoot_{sd}': f'foreshin_{sd}', f'hind_{sd}': 'hips', f'hindshin_{sd}': f'hind_{sd}', f'hindcannon_{sd}': f'hindshin_{sd}'})
    JOINT.update({f'fore_{sd}': (0.18 * x, 0.88, -0.52), f'foreshin_{sd}': (0.150 * x, 0.41, -0.458), f'forefoot_{sd}': (0.150 * x, 0.145, -0.458), f'hind_{sd}': (0.16 * x, 1.05, 0.68), f'hindshin_{sd}': (0.19 * x, 0.80, 0.55), f'hindcannon_{sd}': (0.165 * x, 0.52, 0.85)})
    TIP.update({f'fore_{sd}': (0.150 * x, 0.41, -0.458), f'foreshin_{sd}': (0.150 * x, 0.145, -0.458), f'forefoot_{sd}': (0.153 * x, 0.02, -0.53), f'hind_{sd}': (0.19 * x, 0.80, 0.55), f'hindshin_{sd}': (0.165 * x, 0.52, 0.85), f'hindcannon_{sd}': (0.170 * x, 0.03, 0.75)})
NB = len(BONES); I = {b: i for i, b in enumerate(BONES)}


def seg_dist(p, a, b):
    a, b = np.array(a, float), np.array(b, float); d = b - a; t = np.clip((p - a) @ d / (d @ d), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * d, axis=1), t


def body_weights(p, e):
    """Bones by distance, kept to their own region, then smoothed along the surface."""
    n = len(p); W = np.zeros((n, NB)); x, y, z = p.T
    size = dict(hips=0.34, loin=0.36, chest=0.36, neck1=0.17, neck2=0.13, head=0.10)
    for b in BONES:
        d, _ = seg_dist(p, JOINT[b], TIP[b]); r = size.get(b, 0.06); w = np.exp(-(d / (r * 0.75)) ** 2)
        if b.startswith(('fore', 'hind')):
            s = -1 if b.endswith('L') else 1; w *= (x * s > 0.0) * (z < 0.1 if b.startswith('fore') else z > 0.1)
            top, soft = (0.90, 0.24) if b.startswith('fore') else (1.14, 0.34); w *= np.clip((top - y) / soft, 0, 1) if b[4] == '_' else 1
            w *= 6.0 if b[4] != '_' else 1.6
        elif b in ('hips', 'loin', 'chest'): w *= np.clip((y - 0.46) / 0.25, 0, 1) + 1e-6
        elif b in ('jaw', 'ear_L', 'ear_R') or b.startswith('tail'): w *= 0
        W[:, I[b]] = w
    # Head and neck only in front, along the neck's own axis.
    ax = (z + 0.62) * -1
    for b, lo in (('neck1', -0.10), ('neck2', 0.12), ('head', 0.40)): W[:, I[b]] *= np.clip((ax - lo) / 0.10, 0, 1)
    f = np.clip((ax - 0.47) / 0.06, 0, 1)[:, None]; W = W * (1 - f); W[:, I['head']] += f[:, 0] * 1.0
    jaw = (z < -1.17) & (y < 1.27 + (z + 1.2) * 0.32) & (y < 1.165 - (z + 1.56) * 0.26); W[jaw] = 0; W[jaw, I['jaw']] = 1
    udder = (np.abs(x) < 0.155) & (y > 0.45) & (y < 0.74) & (z > 0.34) & (z < 0.74); W[udder] = 0; W[udder, I['hips']] = 1
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    return smooth(W, e, 0.5, 14)


def head_kit(skin):
    """Ears, eyes, horns, collar with bell: separate little meshes."""
    out = []; M = lambda q: [q, _mirror(q)]
    # Ear: a leaf, cupped, sideways and a little drooping.
    t = np.linspace(0, 1, 9); mid = np.stack([0.095 + 0.215 * t, 1.402 - 0.030 * t - 0.035 * t * t, -1.115 + 0.030 * t], 1); w = np.interp(t, [0, .12, .4, .7, .9, 1], [.022, .042, .060, .050, .026, .004])
    P = np.stack([mid + np.outer(w, (0, 0.86, -0.18)) + (0, 0, -0.012), mid + np.outer(w, (0, 0.35, 0.40)), mid + np.outer(w, (0, -0.35, 0.44)), mid + np.outer(w, (0, -0.95, -0.10)) + (0, 0, -0.010)], 1)
    a, f = loft(P, cap=False, close=False); q = Part(a, f, (0.25, 0, 0.5), 0, COAT, bone=I['ear_R'], nb=NB); out += M(q)
    for x in (1,):
        from meshkit import ellipsoid
        a, f = ellipsoid((0.0925, 1.338, -1.262), (0.0185, 0.0205, 0.0235), 12, 8); q = Part(a, f, (0.006, 0.005, 0.005), 0, PLASTIC, bone=I['head'], nb=NB); out += M(q)
        c = CubicSpline([0, .35, .7, 1], [(0.070, 1.462, -1.120), (0.150, 1.492, -1.128), (0.205, 1.530, -1.165), (0.222, 1.590, -1.200)])(np.linspace(0, 1, 9))
        a, f = tube(c, np.interp(np.linspace(0, 1, 9), [0, .3, .8, 1], [.030, .025, .013, .003]), 8); q = Part(a, f, (0.55, 0.48, 0.36), 0, PLASTIC, bone=I['head'], nb=NB)
        q.c[:, :3] *= np.interp(np.linalg.norm(q.p - c[0], axis=1), [0, .12, .2], [1, .8, .22])[:, None]; out += M(q)
    # Leather collar and a Swiss bell under the throat.
    d = np.array([0, -0.30, 0.954]); o = np.array([0, 1.15, -0.86]); up = np.array([0, 0.954, 0.30]); q = skin - o; near = (np.abs(q @ d) < 0.03) & (skin[:, 1] > 0.80) & (skin[:, 2] < -0.70) & (np.abs(skin[:, 0]) < 0.22)
    ang = np.arctan2(q[near, 0], q[near] @ up); rad = np.hypot(q[near, 0], q[near] @ up); a = np.arange(28) / 28 * 2 * np.pi
    r = np.array([rad[np.abs(np.angle(np.exp(1j * (ang - t)))) < 0.22].max(initial=0.1) for t in a]) + 0.007; r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4 + 0.004
    ring = o + np.outer(np.sin(a) * r, (1, 0, 0)) + np.outer(np.cos(a) * r, up); outw = np.outer(np.sin(a), (1, 0, 0)) + np.outer(np.cos(a), up)
    R = np.stack([ring - d * 0.028, ring + outw * 0.009 - d * 0.026, ring + outw * 0.009 + d * 0.026, ring + d * 0.028], 1); a_, f = loft(np.concatenate([R, R[:1]]), cap=False)
    out.append(Part(a_, f, (0.085, 0.040, 0.018), 0, CLOTH, bone=I['neck2'], nb=NB)); low = ring[14]
    c = low + (0, 0.004, 0.0); S = [(0.000, .030, .020), (-.010, .046, .030), (-.070, .056, .040), (-.120, .062, .048), (-.150, .074, .058)]
    p, f = loft(np.array([superring(c + (0, y, 0), (1, 0, 0), (0, 0, 1), a, b, 14, 2.6) for y, a, b in S])); out.append(Part(p, f, (0.42, 0.33, 0.17), 0, METAL, bone=I['neck2'], nb=NB, crease=50))
    return out


def _mirror(q):
    m = q.mirror(); sw = [I[b[:-1] + {'L': 'R', 'R': 'L'}[b[-1]]] if b.endswith(('_L', '_R')) else I[b] for b in BONES]; m.w = m.w[:, sw]
    return m


def tail():
    c = CubicSpline(np.arange(6), [(0, 1.355, 0.90), (0, 1.325, 0.985), (0, 1.18, 1.030), (0, 0.98, 1.035), (0, 0.78, 1.035), (0, 0.60, 1.030)])(np.linspace(0, 5, 16))
    p, f = tube(c, np.interp(np.linspace(0, 1, 16), [0, .1, .4, 1], [.040, .030, .021, .013]), 8); y = p[:, 1]
    w = np.zeros((len(p), NB)); a = np.clip((1.10 - y) / 0.16, 0, 1); b = np.clip((0.80 - y) / 0.16, 0, 1); hip = np.clip((0.97 - p[:, 2]) / 0.05, 0, 1) * (y > 1.25)
    w[:, I['tail3']] = b; w[:, I['tail2']] = a * (1 - b); w[:, I['tail1']] = (1 - a) * (1 - hip); w[:, I['hips']] += (1 - a) * hip
    out = [Part(p, f, (0.0, 0, 0.6), 0, COAT, w=w)]
    # Switch: a tapering tuft.
    t = np.linspace(0, 1, 7); R = np.array([superring((0.006 * np.sin(5 * k), 0.62 - 0.27 * k, 1.030 - 0.02 * k), (1, 0, 0), (0, 0, 1), r, r * 0.85, 9) for k, r in zip(t, [.014, .026, .036, .038, .032, .020, .003])])
    p, f = loft(R); out.append(Part(p, f, (1.0, 0, 0), 0, COAT, bone=I['tail3'], nb=NB))
    return out


def build():
    sculpt(); B = np.array(BLOBS); h = 0.0125
    xs = np.arange(-0.46, 0.46 + h, h); ys = np.arange(-0.03, 1.56, h); zs = np.arange(-1.72, 1.12, h)
    D = field(B, xs, ys, zs)
    p, f, _, _ = marching_cubes(D, 0.0, spacing=(h, h, h)); p = p + (xs[0], ys[0], zs[0]); f = f[:, ::-1].copy()
    if np.einsum('ij,ij->', p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])) < 0: f = f[:, ::-1].copy()
    # Only the outer skin.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = edges(f); _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(p),) * 2)); big = np.bincount(lab).argmax(); keep = lab == big
    idx = np.cumsum(keep) - 1; f = idx[f[keep[f].all(1)]]; p = p[keep]; e = edges(f)
    p = smooth(p, e, 0.5, 4)
    p[:, 1] = np.maximum(p[:, 1], 0.0)
    x, y, z = p.T; n = normals(p, f); c = np.zeros((len(p), 3)); ss = lambda a, b, v: np.clip((v - a) / (b - a), 0, 1)
    # Light: face, everything below knee and hock, belly line, udder.
    face = ss(-1.10, -1.20, z); leg = np.where(z < 0.1, ss(0.52, 0.40, y), ss(0.66, 0.50, y)); belly = ss(0.72, 0.62, y) * ss(0.0, -0.55, n[:, 1])
    c[:, 0] = np.maximum.reduce([face, leg * (y < 0.7), belly * 0.9, ss(0.86, 0.72, y) * (z > 0.42) * (z < 0.84) * (np.abs(x) < 0.17)])
    c[:, 2] = ss(1.24, 1.34, y) * (z > -0.7)
    muzzle = np.maximum(ss(-1.555, -1.590, z), 0) * ss(1.27, 1.22, y); hoof = ss(0.066, 0.052, y); lids = ss(0.042, 0.026, np.linalg.norm(np.stack([np.abs(x) - 0.092, y - 1.338, z + 1.262], 1), axis=1))
    c[:, 1] = np.maximum.reduce([muzzle, hoof, lids])
    q = Part(p, f, c, 0, COAT, w=body_weights(p, e))
    m = join([q] + head_kit(p) + tail())
    bare = m.m[:, 1] == COAT
    ao = occlusion((m.p, m.f), m.p, m.n, cell=0.02, reach=0.45, floor=0.0, strength=0.9); m.c[:, 3] = ao
    return m


# Motion --------------------------------------------------------------------------------------------------------------------

REST = {b: np.array(JOINT[b], float) for b in BONES}


def solve(local, move=(0, 0, 0)):
    G, P = {}, {}
    for b in BONES:
        q = PARENT[b]; L = local.get(b, np.eye(3))
        if q is None: G[b] = L; P[b] = REST[b] + np.asarray(move, float)
        else: G[b] = G[q] @ L; P[b] = G[q] @ (REST[b] - REST[q]) + P[q]
    return G, P


def pack(G, P):
    return np.array([mat_quat(G[b]) for b in BONES]), np.array([P[b] - G[b] @ REST[b] for b in BONES])


def leg_ik(kind, sd, G, P, foot, lift):
    """Bends one leg so that its foot reaches `foot`. Two long bones by the law of cosines, the last one stays near vertical."""
    a, b, c = (f'{kind}_{sd}', f'{kind}shin_{sd}', f'{kind}foot_{sd}' if kind == 'fore' else f'{kind}cannon_{sd}')
    swing = foot[2] - TIP[c][2]; P[a] = P[a] + (0, -0.12 * swing * swing, (0.36 if kind == 'fore' else 0.10) * swing)
    hip = P[a]; par = G['chest' if kind == 'fore' else 'hips']
    sole = np.array(TIP[c], float); l3 = REST[c] - sole
    if kind == 'fore': up = rx(-38 * lift) @ l3
    else: up = rx(24 * lift) @ l3
    ank = foot + up; d = ank - hip; L1 = np.linalg.norm(REST[b] - REST[a]); L2 = np.linalg.norm(REST[c] - REST[b]); D = np.clip(np.linalg.norm(d), abs(L1 - L2) + 0.01, L1 + L2 - 0.002); d = d / np.linalg.norm(d)
    k = (L1 * L1 + D * D - L2 * L2) / (2 * L1 * D); pole = np.array([0, 0, -1.0]); pole -= (pole @ d) * d; pole /= np.linalg.norm(pole)
    knee = hip + d * k * L1 + pole * np.sqrt(max(1 - k * k, 0)) * L1; ank = hip + d * D
    from human import between
    G[a] = between(par @ (REST[b] - REST[a]), knee - hip) @ par; P[b] = knee
    G[b] = between(G[a] @ (REST[c] - REST[b]), ank - knee) @ G[a]; P[c] = ank
    G[c] = rx(-38 * lift if kind == 'fore' else 24 * lift)


def neck_pose(down, side=0.0, nod=0.0, ear=(0, 0), chew=0.0, tail_=(0, 0)):
    """down 0: head carried level, 1: muzzle in the grass, -0.25: looking up."""
    L = {'chest': rx(-3.6 * np.clip(down, 0, 1)), 'neck1': rx(-55 * down) @ ry(side * 0.35), 'neck2': rx(-26 * down) @ ry(side * 0.35), 'head': rx(9 * down + nod) @ ry(side * 0.3) @ rz(side * 0.12), 'jaw': ry(3.0 * chew) @ rx(-5.0 * abs(chew))}
    for s, e in zip('LR', ear): L[f'ear_{s}'] = ry((1 if s == 'L' else -1) * e) @ rz((1 if s == 'L' else -1) * -e * 0.4)
    L['tail1'] = rz(tail_[0] * 0.5) @ rx(tail_[1]); L['tail2'] = rz(tail_[0]); L['tail3'] = rz(tail_[0] * 1.3)
    return L


def plant(G, P, feet):
    for kind in ('fore', 'hind'):
        for sd in 'LR': leg_ik(kind, sd, G, P, *feet[kind, sd])


SOLE = {(k, s): np.array(TIP[f'{k}foot_{s}' if k == 'fore' else f'{k}cannon_{s}'], float) for k in ('fore', 'hind') for s in 'LR'}


# Grazing cows stand with one fore foot ahead of the other.
STANCE = {('fore', 'L'): np.array([0, 0, -0.17]), ('fore', 'R'): np.array([0, 0, 0.12]), ('hind', 'L'): np.array([0, 0, 0.05]), ('hind', 'R'): np.array([0, 0, -0.11])}


def noise1(rng, n, waves):
    t = np.arange(n) / n * 2 * np.pi
    return sum(a * np.sin(k * t + rng.uniform(0, 6.28)) for k, a in waves)


def standing(seconds, fps, seed, plan):
    """plan: list of (seconds, how far the head is down, sideways) key poses; loops."""
    n = int(seconds * fps); rng = np.random.default_rng(seed); t = np.arange(n) / fps
    ks = np.cumsum([0] + [p[0] for p in plan]); assert abs(ks[-1] - seconds) < 1e-6, ks[-1]
    down = np.empty(n); side = np.empty(n)
    for i, (_, d, s) in enumerate(plan):
        d0, s0 = plan[i - 1][1:]; sel = (t >= ks[i]) & (t < ks[i + 1]); u = np.clip((t[sel] - ks[i]) / 1.5, 0, 1); u = u * u * (3 - 2 * u); down[sel] = d0 + (d - d0) * u; side[sel] = s0 + (s - s0) * u
    graze = np.clip((down - 0.7) / 0.3, 0, 1)
    tug = graze * np.maximum(noise1(rng, n, [(int(seconds * 0.9), 1.0), (int(seconds * 1.3), 0.6)]), 0)            # tearing off grass
    swing = graze * noise1(rng, n, [(int(seconds * 0.12) + 1, 9), (int(seconds * 0.31) + 1, 6)])
    chew = np.where(graze < 0.5, np.sin(2 * np.pi * np.round(seconds * 1.05) * t / seconds), 0.5 * np.sin(2 * np.pi * np.round(seconds * 1.6) * t / seconds))
    ears = [np.zeros(n), np.zeros(n)]; tail_ = np.zeros(n)
    for e in ears:
        for _ in range(int(seconds / 5)): c = rng.uniform(0, seconds); e += 34 * np.exp(-((t - c) / 0.16) ** 2) - 14 * np.exp(-((t - c - 0.35) / 0.2) ** 2)
    for _ in range(int(seconds / 6)):
        c = rng.uniform(1, seconds - 1); s = rng.choice((-1, 1)); tail_ += s * (30 * np.exp(-((t - c) / 0.35) ** 2) - 34 * np.exp(-((t - c - 0.8) / 0.4) ** 2) + 12 * np.exp(-((t - c - 1.6) / 0.4) ** 2))
    sway = noise1(rng, n, [(2, 0.012), (3, 0.008)])
    Q, T = [], []
    for i in list(range(n)) + [0]:
        L = neck_pose(down[i] + 0.035 * tug[i], side[i] + swing[i], -5 * tug[i], (ears[0][i], ears[1][i]), chew[i], (tail_[i], 0))
        G, P = solve(L, (sway[i], 0, 0)); plant(G, P, {k: (v + STANCE[k], 0.0) for k, v in SOLE.items()}); q, tt = pack(G, P); Q.append(q); T.append(tt)
    return fps, continuous(np.array(Q)), np.array(T)


def walking(n=30, stride=1.12, duty=0.64):
    """Four-beat walk: left hind, left fore, right hind, right fore. Head nods with every fore step."""
    phase = {('hind', 'L'): 0.0, ('fore', 'L'): 0.24, ('hind', 'R'): 0.5, ('fore', 'R'): 0.74}; Q, T = [], []
    for i in list(range(n)) + [0]:
        u = i / n; w = 2 * np.pi * u
        L = neck_pose(0.20 + 0.045 * np.sin(2 * w + 1.0), 2.0 * np.sin(w), 0, (0, 0), 0, (7 * np.sin(w + 0.6), 0))
        L['hips'] = rz(1.8 * np.sin(w + 0.3)) @ ry(2.2 * np.sin(w)); L['loin'] = ry(-2.0 * np.sin(w)); L['chest'] = ry(-1.2 * np.sin(w)) @ rz(-1.5 * np.sin(w)); L['neck1'] = L['neck1'] @ rx(2)
        G, P = solve(L, (0.012 * np.sin(w), -0.012 + 0.008 * np.sin(2 * w), 0)); feet = {}
        for k, o in phase.items():
            q = (u - o) % 1.0; s = SOLE[k].copy()
            if q < duty: s[2] += stride * duty * (q / duty - 0.5); lift = 0.0
            else: r = (q - duty) / (1 - duty); e = r * r * (3 - 2 * r); s[2] += stride * duty * (0.5 - e); lift = np.sin(np.pi * r) ** 0.8; s[1] += 0.085 * lift
            s[0] *= 0.86; s[2] -= 0.11 if k[0] == 'hind' else 0.04; feet[k] = (s, lift)
        plant(G, P, feet); q, tt = pack(G, P); Q.append(q); T.append(tt)
    return n, continuous(np.array(Q)), np.array(T)


def main():
    m = build(); lods = [simplify(m, k) for k in (10000, 3200, 760, 130)]
    graze = [(7, 1, 0), (9, 1, 9), (6, 1, -8), (4.5, 0.05, 22), (4, 0.0, -10), (8, 1, -12), (7.5, 1, 6), (3.5, -0.10, 38), (3, 0.02, 30), (7.5, 1, 0)]
    alert = [(6, 0.0, 0), (5, 0.12, 24), (6, -0.08, -18), (4, 0.0, -34), (6, 0.18, 8), (5, 0.02, 14)]
    save(f'{sys.argv[1]}/mesh_cow.npz', lods, dict(graze=standing(60, 10, 4, graze), alert=standing(32, 10, 9, alert), walk=walking()), dict(stride=[1.12]), [REST[b] for b in BONES])


if __name__ == '__main__':
    main()
