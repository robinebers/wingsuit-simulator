"""Paraglider wing: ram-air canopy with real plan form, arc, airfoil, cell openings and a three-row line set.

Root frame of the glider: origin between the pilot's hip carabiners, +Y up along the lines, -Z forward, +X right, metres.
The canopy is stored without ballooning in its normals; the shader adds the bulge of each cell from the cell coordinate,
so that every level of detail shades alike. Level 0 also has the bulge in its geometry.

Canopy vertex: position, smooth normal, span (-1..1), chord (0 leading .. 1 trailing edge), cell (0..CELLS), layer
(0 upper, 1 lower, 2 inside of the openings, 3 tip rib).
Line vertex: both ends of the segment with their canopy coordinates, thickness and colour, see lines().

usage: python -I canopy.py <out.npz>
"""
import sys

import numpy as np

CELLS = 48
HALF = CELLS // 2
FLAT = 11.6            # flat span
ROOT = 2.78            # root chord
LINE = 7.0             # carabiner to canopy
ARC = np.radians(76)   # slope at the tip
TIP = 0.175            # tip chord / root chord
BULGE = 0.105          # height of the bulge / cell width


def cell_edges():
    """Flat span position (0..1) of the ribs of one half. Cells get narrower towards the tip."""
    k = (np.arange(HALF) + 0.5) / HALF
    w = 1 - 0.58 * k ** 3.2
    return np.r_[0, np.cumsum(w) / w.sum()]


EDGE = cell_edges()


def span_of(cell):
    """Cell coordinate 0..CELLS to signed flat span -1..1."""
    k = np.asarray(cell, float) - HALF
    return np.sign(k) * np.interp(np.abs(k), np.arange(HALF + 1), EDGE)


_x = np.linspace(0, 1, 2001)
_th = ARC * _x ** 1.22
_px = np.r_[0, np.cumsum(0.5 * (np.cos(_th[1:]) + np.cos(_th[:-1])))] * (_x[1] * FLAT / 2)
_py = -np.r_[0, np.cumsum(0.5 * (np.sin(_th[1:]) + np.sin(_th[:-1])))] * (_x[1] * FLAT / 2)


def section(u):
    """Rib frame at signed span u: quarter-chord point, chord length, arc angle, incidence."""
    a = np.abs(u)
    c = ROOT * (TIP + (1 - TIP) * np.sqrt(np.clip(1 - a ** 2.35, 0, 1)))
    q = np.stack([np.sign(u) * np.interp(a, _x, _px), np.interp(a, _x, _py), 0.74 * a ** 2.3], -1)
    return q, c, ARC * a ** 1.22 * np.sign(u), np.radians(1.5 + 2.5 * a ** 2)


def airfoil(v, upper, a):
    """Height over the chord line / chord, for chord position v. Thick, slightly reflexed, flat belly."""
    t = 0.172 - 0.03 * a
    yt = 5 * t * (0.2969 * np.sqrt(v) - 0.1260 * v - 0.3516 * v ** 2 + 0.2843 * v ** 3 - 0.1036 * v ** 4)
    yc = 4 * 0.036 * v * (1 - v) * (1.25 - 1.15 * v)
    return np.where(upper, yc + yt, yc - yt)


def skin(cell, v, upper):
    """Points of the skin without the ballooning between the ribs."""
    u = span_of(cell); q, c, th, inc = section(u)
    y = airfoil(v, upper, np.abs(u)) * c; z = (v - 0.25) * c
    # Nose-down incidence about the quarter chord, then into the arc.
    ci, si = np.cos(inc), np.sin(inc)
    yy, zz = y * ci + z * si, z * ci - y * si
    p = np.empty(np.broadcast(cell, v).shape + (3,))
    p[..., 0] = q[..., 0] + yy * np.sin(th)
    p[..., 1] = q[..., 1] + yy * np.cos(th) + LINE
    p[..., 2] = q[..., 2] + zz - 0.10
    return p


def surface(cell, v, upper, bulge=0.0):
    """Points of the skin. bulge = 1 adds the ballooning, outwards along the normal, zero at every rib."""
    p = skin(cell, v, upper)
    if bulge:
        f = cell - np.floor(cell); k = np.clip(np.floor(cell).astype(int), 0, CELLS - 1)
        w = np.abs(span_of(k + 1.0) - span_of(k * 1.0)) * FLAT / 2
        prof = np.where(upper, 1.0, 0.78) * np.clip(1.12 - v, 0, 1) ** 0.6
        prof = np.where(v < 0.02, 1.0 - (1 - prof) * np.clip(v / 0.02, 0, 1), prof)     # both skins meet at the nose
        prof = np.where(v > 0.995, 0.16, prof)
        h = bulge * BULGE * w * (1 - (2 * f - 1) ** 2) * prof
        p = p + smooth_normal(cell, v, upper) * h[..., None]
    return p


def smooth_normal(cell, v, upper):
    e = 0.02; g = 0.003
    c0 = np.clip(cell - e, 0, CELLS); c1 = np.clip(cell + e, 0, CELLS)
    v0 = np.clip(v - g, 0, 1); v1 = np.clip(v + g, 0, 1)
    nose = v < g                                                       # across the leading edge from one skin to the other
    a = skin(c1, v, upper) - skin(c0, v, upper)
    b = np.where(nose[..., None], skin(cell, np.full_like(v, g), np.ones_like(upper)) - skin(cell, np.full_like(v, g), np.zeros_like(upper)),
                 skin(cell, v1, upper) - skin(cell, v0, upper))
    n = np.cross(b, a) * np.where(upper | nose, 1.0, -1.0)[..., None]
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def chord_steps(n, lower):
    """Chord positions, dense at the nose. The lower skin starts behind the opening."""
    t = np.linspace(0, 1, n + 1)
    if lower:
        return 0.055 + (1 - 0.055) * t ** 1.15
    return np.clip(t ** 1.9, 0.0, 1)


def grid(cells, vs, upper, layer, bulge, flip):
    C, Vv = np.meshgrid(cells, vs, indexing='ij')
    U = np.full(C.shape, upper)
    p = surface(C, Vv, U, bulge)
    n = smooth_normal(C, Vv, U)
    a, b = C.shape
    i = np.arange((a - 1) * b).reshape(a - 1, b)[:, :-1].ravel()
    quad = np.stack([i, i + 1, i + b + 1, i + b], 1)
    if flip:
        quad = quad[:, ::-1]
    f = np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
    at = np.stack([span_of(C), Vv, C, np.full(C.shape, float(layer))], -1)
    return p.reshape(-1, 3), n.reshape(-1, 3), at.reshape(-1, 4), f


def nose(cells, n, bulge, flip):
    """Underside of the nose between the leading edge and the opening."""
    return grid(cells, np.linspace(0, 0.014, n + 1), False, 1, bulge, flip)


def openings(cells_per, bulge):
    """Pocket behind each cell opening: a mouth ring that tapers into the dark inside. Cells near the tips are closed."""
    P, N, A, F = [], [], [], []; base = 0
    for k in range(CELLS):
        shut = abs(k + 0.5 - HALF) > HALF - 5
        s = np.linspace(0.0, 1.0, cells_per + 1)
        up = np.stack([k + s, np.full_like(s, 0.014)], 1); lo = np.stack([k + s, np.full_like(s, 0.055)], 1)
        a = surface(up[:, 0], up[:, 1], np.full(len(s), False), bulge); b = surface(lo[:, 0], lo[:, 1], np.full(len(s), False), bulge)
        n = smooth_normal(up[:, 0], np.full(len(s), 0.03), np.full(len(s), False))
        if shut:
            rows = [a, b]; layers = [1, 1]
        else:
            mid = (a + b) / 2; m = mid.mean(0)
            deep = np.array([0, 0.03, 0.17])                                   # into the cell
            ina = a + (m - a) * 0.12 + deep; inb = b + (m - b) * 0.12 + deep
            rows = [a, ina, inb, b]; layers = [2, 2, 2, 2]
        for r, l in zip(rows, layers):
            P.append(r); N.append(n)
            A.append(np.stack([span_of(k + s), np.full_like(s, 0.03), k + s, np.full_like(s, float(l))], 1))
        w = len(s)
        for j in range(len(rows) - 1):
            i = base + j * w + np.arange(w - 1)
            F.append(np.stack([i, i + w, i + w + 1], 1)); F.append(np.stack([i, i + w + 1, i + 1], 1))
        base += w * len(rows)
    return np.concatenate(P), np.concatenate(N), np.concatenate(A), np.concatenate(F)[:, ::-1]


def tips(n):
    """The outermost ribs."""
    P, N, A, F = [], [], [], []; base = 0
    for c, sgn in ((0.0, -1), (float(CELLS), 1)):
        v = np.linspace(0, 1, n + 1) ** 1.5
        a = surface(np.full_like(v, c), v, np.full(len(v), True)); b = surface(np.full_like(v, c), v, np.full(len(v), False))
        th = section(np.array([sgn * 1.0]))[2][0]
        nn = np.tile([np.cos(th) * sgn, -abs(np.sin(th)), 0.0], (2 * len(v), 1))
        P += [a, b]; N.append(nn)
        A.append(np.stack([np.full(2 * len(v), sgn * 1.0), np.r_[v, v], np.full(2 * len(v), c), np.full(2 * len(v), 3.0)], 1))
        i = base + np.arange(n); w = len(v)
        f = np.concatenate([np.stack([i, i + 1, i + w + 1], 1), np.stack([i, i + w + 1, i + w], 1)])
        F.append(f if sgn > 0 else f[:, ::-1]); base += 2 * w
    return np.concatenate(P), np.concatenate(N), np.concatenate(A), np.concatenate(F)


def canopy(per_cell, chord, pockets, bulge, every=1):
    if per_cell > 1:
        cells = np.concatenate([k + np.arange(per_cell) / per_cell for k in range(CELLS)] + [[CELLS]])
    else:
        cells = np.unique(np.r_[np.arange(0, CELLS + 1, every), CELLS]).astype(float)
    parts = [grid(cells, chord_steps(chord, False), True, 0, bulge, True), grid(cells, chord_steps(max(chord * 2 // 3, 2), True), False, 1, bulge, False)]
    if pockets:
        parts += [nose(cells, 2, bulge, False), openings(per_cell, bulge)]
    else:
        parts.append(grid(cells, np.array([0.0, 0.055]), False, 1, 0.0, False))
    parts.append(tips(8 if chord > 12 else 3))
    P, N, A, F, base = [], [], [], [], 0
    for p, n, a, f in parts:
        P.append(p); N.append(n); A.append(a); F.append(f + base); base += len(p)
    P, N, A, F = map(np.concatenate, (P, N, A, F))
    g = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    F = F[g > 1e-9]
    # The winding must agree with the stored normals.
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    bad = (fn * N[F].mean(1)).sum(1) < 0
    F[bad] = F[bad][:, ::-1]
    return P, N, A, F


# ---------------------------------------------------------------------------------------------------------------- lines

ROWS = {'A': (0.10, 0), 'B': (0.36, 1), 'C': (0.64, 2)}      # chord position, colour index
RISER = {'A': -0.055, 'B': 0.0, 'C': 0.055, 'K': 0.075}


def lines():
    """Segments as rows: ax ay az, bx by bz, span/chord/weight of a, span/chord/weight of b, radius (m), colour index.
    Weight says how much of the canopy's movement at that point the line follows."""
    out = []
    ribs = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]
    for side in (-1, 1):
        def canopy_pt(k, v, low=True):
            c = np.array([HALF + side * float(k)])
            return surface(c, np.array([v]), np.array([not low]))[0], (float(span_of(c)[0]), v)
        for row, (v, col) in ROWS.items():
            root = np.array([side * 0.215, 0.56, RISER[row]])
            for g in range(3):
                own = ribs[4 * g:4 * g + 4]
                pts = [canopy_pt(k, v) for k in own]
                mean = np.mean([p for p, _ in pts], 0); uv = np.mean([w for _, w in pts], 0)
                n1 = root + (mean - root) * 0.60
                out.append((*root, *n1, *uv, 0.0, *uv, 0.60, 0.00075 if g < 2 else 0.0006, col))
                for h in range(2):
                    two = pts[2 * h:2 * h + 2]
                    m2 = np.mean([p for p, _ in two], 0); uv2 = np.mean([w for _, w in two], 0)
                    n2 = n1 + (m2 - n1) * 0.56
                    out.append((*n1, *n2, *uv, 0.60, *uv2, 0.82, 0.0005, col))
                    for p, w in two:
                        out.append((*n2, *p, *uv2, 0.82, *w, 1.0, 0.0004, 4))
        # Stabilo: from the B riser to the wing tip.
        root = np.array([side * 0.225, 0.56, RISER['B']])
        pts = [canopy_pt(24, v) for v in (0.12, 0.45, 0.8)]
        mean = np.mean([p for p, _ in pts], 0); uv = np.mean([w for _, w in pts], 0); n1 = root + (mean - root) * 0.8
        out.append((*root, *n1, *uv, 0.0, *uv, 0.8, 0.0006, 3))
        for p, w in pts:
            out.append((*n1, *p, *uv, 0.8, *w, 1.0, 0.0004, 4))
        # Brakes: a fan along the trailing edge, one line through the pulley down to the hand.
        root = np.array([side * 0.225, 0.42, RISER['K']])
        fan = [2, 4, 6, 9, 12, 14, 16, 18, 20]
        pts = [canopy_pt(k, 1.0, True) for k in fan]
        mean = np.mean([p for p, _ in pts], 0); uv = np.mean([w for _, w in pts], 0); n1 = root + (mean - root) * 0.55
        out.append((*root, *n1, *uv, 0.0, *uv, 0.55, 0.0008, 5))
        for g in range(3):
            own = pts[3 * g:3 * g + 3]
            m2 = np.mean([p for p, _ in own], 0); uv2 = np.mean([w for _, w in own], 0); n2 = n1 + (m2 - n1) * 0.5
            out.append((*n1, *n2, *uv, 0.55, *uv2, 0.78, 0.0005, 5))
            for p, w in own:
                out.append((*n2, *p, *uv2, 0.78, *w, 1.0, 0.0004, 4))
        # Risers: webbing from the carabiner to the lines.
        for row in 'ABC':
            out.append((side * 0.205, 0.03, 0.0, side * 0.215, 0.56, RISER[row], 0, 0, 0, 0, 0, 0, 0.008, 6))
    return np.array(out, np.float32)


def build():
    lods = [canopy(4, 26, True, 1.0), canopy(1, 14, False, 0.0), canopy(1, 7, False, 0.0, 3), canopy(1, 4, False, 0.0, 6)]
    out = {}
    for i, (p, n, a, f) in enumerate(lods):
        out.update({f'p{i}': p.astype(np.float32), f'n{i}': n.astype(np.float32), f'a{i}': a.astype(np.float32), f'f{i}': f.astype(np.uint32)})
        print(f'canopy level {i}: {len(p)} vertices, {len(f)} triangles, size {np.ptp(p, axis=0).round(2)}')
    out['lines'] = lines()
    print('line segments', len(out['lines']))
    area = ROOT * FLAT / 2 * np.trapezoid(TIP + (1 - TIP) * np.sqrt(1 - _x ** 2.35), _x) * 2
    print(f'flat area {area:.1f} m2, flat span {FLAT} m, projected span {2 * _px[-1]:.2f} m, arc drop {-_py[-1]:.2f} m, flat aspect ratio {FLAT ** 2 / area:.2f}')
    return out


if __name__ == '__main__':
    np.savez_compressed(sys.argv[1], **build())
