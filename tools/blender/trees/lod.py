"""Mesh levels of detail taken from the reference tree.

Every level is opaque triangles. A level keeps a systematic sample of the needle shoots (or leaves), drawn in proportion to
how much of them one can see, and grows each survivor so that the level covers the same pixels as the reference tree.
The growth factor is measured with the rasteriser, not guessed.
"""
import math
import numpy as np
import conifer
import mesh as M
from core import raster_views, tube, view_basis

VIEWS = [(math.radians(a), math.radians(e)) for a, e in ((10, 0), (100, 0), (190, 20), (280, 25), (55, 50), (235, 85))]


def frame_for(P, H):
    """One frame (half extents) per view that holds every level of a tree."""
    c = np.array([0, H * .5, 0], np.float32)
    R = np.stack([view_basis(a, e) for a, e in VIEWS])
    half = np.array([[np.abs((P - c) @ r[0]).max() * 1.03, np.abs((P - c) @ r[1]).max() * 1.03] for r in R], np.float32)
    return c, R, half


def coverage(P, T, fr, ppm=24):
    """Covered area in m2 per view."""
    c, R, half = fr
    out = []
    for v in range(len(R)):
        W, H = int(2 * half[v, 0] * ppm), int(2 * half[v, 1] * ppm)
        ids, _, _, _ = raster_views(P, T, R[v:v + 1], c, half[v:v + 1], W, H)
        out.append((ids[0] >= 0).sum() / ppm ** 2)
    return np.array(out)


def pick(weight, n, rng):
    """Systematic sample in the given order: evenly spread over the summed weight. Returns indices and copies."""
    w = np.maximum(weight, 0)
    cs = np.cumsum(w)
    q = (np.arange(n) + rng.random()) / n * cs[-1]
    return np.searchsorted(cs, q)


def shoots_to_tris(a, b, w, face, rng, roll=0.5):
    """One triangle per shoot: wide at the base, pointed at the tip, turned mostly towards the open side."""
    ax = M.unit(b - a)
    f = face + rng.normal(size=a.shape) * roll
    side = M.unit(np.cross(ax, f))
    d = side * (w * 0.5)[:, None]
    P = np.stack([a - d, a + d, b], 1).reshape(-1, 3)
    return P.astype(np.float32), np.arange(len(P)).reshape(-1, 3).astype(np.int32)


def elements_shoots(sk, p, vol, n, rng):
    """Single needle shoots, sampled by visible area. For the close level."""
    ph, prP, prR, prL, prT, prK, seP, seL, seI, seS, a, b, w, c, s, k = sk
    pid = M.branch_ids(sk)
    f = np.nonzero(k == 0)[0]
    ao, _, bent = M.light(vol, (a[f] + b[f]) * .5)
    ln = np.linalg.norm(b[f] - a[f], axis=1)
    weight = ln * w[f] * (0.04 + np.clip((ao - 0.015) / 0.12, 0, 1))
    order = np.lexsort((np.arange(len(f)), s[f], pid[f]))
    j = order[np.clip(pick(weight[order], n, rng), 0, len(f) - 1)]
    i = f[j]
    return dict(A=a[i], B=b[i], W=w[i], F=M.unit(bent[j] + 1e-6), C=np.stack([c[i, 0], c[i, 0], c[i, 1]], 1), I=pid[i], anchor=.35)


def elements_branchlets(sk, p, vol, n, rng):
    """Whole hanging branchlets plus the outer end of every branch. For the middle level."""
    ph, prP, prR, prL, prT, prK, seP, seL, seI, seS, a, b, w, c, s, k = sk
    live = np.nonzero(prK == 0)[0]
    A1 = prP[live][:, 4] * .6 + prP[live][:, 3] * .4
    B1 = prP[live][:, -1] + M.unit(prP[live][:, -1] - prP[live][:, -2]) * .10
    top = prT[live] < .10
    A1[top] = prP[live][top, 0]
    n2 = n - len(live)
    mid = seP[:, 3]
    ao, _, bent = M.light(vol, mid)
    ao0, _, bent0 = M.light(vol, B1)
    weight = seL ** 1.5 * (0.03 + np.clip((ao - .02) / .14, 0, 1))
    order = np.lexsort((seS, seI))
    j = order[np.clip(pick(weight[order], n2, rng), 0, len(order) - 1)]
    # copies of the same branchlet are spread along the branch
    off = rng.normal(size=(n2, 3)) * .05
    ax = M.unit(seP[j, -1] - seP[j, 0])
    A2 = seP[j, 0] + off
    B2 = seP[j, -1] + ax * .07 + off
    tone = rng.normal(size=n2) * .07
    C2 = np.stack([.18 + tone, .18 + tone, .74 + tone + .15 * seS[j]], 1)
    C1 = np.tile([.35, .35, .95], (len(live), 1))
    return dict(A=np.concatenate([A1, A2]), B=np.concatenate([B1, B2]), W=np.concatenate([np.full(len(live), .075), .045 + .10 * seL[j]]),
                F=M.unit(np.concatenate([bent0, bent[j]]) + 1e-6), C=np.clip(np.concatenate([C1, C2]), 0, 1), I=np.concatenate([live, seI[j]]), anchor=.5)


def elements_roofs(sk, p, vol, n, rng):
    """Every branch as a small roof: a ridge along the branch and two eaves where its branchlets end. For the far level."""
    ph, prP, prR, prL, prT, prK, seP, seL, seI, seS, a, b, w, c, s, k = sk
    live = np.nonzero(prK == 0)[0]
    ao, _, bent = M.light(vol, prP[live][:, 6])
    score = prL[live] * (.15 + np.clip(ao / .2, 0, 1))
    pieces = np.maximum(1, np.floor(score / score.sum() * (n / 2) * 1.0)).astype(int)
    while pieces.sum() * 2 > n:
        pieces[np.argmax(pieces / score)] -= 1
    while pieces.sum() * 2 < n - 1:
        pieces[np.argmin(pieces / score)] += 1
    q = [[], [], [], [], []]
    for i, m in zip(live, pieces):
        if m == 0:
            continue
        own = np.nonzero(seI == i)[0]
        lat = M.unit(np.cross(M.unit(prP[i, -1] - prP[i, 0]), [0, 1, 0]))
        s0 = .02 if prT[i] < .12 else .16
        cuts = np.linspace(s0, 1, m + 1)

        def at(u):
            f = u * (conifer.PP - 1)
            e = min(conifer.PP - 2, int(f))
            return prP[i, e] * (1 - f + e) + prP[i, e + 1] * (f - e)
        tipv = M.unit(prP[i, -1] - prP[i, -2])
        for g in range(m):
            u0, u1 = cuts[g] - (.10 if g else 0), cuts[g + 1]
            I, T = at(max(0, u0)), at(u1) + (tipv * .12 if g == m - 1 else 0)
            near = own[(seS[own] >= u0 - .05) & (seS[own] <= u1 + .05)]
            for sd in (-1, 1):
                e = I + (T - I) * .62 + lat * sd * .12 + np.array([0, -.10, 0])
                if len(near):
                    side = near[((seP[near, -1] - seP[near, 0]) @ lat) * sd > 0]
                    if len(side):
                        e = seP[side, -1].mean(0) * .75 + seP[side[np.argmax(seL[side])], -1] * .25
                q[0].append(I)
                q[1].append(T)
                q[2].append(e)
                q[3].append(i)
                tn = rng.normal() * .06
                q[4].append([.20 + tn, .62 + tn + (.15 if g == m - 1 else 0), .52 + tn])
    I, T, E = (np.array(x) for x in q[:3])
    return dict(tri=np.stack([I, T, E], 1), C=np.clip(np.array(q[4]), 0, 1), I=np.array(q[3]))


def stem_light(m, n, ys, sides, light):
    """A coarse stem has few rings, so each ring gets the light averaged half a segment up and down instead of only its own."""
    ys = np.asarray(ys, float)
    P = m['P'][:n].copy()
    up = np.repeat(np.diff(ys, append=ys[-1]) * .5, sides)
    dn = np.repeat(np.diff(ys, prepend=ys[0]) * .5, sides)
    A = Y = 0
    for u in (-.9, -.6, -.3, 0, .3, .6, .9):
        q = P.copy()
        q[:, 1] += np.where(u > 0, up, dn) * u
        a, y, _ = light(q.astype(np.float32))
        A, Y = A + a / 7, Y + y / 7
    m['A'][:n], m['Y'][:n] = A, Y


def conifer_level(sk, p, vol, hero_cov, fr, target, spec, seed=1, log=print):
    """spec: trunk (sides, segments), wood (sides, segments, how many primaries), twigs, cones, grow (length exponent)."""
    ph, prP, prR, prL, prT, prK, seP, seL, seI, seS, a, b, w, c, s, k = sk
    rng = np.random.default_rng(seed)
    bp = M.phases(len(prP))
    pid = M.branch_ids(sk)
    base = M.empty()

    # trunk
    sides, segs = spec['trunk']
    ys = np.concatenate([[-1.2], (np.linspace(0, 1, segs) ** 1.25 if segs > 4 else np.linspace(0, 1, segs)) * p.H])
    if segs > 8:
        ys = np.insert(ys, 2, [0.35, 0.9])
        ys = np.unique(ys)
    cc = np.array([conifer.trunk_at(max(y, 0.0), p.H, p.sway, ph) for y in ys])
    rr = np.array([conifer.trunk_radius(y, p.H, p.r0) for y in ys])
    V, N, T, S = tube(np.stack([cc[:, 0], ys, cc[:, 1]], 1), rr * (1 / math.cos(math.pi / sides)) ** .5, sides, True)
    M.add(base, V, T, N, 0.5, M.WOOD)

    # branches, the ones that can be seen first
    bs, bseg, bn = spec['wood']
    if bn:
        ao, _, _ = M.light(vol, prP[:, conifer.PP // 2])
        score = ao * prR * prL * np.where(prK == 1, 1.6, 1.0)
        for i in np.argsort(-score)[:bn]:
            idx = np.linspace(0, (conifer.PP - 1) * (1.0 if prK[i] else 0.8), bseg + 1).round().astype(int)
            r = prR[i] * np.linspace(1, 0.15, bseg + 1)
            V, N, T, S = tube(prP[i][idx], np.maximum(r, spec.get('minr', 0)), bs, True)
            M.add(base, V, T, N, 0.35 if prK[i] == 0 else 0.7, M.WOOD, bp[i], S * min(1, prL[i] / 4))

    def extra(kind, n, mat, wmin, planes):
        f = np.nonzero(k == kind)[0]
        if not n or not len(f):
            return
        if len(f) > n:
            ao, _, _ = M.light(vol, a[f])
            f = f[np.sort(np.argsort(-(ao + rng.random(len(f)) * .2))[:n])]
        g = max(1.0, wmin / float(w[f].mean()))
        V, T = M.shoot_kites(a[f], b[f], w[f] * g, np.tile([.4, .3, .8], (len(f), 1)), planes, .45 if kind == 2 else .1)
        M.add(base, V, T, None, np.tile(np.repeat(c[f, 0], 4), planes), mat, np.tile(np.repeat(bp[np.maximum(pid[f], -1)], 4), planes),
              M.branch_flex(sk, V, np.tile(np.repeat(pid[f], 4), planes)))
    extra(1, spec.get('twigs', 0), M.TWIG, spec.get('twig_w', .012), 1)
    extra(2, spec.get('cones', 0), M.CONE, spec.get('cone_w', .03), 2)
    base = M.done(base)
    fixed = len(base['T'])
    n = target - fixed
    assert n > 0, (target, fixed)
    q = {'shoots': elements_shoots, 'branchlets': elements_branchlets, 'roofs': elements_roofs}[spec['use']](sk, p, vol, n, rng)
    e = spec.get('grow', .35)

    def make(g):
        """g is the area growth of every survivor."""
        if 'tri' in q:
            t = q['tri']
            m = t.mean(1, keepdims=True)
            ax = M.unit(t[:, 1] - t[:, 0])[:, None]
            d = t - m
            along = (d * ax).sum(-1, keepdims=True) * ax
            V = m + along * g ** e + (d - along) * g ** (1 - e)
            return V.reshape(-1, 3).astype(np.float32), np.arange(len(t) * 3).reshape(-1, 3).astype(np.int32)
        fl, fw = g ** e, g ** (1 - e)
        d = (q['B'] - q['A']) * fl
        o = q['A'] + (q['B'] - q['A']) * q['anchor']
        r2 = np.random.default_rng(seed + 5)
        return shoots_to_tris((o - d * q['anchor']).astype(np.float32), (o + d * (1 - q['anchor'])).astype(np.float32), q['W'] * fw, q['F'], r2, spec.get('roll', .55))

    lo, hi = 0.2, 400.0
    want = hero_cov.sum()
    for _ in range(11):
        g = math.sqrt(lo * hi)
        V, T = make(g)
        have = coverage(np.concatenate([base['P'], V]), np.concatenate([base['T'], T + len(base['P'])]), fr).sum()
        if have < want:
            lo = g
        else:
            hi = g
    V, T = make(g)
    m = {x: [v] for x, v in base.items()}
    m['n'] = len(base['P'])
    pv = np.repeat(q['I'], 3)
    M.add(m, V, T, None, q['C'].reshape(-1), M.FOLIAGE, bp[np.maximum(pv, -1)], M.branch_flex(sk, V, pv))
    m = M.done(m)
    uv = np.zeros((len(m['P']), 2), np.float32)
    uv[len(base['P']):] = metric_uv(V, 'tri' in q)
    m['UV'] = uv
    # light nearer to the element centre, so that a triangle does not straddle light and dark
    nb = len(base['P'])
    Pm = m['P'].copy()
    Pm[nb:] = np.repeat(V.reshape(-1, 3, 3).mean(1), 3, 0) * .5 + V * .5
    h = dict(m, P=Pm)
    M.shade(h, vol, 1.0)
    for key in 'NAYS':
        m[key] = h[key]
    stem_light(m, sides * len(ys), ys, sides, lambda q: M.light(vol, q))
    if len(m['T']) < target:
        m['T'] = np.concatenate([m['T'], np.zeros((target - len(m['T']), 3), np.int32)])
    cv = coverage(m['P'], m['T'], fr)
    X = V.reshape(-1, 3, 3)
    ed = np.linalg.norm(X - np.roll(X, 1, 1), axis=2)
    log(f'  level {target}: fixed {fixed} foliage {n} growth {g:.2f} longest edge {np.median(ed.max(1)) * 100:.0f} cm shortest {np.median(ed.min(1)) * 100:.0f} cm '
        f'coverage/reference {np.round(cv / hero_cov, 2)}')
    assert len(m['T']) == target
    return m



def metric_uv(V, ridge):
    """Texture coordinates in metres, v along the growth direction. ridge: the first edge is the direction, else base to tip."""
    X = V.reshape(-1, 3, 3)
    o = X[:, 0] if ridge else (X[:, 0] + X[:, 1]) * .5
    ax = M.unit((X[:, 1] if ridge else X[:, 2]) - o)
    nn = M.unit(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]))
    sd = np.cross(ax, nn)
    d = X - o[:, None]
    uv = np.stack([(d * sd[:, None]).sum(-1), (d * ax[:, None]).sum(-1)], -1)
    uv -= uv.min(1, keepdims=True)
    return uv.reshape(-1, 2).astype(np.float32)


SPECS = {
    # within some 20 m: every triangle stands for two or three shoots
    'near': dict(use='shoots', trunk=(12, 26), wood=(4, 5, 330), twigs=1800, twig_w=.009, cones=75, grow=.55, roll=.60),
    0: dict(use='shoots', trunk=(9, 20), wood=(3, 3, 250), twigs=500, twig_w=.014, cones=60, grow=.42, roll=.55),
    1: dict(use='branchlets', trunk=(5, 8), wood=(3, 1, 110), minr=.014, twigs=0, cones=40, cone_w=.05, grow=.30, roll=.50),
    2: dict(use='roofs', trunk=(3, 4), wood=(3, 1, 0), twigs=0, cones=0, grow=.25),
}
TARGET = {0: 32768, 1: 9216, 2: 2048}
NEAR = 98304
