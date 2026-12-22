"""Broadleaf trees and shrubs: branches by space colonisation inside a crown envelope, then leaves on the finest twigs.

Sycamore maple, beech, ash, green alder, and mountain pine (its brushes are handled as long upright leaves).
"""
import math
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
import mesh as M
from core import Volume, tube, raster_views


@dataclass
class Spec:
    H: float                 # height
    R: float                 # crown radius
    base: float              # clear stem
    r0: float                # stem radius at breast height
    widest: float = .42      # where the crown is widest, 0 bottom .. 1 top
    top: float = .75         # exponent of the upper outline, smaller is rounder
    low: float = .8          # exponent of the lower outline
    stems: int = 1
    lean: float = 0.0        # how far the stems of a shrub lean out
    points: int = 5200
    lump: float = .55        # strength of the billows
    lump_size: float = 2.6
    shell: float = .55       # share of growth near the surface
    step: float = .30
    leaves: int = 45000
    leaf_l: float = .13
    leaf_w: float = .14
    spread: float = .34      # leaf cluster radius around a twig end
    up: float = .45          # leaf normal: weight of up, outside, random
    out: float = .75
    rnd: float = .65
    brush: bool = False      # needle brushes that point up instead of flat leaves
    pal: str = 'maple'


def _noise(p, size, seed):
    """Smooth noise from random plane waves."""
    r = np.random.default_rng(seed)
    k = r.normal(size=(14, 3)) / size * 1.7
    ph = r.random(14) * 6.28
    return np.sin(p @ k.T + ph).mean(1) * 2.2


def envelope(s, y):
    """Crown radius fraction at height y."""
    t = np.clip((y - s.base) / (s.H - s.base), 0, 1)
    lo = np.clip(t / s.widest, 0, 1)
    foot = .32 if s.stems == 1 else .78
    hi = np.clip((1 - t) / (1 - s.widest), 0, 1)
    return np.where(t < s.widest, (foot + (1 - foot) * np.sin(lo * math.pi / 2) ** s.low), np.sin(hi * math.pi / 2) ** s.top)


def grow(s, seed):
    rng = np.random.default_rng(seed)
    # attraction points
    P = []
    while sum(map(len, P)) < s.points:
        q = rng.random((s.points * 6, 3))
        y = s.base + q[:, 0] * (s.H - s.base)
        a = q[:, 1] * 2 * math.pi
        u = np.where(rng.random(len(q)) < s.shell, .72 + .28 * q[:, 2], np.sqrt(q[:, 2]))
        r = u * envelope(s, y) * s.R
        p = np.stack([np.cos(a) * r, y, np.sin(a) * r], 1)
        # billows: the outline swells and shrinks, and growth concentrates in the swellings
        n = _noise(p, s.lump_size, seed + 3)
        keep = (rng.random(len(p)) < np.clip(.55 + s.lump * n * 1.5, .02, 1)) & (rng.random(len(p)) < envelope(s, y) + .12)
        k = 1 + .30 * s.lump * n[keep]
        c = np.array([0, s.base + (s.H - s.base) * .4, 0])
        P.append((p[keep] - c) * np.stack([k, 1 + (k - 1) * .5, k], 1) + c)
    P = np.concatenate(P)[:s.points]
    P[:, 1] = np.maximum(P[:, 1], .10 if s.H < 6 else s.base * .8)

    pos, par = [], []
    if s.stems == 1:
        n = max(3, int(s.base / s.step) + 2)
        b = rng.random(2) * 6.28
        for i in range(n):
            t = i / (n - 1)
            pos.append([math.sin(b[0] + t * 2) * .05 * s.base * t, t * s.base, math.sin(b[1] + t * 2.4) * .05 * s.base * t])
            par.append(i - 1)
    else:
        dirs = []
        for k in range(s.stems):
            az = 6.283 * k / s.stems + rng.normal() * .35
            l = s.lean * rng.uniform(.25, 1.1)
            d = M.unit(np.array([math.cos(az) * l, 1.0, math.sin(az) * l]))
            o = np.array([math.cos(az), 0, math.sin(az)]) * rng.uniform(.03, .22) * s.R * .5
            for i in range(3):
                pos.append(o + d * i * s.step)
                par.append(len(pos) - 2 if i else -1)
                dirs.append(d)
    pos = [np.array(p, float) for p in pos]
    if s.stems == 1:
        dirs = [np.array([0, 1.0, 0]) for _ in pos]
    alive = np.ones(len(P), bool)
    di, dk = s.step * 9, s.step * 1.7
    cap = 26000
    for it in range(170):
        A = P[alive]
        if len(A) < 8 or len(pos) > cap:
            break
        tree = cKDTree(np.array(pos))
        d, j = tree.query(A)
        near = d < (di if it > 12 else di * 3)
        if not near.any():
            break
        N = np.array(pos)
        v = M.unit(A[near] - N[j[near]])
        acc = np.zeros((len(pos), 3))
        np.add.at(acc, j[near], v)
        act = np.unique(j[near])
        D = M.unit(M.unit(acc[act]) + np.array(dirs)[act] * .55 + rng.normal(size=(len(act), 3)) * .16 + np.array([0, .10, 0]))
        new = N[act] + D * s.step
        # do not stack nodes on existing ones
        dd, _ = tree.query(new)
        ok = dd > s.step * .55
        for q, dr, pa in zip(new[ok], D[ok], act[ok]):
            pos.append(q)
            dirs.append(dr)
            par.append(int(pa))
        if not ok.any():
            break
        d2, _ = cKDTree(np.array(pos[-int(ok.sum()):])).query(P)
        alive &= d2 > dk
    pos = np.array(pos)
    par = np.array(par)
    n = len(pos)
    kids = np.zeros(n, int)
    np.add.at(kids, par[par >= 0], 1)
    tips = (kids == 0).astype(float)
    for i in range(n - 1, -1, -1):
        if par[i] >= 0:
            tips[par[i]] += tips[i]
    stem = tips[0] if s.stems == 1 else tips.max()
    rad = np.maximum(.006, s.r0 * (tips / stem) ** (1 / 2.25))
    # main limb of every node, for the wind phase
    limb = np.zeros(n, int)
    for i in range(n):
        if par[i] < 0:
            limb[i] = i
        elif tips[i] < stem * .16 and tips[par[i]] >= stem * .16:
            limb[i] = i
        else:
            limb[i] = limb[par[i]]

    # leaves sit on the finest twigs
    fine = np.nonzero((tips <= 2) & (pos[:, 1] > (s.base * .8 if s.stems == 1 else .06)))[0]
    w = np.where(kids[fine] == 0, 1.0, .45)
    pick = rng.choice(fine, s.leaves, p=w / w.sum())
    d = M.unit(pos[pick] - pos[np.maximum(par[pick], 0)] + 1e-6)
    axis = np.array([0, s.base + (s.H - s.base) * .35, 0])
    outw = M.unit(pos[pick] - axis)
    if s.brush:
        g = M.unit(rng.normal(size=(s.leaves, 3)))
        o = pos[pick] + d * rng.random((s.leaves, 1)) * s.spread * .8 + g * rng.random((s.leaves, 1)) * s.spread * .35
        b = M.unit(np.array([0, .75, 0]) + outw * .65 + g * .45)
        ln = s.leaf_l * np.exp(rng.normal(size=s.leaves) * .2)
        nrm = M.unit(outw + g * .4)
        c0 = .15 + rng.random(s.leaves) * .15
        c1 = c0 + .45 + rng.random(s.leaves) * .25
        wd = s.leaf_w * np.ones(s.leaves)
    else:
        g = M.unit(rng.normal(size=(s.leaves, 3))) * (rng.random((s.leaves, 1)) ** .5) * s.spread
        g[:, 1] *= .62
        o = pos[pick] + d * s.spread * .4 + g
        nrm = M.unit(np.array([0, s.up, 0]) + outw * s.out + rng.normal(size=(s.leaves, 3)) * s.rnd * .8)
        b = M.unit(np.cross(nrm, rng.normal(size=(s.leaves, 3))) + d * .3 + np.array([0, -.35, 0]))
        b = M.unit(b - nrm * (b * nrm).sum(1, keepdims=True))
        ln = s.leaf_l * np.exp(rng.normal(size=s.leaves) * .16)
        wd = s.leaf_w * ln / s.leaf_l
        c0 = np.clip(.42 + rng.normal(size=s.leaves) * .20, 0, 1)
        c1 = np.clip(c0 + .12, 0, 1)
    return dict(spec=s, pos=pos, par=par, rad=rad, tips=tips, limb=limb, kids=kids,
                a=o.astype(np.float32), b=(o + b * ln[:, None]).astype(np.float32), w=wd.astype(np.float32), n=nrm.astype(np.float32),
                c=np.stack([c0, c1], 1).astype(np.float32), node=pick)


def volume(t, k=0.5, cell=None):
    s = t['spec']
    cell = cell or (0.30 if s.H > 6 else 0.12)
    a, b, w = t['a'], t['b'], t['w']
    v = Volume(np.minimum(a.min(0), b.min(0)), np.maximum(a.max(0), b.max(0)), cell)
    l = np.linalg.norm(b - a, axis=1)
    v.splat((a + b) * .5, l * w * (.62 if not s.brush else 1.0))
    return v.finish(k)


def light(t, vol, P):
    s = t['spec']
    st = .28 if s.H > 6 else .12
    ao, bent = vol.visibility(P, M.DIRS, np.ones(len(M.DIRS), np.float32), start=st)
    sky, _ = vol.visibility(P, M.DIRS, M.SKY, start=st)
    return ao, sky, bent


def flex(t, P, limb):
    p0 = t['pos'][limb]
    return np.clip(np.linalg.norm(P - p0, axis=1) / 4.0, 0, 1).astype(np.float32)


def chains(t, min_tips):
    """Branches as node runs, thickest child first."""
    par, tips, n = t['par'], t['tips'], len(t['par'])
    best = np.full(n, -1)
    for i in range(n):
        p = par[i]
        if p >= 0 and (best[p] < 0 or tips[i] > tips[best[p]]):
            best[p] = i
    out = []
    for i in range(n):
        if tips[i] < min_tips or (par[i] >= 0 and best[par[i]] == i):
            continue
        run = [par[i]] if par[i] >= 0 else []
        j = i
        while j >= 0 and tips[j] >= min_tips:
            run.append(j)
            j = best[j]
        if len(run) > 1:
            out.append(run)
    return out


def wood(m, t, min_tips, sides, seg_len, limit=10 ** 9, minr=0.0):
    """Adds the branches with at least min_tips twigs. seg_len is the spacing of the rings in metres."""
    ph = M.phases(len(t['pos']))
    s = t['spec']
    ch = sorted(chains(t, min_tips), key=lambda r: -t['rad'][r[1]] * len(r))
    n0 = sum(len(x) for x in m['T'])
    for i, run in enumerate(ch):
        P, R = t['pos'][run], t['rad'][run].copy()
        if t['par'][run[0]] >= 0 or i:
            R[0] = min(R[0], R[1] * 1.15)
        k = max(1, int(round((len(run) - 1) * s.step / seg_len)))
        idx = np.unique(np.linspace(0, len(run) - 1, k + 1).round().astype(int))
        P, R = P[idx], np.maximum(R[idx], minr)
        sd = sides if i == 0 or R[0] > .06 else max(3, sides - 3)
        if t['par'][run[0]] < 0:
            foot = P[0] - np.array([0, .9 if s.stems == 1 else .4, 0])
            if s.stems == 1 and sides > 4:
                hs = np.array([.18, .45, .9])
                Q = P[:1] + (P[1] - P[0]) / np.linalg.norm(P[1] - P[0]) * hs[:, None]
                ok = hs < np.linalg.norm(P[1] - P[0]) * .9
                P = np.concatenate([[foot], P[:1], Q[ok], P[1:]])
                R = np.concatenate([[R[0] * 1.75], R[:1] * 1.55, R[0] * (1 + .5 * np.exp(-hs[ok] / .35)), R[1:]])
            else:
                P, R = np.concatenate([[foot], P]), np.concatenate([[R[0] * 1.2], R])
        nt = (len(P) - 2) * sd * 2 + sd
        if n0 + nt > limit:
            continue
        n0 += nt
        V, N, T, _ = tube(P, R, sd, True)
        l = t['limb'][run[-1]]
        M.add(m, V, T, N, .5, M.WOOD, ph[l], flex(t, V, np.full(len(V), l)) if len(run) else 0)
    return n0


def hero(t, vol, min_tips=1):
    s = t['spec']
    m = M.empty()
    wood(m, t, min_tips, 9, .3 if s.H > 6 else .15)
    a, b, w, n = t['a'], t['b'], t['w'], t['n']
    ph = M.phases(len(t['pos']))[t['limb'][t['node']]]
    if s.brush:
        V, T = M.shoot_kites(a, b, w, n, 2, .5)
        pl = 2
        N = np.zeros_like(V)
    else:
        # a leaf is a kite folded a little along its middle
        ax = b - a
        sd = M.unit(np.cross(ax, n)) * (w * .5)[:, None]
        mid = a + ax * .45 + n * (w * .10)[:, None]
        V = np.stack([a, mid + sd, b, mid - sd], 1).reshape(-1, 3)
        i = np.arange(len(a))[:, None] * 4
        T = np.concatenate([i + [0, 1, 2], i + [0, 2, 3]], 1).reshape(-1, 3)
        N = np.repeat(n, 4, 0)
        pl = 1
    c = t['c']
    cc = np.tile(np.stack([c[:, 0], c.mean(1), c[:, 1], c.mean(1)], 1).reshape(-1), pl)
    lm = np.tile(np.repeat(t['limb'][t['node']], 4), pl)
    M.add(m, V, T, N, cc, M.FOLIAGE, np.tile(np.repeat(ph, 4), pl), flex(t, V, lm))
    m = M.done(m)
    shade(t, m, vol)
    return m


def shade(t, m, vol):
    ao, sky, bent = light(t, vol, m['P'])
    s = M.unit(bent + np.array([0, .02, 0], np.float32))
    wd = m['K'] == M.WOOD
    m['N'] = np.where(wd[:, None], M.unit(m['N']), s).astype(np.float32)
    m['A'], m['Y'], m['S'], m['BENT'] = ao.astype(np.float32), sky.astype(np.float32), s.astype(np.float32), bent.astype(np.float32)
    return m


def kd_clusters(P, w, n):
    """Splits points into exactly n compact groups of similar weight."""
    out = np.zeros(len(P), int)
    nxt = 0
    st = [(np.arange(len(P)), n)]
    while st:
        idx, k = st.pop()
        if k <= 1 or len(idx) <= 1:
            out[idx] = nxt
            nxt += 1
            continue
        q = P[idx]
        ax = int(np.argmax(q.max(0) - q.min(0)))
        o = idx[np.argsort(q[:, ax])]
        k0 = k // 2
        cs = np.cumsum(w[o])
        cut = int(np.clip(np.searchsorted(cs, cs[-1] * k0 / k), 1, len(o) - 1))
        st.append((o[:cut], k0))
        st.append((o[cut:], k - k0))
    return out, nxt


def level(t, vol, hero_cov, fr, target, spec, seed=1, log=print):
    from lod import coverage
    s = t['spec']
    rng = np.random.default_rng(seed)
    base = M.empty()
    wood(base, t, spec['min_tips'], spec['sides'], spec['seg'], spec['wood'], spec.get('minr', 0))
    base = M.done(base)
    fixed = len(base['T'])
    n = (target - fixed) // 2
    a, b, w = t['a'], t['b'], t['w']
    mid = (a + b) * .5
    ao, _, bent = light(t, vol, mid)
    ar = np.linalg.norm(b - a, axis=1) * w
    W = ar * (.02 + np.clip((ao - .015) / .10, 0, 1))
    keep = np.nonzero(W > ar * .03)[0]
    cid, nc = kd_clusters(mid[keep], W[keep], n)
    k = keep
    ph = M.phases(len(t['pos']))
    wt = W[k]
    sw = np.bincount(cid, wt, nc)

    def mean(x):
        return np.stack([np.bincount(cid, wt * x[:, i], nc) for i in range(x.shape[1])], 1) / sw[:, None]
    C = mean(mid[k])
    if s.brush:
        F = M.unit(mean(M.unit(bent[k])) + rng.normal(size=(nc, 3)) * .35)
        A = M.unit(mean(M.unit(b[k] - a[k])))
    else:
        F = M.unit(mean(t['n'][k]) * .45 + mean(M.unit(bent[k])) * spec.get('face', .9) + rng.normal(size=(nc, 3)) * spec.get('roll', .42))
        A = M.unit(np.cross(F, rng.normal(size=(nc, 3))) + np.array([0, -.5, 0]))
    A = M.unit(A - F * (A * F).sum(1, keepdims=True))
    B = np.cross(F, A)
    # spread of the group inside its own plane sets the size
    d = mid[k] - C[cid]
    ea = np.sqrt(np.bincount(cid, wt * (d * A[cid]).sum(1) ** 2, nc) / sw)
    eb = np.sqrt(np.bincount(cid, wt * (d * B[cid]).sum(1) ** 2, nc) / sw)
    leaf = s.leaf_l * (.5 if not s.brush else .35)
    la, lb = ea * 1.7 + leaf, eb * 1.7 + leaf * (.8 if not s.brush else .3)
    lim = rng.integers(0, len(k), nc)
    first = np.zeros(nc, int)
    first[cid[::-1]] = np.arange(len(k))[::-1]
    limb = t['limb'][t['node'][k[first]]]

    def make(g):
        g = math.sqrt(g)
        bend = F * (np.minimum(la, lb) * g * spec.get('bend', .22))[:, None]
        p0, p1 = C - A * (la * g)[:, None] - bend, C + A * (la * g)[:, None] - bend
        sh = rng_shape * (la * g)[:, None]
        q0, q1 = C + B * (lb * g)[:, None] + A * sh[:, :1], C - B * (lb * g)[:, None] + A * sh[:, 1:]
        V = np.stack([p0, q0, p1, p0, p1, q1], 1).reshape(-1, 3).astype(np.float32)
        return V, np.arange(len(V)).reshape(-1, 3).astype(np.int32), la * g, lb * g
    rng_shape = rng.normal(size=(nc, 2)) * .22 + .05
    lo, hi = .02, 60.0
    for _ in range(12):
        g = math.sqrt(lo * hi)
        V, T, _, _ = make(g)
        have = coverage(np.concatenate([base['P'], V]), np.concatenate([base['T'], T + len(base['P'])]), fr).sum()
        lo, hi = (g, hi) if have < hero_cov.sum() else (lo, g)
    V, T, ga, gb = make(g)
    m = {x: [v] for x, v in base.items()}
    m['n'] = len(base['P'])
    tone = np.clip(.46 + rng.normal(size=nc) * .14 + .10 * (F[:, 1] - .4), 0, 1) if not s.brush else None
    cc = np.repeat(tone, 6) if tone is not None else np.tile([.22, .5, .8, .22, .8, .5], nc) + np.repeat(rng.normal(size=nc) * .08, 6)
    lv = np.repeat(limb, 6)
    M.add(m, V, T, None, np.clip(cc, 0, 1), M.FOLIAGE, ph[lv], flex(t, V, lv))
    m = M.done(m)
    nb = len(base['P'])
    uv = np.zeros((len(m['P']), 2), np.float32)
    uv[nb:] = np.tile(np.array([[.5, 0], [1, .5], [.5, 1], [.5, 0], [.5, 1], [0, .5]], np.float32), (nc, 1)) * np.repeat(np.stack([gb, ga], 1), 6, 0) * 2
    m['UV'] = uv
    if len(m['T']) < target:
        m['T'] = np.concatenate([m['T'], np.zeros((target - len(m['T']), 3), np.int32)])
    Pm = m['P'].copy()
    Pm[nb:] = np.repeat(C, 6, 0) * .5 + V * .5
    h = dict(m, P=Pm.astype(np.float32))
    shade(t, h, vol)
    for key in 'NAYS':
        m[key] = h[key]
    cv = coverage(m['P'], m['T'], fr)
    log(f'  level {target}: wood {fixed} leaves {nc}x2 growth {g:.2f} size {np.median(ga) * 200:.0f} x {np.median(gb) * 200:.0f} cm coverage/reference {np.round(cv / hero_cov, 2)}')
    assert len(m['T']) == target, (len(m['T']), target)
    return m


KINDS = {
    'maple': dict(H=18, R=6.0, base=2.3, r0=.36, widest=.42, top=.52, low=.65, points=6200, lump=.85, lump_size=3.4, leaves=88000, leaf_l=.135, leaf_w=.15, spread=.40, pal='maple'),
    'beech': dict(H=25, R=4.7, base=6.0, r0=.29, widest=.40, top=.62, low=.55, points=7000, lump=.75, lump_size=2.8, leaves=190000, leaf_l=.090, leaf_w=.065, spread=.42, up=.55, out=.65, rnd=.55, pal='beech'),
    'ash': dict(H=13, R=2.9, base=2.0, r0=.13, widest=.42, top=.70, low=.6, points=3400, lump=.80, lump_size=2.0, step=.24, leaves=62000, leaf_l=.105, leaf_w=.065, spread=.32, pal='maple'),
    'alder': dict(H=2.8, R=1.9, base=.05, r0=.030, widest=.35, top=.50, low=.7, stems=12, lean=1.1, points=2600, lump=.75, lump_size=.9, step=.10, leaves=19000, leaf_l=.075, leaf_w=.064, spread=.14, pal='alder'),
    'mugo': dict(H=2.0, R=1.9, base=.05, r0=.040, widest=.30, top=.45, low=.6, stems=14, lean=1.7, points=2300, lump=.80, lump_size=.85, step=.11, leaves=17000, leaf_l=.13, leaf_w=.062, spread=.15, brush=True, pal='pine'),
}


def make_spec(kind, **over):
    d = dict(KINDS[kind])
    d.update(over)
    return Spec(**d)


LEVELS = {
    0: dict(min_tips=3, sides=8, seg=.6, wood=5200),
    1: dict(min_tips=12, sides=5, seg=1.4, wood=700, face=1.1, bend=.28, roll=.38),
    2: dict(min_tips=40, sides=3, seg=3.0, wood=110, face=1.0, bend=.32, roll=.25),
}
SHRUB_LEVELS = {
    1: dict(min_tips=3, sides=4, seg=.45, wood=1100),
    2: dict(min_tips=25, sides=3, seg=1.0, wood=90, face=.8, bend=.3),
}
