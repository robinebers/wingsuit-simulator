"""Builds one tree variant: reference tree, four mesh levels, impostors.

usage: build.py <variant> <out_dir> [preview.png]      variants: see VARIANTS
"""
import math
import os
import sys
import time
sys.dont_write_bytecode = True
os.nice(10)  # many people share this machine
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '2')
import numpy as np
import bake
import broadleaf as B
import conifer
import lod
import look
import mesh as M

# name: species id in the world data, generator, arguments, seed, palette, detail layer, bark layer
VARIANTS = {
    'spruce_a': (0, 'spruce', dict(H=32, R=4.0, base=10.5, dead_n=70, dead_len=1.9, cones=60, gap=.12, lump=.13), 11, 'spruce'),
    'spruce_b': (0, 'spruce', dict(H=25, R=3.9, base=2.6, dead_n=10, cones=75, gap=.05), 23, 'spruce'),
    'spruce_c': (0, 'spruce', dict(H=16, R=2.7, base=1.1, dead_n=8, dead_len=.8, cones=24, spacing=.34, sec_step=.040), 37, 'spruce'),
    'spruce_d': (0, 'spruce', dict(H=7.5, R=1.75, base=.15, dead_n=0, cones=0, spacing=.24, inter=3.0, sec_step=.034, ter_step=.026, leader=.42, sway=.05, r0=.085), 41, 'spruce'),
    'larch_a': (1, 'larch', dict(H=25, R=3.9, base=4.5), 21, 'larch'),
    'larch_b': (1, 'larch', dict(H=14, R=2.8, base=1.6, dead_n=6, dead_len=.7, spacing=.30, leader=.55, sway=.16), 29, 'larch'),
    'maple': (2, 'maple', {}, 5, 'maple'),
    'beech': (2, 'beech', dict(H=27), 9, 'beech'),
    'ash': (2, 'ash', {}, 14, 'beech'),
    'alder': (3, 'alder', {}, 5, 'alder'),
    'mugo': (3, 'mugo', {}, 5, 'pine'),
}
SUNS = [(30, 38), (120, 30), (215, 55), (300, 18)]
VIEWS = [(0, 5), (140, 35)]


def radiance(m, alb, H, ppm):
    """Mean predicted radiance over a few suns and views."""
    out = []
    for az, el in VIEWS:
        for s in SUNS:
            c, a = look.render(m, alb, az, el, H, ppm, 2, sun=s, bg=(0, 0, 0))
            out.append(c.sum((0, 1)) / a.sum())
    return np.array(out)


def proxy(a, b, w, n, limb, c, vol, light, flexfn, trunk, cov, fr, target, pal_mid, seed=2, log=print):
    """A few dozen facets that throw the right shadow. Works for every kind of tree."""
    rng = np.random.default_rng(seed)
    base = M.done(trunk)
    mid = (a + b) * .5
    ao, _, bent = light(mid)
    W = np.linalg.norm(b - a, axis=1) * w * (.02 + np.clip((ao - .015) / .1, 0, 1))
    k = np.nonzero(W > np.percentile(W, 30))[0]
    if len(k) > 60000:
        k = k[rng.permutation(len(k))[:60000]]
    nq = (target - len(base['T'])) // 2
    cid, nc = B.kd_clusters(mid[k], W[k], nq)
    sw = np.bincount(cid, W[k], nc)

    def mean(x):
        return np.stack([np.bincount(cid, W[k] * x[:, i], nc) for i in range(x.shape[1])], 1) / sw[:, None]
    C = mean(mid[k])
    F = M.unit(C - np.array([0, C[:, 1].mean() * .9, 0]) * [0, 1, 0] - C * [0, .7, 0] + 1e-3)
    A = M.unit(np.array([0, 1.0, 0]) - F * F[:, 1:2])
    Bx = np.cross(F, A)
    d = mid[k] - C[cid]
    ea = np.sqrt(np.bincount(cid, W[k] * (d * A[cid]).sum(1) ** 2, nc) / sw)
    eb = np.sqrt(np.bincount(cid, W[k] * (d * Bx[cid]).sum(1) ** 2, nc) / sw)

    def make(g):
        g = math.sqrt(g)
        la, lb = (ea * 1.8 * g)[:, None], (eb * 1.8 * g)[:, None]
        bend = F * (np.minimum(la, lb) * .3)
        p0, p1, q0, q1 = C - A * la - bend, C + A * la - bend, C + Bx * lb + bend * .2, C - Bx * lb + bend * .2
        V = np.stack([p0, q0, p1, p0, p1, q1], 1).reshape(-1, 3).astype(np.float32)
        return V, np.arange(len(V)).reshape(-1, 3).astype(np.int32)
    lo, hi = .05, 20.0
    for _ in range(11):
        g = math.sqrt(lo * hi)
        V, T = make(g)
        have = lod.coverage(np.concatenate([base['P'], V]), np.concatenate([base['T'], T + len(base['P'])]), fr).sum()
        lo, hi = (g, hi) if have < cov.sum() else (lo, g)
    V, T = make(g)
    m = {x: [v] for x, v in base.items()}
    m['n'] = len(base['P'])
    M.add(m, V, T, None, pal_mid, M.FOLIAGE, 0, 0)
    m = M.done(m)
    nb = len(base['P'])
    uv = np.zeros((len(m['P']), 2), np.float32)
    uv[nb:] = lod.metric_uv(V, False)
    m['UV'] = np.clip(uv, 0, 2.5)
    if len(m['T']) < target:
        m['T'] = np.concatenate([m['T'], np.zeros((target - len(m['T']), 3), np.int32)])
    ao, sky, bt = light(np.concatenate([base['P'], np.repeat(C, 6, 0).astype(np.float32) * .4 + V * .6]).astype(np.float32))
    m['A'], m['Y'], m['N'] = ao, sky, np.concatenate([M.unit(base['N']), M.unit(bt[nb:] + 1e-6)]).astype(np.float32)
    m['S'] = m['N']
    log(f'  proxy {target}: growth {g:.2f} coverage/reference {np.round(lod.coverage(m["P"], m["T"], fr) / cov, 2)}')
    return m


def run(name, out, preview=None):
    t0 = time.time()
    lines = []

    def log(*x):
        lines.append(' '.join(str(i) for i in x))
    sp, gen, args, seed, pal = VARIANTS[name]
    small = gen in ('alder', 'mugo')
    cov_ppm = 110 if small else 24
    base_cov = lod.coverage
    lod.coverage = lambda P, T, f, ppm=cov_ppm: base_cov(P, T, f, ppm)
    if gen in ('spruce', 'larch'):
        p = getattr(conifer, gen)(**args)
        H = p.H
        sk = conifer.grow(p, seed)
        vol = M.crown_volume(sk, .25 if H > 10 else .16)
        hero = M.hero(sk, p, vol)
        fr = lod.frame_for(hero['P'], H)
        cov = lod.coverage(hero['P'], hero['T'], fr)
        L = [lod.conifer_level(sk, p, vol, cov, fr, lod.TARGET[i], lod.SPECS[i], log=log) for i in (0, 1, 2)]
        near = lod.conifer_level(sk, p, vol, cov, fr, lod.NEAR, lod.SPECS['near'], log=log) if gen == 'spruce' else None
        f = sk[15] == 0
        ys = np.array([-1.2, .8, H * .55, H * .97])
        tr = M.empty()
        cc = np.array([conifer.trunk_at(max(y, 0), H, p.sway, sk[0]) for y in ys])
        from core import tube
        V, N, T, _ = tube(np.stack([cc[:, 0], ys, cc[:, 1]], 1), [conifer.trunk_radius(max(y, .6), H, p.r0) * 1.15 for y in ys], 3, True)
        M.add(tr, V, T, N, .5, M.WOOD)
        L.append(proxy(sk[10][f], sk[11][f], sk[12][f], None, None, None, vol, lambda q: M.light(vol, q), None, tr, cov, fr, 96, .55, log=log))
        if near:
            L.append(near)
    else:
        s = B.make_spec(gen, **args)
        H = s.H
        t = B.grow(s, seed)
        vol = B.volume(t)
        hero = B.hero(t, vol)
        H = float(hero['P'][:, 1].max())
        fr = lod.frame_for(hero['P'], H)
        cov = lod.coverage(hero['P'], hero['T'], fr)
        L = [None] if small else []
        for i, q in (B.SHRUB_LEVELS if small else B.LEVELS).items():
            L.append(B.level(t, vol, cov, fr, lod.TARGET[i], q, log=log))
        tr = M.empty()
        B.wood(tr, t, 10 ** 9 if not small else 10 ** 9, 3, 3.0, 12)
        if not tr['P']:
            from core import tube
            V, N, T, _ = tube(np.array([[0, -.9, 0], [0, .5 * H, 0]]), [s.r0 * 1.1, s.r0 * .6], 3, True)
            M.add(tr, V, T, N, .5, M.WOOD)
        L.append(proxy(t['a'], t['b'], t['w'], None, None, None, vol, lambda q: B.light(t, vol, q), None, tr, cov, fr, 96, .5, log=log))
    top = float(hero['P'][:, 1].max())
    # crown radius of a disc with the area seen from above, which is what the laser data measures
    c0 = np.array([0, H * .5, 0], np.float32)
    from core import view_basis
    Rt = view_basis(0, math.pi / 2)
    hf = np.array([np.abs(hero['P'][:, [0, 2]]).max() * 1.05] * 2)
    top_area = base_cov(hero['P'], hero['T'], (c0, Rt[None], hf[None].astype(np.float32)), cov_ppm)[0]
    radius = math.sqrt(top_area / math.pi)
    ppm = 110 if small else (10 if H > 10 else 22)
    ref = radiance(hero, M.albedo(hero, pal), H, ppm)
    gains = []
    for m in L:
        if m is None:
            gains.append([1, 1, 1])
            continue
        g = (ref / radiance(m, M.albedo(m, pal), H, ppm)).mean(0)
        gains.append(np.round(g, 3).tolist())
    fol = hero['K'] == 0
    up = hero['S'][fol, 1]
    X = np.stack([hero['A'][fol], hero['A'][fol] * up, up * 0 + 1], 1)
    co, *_ = np.linalg.lstsq(X, hero['Y'][fol], rcond=None)
    r2 = np.corrcoef(X @ co, hero['Y'][fol])[0, 1] ** 2
    A, Bt, fmeta = bake.bake(hero, M.albedo(hero, pal), H, log)
    os.makedirs(out, exist_ok=True)
    meta = dict(name=name, species=sp, palette=pal, height=round(top, 3), radius=round(radius, 3), gains=gains, frame=fmeta, sky_fit=np.round(co, 3).tolist())
    np.savez(os.path.join(out, name + '.npz'), meta=np.array([repr(meta)]), IA=A, IB=Bt,
             **{f'L{i}_{q}': m[q] for i, m in enumerate(L) if m is not None for q in ('P', 'T', 'N', 'A', 'Y', 'C', 'K', 'B', 'F', 'UV')})
    log(f'  gains {gains} sky fit {np.round(co, 2)} r2 {r2:.3f}')
    if preview:
        ims = []
        for m in [hero] + [x for x in L if x]:
            c, a = look.render(m, M.albedo(m, pal), 120, 10, H, 320 / H, 4, sun=(170, 38))
            ims.append(c)
        look.save(preview, ims)
    print(f'{name}: height {top:.1f} radius {radius:.2f} reference {len(hero["T"])} tris, {time.time() - t0:.0f} s\n' + '\n'.join(lines), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
