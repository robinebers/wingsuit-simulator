"""Cloth shape for one key pose. python -I 03_poses.py <work_dir> <pose> [levels]
Writes pose_<name>.npz: v (root space at the last level), d1 (bind-space offsets of the game mesh against neutral)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rig, suit, cloth, inflate, weights, poses
from suit import NZ, NK, NX, NU, CX, RING
F = np.float32

# pose: (pressure top, bottom, gravity, wind xyz, path steps, grippers held)
LOAD = dict(fly_dive=(1.0, .86, 0, None, 4, True), fly_flare=(1.0, .55, 0, None, 3, True), fly_left=(1, .5, 0, None, 3, True),
            fly_right=(1, .5, 0, None, 3, True), fly_pov=(1, .5, 0, None, 4, True), fly_slack=(.035, .03, .02, (0, .03, .10), 1, True),
            deploy_reach=(.35, .22, 0, (0, .04, .10), 8, True), deploy_throw=(.4, .25, 0, (0, .04, .1), 8, True),
            stand_idle=(.030, .030, .055, (.012, .012, .045), 14, True), exit_crouch=(.03, .03, .05, (0, .02, .03), 14, True),
            exit_push=(.10, .07, .03, (0, .06, .03), 10, True), canopy_sit=(.012, .012, .055, (0, .02, .03), 14, False),
            land_flare=(.012, .012, .06, (0, .02, .03), 14, False), stand_land=(.010, .010, .065, (0, .0, .012), 14, False))


def blended(W, P):
    M = P.mats()[:W.shape[1]]; return np.tensordot(W, M, axes=(1, 0))


def apply(T, v): return np.einsum('nij,nj->ni', T[:, :, :3], v) + T[:, :, 3]


def inv(T):
    A = np.linalg.inv(T[:, :, :3]); return np.concatenate([A, -np.einsum('nij,nj->ni', A, T[:, :, 3])[..., None]], 2)


def untangle(X, I, gap=.007, reach=.045, iters=30):
    """Loose cloth folds: push the two skins apart wherever one has slipped through the other (found by nearest surface, not by pairs)."""
    from scipy.spatial import cKDTree
    X = X.astype(float).copy(); n = len(X); top = np.unique(np.concatenate([I[g].ravel() for g in ('BT', 'RT', 'LT')])); bot = np.unique(np.concatenate([I[g].ravel() for g in ('BB', 'RB', 'LB')]))
    both = np.intersect1d(top, bot); free = np.ones(n, bool); free[both] = False; t, b = np.setdiff1d(top, both), np.setdiff1d(bot, both); fc, _ = suit.faces(I); moved = np.zeros(n, bool)
    e = np.concatenate([np.stack([i[1:].ravel(), i[:-1].ravel()], 1) for i in I.values()] + [np.stack([i[:, 1:].ravel(), i[:, :-1].ravel()], 1) for i in I.values()])
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = ((A + A.T) > 0).astype(float).tocsr(); L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A; first = None
    for it in range(iters):
        q = X[fc]; fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); vn = np.zeros_like(X)
        for j in range(4): np.add.at(vn, fc[:, j], fn)
        vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-12; bad = 0; D = np.zeros_like(X); c = np.zeros(n)
        for a, o in ((t, b), (b, t)):
            d, j = cKDTree(X[o]).query(X[a], distance_upper_bound=reach, workers=3); h = np.isfinite(d); i, k = a[h], o[j[h]]; s = ((X[i] - X[k]) * vn[k]).sum(1) + gap       # > 0: outside the other skin
            m = (s > 0) & (np.abs(((X[i] - X[k]) * vn[k]).sum(1)) > .25 * d[h] - 1e-3); bad += int((s[m] > gap).sum()); np.add.at(D, i[m], -vn[k[m]] * s[m][:, None] * .5); np.add.at(D, k[m], vn[k[m]] * s[m][:, None] * .5); np.add.at(c, i[m], 1); np.add.at(c, k[m], 1)
        first = bad if first is None else first; X += np.where(free[:, None], D / np.maximum(c, 1)[:, None], 0) * .8; moved |= c > 0
        near = (L @ moved.astype(float) > 0) & free; X[near] += .12 * (L @ X - X)[near]
    print(f'  untangled: {first} -> {bad} crossing vertices', flush=True); return X


def store(w, name, X1, target, extra):
    """Bind-space offsets of the game mesh for a solved pose."""
    N = np.load(w + '/neutral.npz'); P0 = rig.fly_neutral(); W1 = N['W']; T = blended(W1, target); T0 = blended(W1, P0)
    rel = np.einsum('nij,njk->nik', T[:, :, :3], np.linalg.inv(T0[:, :, :3])); tr = T[:, :, 3] - np.einsum('nij,nj->ni', rel, T0[:, :, 3])
    d1 = np.einsum('nij,nj->ni', np.linalg.inv(rel), X1 - tr) - N['v1']; np.savez(w + f'/pose_{name}.npz', d1=d1, v1=X1, **extra); return d1


def refit(w, name):
    """Untangle a pose that is already solved."""
    Z = np.load(w + f'/pose_{name}.npz'); I1, _ = suit.index_maps(1); target = rig.fly_neutral() if name == 'fly_slack' else poses.ALL[name](); X1 = untangle(Z['v1'], I1)
    store(w, name, X1, target, {k: Z[k] for k in ('v', 'f', 't', 'k')}); print(name, 'refitted', flush=True)


def main(w, name, lv):
    t0 = time.time()
    d = np.load(w + '/body.npz'); N = np.load(w + '/neutral.npz'); g = {k[2:]: N[k] for k in N.files if k.startswith('g_')}
    P0 = rig.fly_neutral(); target = P0 if name == 'fly_slack' else poses.ALL[name]()
    pt, pb, grav, wind, path, held = LOAD[name]
    W1 = N['W']; X = None; kp = 1
    for q, k in enumerate(lv):
        S = inflate.build(g, k, None); Wk = weights.up(W1, k)
        T0i = inv(blended(Wk, P0))                                  # neutral -> rest of the skeleton
        rest = S.rest.copy(); pin = S.W == 0
        # the pack presses on the back: turn the clamp into one-sided anchors
        inflate.container_clamp(S, g); ids, ym = S.clamps.pop()
        hi, hs, hl = S.hold
        hi = np.concatenate([hi, ids]); hs = np.concatenate([hs, np.ones(len(ids), F)]); hl = np.concatenate([hl, np.full(len(ids), .003, F)])
        S.hold = (hi, hs, hl); a_rest = rest[hi]; n_rest = np.stack([0 * hs, hs, 0 * hs], 1)
        if not held:                                                # wing tips hang free from the cuff
            for s in 'RL':
                for t in 'TB': e = S.I[s + t][(RING + 1) * k:, -1]; S.W[e] = 1
        n, c = inflate.LEVELS[k]
        p = inflate.pressures(S, pt, pb, c)
        loose = max(pt, pb) < .5 and name != 'fly_slack'
        if loose: S.thick = .0112 / k ** .8; path = 44                        # small pose steps, so that layers cannot jump through each other
        steps = np.linspace(0, 1, path + 1)[1:] if q == 0 else [1.0]
        x = N['v1'].copy() if q == 0 else inflate.prolong(S, X, kp, k)
        Told = blended(Wk, P0) if q == 0 else None
        pin = S.W == 0
        A = np.concatenate([S.I[t[0]].ravel() for t in (('BT', 'BB'), ('RT', 'RB'), ('LT', 'LB'))])
        B = np.concatenate([S.I[t[1]].ravel() for t in (('BT', 'BB'), ('RT', 'RB'), ('LT', 'LB'))])
        m = A != B; A, B = A[m].astype(np.int32), B[m].astype(np.int32)
        gap = np.minimum(np.linalg.norm(rest[A] - rest[B], axis=1) * .5, .004).astype(F)
        fc, _ = suit.faces(S.I)
        def sep():
            x_ = S.X; qd = x_[fc]; fn = np.cross(qd[:, 2] - qd[:, 0], qd[:, 3] - qd[:, 1]); vn = np.zeros_like(x_)
            for j in range(4): np.add.at(vn, fc[:, j], fn)
            nn = vn[A] - vn[B]; nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-12; S.seps = [(A, B, nn.astype(F), gap)]
        wf = None
        if wind is not None:
            wv = np.asarray(wind, float)
            def wf(sim, Fo, s, wv=wv, c=c):                          # drag on the free fabric
                if s % 40 == 0:
                    x_ = sim.X; qd = x_[fc]; fn = np.cross(qd[:, 2] - qd[:, 0], qd[:, 3] - qd[:, 1])
                    f = (fn * (fn @ wv)[:, None] / (np.linalg.norm(fn, axis=1)[:, None] + 1e-12)) * c / S.mean_area * .125 * 2
                    sim._w = np.zeros_like(x_); [np.add.at(sim._w, fc[:, j], f.astype(F)) for j in range(4)]
                Fo += sim._w
        for i, t in enumerate(steps):
            P = target if t == 1.0 else poses.lerp(P0, target, t)
            Bd = suit.Body(d, P); S.field = Bd.field
            T = np.einsum('nij,njk->nik', blended(Wk, P)[:, :, :3], T0i[:, :, :3]); tr = np.einsum('nij,nj->ni', blended(Wk, P)[:, :, :3], T0i[:, :, 3]) + blended(Wk, P)[:, :, 3]
            Tn = np.concatenate([T, tr[..., None]], 2)               # neutral -> this pose, per vertex
            if q == 0:
                back = inv(Told_n) if i else None
                x = apply(Tn, apply(back, x) if i else x); Told_n = Tn
            x[pin] = apply(Tn, rest)[pin]
            S.X[:] = x; S.Xp[:] = x; S._pairs = None
            S.anchor = apply(Tn[hi], a_rest).astype(F)
            nn = np.einsum('nij,nj->ni', Tn[hi][:, :, :3], n_rest); S.hold_n = (nn / np.linalg.norm(nn, axis=1)[:, None]).astype(F)
            sep()
            last = i == len(steps) - 1
            G = -grav * c * 12
            r, m_ = (n if last else 60 if loose else 90), 60 if loose else 90
            for part in range(max(1, r // m_)):
                S.run(m_, p, grav=(0, G, 0), iters=2, damp=.98, vmax=.0015, wind=wf); sep()
            if last: S.run(n // 4, p, grav=(0, G, 0), iters=2, damp=.92, vmax=.0008, wind=wf)
            x = S.X.astype(float).copy()
        X, kp = x, k
        print(f'{name} level {k}: {time.time() - t0:.0f} s', flush=True)
    I1, n1 = suit.index_maps(1); X1 = np.zeros((n1, 3))
    for q in I1: X1[I1[q]] = X[S.I[q]][::kp, ::kp]
    if name == 'fly_slack': X1 = untangle(X1, I1)
    F_, T_ = suit.faces(S.I); d1 = store(w, name, X1, target, dict(v=X, f=F_, t=T_, k=kp))
    np.savez(w + f'/posed_{name}.npz', v=Bd.v, f=Bd.f)
    print(f'{name}: max offset {np.linalg.norm(d1, axis=1).max():.3f} m, done {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 3 and sys.argv[3] == 'refit':
        for q in sys.argv[2].split(','): refit(sys.argv[1], q)
        sys.exit()
    lv = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '1,2').split(','))
    main(sys.argv[1], sys.argv[2], lv)
