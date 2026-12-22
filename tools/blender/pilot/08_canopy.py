"""Seven-cell ram-air BASE parachute: pattern, inflation, opening sequence. python -I 08_canopy.py <work_dir>

Root frame of the hanging pilot (see rig.py): +Y up the lines, -Z flight direction. Grids (rows nose -> tail, columns left -> right):
top skin, bottom skin, two stabilisers. Fourteen half cells, fifteen ribs, eight of them carry lines (A B C D plus brakes)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cloth
from patch import sstep
F = np.float32
N, HC, CPH = 32, 14, 6                 # chord rows, half cells, columns per half cell
M = HC * CPH
CHORD, SPAN, R = 3.38, 6.90, 4.35      # metres: about 23 m2
TRIM = np.radians(6.5)
LINKS = np.array([[-.215, .985, -.115], [.215, .985, -.115], [-.215, .985, .085], [.215, .985, .085]])   # front L R, rear L R
CY = .985 + 3.42 - R                   # centre of the arc: lower skin 3.4 m above the links
ROWS = {'A': .085, 'B': .33, 'C': .58, 'D': .82}
STAB = 5


def foil(x):
    t, m, p = .158, .040, .36; x = np.asarray(x, float)
    yt = 5 * t * (.2969 * np.sqrt(x) - .1260 * x - .3516 * x ** 2 + .2843 * x ** 3 - .1036 * x ** 4)
    yc = np.where(x < p, m / p ** 2 * (2 * p * x - x * x), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x * x)); return yc + yt, yc - yt * .55


def rows(n): u = np.linspace(0, 1, n + 1); return .015 + .985 * u ** 1.12, .062 + .938 * u ** 1.06


def place(x, y, th):
    """Chord fraction x, height y (fractions of the chord), arc angle th -> root space."""
    c = CHORD * (1 - .035 * (th / (SPAN / R / 2)) ** 4); r = R + y * c + (x - .35) * c * np.sin(TRIM)
    return np.stack([r * np.sin(th), CY + r * np.cos(th), (x - .385) * c * np.cos(TRIM) * np.ones_like(th)], -1)


def pattern(k=1):
    n, m = N * k, M * k; xt, xb = rows(n); th = np.linspace(-1, 1, m + 1) * SPAN / R / 2
    top = place(xt[:, None], foil(xt)[0][:, None], th[None]); bot = place(xb[:, None], foil(xb)[1][:, None], th[None]); top[-1] = bot[-1] = .5 * (top[-1] + bot[-1])
    out = dict(top=top, bot=bot); s = np.linspace(0, 1, STAB * k + 1)
    d = np.interp(xb, [.06, .12, .55, .9, 1], [.05, .40, .34, .16, .02])
    for g, col, sg in (('sl', 0, -1), ('sr', -1, 1)):
        e = bot[:, col]; t = th[col]; dn = np.array([-np.sin(t) * .86 + sg * .10, -np.cos(t) * .95, .05]); dn /= np.linalg.norm(dn); out[g] = e[:, None] + dn * (d[:, None, None] * s[None, :, None])
    return out


def ids(k=1):
    n, m = N * k, M * k; a = (n + 1) * (m + 1); top = np.arange(a).reshape(n + 1, m + 1); bot = top + a; bot[-1] = top[-1]; o = 2 * a; I = dict(top=top, bot=bot)
    for g, col in (('sl', 0), ('sr', -1)): q = np.zeros((n + 1, STAB * k + 1), int); q[:, 0] = bot[:, col]; q[:, 1:] = o + np.arange((n + 1) * STAB * k).reshape(n + 1, -1); o += (n + 1) * STAB * k; I[g] = q
    u, inv = np.unique(np.concatenate([v.ravel() for v in I.values()]), return_inverse=True); p = 0; J = {}
    for g, v in I.items(): J[g] = inv[p:p + v.size].reshape(v.shape); p += v.size
    return J, len(u)


def attach(k=1):
    """Line attachment points: (rib 0..7, row letter) -> (row, col) on the bottom skin."""
    xb = rows(N * k)[1]; return {(j, L): (int(np.argmin(np.abs(xb - x))), j * 2 * CPH * k) for j in range(8) for L, x in ROWS.items()}


def build(k, X=None):
    P = pattern(k); I, n = ids(k); X0 = np.zeros((n, 3))
    for g in P: X0[I[g]] = P[g]
    fr = (np.arange(M * k) + .5) / (CPH * k); rng = np.random.default_rng(2); be = {1: .05, 2: .035, 4: .02}[k]; sh = .10; G = []
    nose = np.interp(np.arange(N * k + 1) / k, [0, 2, 5], [.3, .8, 1])[:, None]; tail = np.interp(np.arange(N * k + 1) / k, [N - 6, N], [1, .35])[:, None]
    for g, sg, b in (('top', -1, .085), ('bot', 1, .050)):                    # sign: outwards
        sc = 1 + b * np.minimum(nose, tail) * np.ones(M * k)[None]; hem = np.where(np.arange(N * k + 1)[:, None] > (N - .7) * k, .985, 1.0); sc = sc * hem
        G.append(cloth.Grid(g, I[g], P[g], sg, 1.006, sc, sh, be))
    for g, sg in (('sl', -1), ('sr', 1)): G.append(cloth.Grid(g, I[g], P[g], sg, 1.0, 1.0, .2, be * 2))
    S = cloth.Sim(X0 if X is None else X, G, None, 0, None, k_co=.9); S.rest = X0; S.I = I; S.n = n
    A, B, L, K = [], [], [], []
    for j in range(HC + 1):
        c = j * CPH * k; a, b = I['top'][:, c], I['bot'][:, c]; pa, pb = P['top'][:, c], P['bot'][:, c]
        for o, w in ((0, .9), (2 * k, .6), (-2 * k, .6), (4 * k, .4), (-4 * k, .4)):
            r = np.arange(N * k + 1); q = r + o; m = (q >= 0) & (q <= N * k); d = np.linalg.norm(pa[r[m]] - pb[q[m]], axis=1); u = a[r[m]] != b[q[m]]
            A.append(a[r[m]][u]); B.append(b[q[m]][u]); L.append(d[u]); K.append(np.full(u.sum(), w))
    A, B, L, K = [np.concatenate(v) for v in (A, B, L, K)]; o = rng.permutation(len(A)); S.links.append((A[o].astype(np.int32), B[o].astype(np.int32), L[o].astype(F), K[o].astype(F), 0.0))
    S.lines = []
    for (j, ch), (r, c) in attach(k).items():
        l = (0 if j < 4 else 1) + (0 if ch in 'AB' else 2); v = I['bot'][r, c]; S.lines.append((v, l, np.linalg.norm(X0[v] - LINKS[l]), j, ch))
    return S


def hold(S, u, spread=1.0):
    """Tension of the suspension lines through the slider. u = 1: slider at the links, 0: slider at the canopy."""
    v = np.array([q[0] for q in S.lines]); l = np.array([q[1] for q in S.lines]); L = np.array([q[2] for q in S.lines])
    mid = LINKS.mean(0); g = LINKS.copy(); h = (1 - u) * 2.95; w = np.clip(.18 + .10 * (1 - u), 0, .27) if u < 1 else 0; sx = np.sign(LINKS[:, 0]); sz = np.array([-1, -1, 1, 1.0])
    g = np.stack([sx * (LINKS[:, 0] * sx * (1 - min(1, h)) + min(1, h) * w * 1.05), LINKS[:, 1] + h, mid[2] + sz * (.10 * (1 - min(1, h)) + min(1, h) * w * .72)], -1); rest = L - np.linalg.norm(g[l] - LINKS[l], axis=1)
    def f(sim):
        d = sim.X[v] - g[l]; q = np.linalg.norm(d, axis=1); e = np.maximum(q - rest, 0) / np.maximum(q, 1e-6); sim.X[v] -= (d * (e * .8)[:, None]).astype(F)
    return f, g


def press(S, top, bot, c):
    out = {}; ar0 = None
    for G in S.grids:
        P = S.rest[G.I]; ar = .5 * np.linalg.norm(np.cross(P[1:, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, 1:]), axis=-1); ar0 = ar.mean() if ar0 is None else ar0
        q = dict(top=top, bot=bot).get(G.name, .12 * top); out[G.name] = np.full(ar.shape, q * c / ar0, F)
    return out


def run(S, n, p, line, grav=0.0, damp=.985, pull=None):
    class Hook:                                                              # lines are solved inside every iteration
        pass
    sep = S.seps; orig = cloth.solve_links
    for s in range(n):
        S.run(1, p, grav=(0, grav, 0), iters=2, damp=damp, vmax=.02, wind=pull); line(S);
    return S


def main(w):
    t0 = time.time(); c = {1: 7e-5, 2: 1.9e-5, 4: 5e-6}; X = None; kp = 1; res = {}
    for k, n in ((1, 700), (2, 450), (4, 260)):
        S = build(k)
        if X is not None:
            from scipy.interpolate import CubicSpline
            Y = np.zeros((S.n, 3)); J, _ = ids(kp); q = k // kp
            for g, i in S.I.items():
                v = X[J[g]]; a, b = v.shape[:2]; v = CubicSpline(np.arange(a), v, axis=0)(np.arange((a - 1) * q + 1) / q); v = CubicSpline(np.arange(b), v, axis=1)(np.arange((b - 1) * q + 1) / q); Y[i] = v
            S.X[:] = Y + np.random.default_rng(k).normal(size=Y.shape) * 3e-4; S.Xp[:] = S.X
        line, _ = hold(S, 1.0); run(S, n, press(S, 1.0, .30, c[k]), line); run(S, n // 4, press(S, 1.0, .30, c[k]), line, damp=.92); X, kp = S.X.astype(float).copy(), k; res[k] = X
        print(f'open level {k}: {S.n} verts, span {np.ptp(X[:, 0]):.2f} m, {time.time() - t0:.0f} s', flush=True)
    I1, n1 = ids(1); O = np.zeros((n1, 3)); I4, _ = ids(4)
    for g in I1: O[I1[g]] = res[4][I4[g]][::4, ::4]
    # opening: play the closing backwards, slider up, pressure down
    S = build(1, O); frames = [O.copy()]; grom = [LINKS.copy()]; us = np.r_[np.linspace(.93, .30, 8), .18, .08, 0.0]
    for u in us:
        line, g = hold(S, u); pr = np.interp(u, [0, .3, 1], [.10, .35, 1.0]); run(S, 170, press(S, pr, pr * .55, c[1]), line, damp=.97); frames.append(S.X.astype(float).copy()); grom.append(g)
        print(f'  slider {u:.2f}: span {np.ptp(S.X[:, 0]):.2f} m, height {np.ptp(S.X[:, 1]):.2f} m, {time.time() - t0:.0f} s', flush=True)
    # line stretch: a long bundle, pulled at the bridle attachment on the top skin
    line, g = hold(S, 0.0); top = S.I['top']; b = top[int(.38 * N), M // 2]; S.W[b] = 0
    for q in np.linspace(0, 1, 10):
        S.X[b] = S.Xp[b] = np.array([0, 4.5 + 1.75 * q, .25], F); run(S, 45, press(S, .02, .02, c[1]), line, grav=-2.5e-5, damp=.95)
    frames.append(S.X.astype(float).copy()); grom.append(g); print(f'  stretched bundle: span {np.ptp(S.X[:, 0]):.2f} m, height {np.ptp(S.X[:, 1]):.2f} m')
    U = np.r_[1.0, us, -0.15]
    np.savez(w + '/canopy.npz', frames=np.array(frames), grom=np.array(grom), u=U, hi=res[4], **{'i_' + g: v for g, v in I1.items()}, **{'h_' + g: v for g, v in I4.items()})
    f = []
    for g, fl in (('top', 0), ('bot', 1), ('sl', 0), ('sr', 1)): i = I1[g]; q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4); f.append(q[:, ::-1] if fl else q)
    np.savez(w + '/canopy_pv.npz', f=np.concatenate(f), **{f'v{i}': v for i, v in enumerate(frames)}); print(f'saved {len(frames)} frames, {time.time() - t0:.0f} s')


if __name__ == '__main__': main(sys.argv[1])
