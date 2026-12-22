"""Everything the pilot wears besides the suit: pack, harness, helmet, visor, camera, collar, booties, altimeter, grippers.
All positions are in the root frame of the neutral flight pose (the bind pose)."""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.interpolate import PchipInterpolator, CubicSpline
import rig, suit
import patch as pt
from patch import Canvas, nrm, sstep, resample_arc, smooth_line, BLACK, ORANGE, WHITE, GREY, RUBBER, STEEL

PX = 2300.0      # texels per metre on gear


def spow(x, e): return np.sign(x) * np.abs(x) ** e


class SuitSurf:
    """Solved suit surface: positions and normals at fractional game-grid coordinates."""

    def __init__(self, N):
        self.k = int(N['k']); I, n = suit.index_maps(self.k); X = N['v']
        self.P = {g: X[i] for g, i in I.items()}
        F, _ = suit.faces(I); q = X[F]; fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); vn = np.zeros_like(X)
        for j in range(4): np.add.at(vn, F[:, j], fn)
        vn = nrm(vn); self.N = {g: vn[i] for g, i in I.items()}
        self.vn = vn; self.X = X

    def at(self, g, r, c):
        q = np.stack([np.ravel(r) * self.k, np.ravel(c) * self.k])
        f = lambda A: np.stack([map_coordinates(A[..., j], q, order=1, mode='nearest') for j in range(3)], -1)
        return f(self.P[g]), nrm(f(self.N[g]))


def locate(Q, pts):
    """Fractional texel (x, y) of 3D points on a surface image Q (H,W,3)."""
    from scipy.spatial import cKDTree
    H, W = Q.shape[:2]; st = 4; s = Q[::st, ::st].reshape(-1, 3)
    _, i = cKDTree(s).query(np.asarray(pts)); w = Q[::st, ::st].shape[1]
    y, x = (i // w) * st * 1.0, (i % w) * st * 1.0
    du, dv = np.gradient(Q, axis=1), np.gradient(Q, axis=0)
    for _ in range(4):
        g = np.stack([y, x]); f = lambda A: np.stack([map_coordinates(A[..., j], g, order=1, mode='nearest') for j in range(3)], -1)
        d = np.asarray(pts) - f(Q); a, b = f(du), f(dv)
        aa, bb, ab = (a * a).sum(-1), (b * b).sum(-1), (a * b).sum(-1); da, db = (d * a).sum(-1), (d * b).sum(-1); D = aa * bb - ab * ab + 1e-18
        x = np.clip(x + (da * bb - db * ab) / D, 0, W - 1); y = np.clip(y + (db * aa - da * ab) / D, 0, H - 1)
    return np.stack([x, y], -1)


def dome(cz, half, depth, e_cross, e_end, end_keep, nr=260, nc=220, sides=1.0):
    """Lofted half superellipsoid. cz: (z0, z1) along the length; half(s) -> (left, right) half widths; depth(s).
    Local axes: x across, y up (depth), z along. end_keep: width that remains at the closed ends (0..1)."""
    ph = np.linspace(0, np.pi, 4 * nr); th = np.linspace(np.pi, 0, 4 * nc)
    s = 0.5 - 0.5 * spow(np.cos(ph), e_end); sc = np.abs(np.sin(ph)) ** e_end
    l, r = half(s); D = depth(s)
    c, d = spow(np.cos(th), e_cross), np.abs(np.sin(th)) ** e_cross
    w = np.where(c[None] < 0, l[:, None], r[:, None]) * (end_keep + (1 - end_keep) * sc[:, None])
    P = np.stack([w * c[None], (D * sc)[:, None] * d[None], np.broadcast_to((cz[0] + (cz[1] - cz[0]) * s)[:, None], w.shape)], -1)
    return resample_arc(resample_arc(P, nc, 1), nr, 0)


def canvas_for(P, px=PX, seed=0, wrap=False):
    lu = np.linalg.norm(np.diff(np.concatenate([P, P[:, :1]], 1) if wrap else P, axis=1), axis=-1).sum(1).max()
    lv = np.linalg.norm(np.diff(P, axis=0), axis=-1).sum(0).max()
    H, W = [int(np.ceil(max(l * px, 24) / 8) * 8) for l in (lv, lu)]
    return Canvas(H, W, px, seed)


def uvm(Q, cv, pts): return locate(Q, pts) / cv.px


# ------------------------------------------------------------------------------------------------------- pack
def pack(S):
    z0, z1 = -0.512, -0.048; L = z1 - z0
    hw = PchipInterpolator([0, .12, .5, .85, 1], [.128, .143, .147, .138, .126])
    dp = PchipInterpolator([0, .15, .45, .72, .9, 1], [.080, .094, .108, .122, .122, .112])
    P = dome((z0, z1), lambda s: (hw(s), hw(s)), dp, .40, .42, .93, 300, 260)
    # stuffed canopy: soft lumps, fuller in the lower half
    s = (P[..., 2] - z0) / L; x = P[..., 0]
    P[..., 1] *= 1 + .035 * np.cos(np.pi * np.clip(x / .15, -1, 1)) * np.exp(-((s - .68) / .3) ** 2)
    # sit on the suit
    from scipy.interpolate import LinearNDInterpolator
    q = S.P['BT'][::4, ::4].reshape(-1, 3); m = (np.abs(q[:, 0]) < .2) & (q[:, 2] < .05)
    f = LinearNDInterpolator(q[m][:, [0, 2]], q[m][:, 1])
    zz = np.clip(P[..., 2], -.50, -.06); xx = np.clip(P[..., 0], -.15, .15)
    P[..., 1] += gaussian_filter(np.nan_to_num(f(xx, zz), nan=.1), 6) - .008
    cv = canvas_for(P, 2200, 11); Q = pt.surf_eval(P, cv.H, cv.W)
    X, Z = Q[..., 0], Q[..., 2]; base = np.interp(Z, [-.5, -.05], [.12, .115])
    side = np.abs(cv.U - cv.W / cv.px / 2) > .148                       # side walls
    cv.paint(np.ones_like(X), BLACK * 1.25, .74, 0, .25); cv.fabric(3.2e-5, .0009)
    top = lambda x, z: np.stack([x, np.full_like(x, .3), z], -1)
    def on(xz, n=140):
        c = smooth_line(xz, n); y = .34 + 0 * c[:, 0]                    # come from above, never from the side walls
        # lift the plan curve onto the surface
        for _ in range(3):
            p = np.stack([c[:, 0], y, c[:, 1]], -1); t = locate(Q, p)
            y = map_coordinates(Q[..., 1], np.stack([t[:, 1], t[:, 0]]), order=1, mode='nearest') + .03
        return locate(Q, np.stack([c[:, 0], y, c[:, 1]], -1)) / cv.px
    # wrinkles from the closing pins and the corners
    a = np.arctan2(Z + .28, X); r = np.hypot(X, Z + .28)
    cv.h += .0011 * np.sin(a * 13 + 1.7 * cv.noise(.05, 3)) * np.exp(-((r - .085) / .05) ** 2) * sstep(np.abs(X), .03, .07)
    cv.h += .0016 * cv.noise(.022, 5, (1, 2.2)) * .5 + .0022 * cv.noise(.06, 6) * .5
    layer = lambda c, h, side_=1: h * sstep(pt.line(X.shape, c * cv.px, .5 * cv.px)[0] * side_ / cv.px, -.0012, .0012)
    # side flaps in orange, below the top flap and above the bottom flap
    tf = on([(-.147, -.418), (-.09, -.385), (0, -.368), (.09, -.385), (.147, -.418)])
    bf = on([(-.142, -.128), (-.08, -.158), (0, -.172), (.08, -.158), (.142, -.128)])
    mid = pt.fill(X.shape, np.concatenate([tf, bf[::-1]]) * cv.px)
    flap = mid * (1 - side)
    cv.paint(flap, ORANGE * .92, .62, 0, .4)
    cv.h += .0020 * (1 - gaussian_filter(mid, 1.2)) * (1 - side)          # top and bottom flaps lie on top
    # piping along the corner edges
    for sg in (-1, 1):
        z = np.linspace(-.497, -.066, 60); u = cv.W / cv.px / 2 + sg * .1465
        v = np.array([locate(Q, [[sg * .13, .2, zz]])[0, 1] for zz in z]) / cv.px
        c = np.stack([np.full(60, u), v], -1)
        D, _ = pt.line(X.shape, c * cv.px, 20); d = np.abs(D / cv.px); m = 1 - sstep(d, .0019, .0026)
        cv.h += .0021 * np.sqrt(np.clip(1 - (d / .0025) ** 2, 0, 1)); cv.h -= .0010 * np.exp(-((d - .0032) / .0012) ** 2); cv.paint(m, WHITE, .5, 0, .2)
        cv.stitch(c, offset=.0055, col=GREY); cv.stitch(c, offset=-.0055, col=GREY)
    cv.tape(tf, .010, .0013, BLACK * 1.1, scol=GREY); cv.tape(bf, .010, .0013, BLACK * 1.1, scol=GREY)
    # centre line where the side flaps meet
    for sg in (-1, 1): cv.tape(on([(sg * .031, -.375), (sg * .033, -.27), (sg * .031, -.165)]), .009, .0012, BLACK * 1.1, scol=GREY)
    # pin cover: padded tongue with a tucked end
    w0, w1, ze = .051, .043, -.205
    t = np.linspace(0, np.pi, 24); arc = np.stack([w1 * np.cos(t), ze - .035 + .035 * np.sin(t)], -1)
    outl = np.concatenate([[(w0, -.492), (w0 - .001, -.42), (w1 + .003, -.32)], arc, [(-w1 - .003, -.32), (-w0 + .001, -.42), (-w0, -.492)]])
    tg = on(outl, 260)
    ins = pt.fill(X.shape, tg * cv.px) * (1 - side)
    cv.h += ins * .0034 + .0022 * ins * np.clip(1 - (X / .05) ** 2, 0, 1); cv.paint(ins, BLACK * 1.35, .66, 0, .35)
    cv.tape(tg, .010, .0014, BLACK * 1.0, scol=GREY)
    # printed chevrons on the tongue
    for k in range(3):
        zz = -.415 + .030 * k; dd = np.abs(Z - zz - .55 * np.abs(X)); m = (1 - sstep(dd, .0052, .0060)) * (np.abs(X) < .034) * ins
        cv.paint(m, [ORANGE, ORANGE, WHITE][k], .5)
    # tuck pocket holding the end of the tongue
    pk = on([(-.066, -.232), (0, -.226), (.066, -.232)]); pk2 = on([(-.060, -.186), (0, -.180), (.060, -.186)])
    m = pt.fill(X.shape, np.concatenate([pk, pk2[::-1]]) * cv.px) * (1 - side)
    cv.h += .0016 * m; cv.paint(m, BLACK * 1.2, .7); cv.tape(pk, .008, .0011, ORANGE, scol=BLACK); cv.stitch(pk2, col=GREY)
    for sg in (-1, 1): cv.stitch(on([(sg * .0615, -.231), (sg * .0605, -.186)], 40), col=GREY)
    # bottom pouch in stretch fabric
    po = on([(-.139, -.098), (-.05, -.112), (.05, -.108), (.139, -.086)])
    WL = cv.W / cv.px; HL = cv.H / cv.px
    m = pt.fill(X.shape, np.concatenate([[[0, po[0, 1]]] if po[0, 0] < po[-1, 0] else [[WL, po[0, 1]]], po, [[WL, po[-1, 1]]] if po[0, 0] < po[-1, 0] else [[0, po[-1, 1]]],
                                         [[WL, HL + .01], [0, HL + .01]] if po[0, 0] < po[-1, 0] else [[0, HL + .01], [WL, HL + .01]]]) * cv.px)
    d = np.abs(pt.line(X.shape, po * cv.px, .05 * cv.px)[0]) / cv.px
    cv.h += .0012 * m - m * .0012 * np.abs(np.sin(cv.U * 260 + 2 * cv.noise(.02, 9))) * np.exp(-(d / .02) ** 2)
    cv.paint(m, BLACK * .9, .50, 0, .5); cv.tape(po, .012, .0016, BLACK * 1.15, scol=WHITE * .6)
    # grab loop webbing across the top
    return dict(name='pack', P=P, cv=cv, low=(34, 30), bone='pack', kind='cloth')


def tube(path, rad, n=40, nr=60, squash=None, up=(0, 1, 0), closed_ends=False):
    """Surface of a tube around a polyline. rad: callable(t) or constant."""
    path = np.asarray(path, float); t = np.linspace(0, 1, nr); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; s /= s[-1]
    c = CubicSpline(s, path)(t) if len(path) > 2 else path[0] + (path[1] - path[0]) * t[:, None]
    T = nrm(np.gradient(c, axis=0)); u = nrm(np.asarray(up, float) - T * (T @ np.asarray(up, float))[:, None]); v = np.cross(T, u)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); r = rad(t) if callable(rad) else np.full(nr, rad)
    sq = np.ones(nr) if squash is None else squash(t)
    if closed_ends:                                                       # flat ends with a rounded edge
        L = np.linalg.norm(np.diff(path, axis=0), axis=1).sum(); t = np.r_[0, 0, 0, np.linspace(0, .02, 10), np.linspace(.02, .98, nr - 26)[1:-1], np.linspace(.98, 1, 11)[1:], 1, 1, 1][:nr]; t = np.r_[t, np.ones(nr - len(t))]
        c = path[0] + (path[-1] - path[0]) * t[:, None]; T = np.tile(nrm(path[-1] - path[0]), (nr, 1)); u = nrm(np.asarray(up, float) - T * (T @ np.asarray(up, float))[:, None]); v = np.cross(T, u)
        e = np.minimum(t, 1 - t) * L; k = r * .35; r = r - k + k * np.sqrt(np.clip(1 - (1 - np.clip(e / k, 0, 1)) ** 2, 0, 1)); r[[0, -1]] = 1e-6; r[[1, -2]] *= .55
    return c[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * u[:, None] * sq[:, None, None] + np.sin(a)[None, :, None] * v[:, None])


def pilot_chute_handle(S):
    y = .160; P = tube([(.012, y, -.060), (.118, y - .004, -.056)], .0118, 40, 80, closed_ends=True)
    cv = canvas_for(P, 2200, 3, True); cv.paint(np.ones((cv.H, cv.W)), ORANGE * .95, .55); L = cv.H / cv.px
    e = np.minimum(cv.V, L - cv.V); cv.paint(1 - sstep(e, .017, .018), BLACK * 1.2, .5)
    cv.h += .0006 * np.sin(cv.V * 2 * np.pi / .0042) * sstep(e, .02, .023) + .0005 * (1 - sstep(e, .017, .018))
    return dict(name='pc_handle', P=P, cv=cv, low=(13, 12), vrows=np.r_[0, .012, .035, .07, .11, .16, .3, .5, .7, .84, .89, .93, .965, .988, 1], wrap=True, bone='pc', kind='plain')


# ---------------------------------------------------------------------------------------------------- webbing
def webbing(S, name, path, width=.043, thick=.0028, lift=.0016, col=None, low=None, seed=1, boxes=(), kind='cloth', stitch_col=None, sink=(0, 0)):
    """Webbing laid on the suit. path: list of (grid, row, col) in game-grid coordinates."""
    pts, ns = [], []
    seg = []
    for a, b in zip(path[:-1], path[1:]):
        if a[0] != b[0]: continue
        n = max(3, int(np.hypot(b[1] - a[1], b[2] - a[2]) * 3)); t = np.linspace(0, 1, n, endpoint=False)
        p, q = S.at(a[0], a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t); pts.append(p); ns.append(q)
    p, q = S.at(*[path[-1][0]], np.array([path[-1][1]]), np.array([path[-1][2]])); pts.append(p); ns.append(q)
    c = np.concatenate(pts); nn = np.concatenate(ns)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; keep = np.r_[True, np.diff(d) > 1e-5]; c, nn, d = c[keep], nn[keep], d[keep]
    n = int(d[-1] / .004); t = np.linspace(0, d[-1], n)
    c = np.stack([np.interp(t, d, c[:, k]) for k in range(3)], -1); nn = np.stack([np.interp(t, d, nn[:, k]) for k in range(3)], -1)
    # webbing is stiff: it bridges small folds and never sinks below them
    c0 = c.copy(); c = gaussian_filter(c, (5, 0), mode='nearest'); nn = nrm(gaussian_filter(nn, (7, 0), mode='nearest'))
    c += nn * np.maximum(gaussian_filter(((c0 - c) * nn).sum(-1), 3), 0)[:, None]
    T = nrm(np.gradient(c, axis=0)); w = nrm(np.cross(nn, T))
    # tilt the ribbon to rest on the fabric on both sides
    e = np.minimum(np.linspace(0, d[-1], n), d[-1] - np.linspace(0, d[-1], n))
    drop = np.where(np.linspace(0, 1, n) < .5, sink[0], sink[1]) * (1 - sstep(e, 0, .03))
    c = c + nn * (lift - drop)[:, None]
    ang = np.linspace(np.pi, 0, 41); cs, sn = spow(np.cos(ang), .16), np.abs(np.sin(ang)) ** .30
    P = c[:, None] + w[:, None] * (cs * width / 2)[None, :, None] + nn[:, None] * ((sn - .55) * thick)[None, :, None]
    P = resample_arc(P, 41, 1)
    cv = canvas_for(P, 2300, seed); u = (cv.U / (cv.W / cv.px) - .5) * (width + 2 * thick); s = cv.V
    cv.paint(np.ones_like(u), BLACK * 1.15 if col is None else col, .70, 0, .3)
    ribs = np.cos(2 * np.pi * u / (width / 9)); cv.h += .00016 * ribs + 6e-5 * np.sin(2 * np.pi * (s / .0016 + .5 * np.sign(np.sin(2 * np.pi * u / (width / 9)))))
    cv.fabric(1.5e-5, .0009)
    cv.paint((1 - sstep(np.abs(np.abs(u) - width * .36), .0006, .0011)) * .9, np.array([.30, .30, .29]) if stitch_col is None else stitch_col, .6)
    for s0, s1 in boxes:                                                 # box-X bar tack stitching
        a = width * .36; q = [(-a, s0), (a, s0), (a, s1), (-a, s1), (-a, s0)]; o = cv.W / cv.px / 2
        cv.stitch([(x + o, y) for x, y in q], col=WHITE * .8); cv.stitch([(-a + o, s0), (a + o, s1)], col=WHITE * .8); cv.stitch([(a + o, s0), (-a + o, s1)], col=WHITE * .8)
    return dict(name=name, P=P, cv=cv, low=low or (max(4, int(d[-1] / .022)), 6), weights='suit', kind=kind)


def harness(S):
    out = []
    for sd, m in (('R', 1), ('L', -1)):
        col = lambda c: 28 + m * c
        shoulder = [('BT', 15.5, col(17.5)), ('BT', 8, col(18.2)), ('BT', 0.01, col(19.0)), ('BB', 0.0, col(19.0)), ('BB', 6, col(19.6)), ('BB', 12, col(20.0))]
        out.append(webbing(S, f'riser_{sd}', shoulder, .050, .0055, .0030, BLACK * 1.25, seed=5, boxes=[(.17, .20)], sink=(.004, .0)))
        mlw = [('BB', 9, col(19.9)), ('BB', 20, col(20)), ('BB', 32, col(20)), ('BB', 44, col(20.4))]
        out.append(webbing(S, f'mlw_{sd}', mlw, .043, .0030, .0016, seed=6, boxes=[(.02, .045), (.34, .37)]))
        out.append(webbing(S, f'leg_{sd}', [('BB', 42, col(21)), ('BB', 48, col(18)), ('BB', 55, col(13)), ('BB', 60, col(9.5))], .043, .0034, .0018, seed=7,
                           col=BLACK * 1.1, sink=(0, .014)))
        out.append(webbing(S, f'lateral_{sd}', [('BB', 41, col(20)), ('BB', 38, col(24)), ('BB', 35.5, col(28))], .030, .0026, .0015, seed=8, sink=(0, .008)))
    out.append(webbing(S, 'chest', [('BB', 15.5, 28 - 20.5), ('BB', 14.5, 28), ('BB', 15.5, 28 + 20.5)], .026, .0026, .0022, seed=9, boxes=[(.02, .035), (.205, .22)]))
    return out


def ring_buckles(S):
    """Three-ring release and chest strap adapter as small metal parts."""
    out = []
    def torus(c, n, t, R, r, name, sq=1.0):
        w = np.cross(n, t); a = np.linspace(0, 2 * np.pi, 48, endpoint=False); b = np.linspace(0, 2 * np.pi, 24)
        ctr = c + R * (np.cos(a)[:, None] * t * sq + np.sin(a)[:, None] * w); rad = nrm(np.cos(a)[:, None] * t + np.sin(a)[:, None] * w)
        P = ctr[None] + r * (np.cos(b)[:, None, None] * rad[None] + np.sin(b)[:, None, None] * n)
        cv = canvas_for(P, 1500, 2, True); cv.paint(np.ones((cv.H, cv.W)), STEEL, .28, 1, 0); cv.fabric(8e-6, .002)
        return dict(name=name, P=P, cv=cv, low=(6, 14), wrap=True, weights='suit', kind='plain')
    for sd, m in (('R', 1), ('L', -1)):
        for k, (r_, R, r) in enumerate(((13.2, .021, .0031), (10.6, .0135, .0023), (8.9, .0085, .0018))):
            c, n = S.at('BB', np.array([r_]), np.array([28 + m * 20.0])); t_, _ = S.at('BB', np.array([r_ + 1]), np.array([28 + m * 20.0]))
            c, n = c[0], n[0]; t = nrm((t_[0] - c) - n * np.dot(t_[0] - c, n)); out.append(torus(c + n * (.0085 - .001 * k), nrm(n + .25 * t), nrm(t - .25 * n), R, r, f'ring{k}_{sd}'))
    c, n = S.at('BB', np.array([14.6]), np.array([33.0])); w_, _ = S.at('BB', np.array([14.6]), np.array([34.0])); c, n = c[0], n[0]; t = nrm((w_[0] - c) - n * np.dot(w_[0] - c, n))
    out.append(torus(c + n * .006, n, t, .017, .0026, 'chest_buckle', .62))
    return out


# --------------------------------------------------------------------------------------------- body stand-ins
def body_part(D, P0, bones, name, col, group='body', thr=.5):
    """Plain part of the base body, used until the real gear replaces it."""
    W = D['W1']; v, _ = rig.skin(D['v1'], W, P0.mats()); s = W[:, [rig.BINDEX[b] for b in bones if b in rig.BINDEX]].sum(1); f = D['f1']; keep = (s[f] > thr).all(1); f = f[keep]
    u, i = np.unique(f, return_inverse=True); f = i.reshape(-1, 4); v = v[u]; q = v[f]; fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); n = np.zeros_like(v)
    for j in range(4): np.add.at(n, f[:, j], fn)
    n = nrm(n); t = nrm(np.cross(n, [0.3, .2, .9])); cv = Canvas(24, 24, 1000); cv.paint(np.ones((24, 24)), col, .55)
    full = np.zeros((len(u), len(rig.BONES))); full[:, :W.shape[1]] = W[u]; f3 = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    ts = np.zeros((24, 24, 3), np.float32); ts[..., 2] = 1
    m = dict(v=v, n=n, t=np.concatenate([t, np.ones((len(t), 1))], 1), uv=np.full((len(v), 2), .5), f=f3, W=full, ts=ts, ao=np.ones((24, 24), np.float32), col=cv.col, rough=cv.rough, sheen=cv.sheen, grid=None)
    return dict(name=name, cv=cv, mesh=m, weights='own', kind='plain', group=group)


TASKS = ['pack', 'pc_handle', 'harness', 'rings', 'helmet', 'visor', 'camera', 'neck', 'collar', 'booty_R', 'booty_L', 'gloves', 'altimeter', 'grippers']


def build(task, S, D, P0):
    """All items of one task, so that tasks can run in parallel."""
    import worn
    one = dict(pack=lambda: [pack(S)], pc_handle=lambda: [pilot_chute_handle(S)], harness=lambda: harness(S), rings=lambda: ring_buckles(S), helmet=lambda: [worn.helmet(P0)],
               visor=lambda: [worn.visor(P0)], camera=lambda: worn.action_camera(P0), neck=lambda: [worn.neck(P0)], collar=lambda: [worn.collar(S, P0)],
               booty_R=lambda: worn.booty(D, P0, 'R'), booty_L=lambda: worn.booty(D, P0, 'L'), gloves=lambda: worn.gloves(D, P0), altimeter=lambda: worn.altimeter(P0), grippers=lambda: worn.grippers(P0))
    return one[task]()
