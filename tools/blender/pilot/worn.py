"""Helmet, visor, camera, neck, collar, booties, gloves, altimeter and gripper bars.

Head and foot parts are modelled in the rest pose (standing, see rig.py) and carried into the bind pose by their bones."""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import PchipInterpolator, CubicSpline
import rig, suit, cloth
import patch as pt
from patch import Canvas, nrm, sstep, resample_arc, smooth_line, BLACK, ORANGE, WHITE, GREY, RUBBER, STEEL
from gear import canvas_for, tube, dome, locate, spow

SHELL = np.array([0.60, 0.585, 0.545])


def carry(P, pose, weights):
    """Rest-pose points (..., 3) -> bind pose. weights: {bone: array or scalar}."""
    p = P.reshape(-1, 3); out = np.zeros_like(p); tot = 0
    for b, w in weights.items():
        w = np.broadcast_to(np.asarray(w, float), P.shape[:-1]).reshape(-1, 1); out += w * ((p - rig.HEAD[b]) @ pose.R[b].T + pose.J[b]); tot = tot + w
    return (out / tot).reshape(P.shape)


def bone_weights(weights, shape, rows=None):
    """Same as an (n, bones) array for the low grid: weights are functions of the grid's v coordinate (0..1) or scalars."""
    nr, nc = shape; q = np.zeros((nr + 1, nc + 1, len(rig.BONES))); v = np.linspace(0, 1, nr + 1) if rows is None else np.asarray(rows)
    for b, w in weights.items(): q[..., rig.BINDEX[b]] = np.broadcast_to((w(v) if callable(w) else np.full(nr + 1, float(w)))[:, None], (nr + 1, nc + 1))
    q /= q.sum(-1, keepdims=True); return q.reshape(-1, len(rig.BONES))


# ----------------------------------------------------------------------------------------------------- helmet
HC = rig.b2g((0, -0.055, 1.688))          # centre of the head, rest pose


def ell(p, c, r):
    q = (p - np.asarray(c)) / np.asarray(r); l = np.linalg.norm(q, axis=-1); g = np.linalg.norm(q / np.asarray(r), axis=-1) + 1e-9
    return l * (l - 1) / g


def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)


def shell_sdf(p):
    d = ell(p, (0, .020, .004), (.1130, .1180, .1440))
    d = smin(d, ell(p, (0, -.046, -.058), (.0960, .0940, .1010)), .040)
    d = smin(d, ell(p, (0, -.088, -.098), (.0600, .0420, .0580)), .040)
    d = smin(d, ell(p, (0, -.040, .050), (.0960, .0760, .0880)), .035)
    # flattened temples
    d = np.maximum(d, np.abs(p[..., 0]) - .1118 + .010 * np.clip(1 - ((p[..., 1] - .01) / .09) ** 2, 0, 1) * 0) if True else d
    return d


def star(sdf, dirs, rmax=.26):
    lo = np.zeros(dirs.shape[:-1]); hi = np.full(dirs.shape[:-1], rmax)
    for _ in range(34):
        m = .5 * (lo + hi); inside = sdf(dirs * m[..., None]) < 0; lo = np.where(inside, m, lo); hi = np.where(inside, hi, m)
    return dirs * (.5 * (lo + hi))[..., None]


def direction(a, th): a, th = np.broadcast_arrays(a, th); return np.stack([np.sin(th) * np.sin(a), np.cos(th), -np.sin(th) * np.cos(a)], -1)


def rim_y(a):
    c = .5 + .5 * np.cos(a); return -.074 - .012 * sstep(c, 0, .55) - .050 * sstep(c, .55, .98)


def eye_port(a):
    """Upper and lower edge (y) of the visor opening at azimuth a; closes at about 100 degrees."""
    t = np.clip(np.abs(a) / np.radians(101), 0, 1); f = (1 - t ** 5.5) ** .5
    mid = .013 + .010 * t ** 2; return mid + .050 * f, mid - .056 * f * (1 - .12 * t)


def helmet(pose):
    na, nt = 360, 300; a = np.linspace(0, 2 * np.pi, na, endpoint=False) + np.pi     # texture seam at the back
    th = np.linspace(.0, np.radians(158), 900)
    dirs = direction(a[None], th[:, None]); t0 = MOUNT; dirs = dirs @ np.array([[1, 0, 0], [0, np.cos(t0), -np.sin(t0)], [0, np.sin(t0), np.cos(t0)]])   # pole under the camera mount
    S = star(shell_sdf, dirs)
    rows = []
    for j in range(na):
        y = S[:, j, 1]; ry = rim_y(np.arctan2(S[:, j, 0], -S[:, j, 2])); g_ = y - ry; g_[: 200] = 1; i = np.argmax(g_ < 0); t = g_[i - 1] / (g_[i - 1] - g_[i]); c = np.concatenate([S[:i, j], [S[i - 1, j] * (1 - t) + S[i, j] * t]])
        # rolled edge: in and up into the dark lining
        e = c[-1]; inn = -nrm(e * [1, 0, 1]); n = 14; ang = np.linspace(0, np.pi, n)[1:]
        lip = e + inn * (.0065 * (1 - np.cos(ang)))[:, None] - np.array([0, 1, 0]) * (.0065 * np.sin(ang))[:, None]
        up = lip[-1] + np.stack([inn * (.004 + .010 * q) + np.array([0, .045 * q, 0]) for q in np.linspace(.1, 1, 8)])
        c = np.concatenate([c, lip, up]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; rows.append(np.stack([np.interp(np.linspace(0, s[-1], nt), s, c[:, k]) for k in range(3)], -1))
    P = np.stack(rows, 1); cv = canvas_for(P, 2300, 21, True); Q = pt.surf_eval(P, cv.H, cv.W, True)
    x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]; az = np.arctan2(x, -z); aa = np.abs(az); inside = np.linalg.norm(Q, axis=-1)
    du = np.gradient(Q, axis=0); lining = np.maximum.accumulate((du[..., 1] > 1e-5) & (y < -.05), axis=0)
    yr = rim_y(az)
    cv.paint(np.ones_like(x), SHELL, .24, 0, 0); cv.sheen[:] = .55
    cv.h += 6e-6 * cv.noise(.0011) + 9e-6 * cv.noise(.004)
    # graphics: broad orange band front to back, flanked by black, dark lower third
    band = 1 - sstep(np.abs(x), .0265, .0269); pin = (1 - sstep(np.abs(x), .0335, .0339)) * sstep(np.abs(x), .0290, .0294)
    cv.paint(pin * (y > -.02), BLACK * 1.2, .26); cv.paint(band * (y > -.055), ORANGE, .26)
    sweep = -.030 + .42 * np.clip(z + .02, -.09, .20) * .35 - .012; low = 1 - sstep(y - sweep, -.0002, .0002); cv.paint(low, BLACK * 1.4, .30)
    ln = np.exp(-((y - sweep - .0055) / .0014) ** 4); cv.paint(ln * (1 - band), ORANGE, .28)
    for k in range(3):                                                  # chevrons at the rear quarter
        d = np.abs((z - .035 - .0135 * k) - .6 * np.abs(y - .030)); m = (1 - sstep(d, .0032, .0035)) * (np.abs(y - .030) < .017) * (z > .0) * (aa < 2.75); cv.paint(m, [BLACK * 1.3, BLACK * 1.3, ORANGE][k], .27)
    # visor opening: gasket and recess
    yu, yl = eye_port(az); d_open = np.maximum(y - yu, yl - y) * .92; op = np.radians(101); d_open = np.where(aa > op, np.maximum(d_open, (aa - op) * .11), d_open)
    cv.h += .0016 * (1 - sstep(np.abs(d_open - .0055), .0025, .0040)); gas = 1 - sstep(np.abs(d_open - .0012), .0021, .0025)
    cv.paint(gas, RUBBER, .55); cv.h -= .0045 * (1 - sstep(d_open, -.0016, .0002)); cv.paint(1 - sstep(d_open, -.0016, -.001), BLACK * .4, .6)
    # pivots
    for sg in (-1, 1):
        d = np.sqrt((z - .020) ** 2 + (y - .021) ** 2); m = (x * sg > .03); disc = (1 - sstep(d, .0205, .0212)) * m
        cv.h += .0030 * disc - .0011 * np.exp(-((d - .0165) / .0011) ** 2) * m + .0010 * (1 - sstep(d, .0062, .0068)) * m - .0014 * (1 - sstep(np.abs((z - .020) * .8 + (y - .021) * .6), .0010, .0014)) * (d < .0058) * m
        cv.paint(disc, BLACK * 1.6, .42); cv.paint((1 - sstep(d, .0062, .0066)) * m, STEEL * .5, .35)
    # chin vents with mesh
    for sg in (-1, 0, 1):
        q = az - sg * np.radians(25); w = .012 if sg else .015; dx = np.abs(q) * .115 - w; dy = np.abs(y + .092) - .0035; d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - .0022
        m = (1 - sstep(d, -.0004, .0004)) * (z < 0); cv.h -= .0040 * m; cv.h += .0009 * np.exp(-((d - .0012) / .0012) ** 2) * (z < 0); ms = (np.sin(x * 2 * np.pi / .0022) * np.sin(y * 2 * np.pi / .0022)) > .1; cv.paint(m, BLACK * .5, .6); cv.h += m * ms * .0006
    # shell split line, size dial and strap at the back
    d = np.abs(y - (-.062 + .05 * np.clip(-z - .02, 0, .1))); cv.h -= .0008 * np.exp(-(d / .0008) ** 2) * (aa < 1.45) * (aa > .35)
    d = np.hypot(x, y + .046); m = z > .05; k = np.arctan2(y + .046, x); cv.h += m * .0050 * (1 - sstep(d, .0135, .0150)) + m * .0006 * np.sin(k * 26) * (1 - sstep(np.abs(d - .0135), .0012, .0020)); cv.paint(m * (1 - sstep(d, .0148, .0153)), BLACK * 1.7, .5)
    cv.paint(m * (1 - sstep(np.abs(y + .046), .0060, .0064)) * sstep(d, .0155, .0160) * (np.abs(x) < .060), BLACK * 1.3, .72)
    # rubber edge trim and lining
    e = y - yr; trim = (1 - sstep(e, .0045, .0050)); cv.h += .0013 * (1 - sstep(np.abs(e - .0015), .0030, .0040)) * (1 - lining); cv.paint(np.maximum(trim, lining), RUBBER * 1.2, .72); cv.sheen[:] = np.where(np.maximum(trim, lining) > .5, .45, cv.sheen)
    # use marks: fine scratches, scuffs near the crown and rim
    sc = np.clip(cv.noise(.0016, 5, (.35, 9)) - 2.6, 0, 1) + np.clip(cv.noise(.0016, 6, (6, .4)) - 2.8, 0, 1); cv.rough += .12 * sc * (1 - lining); cv.rough += .035 * cv.noise(.030, 8); cv.h -= 1.2e-5 * sc
    cv.col *= (1 - .10 * np.clip(cv.noise(.02, 9) - .8, 0, 1))[..., None]
    return dict(name='helmet', P=carry(P + HC, pose, dict(head=1)), cv=cv, low=(32, 60), wrap=True, bone='head', group='head', kind='plain')


MOUNT = np.radians(9)          # the camera sits this far in front of the crown


def visor(pose):
    n = 260; a = np.linspace(-1, 1, n) * np.radians(100.2); yu, yl = eye_port(a); m = 90; t = np.linspace(0, 1, m)[:, None]
    y = (yu - .0004) * (1 - t) + (yl + .0004) * t; yf = y
    # solve the polar angle for each (azimuth, y) on the shell
    th = np.linspace(np.radians(35), np.radians(150), 700); S = star(shell_sdf, direction(a[None], th[:, None]))
    P = np.zeros((m, n, 3))
    for j in range(n):
        s = S[:, j]; P[:, j] = np.stack([np.interp(-yf[:, j], -s[:, 1], s[:, k]) for k in range(3)], -1)
    N = nrm(P); e = np.minimum(np.minimum(np.abs(P[..., 1] - yu), np.abs(P[..., 1] - yl)), (np.radians(100.2) - np.abs(a))[None] * .11)
    lift = .0036 * np.sqrt(np.clip(1 - (1 - np.clip(e / .0030, 0, 1)) ** 2, 0, 1)) - .0006; P = P + N * lift[..., None]
    # smooth out the shell's features: a visor is one clean curve
    cv = canvas_for(P, 1500, 22); cv.paint(np.ones((cv.H, cv.W)), np.array([.012, .011, .012]), .045, 0, 0); cv.sheen[:] = .7
    Q = pt.surf_eval(P, cv.H, cv.W); u = cv.U / (cv.W / cv.px)
    ed = np.minimum(np.minimum(cv.U, cv.W / cv.px - cv.U), np.minimum(cv.V, cv.H / cv.px - cv.V)); cv.paint(1 - sstep(ed, .0015, .0022), BLACK * .8, .25)
    cv.rough += .05 * np.clip(cv.noise(.012, 3) - 1.0, 0, 1) + .10 * np.clip(cv.noise(.0014, 4, (.4, 7)) - 2.9, 0, 1)
    d = np.hypot(cv.U - cv.W / cv.px * .5, cv.V - cv.H / cv.px + .006); cv.h += .0012 * (1 - sstep(d, .007, .009)); cv.paint(1 - sstep(d, .007, .009), BLACK * 1.4, .4)
    return dict(name='visor', P=carry(P + HC, pose, dict(head=1)), cv=cv, low=(12, 36), bone='head', group='visor', kind='glass')


def turned_box(c, ax, h, r, e=.18, nr=120, na=200):
    """Closed rounded box/cylinder: axes ax (3 rows: right, up, back), half sizes h, edge radius r. e: 1 = round, .15 = square."""
    a = np.linspace(0, 2 * np.pi, 4001) + np.pi; ring = np.stack([spow(np.sin(a), e) * (h[0] - r), spow(np.cos(a), e) * (h[2] - r)], -1); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    a = np.interp(np.linspace(0, l[-1], na, endpoint=False), l, a); ring = np.stack([spow(np.sin(a), e), spow(np.cos(a), e)], -1); tn = np.gradient(np.concatenate([ring[-1:], ring, ring[:1]]) * [h[0] - r, h[2] - r], axis=0)[1:-1]; on = nrm(np.stack([-tn[:, 1], tn[:, 0]], -1)); on *= np.sign((on * ring).sum(1))[:, None]
    ang = np.linspace(0, np.pi / 2, 24)
    rx, rz = h[0] - r, h[2] - r; P = []
    for q in np.linspace(0.0, 1, 40)[:-1]: P.append(np.stack([ring[:, 0] * rx * q, np.full(na, h[1]), ring[:, 1] * rz * q], -1))
    for t in ang: P.append(np.stack([ring[:, 0] * rx + on[:, 0] * r * np.sin(t), np.full(na, h[1] - r + r * np.cos(t)), ring[:, 1] * rz + on[:, 1] * r * np.sin(t)], -1))
    for t in ang: P.append(np.stack([ring[:, 0] * rx + on[:, 0] * r * np.cos(t), np.full(na, -h[1] + r - r * np.sin(t)), ring[:, 1] * rz + on[:, 1] * r * np.cos(t)], -1))
    for q in np.linspace(1, 0.0, 20)[1:]: P.append(np.stack([ring[:, 0] * rx * q, np.full(na, -h[1]), ring[:, 1] * rz * q], -1))
    P = np.stack(P); P[0] = [0, h[1], 0]; P[-1] = [0, -h[1], 0]
    return resample_arc(P, nr, 0) @ np.asarray(ax) + np.asarray(c)


def action_camera(pose):
    d = np.array([0, np.cos(MOUNT), -np.sin(MOUNT)]); s = star(shell_sdf, d[None])[0]; q_ = 1e-3; n = nrm(np.array([shell_sdf(s + q_ * np.eye(3)[k]) - shell_sdf(s - q_ * np.eye(3)[k]) for k in range(3)]))
    f = nrm(np.array([0, .10, -1.0]) - n * np.dot([0, .10, -1.0], n)); f = nrm(f * .985 - n * .10); up = nrm(n - f * np.dot(n, f)); right = np.cross(f, up); ax = np.stack([right, up, -f]); out = []
    # adhesive base following the shell
    u, v = np.meshgrid(np.linspace(-.021, .021, 40), np.linspace(-.026, .022, 40)); base = s + right * u[..., None] + (-f) * v[..., None]; sh = star(shell_sdf, nrm(base)); e = np.minimum(.021 - np.abs(u), np.minimum(.022 - v, v + .026)); lift = .0042 * np.sqrt(np.clip(1 - (1 - np.clip(e / .004, 0, 1)) ** 2, 0, 1)) - .0006
    P = sh + nrm(sh) * lift[..., None]; cv = canvas_for(P, 2000, 31); cv.paint(np.ones((cv.H, cv.W)), BLACK * 1.5, .5); cv.sheen[:] = .5; cv.fabric(1.5e-5, .001)
    out.append(dict(name='mount_base', P=carry(P + HC, pose, dict(head=1)), cv=cv, low=(4, 4), bone='head', group='head', kind='plain'))
    stem = s + up * .0115 - f * .001; P = turned_box(stem, ax, (.0085, .0095, .0100), .002, .30, 60, 80); cv = canvas_for(P, 2000, 32, True); cv.paint(np.ones((cv.H, cv.W)), BLACK * 1.5, .5); cv.sheen[:] = .5
    out.append(dict(name='mount_stem', P=carry(P + HC, pose, dict(head=1)), cv=cv, low=(6, 8), wrap=True, bone='head', group='head', kind='plain', flip=True))
    c = s + up * .0395 - f * .002; h = np.array([.0305, .0215, .0165]); P = turned_box(c, ax, h, .0052, .20, 150, 220); cv = canvas_for(P, 2600, 33, True); Q = (pt.surf_eval(P, cv.H, cv.W, True) - c) @ ax.T
    x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]; cv.paint(np.ones_like(x), GREY * .75, .46); cv.sheen[:] = .5; cv.h += 1.6e-5 * cv.noise(.0007)
    back = z > h[2] - .0008; fr = z < -h[2] + .0008; tp = y > h[1] - .0008
    rr = lambda a, b, w, hh, r_: np.hypot(np.maximum(np.abs(a) - w + r_, 0), np.maximum(np.abs(b) - hh + r_, 0)) + np.minimum(np.maximum(np.abs(a) - w + r_, np.abs(b) - hh + r_), 0) - r_
    d = rr(x, y, .0245, .0155, .003); m = back * (1 - sstep(d, -.0002, .0002)); cv.paint(m, np.array([.006, .0065, .008]), .07); cv.sheen[:] = np.where(m > .5, .6, cv.sheen); cv.h -= back * .0007 * np.exp(-((d) / .0007) ** 2)
    d = rr(x + .0195, y - .0085, .0065, .0075, .0015); m = fr * (1 - sstep(d, -.0002, .0002)); cv.paint(m, np.array([.006, .0065, .008]), .08); cv.h -= fr * .0006 * np.exp(-(d / .0006) ** 2)
    for q in range(5): m = fr * (np.abs(x + .0195) < .007) * (1 - sstep(np.abs(y + .0035 + .0030 * q), .0006, .0009)); cv.h -= .0012 * m; cv.paint(m, BLACK * .4, .6)
    d = np.hypot(x - .014, z + .002); cv.h += tp * (.0011 * (1 - sstep(d, .0050, .0056)) - .0006 * np.exp(-((d - .0064) / .0006) ** 2)); cv.paint(tp * (1 - sstep(np.abs(d - .0036), .0006, .0009)), np.array([.55, .03, .012]), .4)
    sd = np.abs(x) > h[0] - .0008; cv.h -= sd * .0006 * np.exp(-(rr(z, y, .0105, .0145, .003) / .0006) ** 2); cv.h -= .0005 * np.exp(-((np.abs(z) - .0112) / .0005) ** 2) * (1 - back) * (1 - fr) * (np.abs(y) > .0205)
    out.append(dict(name='camera', P=carry(P + HC, pose, dict(head=1)), cv=cv, low=(12, 20), wrap=True, bone='head', group='head', kind='plain', flip=True))
    # lens barrel towards -z
    lc = c + f * (.0165 + .0036) + right * .0135 + up * .0035; axl = np.stack([right, f, up]); P = turned_box(lc, axl, (.0122, .0048, .0122), .0016, 1.0, 110, 96); cv = canvas_for(P, 2600, 34, True); Q = (pt.surf_eval(P, cv.H, cv.W, True) - lc) @ axl.T; d = np.hypot(Q[..., 0], Q[..., 2]); m = Q[..., 1] > .0045
    cv.paint(np.ones_like(d), BLACK * 1.3, .4); cv.sheen[:] = .5; cv.paint(m * (1 - sstep(d, .0088, .0090)), np.array([.008, .010, .020]), .05); cv.h -= m * .0010 * (1 - sstep(d, .0086, .0092)); cv.paint(m * (1 - sstep(np.abs(d - .0098), .0004, .0006)), ORANGE, .4)
    out.append(dict(name='lens', P=carry(P + HC, pose, dict(head=1)), cv=cv, low=(8, 14), wrap=True, bone='head', group='head', kind='plain', flip=True))
    return out


# ------------------------------------------------------------------------------------------------ neck, collar
def neck(pose):
    p = [rig.b2g(q) for q in ((0, .036, 1.462), (0, .024, 1.515), (0, .000, 1.565), (0, -.022, 1.615), (0, -.030, 1.66))]
    P = tube(p, PchipInterpolator([0, .3, .6, 1], [.0860, .0660, .0635, .0660]), 120, 90, up=(0, 0, -1)); v = np.linspace(0, 1, 90)[:, None]
    wn, wh = sstep(v, .10, .50), sstep(v, .55, .95); W = dict(spine2=1 - wn, neck=wn * (1 - wh), head=wh)
    cv = canvas_for(P, 1700, 41, True); cv.paint(np.ones((cv.H, cv.W)), BLACK * .95, .78, 0, .5); cv.sheen[:] = .5; cv.h += .00018 * np.sin(cv.U * 2 * np.pi / .0026) + .0016 * cv.noise(.016, 1, (.5, 3)) * .6
    lv = lambda f: (lambda t: f(t)); g = dict(spine2=lambda t: 1 - sstep(t, .10, .50), neck=lambda t: sstep(t, .10, .50) * (1 - sstep(t, .55, .95)), head=lambda t: sstep(t, .55, .95))
    return dict(name='neck', P=carry(P, pose, W), cv=cv, low=(8, 16), wrap=True, weights=lambda _: bone_weights(g, (8, 16)), group='head', kind='cloth')


def collar(S, pose):
    """Stand-up collar sewn to the neck opening of the solved suit."""
    n0, n1 = 2 * suit.CX, 5 * suit.CX; c = np.linspace(n0, n1, 90)
    a, _ = S.at('BT', 0 * c, c); b, _ = S.at('BB', 0 * c, c); ring = np.concatenate([a, b[::-1][1:-1]]); ring = np.concatenate([ring[45:], ring[:45]]); m = len(ring)
    ring = np.stack([gaussian_filter(ring[:, k], 2.5, mode='wrap') for k in range(3)], -1); ctr = ring.mean(0); up = nrm(pose.R['neck'] @ np.array([0, 1, 0.0]) * .8 + pose.R['spine2'] @ np.array([0, 1, 0]) * .5); rad = nrm(ring - ctr - up * ((ring - ctr) @ up)[:, None])
    front = (rad @ (pose.R['spine2'] @ np.array([0, 0, -1.0]))); hgt = .040 - .010 * np.clip(front, 0, 1)
    prof = [(-.012, .0005), (0, .0020), (.35, .0035), (.8, .0062), (.97, .0060), (1.03, .0030), (.97, .0002), (.75, -.0012), (.3, -.0020)]
    P = np.stack([ring + up * (hgt * h if h > 0 else h)[:, None] * 1.0 + rad * r if h > 0 else ring - up * .012 + rad * r for h, r in prof]); P = CubicSpline(np.arange(len(prof)), P, axis=0)(np.linspace(0, len(prof) - 1, 80)); P = resample_arc(P, 80, 0)
    cv = canvas_for(P, 2300, 42, True); L = cv.H / cv.px; cv.paint(np.ones((cv.H, cv.W)), BLACK * 1.1, .60, 0, .4); cv.fabric()
    w = cv.W / cv.px; row = lambda s: np.stack([np.linspace(0, w, 200), np.full(200, s)], -1); cv.tape(row(L * .50), .010, .0011, ORANGE, scol=BLACK); cv.stitch(row(L * .12), col=GREY); cv.stitch(row(L * .40), col=GREY); cv.h += .0009 * cv.noise(.012, 3, (2.2, .7)) * .6
    return dict(name='collar', P=P, cv=cv, low=(8, 28), wrap=True, weights='suit', kind='cloth')


# ----------------------------------------------------------------------------------------------------- booties
def foot_field(D):
    v = D['v1']; W = D['W1']; k = W[:, [rig.BINDEX[b] for b in ('foot_R', 'toe_R', 'shin_R')]].sum(1); m = (k > .5) & (v[:, 1] < -.62); lo = v[m].min(0) - .06; hi = v[m].max(0) + .06
    f = cloth.body_field(v, D['f1'], lo, hi, .004, band=.05, mask=m); f['vol'] = gaussian_filter(f['vol'], 1.6).astype(np.float32); return f


FOOT = None


def foot_frame():
    """Shoe frame of the right foot in the rest pose: heel (ground), direction to the toes, sideways (outside), up."""
    heel = rig.b2g((-.186, .108, .0)); toe = rig.b2g((-.236, -.146, .0)); d = nrm(toe - heel); up = np.array([0, 1.0, 0]); return heel, d, nrm(np.cross(d, up)), up


def mirror(it, side):
    if side == 'R': return it
    return it


VB = np.r_[0, .012, .030, .055, .085, .12, np.linspace(.165, .93, 14), .955, .98, 1]
SOLE_TOP = -.0040          # above the bare foot's ground plane (rest pose)


def booty(D, pose, side):
    global FOOT
    if FOOT is None: FOOT = foot_field(D)
    fd = FOOT; heel, d, w, up = foot_frame(); m = np.array([1, 1, 1.0]) if side == 'R' else np.array([-1, 1, 1.0]); out = []
    samp = lambda p: cloth.sample_field(fd['vol'], fd['lo'], fd['h'], p.reshape(-1, 3).astype(np.float32))[0].reshape(p.shape[:-1])
    # ---- fabric bootie: rings from the toes around the ankle up the shin, shrink-wrapped onto the foot
    ank = rig.HEAD['foot_R']; shin = nrm(rig.HEAD['shin_R'] - ank); piv = heel + d * .152 + up * .118                       # crease in front of the ankle
    ring_c, ring_n = [], []
    for s in np.linspace(.266, .150, 30): ring_c.append(heel + d * s + up * (.024 + .032 * sstep(.266 - s, 0, .10))); ring_n.append(-d)
    a0 = nrm(ring_c[-1] - piv); r0 = np.linalg.norm(ring_c[-1] - piv); c1 = ank + shin * .030; a1 = nrm(c1 - piv); r1 = np.linalg.norm(c1 - piv)
    for t in np.linspace(0, 1, 34)[1:]:
        q = nrm(a0 * (1 - t) + a1 * t); ring_c.append(piv + q * (r0 * (1 - t) + r1 * t) * (1 + .22 * np.sin(np.pi * t))); ring_n.append(nrm(-d * (1 - t) + shin * t))
    for s in np.linspace(.034, .062, 8): ring_c.append(ank + shin * s); ring_n.append(shin)
    ring_c, ring_n = np.array(ring_c), np.array(ring_n); na = 120; an = np.linspace(0, 2 * np.pi, na, endpoint=False); P = []
    for c, n in zip(ring_c, ring_n):
        u = nrm(w - n * np.dot(w, n)); v = np.cross(n, u); di = np.cos(an)[:, None] * u + np.sin(an)[:, None] * v; r = np.linspace(.001, .125, 180); p = c + di[:, None] * r[None, :, None]; f = samp(p) - .0105
        i = f.shape[1] - 1 - np.argmax((f < 0)[:, ::-1], 1); i = np.where((f < 0).any(1), np.minimum(i, 178), 2); g0, g1 = f[np.arange(na), i], f[np.arange(na), i + 1]; t = np.clip(-g0 / (g1 - g0 + 1e-9), 0, 1); P.append(c + di * (r[i] + t * (r[1] - r[0]))[:, None])
    P = np.stack(P); P[..., 0] = gaussian_filter(P[..., 0], (1.6, 1.8), mode=('nearest', 'wrap')); P[..., 1] = gaussian_filter(P[..., 1], (1.6, 1.8), mode=('nearest', 'wrap')); P[..., 2] = gaussian_filter(P[..., 2], (1.6, 1.8), mode=('nearest', 'wrap'))
    ctr = P[0].mean(0); P = np.concatenate([[ctr + d * .030 * np.sqrt(1 - q * q) + (P[0] - ctr) * q for q in (0.0, .2, .4, .6, .75, .87, .95, .985)], P]); hem = P[-1] - ring_c[-1]; P = np.concatenate([P, [ring_c[-1] + shin * .002 + hem * 1.02, ring_c[-1] + shin * .001 + hem * .93, ring_c[-1] - shin * .012 + hem * .90]])
    P = resample_arc(P, 200, 0); cv = canvas_for(P, 2100, 51, True); Q = pt.surf_eval(P, cv.H, cv.W, True); X = Q - heel; l, y, sd = X @ d, X @ up, X @ w
    cv.paint(np.ones_like(l), BLACK * 1.25, .74, 0, .3); cv.sheen[:] = .3; cv.fabric(3e-5, .0009)
    # wrinkles across the instep and the heel tendon, soft folds elsewhere
    q = Q - piv; rr = np.hypot(q @ d, q @ up); aa = np.arctan2(q @ up, -(q @ d)); cv.h += .0021 * np.sin(aa * 12 + 1.2 * cv.noise(.03, 2)) * np.exp(-(rr / .050) ** 2) + .0012 * cv.noise(.011, 3, (.6, 2.2)) * .6
    # toe cap, heel counter in orange, side stripe
    cap = 1 - sstep(l - .245 + .25 * np.clip(y - .03, 0, .1), -.0004, .0004); capm = 1 - cap; cv.paint(capm, RUBBER * 1.6, .62); cv.h += .0011 * capm; hc = (1 - sstep(l - .046 - .18 * np.clip(y - .02, 0, .2), -.0004, .0004)) * (1 - sstep(y, .0885, .0893)); cv.paint(hc, ORANGE * .95, .52, 0, .35); cv.h += .0010 * hc
    for lv_, col in ((0, GREY),):
        dd = np.abs(l - .245 + .25 * np.clip(y - .03, 0, .1) + .004); cv.h -= .0003 * np.exp(-(dd / .0008) ** 2)
    st = (1 - sstep(np.abs((l - .125) - .75 * (y - .05)), .0075, .0079)) + (1 - sstep(np.abs((l - .148) - .75 * (y - .05)), .0040, .0044)); cv.paint(st * (y > .020) * (y < .082), WHITE * .95, .55)
    strap = 1 - sstep(np.abs((l - .150) + .55 * (y - .085)), .0125, .0130); strap = strap * (y > .035); cv.paint(strap, BLACK * 1.0, .66); cv.h += .0021 * strap + 9e-5 * strap * np.sin(l * 2 * np.pi / .0018)
    W_ = cv.W / cv.px; H_ = cv.H / cv.px; row = lambda s: np.stack([np.linspace(0, W_, 200), np.full(200, s)], -1); cv.tape(row(H_ - .020), .013, .0014, BLACK * 1.5, scol=WHITE * .6); cv.stitch(row(H_ - .034), col=GREY)
    s_ = np.linspace(0, 1, 200); wf = 1 - sstep(s_, .62, .92); g = {f'foot_{side}': lambda t: 1 - sstep(t, .66, .95), f'shin_{side}': lambda t: sstep(t, .66, .95)}
    Pm = P * m; Wd = {f'foot_{side}': g[f'foot_{side}'](s_)[:, None], f'shin_{side}': g[f'shin_{side}'](s_)[:, None]}
    out.append(dict(name=f'bootie_{side}', P=carry(Pm, pose, Wd), cv=cv, low=(len(VB) - 1, 18), vrows=VB, wrap=True, weights=lambda _, g=g: bone_weights(g, (len(VB) - 1, 18), VB), kind='cloth'))
    # ---- sole
    kn = [0, .08, .2, .38, .55, .72, .86, .95, 1]; lat = PchipInterpolator(kn, [.0330, .0385, .0405, .0420, .0490, .0545, .0480, .0330, .0190]); med = PchipInterpolator(kn, [.0330, .0365, .0365, .0330, .0380, .0480, .0450, .0310, .0190]); dep = PchipInterpolator([0, .15, .4, .7, 1], [.0300, .0310, .0255, .0225, .0215])
    So = dome((0, .306), lambda s: (med(s), lat(s)), dep, .20, .30, .42, 280, 200); s_ = np.clip(So[..., 2] / .306, 0, 1)
    toe = .016 * sstep(s_, .70, 1.02) ** 1.5; hl = .004 * (1 - sstep(s_, 0, .10)); top = SOLE_TOP
    P = heel - d * .016 + d * So[..., 2:3] + w * So[..., 0:1] + up * (top - So[..., 1:2] + (toe + hl)[..., None])
    cv = canvas_for(P, 2300, 52); Q = pt.surf_eval(P, cv.H, cv.W); X = Q - heel; l, y, sd = X @ d + .016, X @ up, X @ w; bot = (y - .016 * sstep(l / .306, .70, 1.02) ** 1.5) < top - dep(np.clip(l / .306, 0, 1)) + .0035
    b = gaussian_filter(bot.astype(float), 1.2); cv.paint(np.ones_like(l), WHITE * .88, .62); cv.sheen[:] = .5; g_ = (top - y + toe_at(l)); cv.h -= (1 - b) * .0011 * np.exp(-((g_ - .0105) / .0012) ** 2); cv.paint((1 - b) * (1 - sstep(np.abs(g_ - .0068), .0011, .0013)), ORANGE, .5)
    cv.paint(b, RUBBER * 1.3, .70); lug = tread(l, sd); cv.h -= b * .0042 * (1 - lug); cv.paint(b * (1 - lug), RUBBER * .9, .82); zone = b * lug * ((l < .070) | (l > .262)); cv.paint(zone, ORANGE * .85, .66); cv.paint(b * lug * (np.abs(l - .150) < .020) * (np.abs(sd) < .018), WHITE * .8, .66)
    cv.fabric(2.5e-5, .0010); cv.col *= (1 - .16 * np.clip(cv.noise(.014, 4) + .2, 0, 1) * b)[..., None]
    g = {f'foot_{side}': lambda t: 1 - sstep(t, .70, .84), f'toe_{side}': lambda t: sstep(t, .70, .84)}; t_ = np.linspace(0, 1, 280); Wd = {k: f(t_)[:, None] for k, f in g.items()}
    out.append(dict(name=f'sole_{side}', P=carry(P * m, pose, Wd), cv=cv, low=(22, 14), weights=lambda _, g=g: bone_weights(g, (22, 14)), kind='plain'))
    return out


def toe_at(l): return .016 * sstep(l / .306, .70, 1.02) ** 1.5


def tread(l, s):
    """Trail-shoe lugs: chevrons in the middle, blocks along the edge. 1 = lug."""
    p = .0165; a = l + .55 * np.abs(s); c = (np.abs((a / p) % 1 - .5) < .315) & (np.abs(s) > .0022) & (np.abs(s) < .026)
    q = .0150; e = (np.abs((l / q + .25) % 1 - .5) < .345) & (np.abs(s) > .0295); f = c | e; return gaussian_filter(f.astype(float), 1.4)


# ------------------------------------------------------------------------------------------------------ gloves
@njit(cache=True)
def _raster(uv, f, H, W, tri, bar, grow):
    for t in range(len(f)):
        a, b, c = uv[f[t, 0]], uv[f[t, 1]], uv[f[t, 2]]; d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-9: continue
        for y in range(max(0, int(min(a[1], b[1], c[1]) - grow)), min(H - 1, int(max(a[1], b[1], c[1]) + grow) + 1) + 1):
            for x in range(max(0, int(min(a[0], b[0], c[0]) - grow)), min(W - 1, int(max(a[0], b[0], c[0]) + grow) + 1) + 1):
                v = ((x + .5 - a[0]) * (c[1] - a[1]) - (y + .5 - a[1]) * (c[0] - a[0])) / d; q = ((b[0] - a[0]) * (y + .5 - a[1]) - (b[1] - a[1]) * (x + .5 - a[0])) / d; u = 1 - v - q
                if min(u, v, q) >= -1e-6 or tri[y, x] < 0: tri[y, x] = t; bar[y, x, 0] = u; bar[y, x, 1] = v; bar[y, x, 2] = q


def gloves(D, pose, sides='RL'):
    """Hands of the base body turned into padded gloves. Both hands share one texture."""
    out = []; shared = None; v = D['v1']; W = D['W1']; f = D['f1']; uv = D['uv1']
    for side in sides:
        hb = [rig.BINDEX[f'hand_{side}']] + [rig.BINDEX[f'{q}{k}_{side}'] for q in rig.FINGERS for k in (1, 2, 3) if f'{q}{k}_{side}' in rig.BINDEX]
        wr = rig.HEAD[f'hand_{side}']; dn = rig.bone_dir(f'forearm_{side}'); along = (v - wr) @ dn; near = np.linalg.norm(v - wr, axis=1) < .26
        keep = near & (along > -.045); fm = keep[f].all(1); F = f[fm]; U = uv[fm]; tile = np.floor(U.reshape(-1, 2).min(0)); U = U - [2, tile[1] if tile[1] < 1.5 else 2]
        uq, inv = np.unique(np.concatenate([F.reshape(-1, 1), np.round(U.reshape(-1, 2) * 1e5)], 1).astype(np.int64), axis=0, return_inverse=True); src = uq[:, 0]; uvv = uq[:, 1:] / 1e5; q4 = inv.reshape(-1, 4)
        # position weld for smoothing and normals
        ids, w_ = np.unique(src, return_inverse=True); p = v[ids].copy(); fw = w_[q4]; n = len(ids)
        import scipy.sparse as sp
        e = np.concatenate([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 3]], fw[:, [3, 0]]]); A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = ((A + A.T) > 0).astype(float).tocsr(); L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        def normals(p): q = p[fw]; fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); vn = np.zeros_like(p); [np.add.at(vn, fw[:, j], fn) for j in range(4)]; return nrm(vn)
        for _ in range(5): p = p + .55 * (L @ p - p)
        N = normals(p); al = (p - wr) @ dn; p = p + N * (.0030 + .0022 * (1 - sstep(al, -.02, .012)))[:, None]
        for _ in range(2): p = p + .3 * (L @ p - p)
        Wf = np.zeros((n, len(rig.BONES))); Wf[:, :W.shape[1]] = W[ids]
        # texture (once): seams, knuckle guards, strap, grip palm
        px = 2300 / 2.28; H = int(np.ceil(.96 * px / 8) * 8); Wd = H; uvp = uvv * px
        tris = np.concatenate([q4[:, [0, 1, 2]], q4[:, [0, 2, 3]]])
        nr_ = normals(p)
        ba = carry_w(p, Wf, pose); bn = None
        def nbind(p): q = p[fw]; fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); vn = np.zeros_like(p); [np.add.at(vn, fw[:, j], fn) for j in range(4)]; return nrm(vn)
        bn = nbind(ba); vb, nb = ba[w_], bn[w_]
        e1, e2 = vb[tris[:, 1]] - vb[tris[:, 0]], vb[tris[:, 2]] - vb[tris[:, 0]]; d1, d2 = uvp[tris[:, 1]] - uvp[tris[:, 0]], uvp[tris[:, 2]] - uvp[tris[:, 0]]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; ok = np.abs(det) > 1e-9; T = np.where(ok[:, None], (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / np.where(ok, det, 1)[:, None], 0); B = np.where(ok[:, None], (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / np.where(ok, det, 1)[:, None], 0)
        tl, bl = np.zeros_like(vb), np.zeros_like(vb); [(np.add.at(tl, tris[:, j], T * np.abs(det)[:, None]), np.add.at(bl, tris[:, j], B * np.abs(det)[:, None])) for j in range(3)]; tl = nrm(tl - nb * (tl * nb).sum(1)[:, None]); ws = np.where((np.cross(nb, tl) * bl).sum(1) < 0, -1.0, 1.0)
        if shared is None:
            tri = np.full((H, Wd), -1, np.int32); bar = np.zeros((H, Wd, 3), np.float32); _raster(uvp, tris, H, Wd, tri, bar, 5.0); mk = tri >= 0; tt = tris[tri[mk]]; bb = bar[mk]
            Pr = np.einsum('nij,ni->nj', p[w_][tt], bb); Nr = nrm(np.einsum('nij,ni->nj', nr_[w_][tt], bb)); Wt = np.einsum('nij,ni->nj', Wf[w_][tt], bb)
            cv = Canvas(H, Wd, 2300, 61); full = lambda a, z=0.: (lambda o: (o.__setitem__(mk, a), o)[1])(np.full((H, Wd), float(z)))
            d_, nn, ww_ = rig.hand_axes(side); rel = Pr - wr; al = full(rel @ dn, -1); dors = full(Nr @ nn); ac = full((Pr - rig.HEAD[f'middle1_{side}']) @ ww_); hd = full((Pr - wr) @ d_, -1)
            fi = np.stack([full(sum(Wt[:, rig.BINDEX[f'{q}{k}_{side}']] for k in (1, 2, 3) if f'{q}{k}_{side}' in rig.BINDEX)) for q in rig.FINGERS]); fmax = fi.max(0)
            cv.paint(np.ones((H, Wd)), BLACK * 1.15, .66, 0, .35); cv.fabric(2.6e-5, .0010); cv.h += .0007 * cv.noise(.010, 2) * .5
            # palm: leather with fine grip dots
            palm = sstep(-dors, .15, .35); cv.paint(palm, BLACK * 1.8, .58, sheen=.12); g = np.maximum(0, np.sin(cv.U * 2 * np.pi / .0034) * np.sin(cv.V * 2 * np.pi / .0034)); cv.h += palm * .00022 * g; cv.h -= .0005 * np.exp(-((dors + .18) / .10) ** 2)
            # finger joints: folds across, padded bars on top
            for qi, q in enumerate(rig.FINGERS):
                for k in (1, 2, 3):
                    b = f'{q}{k}_{side}'
                    if b not in rig.BINDEX: continue
                    ax = rig.bone_dir(b); s = full((Pr - rig.HEAD[b]) @ ax, 9); Lb = np.linalg.norm(rig.TAIL[b] - rig.HEAD[b]); wq = fi[qi] > .5
                    cv.h -= wq * .0011 * sum(np.exp(-((s - o) / .0011) ** 2) for o in (-.0026, .0006, .0038)) * (.35 + .65 * sstep(np.abs(dors), 0, .5))
                    if q != 'thumb' and k < 3: r = np.abs(s - Lb * .54) / (Lb * .30); pad = wq * (1 - sstep(r, .86, 1.0)) * sstep(dors, .42, .62); cv.h += .0021 * pad * np.sqrt(np.clip(1 - .55 * r ** 2, 0, 1)); cv.paint(pad, ORANGE * .92 if k == 1 else BLACK * 1.9, .50)
                    if k == (3 if q != 'thumb' else 2): tip = wq * sstep(s, Lb * .35, Lb * .42); cv.paint(tip, BLACK * 1.7, .62)
            # knuckle guard and back panel
            kn = full((Pr - .5 * (rig.HEAD[f'index1_{side}'] + rig.HEAD[f'pinky1_{side}'])) @ d_, 9); gd = (1 - sstep(np.abs(kn + .010), .0100, .0112)) * sstep(dors, .40, .56) * (fmax < .5) * (np.abs(ac) < .050); cv.h += .0028 * gd * (.75 + .25 * np.cos(ac * 2 * np.pi / .0215)); cv.paint(gd, BLACK * 2.0, .42)
            pan = sstep(dors, .55, .62) * (np.abs(hd - .043) < .020) * (np.abs(ac - .002) < .020); m = gaussian_filter(pan, 1.0); cv.paint(m, ORANGE * .95, .55, sheen=.4); cv.h += .0008 * m
            for o in (-.0062, .0062): cv.paint((1 - sstep(np.abs(np.abs(hd - .043) + 1.0 * (ac - .002) * .8 - .006 - o), .0011, .0014)) * m, WHITE, .55)
            # wrist strap
            st = (1 - sstep(np.abs(al - .004), .0125, .0132)); cv.h += .0022 * st + 6e-5 * st * np.sin(al * 2 * np.pi / .0016); cv.paint(st, BLACK * 1.35, .76); cf = 1 - sstep(np.abs(al + .036), .0035, .0042); cv.h += .0012 * cf; cv.paint(cf, BLACK * 1.6, .7)
            hx = np.gradient(cv.h, axis=1)[mk] * 2300; hy = np.gradient(cv.h, axis=0)[mk] * 2300; hx, hy = np.clip(hx, -1.2, 1.2), np.clip(hy, -1.2, 1.2)
            # islands end at seams: ignore the jump there
            er = gaussian_filter(mk.astype(float), 1.5)[mk] > .97; hx, hy = hx * er, hy * er
            ts = nrm(np.stack([-hx, -hy, np.ones_like(hx)], -1)); tsf = np.zeros((H, Wd, 3), np.float32); tsf[..., 2] = 1; tsf[mk] = ts; ao = np.ones((H, Wd))
            for r, k in ((.0014, .5), (.004, .6)): ao -= k * np.clip((gaussian_filter(cv.h, r * 2300) - cv.h) / r, 0, .5)
            shared = dict(ts=tsf, ao=np.clip(ao, .3, 1).astype(np.float32), col=cv.col.astype(np.float32), rough=cv.rough.astype(np.float32), sheen=cv.sheen.astype(np.float32), cv=cv)
        q = vb[tris]; fn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); tris = tris if (fn * nb[tris[:, 0]]).sum(1).mean() > 0 else tris[:, ::-1]
        mesh = dict(v=vb, n=nb, t=np.concatenate([tl, ws[:, None]], 1), uv=uvp / [Wd, H], f=tris, W=Wf[w_], grid=None, **{k: shared[k] for k in ('ts', 'ao', 'col', 'rough', 'sheen')})
        out.append(dict(name=f'glove_{side}', cv=shared['cv'], mesh=mesh, weights='own', kind='cloth', group='body', share='glove'))
    return out


def carry_w(p, W, pose):
    M = pose.mats(); T = np.tensordot(W, M, axes=(1, 0)); return np.einsum('nij,nj->ni', T[:, :, :3], p) + T[:, :, 3]


# --------------------------------------------------------------------------------------- altimeter, gripper bars
ALTI = (.040, .0345)          # centre of the dial: along the hand, above it


def altimeter(pose):
    s = 'L'; d, n, w = rig.hand_axes(s); R = pose.R[f'hand_{s}']; wr = pose.J[f'hand_{s}']; up, along, side_ = R @ n, R @ d, R @ w; c = wr + along * ALTI[0] + up * ALTI[1]; right = np.cross(up, -along) * 1.0
    # dial reads from the pilot's side: "up" of the face points to the finger tips' left like a watch
    ax = np.stack([right, up, np.cross(right, up)]); out = []
    P = turned_box(c, ax, (.0290, .0085, .0290), .0035, 1.0, 180, 200); cv = canvas_for(P, 3000, 71, True); Q = (pt.surf_eval(P, cv.H, cv.W, True) - c) @ ax.T; x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]; r = np.hypot(x, z); a = np.arctan2(x, -z); tp = y > .0045
    cv.paint(np.ones_like(x), BLACK * 1.6, .46); cv.sheen[:] = .5; cv.h -= tp * .0016 * (1 - sstep(r, .0232, .0240)); cv.h += tp * .0004 * np.sin(a * 60) * (1 - sstep(np.abs(r - .0268), .0010, .0016)); face = tp * (1 - sstep(r, .0230, .0233)); cv.paint(face, WHITE * .95, .5)
    for k in range(60):
        b = k * 2 * np.pi / 60; da = np.abs((a - b + np.pi) % (2 * np.pi) - np.pi) * r; L = .0168 if k % 5 == 0 else .0196; cv.paint(face * (1 - sstep(da, .00045 if k % 5 == 0 else .00022, .00065 if k % 5 == 0 else .0004)) * sstep(r, L, L + .0003) * (1 - sstep(r, .0216, .0219)), BLACK * .8, .5)
    red = face * (a > np.radians(62)) * (a < np.radians(98)) * (r > .0198) * (r < .0216); cv.paint(red, np.array([.55, .02, .01]), .5)
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('L', (900, 900), 0); dr = ImageDraw.Draw(im); ft = ImageFont.load_default(size=118)
    for k in range(12): b = k * np.pi / 6; dr.text((450 + np.sin(b) * 262, 450 - np.cos(b) * 262), str(k), font=ft, fill=255, anchor='mm')
    dr.text((450, 600), 'x 1000 ft', font=ImageFont.load_default(size=52), fill=255, anchor='mm'); T = np.asarray(im) / 255.0
    g = np.stack([450 + z / .0232 * 450, 450 + x / .0232 * 450]); txt = map_coordinates(T, g, order=1); cv.paint(face * txt, BLACK * .7, .5)
    out.append(dict(name='altimeter', P=P, cv=cv, low=(14, 20), wrap=True, bone=f'hand_{s}', kind='plain', flip=True))
    # needle turns around +up of the dial; it points to 0 in the file
    L = .0165; u = np.linspace(-.35, 1, 30)[:, None]; ww = np.where(u < 0, .0014, .0014 * (1 - .75 * np.clip(u, 0, 1))); v = np.linspace(-1, 1, 7)[None]; nd = c + up * (.0094 + .0004) + (-ax[2]) * (u * L)[..., None] + right * (ww * v)[..., None] + up * (.0004 * (1 - v ** 2))[..., None]
    cv = Canvas(48, 24, 1200); cv.paint(np.ones((48, 24)), np.array([.62, .035, .012]), .45); cv.sheen[:] = .5; out.append(dict(name='needle', P=nd, cv=cv, low=(2, 2), bone='needle', kind='plain'))
    # strap around wrist and glove
    hc = wr + along * (ALTI[0] - .004) - side_ * .003; an = np.linspace(0, 2 * np.pi, 160, endpoint=False); rr = np.stack([spow(np.cos(an), .8) * .0450, spow(np.sin(an), .8) * .0245 - .0015], -1); pf = [(-.0100, -.0005), (-.0104, .0008), (-.0085, .0020), (0, .0022), (.0085, .0020), (.0104, .0008), (.0100, -.0005)]
    P = np.stack([hc + side_ * (rr[:, 0:1] * (1 + o / .034)) + up * (rr[:, 1:2] * (1 + o / .034)) + along * l_ for l_, o in pf]); P = resample_arc(P, 40, 0); cv = canvas_for(P, 2000, 72, True); cv.paint(np.ones((cv.H, cv.W)), BLACK * 1.2, .72); cv.h += 8e-5 * np.sin(cv.V * 2 * np.pi / .0016) + 8e-5 * np.sin(cv.U * 2 * np.pi / .0016)
    out.append(dict(name='alti_strap', P=P, cv=cv, low=(4, 18), wrap=True, bone=f'hand_{s}', kind='cloth')); return out


def dial_frame(pose):
    """Centre and axis of the altimeter needle in the bind pose."""
    d, n, w = rig.hand_axes('L'); R = pose.R['hand_L']; up, along = R @ n, R @ d; return pose.J['hand_L'] + along * ALTI[0] + up * ALTI[1], up


END = np.r_[0, .008, .022, .042, .058, np.linspace(.10, .90, 7), .942, .958, .978, .992, 1]     # rows of bars with rounded ends


def grippers(pose):
    out = []
    for s in 'RL':
        a, b = suit.grip_bar(pose, s); a = a - (b - a) * .03; P = tube([a, b], .0126, 60, 200, closed_ends=True); cv = canvas_for(P, 2100, 81, True); L = cv.H / cv.px; cv.paint(np.ones((cv.H, cv.W)), BLACK * 1.5, .72); cv.sheen[:] = .5
        grip = (cv.V > .018) * (cv.V < .135); cv.h += grip * .0009 * np.sin(cv.V * 2 * np.pi / .0052) + .0004 * cv.noise(.003, 2) * grip; e = np.minimum(cv.V, L - cv.V); cv.paint(1 - sstep(e, .0145, .0150), ORANGE, .45); cv.h += .0009 * (1 - sstep(e, .0145, .0155))
        web = 1 - sstep(np.abs(cv.V - .172), .0140, .0146); cv.h += .0016 * web + 8e-5 * web * np.sin(cv.U * 2 * np.pi / .0016); cv.paint(web, BLACK * 1.1, .7)
        out.append(dict(name=f'gripper_{s}', P=P, cv=cv, low=(15, 12), vrows=END, wrap=True, bone=f'grip_{s}', kind='plain'))
    return out
