"""Panels, seams, zips, inlets of the suit. python -I 05_suit_paint.py <work_dir> [out_dir]
Reads suit_lookup.npz, writes suit_color.png (rgb sRGB, a = sheen), suit_nra.png (normal xy, roughness, occlusion) + previews."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from PIL import Image
import suit
import patch as pt
from patch import nrm, sstep, BLACK, ORANGE, WHITE, GREY, Canvas
from suit import NZ, NK, NX, NU, CX, CU, RING

w = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else w; t0 = time.time()
L = np.load(w + '/suit_lookup.npz'); A = int(L['size']); ppm = float(L['ppm']); m = np.unpackbits(L['m'], count=A * A).reshape(A, A).astype(bool)
par, sheet = L['par'], L['sheet']; GN = ['BT', 'RT', 'LT', 'BB', 'RB', 'LB']; UV = {g: L['uv_' + g] for g in GN}
N = np.load(w + '/neutral.npz'); pat = {q[2:]: N[q] for q in N.files if q.startswith('g_')}
full = lambda v, fill=0.0: (lambda a: (a.__setitem__(m, v), a)[1])(np.full((A, A) + np.shape(v)[1:], fill, np.float32))
R_, C_ = full(par[:, 0], -1), full(par[:, 1], -1); SH = full(sheet.astype(np.float32), 9).astype(np.uint8)
Px = np.zeros((len(par), 3), np.float32)
for gi, g in enumerate(GN):
    s = sheet == gi; c = np.stack([par[s, 0], par[s, 1]]); Px[s] = np.stack([map_coordinates(pat[g][..., j], c, order=1, mode='nearest') for j in range(3)], -1)
X, Z = full(Px[:, 0]), full(Px[:, 2]); ax = np.abs(X)
top = SH < 3; bot = (SH >= 3) & (SH < 6); ctr = (SH == 0) | (SH == 3); arm = ~ctr & m
AC = np.where(ctr, np.abs(C_ - NX / 2), C_)                                # distance from the centre line in columns
cv = Canvas(A, A, ppm, 4)
print(f'setup {time.time() - t0:.1f} s')


def path(g, pts, step=.25):
    """Grid path -> metres in the atlas."""
    q = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step)); t = np.linspace(0, 1, n, endpoint=False)[:, None]; q.append(np.asarray(a, float) + (np.asarray(b, float) - a) * t)
    q = np.concatenate(q + [np.asarray(pts[-1], float)[None]])
    u = np.stack([map_coordinates(UV[g][..., j], q.T, order=1, mode='nearest') for j in range(2)], -1)
    d = np.r_[True, np.linalg.norm(np.diff(u, axis=0), axis=1) > 1e-3]; return u[d] / ppm


# ------------------------------------------------------------------------------------------- colour panels
cv.col[:] = BLACK; cv.rough[:] = .50; cv.sheen[:] = .45
edge = lambda d, w_=.0009: sstep(d, -w_, w_)
tail = lambda k, z0: Z - (z0 + k * ax)                                      # chevron, apex towards the head
inner = ctr & (AC <= 20.0)
OR, WH, BK = ORANGE, WHITE, BLACK
# top skin: orange tail with a double chevron, black trailing band
d1 = tail(.62, .245); te = np.where(ctr, NZ - R_, 99)
dist_te = np.zeros((A, A)); Dte, _ = pt.line((A, A), path('BT', [(NZ, CX), (NZ, NX - CX)]) * ppm, 200); Dte = np.abs(Dte) / ppm
Dtb, _ = pt.line((A, A), path('BB', [(NZ, CX), (NZ, NX - CX)]) * ppm, 200); Dtb = np.abs(Dtb) / ppm
tz = edge(d1) * inner * edge(Dte - .046)
cv.paint(tz * top, OR, .46, sheen=.5)
st = edge(tail(.62, .245 - .052)) * (1 - edge(tail(.62, .245 - .024))) * inner
cv.paint(st * top, WH, .5, sheen=.45)
# centre spear over the tail
sp = 1 - edge(ax - np.interp(Z, [.2, .62, .80], [.030, .016, 0.0]))
cv.paint(sp * inner * top * (Z > .2) * (Z < .81), BK, .5)
# arm wings: orange field behind the smooth leading edge, white slash, black trailing zone
for g in ('RT', 'LT'):
    a = SH == GN.index(g); Da, _ = pt.line((A, A), path(g, [(NK, 0), (NK, NU)]) * ppm, 420); Da = np.abs(Da) / ppm
    f = a * edge(C_ - CU, .04) * edge(R_ - 17, .04)
    zone = f * edge(Da - .098); cv.paint(zone, OR, .46, sheen=.5)
    cv.paint(f * edge(Da - .062) * (1 - edge(Da - .084)), WH, .5, sheen=.45)
    # orange tip cap behind the gripper
    cv.paint(a * edge(C_ - 4 * CU, .04) * (1 - edge(Da - .048)) * edge(R_ - 17, .04), OR, .46, sheen=.5)
# leading edge: smooth foam-lined fabric with an orange stripe on the forearm
le = arm & (R_ < 17); cv.paint(le * 1.0, BLACK * 1.15, .40, sheen=.3)
for g in ('RT', 'LT'):
    a = SH == GN.index(g); cv.paint(a * edge(R_ - 6.2, .05) * (1 - edge(R_ - 7.6, .05)) * edge(C_ - 14, .1), OR, .42)
    cv.paint(a * edge(R_ - 8.3, .05) * (1 - edge(R_ - 8.8, .05)) * edge(C_ - 14, .1), WH, .42)
# bottom skin: orange tail between the legs, white pin stripe, orange arm edge
cv.paint(bot * inner * edge(tail(-.45, .47)) * edge(Dtb - .046), OR, .46, sheen=.5)
cv.paint(bot * inner * edge(tail(-.45, .418)) * (1 - edge(tail(-.45, .446))), WH, .5)
for g in ('RB', 'LB'):
    a = SH == GN.index(g); Da, _ = pt.line((A, A), path(g, [(NK, 0), (NK, NU)]) * ppm, 420); Da = np.abs(Da) / ppm
    cv.paint(a * edge(Da - .040) * (1 - edge(Da - .150)) * edge(C_ - 2 * CU, .04), OR, .46, sheen=.5)
# wear panels in cordura: calves, knees, tail corners
cord = ctr & (AC > 20) & (R_ > 84); cv.paint(cord * 1.0, BLACK * 1.5, .78, sheen=.2)
knee = bot & (np.hypot(AC - 20, (R_ - 74) * 1.0) < 7.5); cv.paint(knee * 1.0, BLACK * 1.5, .78, sheen=.2)
print(f'colour {time.time() - t0:.1f} s')
# ------------------------------------------------------------------------------------------- construction
seams = []
for t in 'TB':
    b = 'B' + t
    for c in (2, 3, 4, 5): seams.append((b, [(26 if t == 'T' else 48, c * CX), (NZ, c * CX)]))
    for c in (1, 6): seams.append((b, [(34 if t == 'T' else 46, c * CX), (NZ, c * CX)]))
    for s in 'RL':
        a = s + t; seams.append((a, [(9, 0), (NK, 0)])); seams.append((a, [(17, 0), (17, NU)]))
        for c in (1, 2, 3, 4): seams.append((a, [(17, c * CU), (NK, c * CU)]))
for g, p in seams: cv.seam(path(g, p), .0078, .00055, True, GREY * .9)
# hems: folded edge with twin stitches, binding tape on the tail edge
for t in 'TB':
    p = path('B' + t, [(NZ, CX), (NZ, NX - CX)]); d = np.abs(pt.line((A, A), p * ppm, 110)[0]) / ppm
    cv.h += .0009 * (1 - sstep(d, .0205, .0220)) * (m & ctr)
    for o in (.0165, .0195, -.0165, -.0195): cv.stitch(p, offset=o, col=GREY, band=.024)
    cv.tape(p, .018, .0012, ORANGE * .95, scol=BLACK)
    p2 = path('B' + t, [(NZ - 3.55, CX), (NZ - 3.55, NX - CX)]); cv.stitch(p2, col=GREY)
    for s in 'RL':
        p = path(s + t, [(NK, 0), (NK, NU)]); d = np.abs(pt.line((A, A), p * ppm, 80)[0]) / ppm; g = SH == GN.index(s + t)
        cv.h += .0007 * (1 - sstep(d, .0155, .0170)) * g
        for o in (.0125, -.0125): cv.stitch(p, offset=o, col=GREY, band=.018)
        cv.tape(p, .012, .0010, BLACK * 1.2, scol=GREY)
        p = path(s + t, [(RING, NU), (NK, NU)]); d = np.abs(pt.line((A, A), p * ppm, 90)[0]) / ppm
        mm = (1 - sstep(d, .034, .0345)) * g; cv.paint(mm, BLACK * 1.5, .76, sheen=.2); cv.h += .0006 * mm
        for o in (.0315, -.0315): cv.stitch(p, offset=o, col=WHITE * .7, band=.036)
        cv.tape(path(s + t, [(0, NU), (RING, NU)]), .026, .0010, BLACK * 1.2, scol=GREY)
        cv.stitch(path(s + t, [(0, 0), (0, NU)]), offset=.004, col=GREY); cv.stitch(path(s + t, [(0, 0), (0, NU)]), offset=-.004, col=GREY)
# reinforcement where wing and knee meet
for t in 'TB':
    for s in 'RL':
        a = SH == GN.index(s + t); r = np.hypot((R_ - NK) * 1.35, C_ * 1.0); mm = a * (1 - sstep(r, 7.0, 7.15)); cv.paint(mm, BLACK * 1.5, .78, sheen=.2); cv.h += .0006 * mm


def zipper(g, p, flap=1):
    """Coil zip under a storm flap."""
    q = path(g, p); D, S = pt.line((A, A), q * ppm, .03 * ppm); d, s = D / ppm, S / ppm; inside = np.abs(D) < .03 * ppm
    tape_ = inside * (1 - sstep(np.abs(d), .0125, .0135)); cv.paint(tape_, BLACK * .9, .70, sheen=.2); cv.h -= .0008 * tape_
    coil = inside * (1 - sstep(np.abs(d), .0026, .0031)); ph = np.sin(2 * np.pi * s / .0021 + np.sign(d) * 1.2)
    cv.h += coil * (.0016 + .00045 * ph); cv.paint(coil, BLACK * 2.6, .30, sheen=0)
    fl = inside * sstep(d * flap, .0035, .0042) * (1 - sstep(d * flap, .0175, .0185)); cv.h += .0013 * fl; cv.paint(fl, BLACK * 1.2, .55)
    cv.stitch(q, offset=.0062 * flap, col=GREY); cv.stitch(q, offset=.0158 * flap, col=GREY, band=.02); cv.stitch(q, offset=-.0112 * flap, col=GREY, band=.016)


for s in 'RL': zipper(s + 'T', [(14.3, 3), (14.3, 34)], -1 if s == 'R' else 1)
zipper('BB', [(2, 31), (30, 33), (60, 42), (104, 50)], 1); zipper('BB', [(2, 25), (30, 23), (60, 14), (104, 6)], -1)


def inlet(g, r, c, lr, lc, rot=0.0):
    """Air inlet: stiff rounded lip around a dark mesh."""
    p = path(g, [(r, c), (r + .01, c)])[0]; e = path(g, [(r, c), (r, c + 1)]); u = e[-1] - e[0]; a0 = np.arctan2(u[1], u[0]) + rot
    dx, dy = cv.U - p[0], cv.V - p[1]; x = dx * np.cos(a0) + dy * np.sin(a0); y = -dx * np.sin(a0) + dy * np.cos(a0)
    rr = min(lr, lc) * .95; qx, qy = np.abs(x) - (lc - rr), np.abs(y) - (lr - rr); d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rr
    g_ = SH == GN.index(g); lip = np.exp(-((d - .003) / .0045) ** 2) * g_; hole = (1 - sstep(d, -.003, -.001)) * g_
    cv.h += .0042 * lip - .009 * hole * (1 - sstep(d, -.018, -.004) * .55); mesh = (np.sin(2 * np.pi * x / .0030) * np.sin(2 * np.pi * y / .0030)) > .25
    cv.paint(np.exp(-((d - .003) / .0055) ** 2) * g_ > .35, ORANGE * .95, .5); cv.paint(hole, np.where(mesh[..., None], BLACK * .10, BLACK * 1.1), .85, sheen=0)
    cv.h += hole * np.where(mesh, 0, .0005)


for s in 'RL':
    inlet(s + 'B', 11.6, 6, .026, .068); inlet(s + 'B', 11.6, 16.5, .024, .060)
inlet('BB', 55, 28 - 7, .070, .024); inlet('BB', 55, 28 + 7, .070, .024)
for s in 'RL': inlet(s + 'T', 12.0, 2.2, .018, .034)
print(f'construction {time.time() - t0:.1f} s')
# ------------------------------------------------------------------------------------------- fabric and output
cv.h += 1.3e-5 * cv.noise(.0016, 1) + 5e-5 * cv.noise(.006, 2)
cv.rough += .035 * cv.noise(.03, 3) + .025 * cv.noise(.004, 5)
# slight wear and handling marks: seams lighter, broad tone changes
cv.col *= (1 + .05 * cv.noise(.09, 7) + .035 * cv.noise(.02, 8))[..., None]
Nh, Ni, Ti, ws = L['Nh'], L['Ni'], L['Ti'], L['ws'][:, None]
hx = np.gradient(cv.h, axis=1)[m] * ppm; hy = np.gradient(cv.h, axis=0)[m] * ppm
Tu = nrm(Ti - Nh * (Ti * Nh).sum(1)[:, None]); Tv = np.cross(Nh, Tu) * ws
n = nrm(Nh - hx[:, None] * Tu - hy[:, None] * Tv); Bi = np.cross(Ni, Ti) * ws
M = np.stack([Ti, Bi, Ni], -1).astype(np.float64); bad = np.abs(np.linalg.det(M)) < 1e-5; M[bad] = np.eye(3)
ts = nrm(np.linalg.solve(M, n[..., None].astype(np.float64))[..., 0]); ts[:, 2] = np.maximum(ts[:, 2], .06); ts = nrm(ts)
print('tangent normal z p1', np.percentile(ts[:, 2], 1).round(3), 'bad', bad.sum())
ao = np.ones((A, A), np.float32)
for r, k in ((.0015, .45), (.005, .55), (.014, .45)): ao -= k * np.clip((gaussian_filter(cv.h, r * ppm) - cv.h) / r, 0, .6)
big = w + '/suit_ao.npy'
if os.path.exists(big): ao = ao * np.load(big)
ao = np.clip(ao, .2, 1)
to8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
def dilate(img, it=10):                                                      # fill the gutters
    import cv2
    f = img.copy(); mk = (m * 255).astype(np.uint8); d, lab = cv2.distanceTransformWithLabels(255 - mk, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(mk); lut = np.zeros(lab.max() + 1, np.int64); lut[lab[ys, xs]] = ys * A + xs; near = lut[lab]; g = (d > 0) & (d < 40)
    f[g] = img.reshape(-1, img.shape[-1])[near[g]]; return f
col = np.dstack([to8(pt.srgb(cv.col)), to8(cv.sheen)]); nra = np.zeros((A, A, 4), np.uint8); nra[..., :2] = 128
nxy = full(ts[:, :2].astype(np.float32)); nra[..., :2] = to8(nxy * .5 + .5); nra[..., 2] = to8(np.clip(cv.rough, .2, .95)); nra[..., 3] = to8(ao)
col, nra = dilate(col), dilate(nra)
Image.fromarray(col, 'RGBA').save(out + '/suit_color.png', compress_level=3); Image.fromarray(nra, 'RGBA').save(out + '/suit_nra.png', compress_level=3)
# previews for Blender (green up)
nz = np.sqrt(np.clip(1 - (nra[..., 0] / 127.5 - 1.0) ** 2 - (nra[..., 1] / 127.5 - 1.0) ** 2, 0, 1))
Image.fromarray(np.dstack([nra[..., 0], 255 - nra[..., 1], to8(nz * .5 + .5)])).save(w + '/pv_suit_n.png', compress_level=1)
Image.fromarray(col[..., :3]).save(w + '/pv_suit_c.png', compress_level=1); Image.fromarray(np.dstack([nra[..., 3], nra[..., 2], 0 * nra[..., 2]])).save(w + '/pv_suit_o.png', compress_level=1)
print(f'done {time.time() - t0:.1f} s')
