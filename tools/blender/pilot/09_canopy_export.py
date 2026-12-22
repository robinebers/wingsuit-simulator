"""Textures and canopy.glb. python -I 09_canopy_export.py <work_dir> <out_dir>"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
import numpy as np
from PIL import Image
import rig, suit, gear, glb
import patch as pt
from patch import nrm, sstep, BLACK, ORANGE, WHITE, GREY, Canvas
C = importlib.import_module('08_canopy'); N, M, HC, CPH, STAB = C.N, C.M, C.HC, C.CPH, C.STAB
w, out = sys.argv[1:3]; t0 = time.time(); D = np.load(w + '/canopy.npz'); fr = D['frames']; A = 2048; K = len(fr)
I = {g: D['i_' + g] for g in ('top', 'bot', 'sl', 'sr')}; H = {g: D['hi'][D['h_' + g]] for g in I}; px = A / 7.45
col = np.zeros((A, A, 4), np.uint8); nra = np.zeros((A, A, 4), np.uint8); nra[..., :2] = 128; nra[..., 2] = 150; nra[..., 3] = 255
to8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
V, NN, TT, UV, FF, COL, SRC, LK, AB = [[] for _ in range(9)]; o = 0; grids = {}


def cells(cv, bottom):
    """Panels by cell, printed chevrons, tapes on the loaded ribs, reinforced nose and tail."""
    W = cv.W / cv.px; L = cv.H / cv.px; u = cv.U / W * 7; c = np.floor(u); f = u - c; v = cv.V / L; s = np.abs(u - 3.5)
    pal = [BLACK * 1.3, ORANGE, ORANGE, WHITE, ORANGE, ORANGE, BLACK * 1.3]
    for k, q in enumerate(pal): cv.paint(c == k, q, .44, sheen=.55)
    if not bottom:
        ch = (v - .60 - .30 * (s / .5) * .5); m = (np.abs(u - 3.5) < .5) * (np.abs(ch) < .055); cv.paint(m, ORANGE, .44); m = (np.abs(u - 3.5) < .5) * (np.abs(ch + .13) < .055); cv.paint(m, BLACK * 1.3, .44)
        for sg in (-1, 1): q = (u - 3.5) * sg; m = (q > .5) * (q < 2.5) * (np.abs(v - .86 + .11 * (q - .5)) < .022); cv.paint(m, WHITE, .44)
        cv.paint(sstep(s - 2.5, .0, .001) * sstep(v, .74, .742), ORANGE, .44)
    else:
        for sg in (-1, 1): q = (u - 3.5) * sg; cv.paint((q > 1.5) * (q < 2.5) * (v > .72), BLACK * 1.3, .44)
    for j in range(8):                                                       # loaded ribs
        d = np.abs(cv.U - j / 7 * W); m = 1 - sstep(d, .0125, .0140); cv.paint(m * .55, BLACK * 2.0, .6); cv.h += .0012 * m - .0010 * np.exp(-((d - .015) / .004) ** 2)
    for j in range(7): d = np.abs(cv.U - (j + .5) / 7 * W); cv.h -= .0012 * np.exp(-(d / .005) ** 2); cv.paint((1 - sstep(d, .0045, .0060)) * .35, BLACK * 2, .6)
    for e in (cv.V, L - cv.V): m = 1 - sstep(e, .026, .028); cv.paint(m, BLACK * 1.4, .58); cv.h += .0010 * m
    if bottom:
        for (j, ch_), (r, cc) in C.attach(1).items():
            x, y = cc / M * W, r / N * L; dx, dy = np.abs(cv.U - x), cv.V - y; m = (dx + np.abs(dy) * .55 < .070); cv.paint(m * 1.0, BLACK * 1.8, .7); cv.h += .0010 * m
    cv.h += 2.2e-4 * cv.noise(.014, 5); cv.rough += .03 * cv.noise(.05, 6); cv.col *= (1 + .03 * cv.noise(.12, 7))[..., None]


def add(name, P1, src, uv, sgn, shade, amp, phase, thin, tile=None):
    """One structured grid. P1 low positions (R,C,3), src ids into the solver frames (or -1), uv (R,C,2)."""
    global o
    Rn, Cn = P1.shape[:2]; i = np.arange(Rn * Cn).reshape(Rn, Cn) + o; grids[name] = i; q = P1.reshape(-1, 3)
    L_, R_, U_, D_ = [i.copy() for _ in range(4)]; L_[:, 1:] = i[:, :-1]; R_[:, :-1] = i[:, 1:]; U_[1:] = i[:-1]; D_[:-1] = i[1:]
    dc = P1.reshape(-1, 3)[(R_ - o).ravel()] - q[(L_ - o).ravel()]; dr = q[(D_ - o).ravel()] - q[(U_ - o).ravel()]
    n = nrm(np.cross(dr, dc)) * sgn; t = nrm(dc - n * (dc * n).sum(1)[:, None]); a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    f = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]); f = f[:, ::-1] if sgn > 0 else f
    V.append(q); NN.append(n); TT.append(np.concatenate([t, np.full((len(t), 1), -sgn)], 1)); UV.append(uv.reshape(-1, 2)); FF.append(f); SRC.append(np.ravel(src)); LK.append(np.stack([L_, R_, U_, D_], -1).reshape(-1, 4)); AB.append(np.tile([1.0, 0.0, sgn], (len(q), 1)))
    COL.append(np.stack([np.broadcast_to(x, (Rn, Cn)).ravel() for x in (amp, phase, thin, shade / 255)], 1)); o += Rn * Cn


O = fr[0]; y = 4; rn, cn = np.mgrid[0:N + 1, 0:M + 1]; mid = np.sin(np.pi * (cn % CPH) / CPH) ** 2; cell = ((cn // CPH) * .618) % 1
for g, sgn in (('top', 1), ('bot', -1)):
    P = H[g]; Wm = np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(1).max(); Lm = np.linalg.norm(np.diff(P, axis=0), axis=-1).sum(0).mean()
    h_, w_ = int(Lm * px / 4) * 4, min(A - 8, int(Wm * px / 4) * 4); cv = Canvas(h_, w_, w_ / Wm, 7 if sgn > 0 else 8); cells(cv, sgn < 0)
    b = pt.bake(P, cv, (N, M), flip=sgn > 0, disp=0.0); x = 4
    # the bake decides orientation from the grid: rows aft, columns right
    ts = b['ts']; col[y:y + h_, x:x + w_] = np.dstack([to8(pt.srgb(b['col'])), to8(b['sheen'])]); nra[y:y + h_, x:x + w_] = np.dstack([to8(ts[..., :2] * .5 + .5), to8(b['rough']), to8(b['ao'])])
    print(g, f'{w_}x{h_} px, low normal agrees', np.sign((b['n'].reshape(N + 1, M + 1, 3)[N // 2, M // 2] @ [0, 1, 0]) * sgn), 'ts z p1', np.percentile(ts[..., 2], 1).round(2))
    uv = np.stack([x + cn / M * w_, y + rn / N * h_], -1) / A; tail = sstep(rn, N - 7, N) ** 1.3
    add(g, O[I[g]], I[g], uv, sgn, 3, .20 * mid * sstep(rn, 0, 3) + (.9 if sgn > 0 else .9) * tail * (.6 + .4 * mid) + .35 * (rn == 0), cell, .62, None); y += h_ + 8
# flat colour swatches for ribs, stabilisers, slider, pilot chute
sw = {}; x = 8
for n_, c_, ro in (('white', WHITE * .9, .5), ('black', BLACK * 1.5, .6), ('orange', ORANGE, .46), ('mesh', GREY * .8, .8)): col[y:y + 48, x:x + 48] = np.r_[to8(pt.srgb(c_)), 120]; nra[y:y + 48, x:x + 48, 2] = int(ro * 255); sw[n_] = (np.array([x + 24, y + 24]) / A); x += 56
for g, sgn in (('sl', -1), ('sr', 1)): R_, C_ = I[g].shape; add(g, O[I[g]], I[g], np.tile(sw['black'], (R_, C_, 1)), sgn, 3, np.linspace(0, .9, C_)[None], .3, .45)
for j in range(HC + 1):
    n_ = N + 1 if j in (0, HC) else 9; c = j * CPH; ids = np.stack([I['top'][:n_, c], I['bot'][:n_, c]], 1); add(f'rib{j}', O[ids], ids, np.tile(sw['white' if j not in (0, HC) else 'black'], (n_, 2, 1)), 1 if j < HC else -1, 3, 0.0, 0.0, .5)
# slider: a small square of cloth between the four grommets, per frame
s = np.linspace(0, 1, 7); u_, v_ = np.meshgrid(s, s)
def slider(g): a = g[0] * (1 - u_)[..., None] + g[1] * u_[..., None]; b = g[2] * (1 - u_)[..., None] + g[3] * u_[..., None]; return a * (1 - v_)[..., None] + b * v_[..., None] + np.array([0, 1, 0]) * (.075 * np.sin(np.pi * u_) * np.sin(np.pi * v_))[..., None]
SL = np.array([slider(g) for g in D['grom']]); s0 = o; add('slider', SL[0], np.full((7, 7), -1), np.tile(sw['black'], (7, 7, 1)), 1, 3, .5 * np.sin(np.pi * u_) * np.sin(np.pi * v_), .7, .35)
# pilot chute: apex up, bridle at the origin
nv, nu = 11, 21; a = np.linspace(0, 2 * np.pi, nu); prof = np.array([[.02, .60], [.14, .592], [.26, .565], [.36, .52], [.43, .455], [.452, .40], [.40, .30], [.30, .20], [.19, .105], [.08, .03], [.006, .0]])
P = np.stack([prof[:, 0:1] * np.cos(a) * (1 + .03 * np.cos(4 * a)), np.repeat(prof[:, 1:2], nu, 1), prof[:, 0:1] * np.sin(a) * (1 + .03 * np.cos(4 * a))], -1); uvc = np.where((np.arange(nv) < 6)[:, None, None], sw['orange'], sw['mesh']) * np.ones((nv, nu, 1)); c0 = o
add('chute', P, np.full((nv, nu), -2), uvc, 1, 3, np.linspace(.2, .5, nv)[:, None] * np.ones((1, nu)), .5, .5)
V, NN, TT, UV, FF, COL, SRC, LK, AB = [np.concatenate(x) for x in (V, NN, TT, UV, FF, COL, SRC, LK, AB)]
def pose(k):
    q = V.copy(); m = SRC >= 0; q[m] = fr[k][SRC[m]]; q[s0:s0 + 49] = SL[k].reshape(-1, 3); return q
mor = [pose(k) - V for k in range(1, K)]
# lines and brakes: vertex ids on the bottom skin
At = C.attach(1); lines = [dict(v=int(grids['bot'][r, c]), riser=(0 if j < 4 else 1) + (0 if ch in 'AB' else 2), rib=j, row=ch) for (j, ch), (r, c) in At.items()]
brk = [dict(v=int(grids['bot'][N, j * CPH]), side=0 if j < 7 else 1, rib=j) for j in (0, 1, 2, 3, 4, 10, 11, 12, 13, 14)]
S = gear.SuitSurf(np.load(w + '/neutral.npz')); base = [[float(x) for x in S.at('BB', np.array([12.6]), np.array([28 + m * 20.0]))[0][0]] for m in (-1, 1)]
ex = dict(slider=[float(x) for x in D['u']], grommets=np.round(D['grom'], 4).tolist(), links=C.LINKS.tolist(), lines=lines, brakes=brk, riserBase=base, bridle=int(grids['top'][int(.38 * N), M // 2]), chute=c0, sliderStart=s0, rows=[0, N + 1, M + 1])
G = glb.Writer(); mt = G.material(name='canopy', pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=.5), doubleSided=True)
zero = np.zeros((len(V), 4), np.uint8); one = np.tile([1.0, 0, 0, 0], (len(V), 1)); n_ = G.node(name='canopy'); G.j['scenes'][0]['nodes'] = [n_]
G.j['nodes'][n_]['mesh'] = G.mesh('canopy', V, FF, NN, TT, UV, None, COL, None, None, mor, [f'open{k:02d}' for k in range(1, K)], [0] * (K - 1), mt, ex)
lm = G.mesh('canopy_links', AB, np.zeros((1, 3))); at = G.j['meshes'][lm]['primitives'][0]['attributes']; at['JOINTS_0'] = G.acc(LK.astype(np.uint16), 'VEC4', 34962); at['WEIGHTS_0'] = G.acc(one.astype(np.float32), 'VEC4', 34962)
size = G.save(out + '/canopy.glb'); Image.fromarray(col, 'RGBA').save(out + '/canopy_color.png', compress_level=4); Image.fromarray(nra, 'RGBA').save(out + '/canopy_nra.png', compress_level=4)
nz = np.sqrt(np.clip(1 - (nra[..., 0] / 127.5 - 1.0) ** 2 - (nra[..., 1] / 127.5 - 1.0) ** 2, 0, 1)); Image.fromarray(np.dstack([nra[..., 0], 255 - nra[..., 1], to8(nz * .5 + .5)])).save(w + '/pv_can_n.png'); Image.fromarray(col[..., :3]).save(w + '/pv_can_c.png'); Image.fromarray(np.dstack([nra[..., 3], nra[..., 2], 0 * nra[..., 2]])).save(w + '/pv_can_o.png')
uv = UV.copy(); uv[:, 1] = 1 - uv[:, 1]; np.savez(w + '/pv_can.npz', v=V, n=NN, uv=uv, f=FF[(FF < c0).all(1)])
print(f'canopy.glb {size / 1e6:.1f} MB, {len(V)} verts, {len(FF)} tris, {K} frames, {len(lines)} lines, rows used {y}/{A}, {time.time() - t0:.1f} s')
