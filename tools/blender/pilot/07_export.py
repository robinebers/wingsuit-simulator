"""Assemble public/pilot/pilot.glb. python -I 07_export.py <work_dir> <out_dir>"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rig, suit, clips, glb, links
from suit import NZ, NK, NX, NU, CX, CU, RING
from patch import sstep
w, out = sys.argv[1:3]; t0 = time.time(); P0 = rig.fly_neutral()
M = np.load(w + '/suit_mesh.npz'); N = np.load(w + '/neutral.npz'); G = np.load(w + '/gear_mesh.npz'); gid = M['gid']
W = glb.Writer()
mat = [W.material(name=n, pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=.6), doubleSided=n == 'suit') for n in ('suit', 'gear')]
# ---- skeleton: bind pose = neutral flight
bones = rig.BONES; nid = {}
for b in bones: nid[b] = W.node(name=b)
def local(P, b):
    p = rig.PARENT[b]
    return (P.R[b], P.J[b]) if p is None else (P.R[p].T @ P.R[b], P.R[p].T @ (P.J[b] - P.J[p]))
for b in bones:
    R, t = local(P0, b); W.j['nodes'][nid[b]].update(translation=[float(x) for x in t], rotation=[float(x) for x in glb.quat(R)])
    p = rig.PARENT[b]
    if p: W.j['nodes'][nid[p]].setdefault('children', []).append(nid[b])
root = W.node(name='root', children=[nid['hips']])
ib = np.zeros((len(bones), 16), np.float32)
for i, b in enumerate(bones):
    m = np.eye(4); m[:3, :3] = P0.R[b].T; m[:3, 3] = -P0.R[b].T @ P0.J[b]; ib[i] = m.T.ravel()
W.j['skins'].append(dict(name='pilot', joints=[nid[b] for b in bones], skeleton=nid['hips'], inverseBindMatrices=W.acc(ib, 'MAT4')))
# ---- suit
v = M['v']; d = {k: np.load(f'{w}/pose_{k}.npz')['d1'][gid] for k in clips.TARGETS[1:] + ['fly_slack']}
base = v + d['fly_slack']; morphs = [v - base] + [d[k] for k in clips.TARGETS[1:]]
Wt = N['W'][gid]; o = np.argsort(-Wt, 1)[:, :4]; ww = np.take_along_axis(Wt, o, 1); ww /= ww.sum(1)[:, None]
rc = M['rc']; gi = rc[:, 0].astype(int); r, c = rc[:, 1], rc[:, 2]; ntop = int(M['ntop']); top = np.arange(len(v)) < ntop
ctr = gi == 0; ac = np.abs(c - NX / 2)
frac = np.where(ctr, (c % CX) / CX, (c % CU) / CU); mid = np.sin(np.pi * frac) ** 2
fa = np.where(ctr, 0, 1)
arm_amp = mid * sstep(r, 17, 46) * .40 + sstep(r, 58, 80) ** 1.5 * (.55 + .45 * mid)
arm_amp *= 1 - .75 * sstep(c, 4.3 * CU, NU)                                   # the gripper holds the tip
inner = ac <= 20
b_amp = np.where(inner, mid * sstep(r, 50, 74) * .32 + sstep(r, 92, 112) ** 1.5 * (.30 + .30 * mid) * (1 - .8 * sstep(ac, 15, 20)), sstep(r, 40, 60) * .16 * np.sin(np.pi * np.clip((ac - 20) / 8, 0, 1)) ** 2)
b_amp = np.maximum(b_amp, .10 * mid * sstep(r, 36, 50) * inner)
amp = np.where(ctr, b_amp, arm_amp)
cell = np.where(ctr, 20 + np.minimum(c // CX, 6), np.where(gi == 1, 1, 10) + np.minimum(c // CU, 4))                # both skins of a cell move together
phase = (cell * .618034) % 1
thin = np.where(ctr, sstep(r, 50, 62) * inner, sstep(r, 17, 24)) * .85
col = np.stack([amp, phase, thin, np.full(len(v), 3 / 255)], 1)
ui = v[:, :0]
skin = dict(joints=o, weights=ww)
sm = W.mesh('suit', base, M['f'], M['n'], M['t'], M['uv'], None, col, o, ww, morphs, clips.TARGETS, [1] + [0] * (len(morphs) - 1), mat[0])
W.j['scenes'][0]['nodes'] = [root]
sn = W.node(name='suit', mesh=sm, skin=0); W.j['scenes'][0]['nodes'].append(sn)
nb, ab = M['nb'], M['ab']
lm = W.mesh('suit_links', ab, np.zeros((1, 3)), joints=None)
W.j['meshes'][lm]['primitives'][0]['attributes']['JOINTS_0'] = W.acc(nb.astype(np.uint16), 'VEC4', 34962)
W.j['meshes'][lm]['primitives'][0]['attributes']['WEIGHTS_0'] = W.acc(np.tile(np.float32([1, 0, 0, 0]), (len(v), 1)), 'VEC4', 34962)
# coarser suits: every 2nd / 4th grid line, TEXCOORD_1.x = vertex of the full mesh
def grid_lod(st):
    f = []
    for g in ('BT', 'RT', 'LT', 'BB', 'RB', 'LB'):
        i = M['id_' + g][::st, ::st]; a, b, c_, e = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        q = np.concatenate([np.stack([a, b, c_], -1).reshape(-1, 3), np.stack([a, c_, e], -1).reshape(-1, 3)]); f.append(q if (g[1] == 'B') ^ (g[0] == 'L') else q[:, ::-1])
    return np.concatenate(f)
def lod_mesh(name, f, A, material):
    u, i = np.unique(f, return_inverse=True); f = i.reshape(-1, 3)
    return W.mesh(name, A['v'][u], f, A['n'][u], A['t'][u], A['uv'][u], np.stack([u, 0 * u], 1), A['col'][u], A['j'][u], A['w'][u], material=material), len(f)
SA = dict(v=v, n=M['n'], t=M['t'], uv=M['uv'], col=col, j=o, w=ww)
tri = [len(M['f'])] + [lod_mesh(f'suit_lod{k}', grid_lod(2 ** k), SA, mat[0])[1] for k in (1, 2)]
# ---- gear
sh = G['shade'] / 255; gcol = np.stack([0 * sh, 0 * sh, 0 * sh, sh], 1); GA = dict(v=G['v'], n=G['n'], t=G['t'], uv=G['uv'], col=gcol, j=G['joints'], w=G['weights'])
# the harness follows the cloth: every strap vertex takes the pose offsets of the suit below it
from scipy.spatial import cKDTree
soft = np.zeros(len(G['v']), bool)
for nm, (o_, nv, *_) in zip(G['names'], G['ranges']):
    if str(nm).split('_')[0] in ('riser', 'mlw', 'leg', 'lateral', 'chest', 'collar', 'gripper') or str(nm).startswith('ring'): soft[o_:o_ + nv] = True
dist, near = cKDTree(N['v1']).query(G['v'][soft], k=6); wn = 1 / (dist + 2e-3) ** 2; wn /= wn.sum(1)[:, None]
dn = {k: np.load(f'{w}/pose_{k}.npz')['d1'] for k in clips.TARGETS[1:] + ['fly_slack']}; ip = lambda k: (dn[k][near] * wn[..., None]).sum(1)
hs = np.zeros((len(G['v']), 3)); hs[soft] = ip('fly_slack'); HM = [np.where(soft[:, None], -hs, 0)]
for k in clips.TARGETS[1:]: q = np.zeros_like(hs); q[soft] = ip(k); HM.append(q)
fsoft = soft[G['f'][:, 0]]; u, i = np.unique(G['f'][fsoft], return_inverse=True)
mi = W.mesh('harness', (G['v'] + hs)[u], i.reshape(-1, 3), G['n'][u], G['t'][u], G['uv'][u], None, gcol[u], G['joints'][u], G['weights'][u], [q[u] for q in HM], clips.TARGETS, [1] + [0] * (len(HM) - 1), mat[1])
W.j['scenes'][0]['nodes'].append(W.node(name='harness', mesh=mi, skin=0)); print('harness', len(u), 'verts', fsoft.sum(), 'tris')
G = dict(G); G['f'] = G['f'][~fsoft]
fg = G['group'][G['f'][:, 0]]; gt = []
for q, name in enumerate(('gear', 'head', 'visor')):
    f = G['f'][fg == q]
    if len(f): mi, k = lod_mesh(name, f, GA, mat[1]); gt.append((name, k)); W.j['scenes'][0]['nodes'].append(W.node(name=name, mesh=mi, skin=0))
glod = np.load(w + '/glove_lod.npz')
# coarse gear: patches at half and quarter resolution, small parts dropped
for lod in (1, 2):
    fs = {0: [], 1: [], 2: []}
    for nm, (o_, nv, nt, nr, nc) in zip(G['names'], G['ranges']):
        if soft[o_]: continue                                             # straps: only on the full mesh
        if nr == 0:
            fs[int(G['group'][o_])].append(glod[f'{nm}_{lod}']); continue                       # gloves: glove_lod.py
        if nt < (100 if lod == 1 else 400): continue
        a = np.unique(np.round(np.linspace(0, nr, max(2, nr // 2 ** lod) + 1)).astype(int)); b = np.unique(np.round(np.linspace(0, nc, max(4 if lod == 1 else 3, nc // 2 ** lod) + 1)).astype(int))
        i = o_ + a[:, None] * (nc + 1) + b[None]; q = np.concatenate([np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3)])
        p = G['v'][q]; fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); q = q[np.linalg.norm(fn, axis=1) > 1e-10]
        if ((fn * G['n'][i[len(a) // 2, len(b) // 2]]).sum(1).mean()) < 0: q = q[:, ::-1]
        fs[int(G['group'][o_])].append(q)
    for q, name in enumerate(('gear', 'head', 'visor')):
        if fs[q]: _, k = lod_mesh(f'{name}_lod{lod}', np.concatenate(fs[q]), GA, mat[1]); gt.append((f'{name}_lod{lod}', k))
# ---- clips
C = clips.all_clips()
for name, (loop, seq) in C.items():
    n = len(seq); ti = W.acc(np.arange(n, dtype=np.float32) / clips.FPS, 'SCALAR', minmax=True); S_, Ch = [], []
    def add(node, path, a, typ): S_.append(dict(input=ti, output=W.acc(a.astype(np.float32), typ), interpolation='LINEAR')); Ch.append(dict(sampler=len(S_) - 1, target=dict(node=node, path=path)))
    Q = {b: np.array([glb.quat(local(P, b)[0]) for P, _ in seq]) for b in bones}
    for b in bones:
        q = Q[b]
        for i in range(1, n):
            if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
        add(nid[b], 'rotation', q, 'VEC4')
    add(nid['hips'], 'translation', np.array([P.J['hips'] for P, _ in seq]), 'VEC3')
    add(sn, 'weights', np.array([[wt.get(t, 0) for t in clips.TARGETS] for _, wt in seq]).ravel(), 'SCALAR')
    W.j['animations'].append(dict(name=name, samplers=S_, channels=Ch, extras=dict(loop=loop)))
os.makedirs(out, exist_ok=True); size = W.save(out + '/pilot.glb')
print(f'pilot.glb {size / 1e6:.1f} MB, suit tris {tri}, gear {gt}, {len(bones)} bones, {len(C)} clips, {time.time() - t0:.1f} s')
