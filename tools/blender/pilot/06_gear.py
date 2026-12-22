"""Bake all gear into one atlas and one mesh. python -I 06_gear.py <work_dir> [out_dir]"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import rig, suit, gear, weights
import patch as pt
import pickle, hashlib
from multiprocessing import get_context
w = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else w; only = sys.argv[3].split(',') if len(sys.argv) > 3 else []; t0 = time.time(); A = 4096
CACHE = w + '/gear_cache'; os.makedirs(CACHE, exist_ok=True)


def job(task):
    """Model and bake one group of items. Cached, rebuilt when named on the command line or when the cache is missing."""
    t = time.time(); f = f'{CACHE}/{task}.pkl'
    if os.path.exists(f) and task not in only and only != ['all']: return pickle.load(open(f, 'rb'))
    S = gear.SuitSurf(np.load(w + '/neutral.npz')); D = np.load(w + '/body.npz'); P0 = rig.fly_neutral(); res = []
    for it in gear.build(task, S, D, P0):
        cv = it['cv']
        b = it['mesh'] if 'mesh' in it else pt.bake(it['P'], cv, it['low'], wrap=it.get('wrap', False), flip=None if it.get('wrap') and it.get('flip') is None else it.get('flip', False), vrows=it.get('vrows'))
        if callable(it.get('weights')): b['W'] = it['weights'](b['v'])
        res.append(dict(H=cv.H, W=cv.W, b=b, **{k: it[k] for k in ('name', 'bone', 'weights', 'kind', 'group', 'share', 'wrap') if k in it and not callable(it[k])}))
    pickle.dump(res, open(f, 'wb')); print(f'  {task}: {time.time() - t:.1f} s', flush=True); return res



def main():
    N = np.load(w + '/neutral.npz')
    with get_context('spawn').Pool(3) as pool: items = [i for r in pool.map(job, gear.TASKS, chunksize=1) for i in r]
    print(f'{len(items)} items, {time.time() - t0:.1f} s')
    pad = 6
    uniq = {}                                                              # items with the same 'share' key use one texture
    for q, i in enumerate(items): i['slot'] = uniq.setdefault(i.get('share', q), len(uniq))
    first = {}; [first.setdefault(i['slot'], i) for i in items]
    sizes = [(first[k]['H'] + 2 * pad, first[k]['W'] + 2 * pad) for k in range(len(uniq))]
    pos, used = pt.pack_rects(sizes, A); pos = [pos[i['slot']] for i in items]; print('atlas rows used', used, 'of', A); assert used <= A
    col = np.zeros((A, A, 4), np.uint8); nra = np.zeros((A, A, 4), np.uint8); nra[..., :2] = 128; nra[..., 2] = 180; nra[..., 3] = 255
    V, NN, TT, UV, FF, J, WW, SH, GR, GRID = [[] for _ in range(10)]; o = 0; names = []; ranges = []
    tree = cKDTree(N['v1']); SHADE = dict(cloth=3, plain=0, metal=6, glass=7)
    to8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    low = {}
    for it, (y, x) in zip(items, pos):
        H, W, b = it['H'], it['W'], it['b']
        c = np.dstack([to8(pt.srgb(b['col'])), to8(b['sheen'])]); n = np.dstack([to8(b['ts'][..., :2] * .5 + .5), to8(np.clip(b['rough'], .05, .95)), to8(b['ao'])])
        wr = it.get('wrap', False)
        for img, a in ((col, c), (nra, n)):
            a = np.pad(a, ((pad, pad), (0, 0), (0, 0)), 'edge'); a = np.pad(a, ((0, 0), (pad, pad), (0, 0)), 'wrap' if wr else 'edge')
            img[y:y + H + 2 * pad, x:x + W + 2 * pad] = a
        nv = len(b['v']); V.append(b['v']); NN.append(b['n']); TT.append(b['t']); UV.append((b['uv'] * [W, H] + [x + pad, y + pad]) / A); FF.append(b['f'] + o)
        if 'bone' in it: q = np.zeros((nv, len(rig.BONES))); q[:, rig.BINDEX[it['bone']]] = 1
        elif isinstance(it.get('weights'), str) and it['weights'] == 'suit':
            d, i = tree.query(b['v'], k=4); ww = 1 / (d + 1e-4); q = (N['W'][i] * (ww / ww.sum(1)[:, None])[..., None]).sum(1)
        else: q = b['W']
        order = np.argsort(-q, 1)[:, :4]; qq = np.take_along_axis(q, order, 1); WW.append(qq / qq.sum(1)[:, None]); J.append(order)
        SH.append(np.full(nv, SHADE[it['kind']])); GR.append(np.full(nv, {'body': 0, 'head': 1, 'visor': 2}[it.get('group', 'body')]))
        names.append(it['name']); ranges.append((o, nv, len(b['f']), *(b.get('grid') or (0, 0)))); low[it['name']] = b; o += nv
    V, NN, TT, UV, FF, J, WW, SH, GR = [np.concatenate(a) for a in (V, NN, TT, UV, FF, J, WW, SH, GR)]
    np.savez(w + '/gear_mesh.npz', v=V, n=NN, t=TT, uv=UV, f=FF, joints=J, weights=WW, shade=SH, group=GR, names=np.array(names), ranges=np.array(ranges))
    Image.fromarray(col, 'RGBA').save(out + '/gear_color.png', compress_level=3); Image.fromarray(nra, 'RGBA').save(out + '/gear_nra.png', compress_level=3)
    nz = np.sqrt(np.clip(1 - (nra[..., 0] / 127.5 - 1.0) ** 2 - (nra[..., 1] / 127.5 - 1.0) ** 2, 0, 1))
    Image.fromarray(np.dstack([nra[..., 0], 255 - nra[..., 1], to8(nz * .5 + .5)])).save(w + '/g_nrm.png', compress_level=1); Image.fromarray(col[..., :3]).save(w + '/g_col.png', compress_level=1)
    met = np.zeros((A, A), np.uint8)
    for it, (y, x) in zip(items, pos):
        if it['kind'] == 'metal': met[y:y + it['H'] + 12, x:x + it['W'] + 12] = 255
    Image.fromarray(np.dstack([nra[..., 3], nra[..., 2], met])).save(w + '/g_orm.png', compress_level=1)
    for q in ('body', 'head', 'visor'):
        s = GR[FF[:, 0]] == {'body': 0, 'head': 1, 'visor': 2}[q]; uv = UV.copy(); uv[:, 1] = 1 - uv[:, 1]; np.savez(w + f'/pv_gear_{q}.npz', v=V, n=NN, uv=uv, f=FF[s])
    print(f"{len(V)} verts {len(FF)} tris: " + ', '.join(f'{n} {r[2]}' for n, r in zip(names, ranges))); print(f'done {time.time() - t0:.1f} s')


if __name__ == '__main__': main()
