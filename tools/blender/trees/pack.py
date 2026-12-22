"""Packs the built variants into public/trees/. Format: docs/assets/trees.md.

usage: pack.py <build_dir with var/*.npz and detail.npy> <out_dir>
"""
import ast
import gzip
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
os.nice(10)  # many people share this machine
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '3')
import etcpak
import numpy as np
import bake
import detail
import mesh as M

ORDER = ['spruce_a', 'spruce_b', 'spruce_c', 'spruce_d', 'larch_a', 'larch_b', 'maple', 'beech', 'ash', 'alder', 'mugo']
COUNT = [32768, 9216, 2048, 96, 98304]
Y0 = -1.4
FOLIAGE_TILE = {'spruce': 'spruce', 'larch': 'larch', 'maple': 'maple', 'beech': 'beech', 'alder': 'beech', 'pine': 'pine'}
# card layer for the closest level, share of the card that is covered, kite or triangle
SPRIG = {'spruce': ('sprig_spruce', .43, 0), 'larch': ('sprig_larch', .40, 0), 'maple': ('sprig_maple', .70, 1), 'beech': ('sprig_beech', .60, 1), 'alder': ('sprig_beech', .60, 1), 'pine': ('sprig_pine', .55, 1)}
BARK_TILE = {'spruce': 'bark_spruce', 'larch': 'bark_larch', 'maple': 'bark_maple', 'beech': 'bark_beech', 'alder': 'bark_beech', 'pine': 'bark_pine'}


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def bc7(img, colour):
    """img: float (h, w, 4) in 0..1."""
    u = (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)
    h, w = u.shape[:2]
    if h < 4 or w < 4:
        u = np.pad(u, ((0, max(0, 4 - h)), (0, max(0, 4 - w)), (0, 0)), 'edge')
        h, w = u.shape[:2]
    p = etcpak.BC7CompressBlockParams()
    if not colour:
        p.init_linear_weights()
    # the encoder may hold colour in BGRA order, so the order is checked once against the decoder below
    return etcpak.compress_bc7(np.ascontiguousarray(u).tobytes(), w, h, p)


def check_order():
    t = np.zeros((8, 8, 4), np.float32)
    t[..., 0], t[..., 1], t[..., 2], t[..., 3] = .9, .5, .1, 1
    d = np.frombuffer(etcpak.decompress_bc7(bc7(t, False), 8, 8), np.uint8).reshape(8, 8, 4)[0, 0]
    return d


def psnr(img, blocks):
    h, w = img.shape[:2]
    d = np.frombuffer(etcpak.decompress_bc7(blocks, w, h), np.uint8).reshape(h, w, 4).astype(np.float32) / 255
    if BGRA_OUT:
        d = d[..., [2, 1, 0, 3]]
    e = ((d - np.clip(img, 0, 1)) ** 2).mean((0, 1))
    return -10 * np.log10(np.maximum(e, 1e-9))


def write_gz(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(gzip.compress(data, 6, mtime=0))
    os.replace(tmp, path)
    return os.path.getsize(path)


def pack_vertices(z, lv, sx, sy):
    """uint32 x 4 per vertex, one after the other for every triangle corner."""
    g = {k: z[f'L{lv}_{k}'] for k in ('P', 'T', 'N', 'A', 'Y', 'C', 'K', 'B', 'F', 'UV')}
    # foliage first: the shader finds the corners of a leaf card by counting from the start of the shape
    T = g['T'][np.argsort(g['K'][g['T'][:, 0]] != 0, kind='stable')]
    i = T.reshape(-1)
    P, N = g['P'][i], g['N'][i]
    v = np.zeros((len(i), 4), np.uint32)
    q = lambda x, s: (np.clip(np.round(x * s), -s, s).astype(np.int32) & 0xffff).astype(np.uint32)
    u8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint32)
    v[:, 0] = q(P[:, 0] / sx, 32767) | (q(P[:, 2] / sx, 32767) << 16)
    v[:, 1] = np.clip(np.round((P[:, 1] - Y0) / sy * 65535), 0, 65535).astype(np.uint32) | (u8(g['B'][i]) << 16) | (u8(g['F'][i]) << 24)
    o = np.round(np.clip(bake.oct_encode(M.unit(N)), -1, 1) * 127).astype(np.int32) & 0xff
    v[:, 2] = o[:, 0].astype(np.uint32) | (o[:, 1].astype(np.uint32) << 8) | (u8(g['A'][i]) << 16) | (u8(g['C'][i]) << 24)
    uv = np.clip(np.round(g['UV'][i] * 100), 0, 255).astype(np.uint32)
    k = g['K'][i].astype(np.uint32)
    # wood: u runs once around the stem, v follows from the height
    wood = k == 1
    a = np.arctan2(P[:, 2], P[:, 0]) / (2 * math.pi) + .5
    t = a.reshape(-1, 3)
    t = np.where(t.max(1, keepdims=True) - t > .5, t + 1, t).reshape(-1) * .5
    uv[wood, 0] = u8(t)[wood]
    v[:, 3] = uv[:, 0] | (uv[:, 1] << 8) | (k << 16) | (u8(g['Y'][i]) << 24)
    return v


if __name__ == '__main__':
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    BGRA_OUT = check_order()[0] < 100
    print('decoder order', 'BGRA' if BGRA_OUT else 'RGBA', check_order())
    Z = {n: np.load(os.path.join(src, 'var', n + '.npz'), allow_pickle=False) for n in ORDER}
    meta = {n: ast.literal_eval(str(Z[n]['meta'][0])) for n in ORDER}
    verts = [[] for _ in COUNT]
    variants = []
    names = detail.LAYERS
    for n in ORDER:
        z, m = Z[n], meta[n]
        have = [i for i in range(5) if f'L{i}_P' in z]
        sx = max(float(np.abs(z[f'L{i}_P'][:, [0, 2]]).max()) for i in have) * 1.001
        top = max(float(z[f'L{i}_P'][:, 1].max()) for i in have)
        sy = top - Y0 + .05
        for i in have:
            v = pack_vertices(z, i, sx, sy)
            assert len(v) == COUNT[i] * 3
            verts[i].append(v)
        lo, hi = M.PAL[m['palette']]
        variants.append(dict(
            name=n, species=m['species'], height=m['height'], radius=m['radius'], scale=[round(sx, 4), Y0, round(sy, 4)], top=round(top, 3),
            reach=round(max(float(np.hypot(z[f'L{i}_P'][:, 0], z[f'L{i}_P'][:, 2]).max()) for i in have), 3),
            levels=have, gains=m['gains'], low=np.round(lo, 4).tolist(), high=np.round(hi, 4).tolist(), bark=np.round(M.BARK[m['palette']], 4).tolist(),
            foliageLayer=names.index(FOLIAGE_TILE[m['palette']]), foliageTile=detail.TILE[FOLIAGE_TILE[m['palette']]],
            sprigLayer=names.index(SPRIG[m['palette']][0]), sprigCover=SPRIG[m['palette']][1], sprigKite=SPRIG[m['palette']][2],
            fineLayer=names.index('sprig_fine'), fineCover=.36,
            barkLayer=names.index(BARK_TILE[m['palette']]), barkTile=detail.TILE[BARK_TILE[m['palette']]],
            impostor=m['frame']))
    first, at = [], 0
    for i, v in enumerate(verts):
        first.append(at)
        at += len(v) * COUNT[i] * 3
    data = np.concatenate([x for v in verts for x in v])
    sizes = {'mesh.bin.gz': write_gz(os.path.join(out, 'mesh.bin.gz'), data.astype('<u4').tobytes())}

    # impostors
    jobs, info = [], []
    chain = {n: bake.mips(Z[n]['IA'].astype(np.float32), Z[n]['IB'].astype(np.float32)) for n in ORDER}
    levels = len(chain[ORDER[0]])
    with ThreadPoolExecutor(3) as ex:
        for tex in (0, 1):
            for l in range(levels):
                for n in ORDER:
                    im = chain[n][l][tex]
                    if tex == 0:
                        im = np.concatenate([srgb(im[..., :3]), im[..., 3:]], -1)
                    jobs.append((tex, l, n, im, ex.submit(bc7, im, tex == 0)))
        blob = b''.join(j[4].result() for j in jobs)
        for tex in (0, 1):
            p = np.array([psnr(j[3], j[4].result()) for j in jobs if j[0] == tex and j[1] == 0])
            print('impostor texture', tex, 'PSNR per channel', np.round(p.mean(0), 1))
        sizes['impostor.bin.gz'] = write_gz(os.path.join(out, 'impostor.bin.gz'), blob)
        # detail tiles
        D = np.load(os.path.join(src, 'detail.npy')).astype(np.float32) / 255
        dl = []
        cur = D
        while cur.shape[1] >= 4:
            dl.append(cur)
            cur = cur.reshape(cur.shape[0], cur.shape[1] // 2, 2, cur.shape[2] // 2, 2, 4).mean((2, 4))
        fut = [ex.submit(bc7, x, False) for lv in dl for x in lv]
        sizes['detail.bin.gz'] = write_gz(os.path.join(out, 'detail.bin.gz'), b''.join(f.result() for f in fut))
        print('detail PSNR', np.round(psnr(dl[0][0], fut[0].result()), 1))

    man = dict(
        about='Trees. Format and shading model: docs/assets/trees.md. Made by tools/blender/trees.',
        vertex=dict(files=[f'mesh_{i}.bin.gz' for i in range(len(COUNT))], stride=16, trianglesPerLevel=COUNT, firstVertex=first),
        impostor=dict(file='impostor.bin.gz', bytes=len(blob), width=bake.AZIM * bake.CELL_W, height=len(bake.ELEV) * bake.CELL_H, layers=len(ORDER), mips=levels,
                      azimuths=bake.AZIM, elevations=bake.ELEV, cell=[bake.CELL_W, bake.CELL_H], formats=['bc7-rgba-unorm-srgb', 'bc7-rgba-unorm']),
        detail=dict(file='detail.bin.gz', size=detail.N, layers=len(names), mips=len(dl), names=names, format='bc7-rgba-unorm'),
        variants=variants)
    tmp = os.path.join(out, 'trees.json.tmp')
    json.dump(man, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(out, 'trees.json'))
    print('files', {k: f'{v / 1e6:.1f} MB' for k, v in sizes.items()}, 'GPU: mesh %.1f MB, impostors %.1f MB, detail %.1f MB' % (data.nbytes / 1e6, len(blob) / 1e6, sum(x.shape[0] * x.shape[1] * x.shape[2] for x in dl) / 1e6))
