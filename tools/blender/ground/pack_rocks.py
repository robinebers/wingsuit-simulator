"""Packs baked rocks (bake_rock.py, snow_chunk.py) into public/ground.

    python pack_rocks.py OUT_DIR BAKES_DIR name:kind ...      kind: angular, round or snow

rocks.bin   vertices (4 x snorm16: x, y, z in units of the largest half extent, w unused), then u16 indices
rocks.json  { vertices, indexOffset, indices, shapes: [{ name, kind, box: [x, y, z], lods: [{ first, count, base, vertices }] }] }
rock_n_<i>.webp  1024 x 1024 octahedral map by direction from the centre: object-space normal * 0.5 + 0.5, alpha = occlusion
rock_c_<i>.webp  512 x 512, the same mapping: colour relative to the mean colour of the rock * 0.5, alpha = roughness
Maps have a gutter of 8 / 1024 of their width that mirrors the other side of the fold.
"""
import json
import os
import sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
from scipy import ndimage as nd

out, bakes = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
verts, idx, shapes, base, first = [], [], [], 0, 0


def save(name, a):
    """Lossless, because BC7 compression follows and must not eat WebP blocks."""
    tmp = os.path.join(out, name + '.tmp')
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype('u1'), 'RGBA').save(tmp, format='WEBP', lossless=True, quality=30, method=1, exact=True)
    os.replace(tmp, os.path.join(out, name))
    return os.path.getsize(os.path.join(out, name))


def resize(a, n):
    k = a.shape[0] // n
    return a if k <= 1 else a.reshape(n, k, n, k, -1).mean((1, 3))


def small_blur(a, sigma):
    """Wide blurs run on a quarter of the resolution, nobody sees the difference."""
    k = 4
    lo = a.reshape(a.shape[0] // k, k, a.shape[1] // k, k, -1).mean((1, 3))
    lo = nd.gaussian_filter(lo, (sigma / k, sigma / k, 0))
    return nd.zoom(lo, (k, k, 1), order=1, mode='nearest', grid_mode=True).reshape(a.shape)


def work(job):
    """Makes the two maps of one rock and returns what the mesh file needs."""
    i, item = job
    name, kind = item.split(':')
    z = np.load(os.path.join(bakes, name + '.npz'))
    n = z['normal'].astype('f4')
    if n.shape[0] < 1024:
        k = 1024 // n.shape[0]
        n = nd.zoom(n, (k, k, 1), order=1, mode='nearest', grid_mode=True)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    ao = z['ao'].astype('f4')
    ao = resize(ao[..., None], 1024)[..., 0] if ao.shape[0] >= 1024 else nd.zoom(ao, 1024 // ao.shape[0], order=1)
    c = z['albedo'].astype('f4')
    if kind != 'snow':
        # Take out stains bigger than a hand: the rock gets the colour of the place where it lies. Grain, cracks and lichen stay.
        lum = c @ np.array([0.2126, 0.7152, 0.0722], 'f4')
        s = c.shape[0] / 1024
        low = small_blur(lum, 70 * s) + 1e-4
        hue = c / (lum[..., None] + 1e-4)
        hue = 1 + (hue / small_blur(hue, 110 * s) - 1) * 0.55
        c = hue * (lum / (low ** 0.75 * lum.mean() ** 0.25))[..., None]
        c /= c.mean((0, 1))
        c = np.clip(c, 0.25, 2.0)
    size = save(f'rock_n_{i}.webp', np.dstack([n * 0.5 + 0.5, ao]))
    size += save(f'rock_c_{i}.webp', np.dstack([resize(c, 512) * 0.5, resize(z['rough'].astype('f4')[..., None], 512)]))
    return name, kind, size, [(z[f'v{k}'], z[f'f{k}']) for k in range(4)]


if __name__ == '__main__':
    total = 0
    with Pool(3) as pool:
        done = pool.map(work, list(enumerate(sys.argv[3:])), chunksize=1)
    for i, (name, kind, size, lods) in enumerate(done):
        total += size
        e = dict(name=name, kind=kind, box=[round(float(v), 3) for v in np.ptp(lods[0][0], axis=0) / 2], lods=[])
        for v, f in lods:
            v = np.clip(v, -1.2, 1.2) / 1.2
            a = np.zeros((len(v), 4), '<i2')
            a[:, :3] = np.round(v * 32767)
            verts.append(a); idx.append(f.astype('<u2').ravel())
            e['lods'].append(dict(first=first, count=int(f.size), base=base, vertices=len(v)))
            first += int(f.size); base += len(v)
        shapes.append(e)
        print(f"{i:2d} {name} {kind:8s} box {e['box']} tris {[l['count'] // 3 for l in e['lods']]}")
    v = np.concatenate(verts).tobytes()
    ix = np.concatenate(idx)
    if len(ix) & 1:
        ix = np.append(ix, np.uint16(0))
    meta = dict(scale=1.2, vertices=base, indexOffset=len(v), indices=len(ix), shapes=shapes)
    for name, data in (('rocks.bin', v + ix.astype('<u2').tobytes()), ('rocks.json', json.dumps(meta).encode())):
        open(os.path.join(out, name + '.tmp'), 'wb').write(data)
        os.replace(os.path.join(out, name + '.tmp'), os.path.join(out, name))
    print(f'{len(shapes)} shapes, {(len(v) + 2 * len(ix)) / 1e3:.0f} kB meshes, {total / 1e6:.1f} MB maps')
