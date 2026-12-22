"""Writes public/ground/plants.bin and plants.json: all plant meshes with their levels of detail.

    python build_plants.py OUT_DIR [--obj DIR]

plants.bin: vertices (16 bytes each), then u16 indices relative to each mesh's first vertex.
  4 x snorm16  x, y, z in units of `size`, tint (1: the colour follows the meadow, 0: own colour)
  4 x snorm8   normal, occlusion
  4 x unorm8   sqrt(linear albedo), translucency
plants.json: { vertices, indexOffset, meshes: [{ name, height, size, lods: [{ first, count, base, vertices }] }] }
  height: metres to the top of the plant, size: metres of 1.0 in the vertex positions.
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meadow import SPECIES  # noqa: E402
from plantkit import norm  # noqa: E402
from shrubs import SHRUBS  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
VERTEX = np.dtype([('p', '<i2', 4), ('n', 'i1', 4), ('c', 'u1', 4)])


def weld(m):
    """Merges vertices that are the same in every attribute."""
    key = np.concatenate([np.round(m.v * 1e5), np.round(m.n * 40), np.round(m.c * 200), m.tint[:, None], np.round(m.ao[:, None] * 50)], 1).astype('i8')
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    f = inv[m.f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    used, f2 = np.unique(f, return_inverse=True)
    return first[used], f2.reshape(-1, 3)


def order(f):
    """Keeps triangles that share vertices together (the generators already emit parts one after the other)."""
    return f[np.argsort(f.min(1), kind='stable')]


verts, idx, meshes, base, first = [], [], [], 0, 0
for fn, lods in [(s, 2) for s in SPECIES] + [(s, 3) for s in SHRUBS]:
    ms = [fn(q) for q in range(lods)]
    size = max(float(np.abs(m.v).max()) for m in ms) * 1.0001
    height = float(ms[0].v[:, 1].max())
    entry = dict(name=fn.__name__, height=round(height, 4), size=size, lods=[])
    for m in ms:
        keep, f = weld(m)
        f = order(f)
        a = np.zeros(len(keep), VERTEX)
        a['p'][:, :3] = np.round(m.v[keep] / size * 32767)
        a['p'][:, 3] = np.round(m.tint[keep] * 32767)
        a['n'][:, :3] = np.round(norm(m.n[keep]) * 127)
        a['n'][:, 3] = np.round(np.clip(m.ao[keep], 0, 1) * 127)
        a['c'][:, :3] = np.round(np.sqrt(np.clip(m.c[keep], 0, 1)) * 255)
        a['c'][:, 3] = np.round(np.clip(m.trans[keep], 0, 1) * 255)
        verts.append(a); idx.append(f.astype('<u2').ravel())
        entry['lods'].append(dict(first=first, count=f.size, base=base, vertices=len(keep)))
        first += f.size; base += len(keep)
    meshes.append(entry)
    print(f"{entry['name']:13s} height {height:.3f} m  " + '  '.join(f"{l['count'] // 3} tris {l['vertices']} verts" for l in entry['lods']))
v = np.concatenate(verts).tobytes()
i = np.concatenate(idx)
if len(i) & 1:
    i = np.append(i, np.uint16(0))
for name, data in (('plants.bin', v + i.astype('<u2').tobytes()), ('plants.json', json.dumps(dict(vertices=base, indexOffset=len(v), indices=len(i), meshes=meshes)).encode())):
    tmp = os.path.join(out, name + '.tmp')
    open(tmp, 'wb').write(data)
    os.replace(tmp, os.path.join(out, name))
print(f'{base} vertices, {first // 3} triangles, {(len(v) + 2 * len(i)) / 1e6:.2f} MB')
