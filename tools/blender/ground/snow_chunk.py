"""Broken blocks of old wind-packed snow, made without a scan, in the same format as bake_rock.py.

    python snow_chunk.py OUT.npz SEED [size=512]

The block is star-shaped: its radius per direction is a soft minimum over a dozen cutting planes plus layers and pits.
"""
import sys
import numpy as np

out, seed = sys.argv[1], int(sys.argv[2])
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 512
GUTTER = 8 * SIZE // 1024
rng = np.random.default_rng(seed)

axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
planes = np.concatenate([axes + rng.normal(0, 0.22, axes.shape), rng.normal(size=(6, 3))])
planes /= np.linalg.norm(planes, axis=1, keepdims=True)
dist = np.concatenate([np.array([1.0, 1.0, 0.62, 0.55, 0.8, 0.8]) * rng.uniform(0.85, 1.1, 6), rng.uniform(0.85, 1.15, 6)])
waves = [(rng.normal(size=(18, 3)) * f, rng.uniform(0, 6.28, 18), a) for f, a in ((2.5, 0.060), (7.0, 0.026), (19.0, 0.010), (52.0, 0.0035))]


def radius(d):
    k = 17.0
    s = np.zeros(d.shape[0])
    for n, h in zip(planes, dist):
        c = d @ n
        s += np.exp(-k * np.where(c > 0.05, h / np.maximum(c, 0.05), 20))
    r = -np.log(s) / k
    p = d * r[:, None]
    for w, ph, a in waves:
        r = r + a * np.sin(p @ w.T + ph).mean(1) * 3.2
    # Wind layers: faint shelves along the bedding of the snow.
    return r + 0.0016 * np.tanh(2 * np.sin(p[:, 1] * 19 + 2.5 * np.sin(p[:, 0] * 2) + 2 * np.sin(p[:, 2] * 2.6)))


def oct_dirs(n, g):
    i = (np.arange(n) + 0.5 - g) / (n - 2 * g) * 2 - 1
    ex, ey = np.meshgrid(i, i)
    fx = np.abs(ex) > 1
    ux, uy = np.where(fx, np.sign(ex) * 2 - ex, ex), np.where(fx, -ey, ey)
    fy = np.abs(uy) > 1
    uy, ux = np.where(fy, np.sign(uy) * 2 - uy, uy), np.where(fy, -ux, ux)
    z = 1 - np.abs(ux) - np.abs(uy)
    t = np.maximum(-z, 0)
    d = np.stack([ux - np.sign(ux) * t, uy - np.sign(uy) * t, z], -1).reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def surface(d):
    r = radius(d)
    p = d * r[:, None]
    # Normal of the implicit surface |p| - r(p/|p|) = 0.
    e, g = 2e-3, np.zeros_like(p)
    for a in range(3):
        for s in (1, -1):
            q = p.copy(); q[:, a] += s * e
            l = np.linalg.norm(q, axis=1)
            g[:, a] += s * (l - radius(q / l[:, None]))
    return p, g / np.linalg.norm(g, axis=1, keepdims=True)


def icosphere(n):
    t = (1 + 5 ** 0.5) / 2
    v = [np.array(p, float) for p in [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [p / np.linalg.norm(p) for p in v]
    for _ in range(n):
        mid, g = {}, []
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = v[a] + v[b]; v.append(p / np.linalg.norm(p)); mid[k] = len(v) - 1
            return mid[k]
        for a, b, c in f:
            x, y, z = m(a, b), m(b, c), m(c, a)
            g += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        f = g
    return np.array(v), np.array(f)


p, n = surface(oct_dirs(SIZE, GUTTER))
unit = np.abs(p).max()
lods = {}
for k, level in enumerate((3, 2, 1, 0)):
    v, f = icosphere(level)
    lods[f'v{k}'] = (v * radius(v)[:, None] / unit * (1.0, 1.0, 1.04, 1.1)[k]).astype('f4')
    lods[f'f{k}'] = f.astype('i4')
s = (SIZE, SIZE)
shade = 1 + 0.035 * np.sin(p @ waves[1][0][:6].T).mean(1)
np.savez_compressed(out, dims=np.ptp(p, axis=0) / unit, unit=unit, normal=n.reshape(*s, 3).astype('f2'), albedo=np.repeat(shade[:, None], 3, 1).reshape(*s, 3).astype('f2'),
                    ao=np.ones(s, 'f2'), rough=np.full(s, 0.8, 'f2'), star=1.0, **lods)
print('SNOW', out.split('/')[-1], 'dims', np.round(np.ptp(p, axis=0) / unit, 2), 'tris', [len(lods[f'f{k}']) for k in range(4)])
