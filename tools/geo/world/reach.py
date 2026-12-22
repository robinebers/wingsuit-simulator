"""From how near can every part of the ground be seen? The packer spends its bytes by the answer.

    $PY tools/geo/world/reach.py <reference public/world> <out folder>

1. How high can somebody be over each place? The best glides of the simulation, from all exits, round every mountain in the way:
   `suit` in the wingsuit with a tail wind, `canopy` with the parachute opened at once and a storm behind it (glide.mjs).
2. Rays from there, from a few heights each, from the test cameras and the title cameras. A cell is seen when it stands out over
   everything before it, with a margin of 0.4 mrad, about a pixel.

Writes <who>_<level>.npy: metres per block of 16 x 16 samples, infinite where nobody can ever look.
"""
import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.ndimage import minimum_filter

from reference import LEVELS, Reference

EARTH = 6371000 / (1 - 0.13)
CELL, SIDE, WEST = 64, 512, -16384    # grid of the reach
# Metres above the pilot that a camera may be.
CAMERA = 30


def drop(who, d):
    """Least height lost on the first d metres, from glide.mjs. The storm blows at 16 m/s and a little more in its swells."""
    if who == 'canopy':
        return np.where(d < 250, 0.5 * d, 125 + (d - 250) * 0.115)
    return np.select([d < 250, d < 750], [0.8 * d, 200 + (d - 250) * 0.4], 400 + (d - 750) * 0.25)


def reach(who, exits, ground):
    top = np.full(ground.shape, -np.inf)
    star = [(i, j, math.hypot(i, j) * CELL) for i in range(-3, 4) for j in range(-3, 4) if math.gcd(i, j) == 1]
    for e in exits:
        way = np.full(ground.shape, np.inf)
        i, j = int((e['x'] - WEST) // CELL), int((e['z'] - WEST) // CELL)
        way[j, i] = 0
        queue = [(0.0, i, j)]
        while queue:
            d, i, j = heapq.heappop(queue)
            if d > way[j, i]:
                continue
            for a, b, s in star:
                x, z, t = i + a, j + b, d + s
                if 0 <= x < SIDE and 0 <= z < SIDE and t < way[z, x] and e['y'] + CAMERA - drop(who, t) > ground[z, x] + 2:
                    way[z, x] = t
                    heapq.heappush(queue, (t, x, z))
        ok = np.isfinite(way)
        top[ok] = np.maximum(top[ok], e['y'] + CAMERA - drop(who, way[ok]))
    return top


def viewpoints(top, ground, exits, views):
    near, far = [], []
    step = 4
    for j in range(0, SIDE, step):
        for i in range(0, SIDE, step):
            w = top[j:j + step, i:i + step]
            b, a = divmod(int(np.argmax(w)), step)
            t, g = w[b, a], ground[j + b, i + a]
            if t < 0:
                continue
            x, z = WEST + (i + a + 0.5) * CELL, WEST + (j + b + 0.5) * CELL
            near += [(x, z, max(g + 6, g + (t - g) * f)) for f in (0.04, 0.3, 1)]
            if j % 16 == 4 and i % 16 == 4:
                far += [(x, z, t), (x, z, (t + g) / 2)]
    for v in views['views'].values():
        x, y, z = v['pos']
        near += [(x, z, y), (x, z, y + 8)]
        far.append((x, z, y + 15))
    near += [(x, z, y + 3) for f in views['flights'].values() for x, y, z in f['points']]
    for e in exits:
        near += [(e['x'] + a, e['z'] + b, e['y'] + h) for h in (2, 12) for a in (-30, 0, 30) for b in (-30, 0, 30)]
        far.append((e['x'], e['z'], e['y'] + CAMERA))
    return np.array(near), np.array(far)


@njit
def ray(x, z, y, sa, ca, reach, h1, h2, h3, d1, d2, d3):
    best = -1e9
    d = 4.0
    while d < reach:
        X, Z = x + sa * d, z + ca * d
        out = max(abs(X), abs(Z))
        if out < 8192:
            i, j, h, seen = int((X + 8192) / 8), int((Z + 8192) / 8), h1, d1
        elif out < 32768:
            i, j, h, seen = int((X + 32768) / 16), int((Z + 32768) / 16), h2, d2
        elif out < 131072:
            i, j, h, seen = int((X + 131072) / 64), int((Z + 131072) / 64), h3, d3
        else:
            break
        r = h[j, i] - d * d / (2 * EARTH) - y
        s = r / d
        if s >= best - 4e-4:
            seen[j, i] = min(seen[j, i], math.sqrt(d * d + r * r))
        best = max(best, s)
        d += 6.0 if d < 2500 else min(d * 0.0024, 48.0)


@njit(parallel=True)
def march(points, rays, reach, heights, seen):
    # Rays of different directions may write the same cell at the same time. Either distance will do.
    for a in prange(rays):
        t = 2 * math.pi * (a + 0.5) / rays
        for k in range(points.shape[0]):
            ray(points[k, 0], points[k, 1], points[k, 2], math.sin(t), math.cos(t), reach, *heights, *seen)


def pool(a, n, f):
    k = a.shape[0] // n
    return f(a.reshape(n, k, n, k), axis=(1, 3))


if __name__ == '__main__':
    ref, out = Reference(Path(sys.argv[1]), None), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    exits = ref.json('exits.json')['exits']
    views = json.loads((Path(__file__).parents[2] / 'shot/views.json').read_text())
    h1, h2, h3 = ((LEVELS[l].min + ref.height(l) * LEVELS[l].unit).astype(np.float32) for l in ('L1', 'L2', 'L3'))
    ground = pool(h2, 1024, np.min)[256:768, 256:768]
    h1 = pool(h1, 2048, np.max)     # a ridge counts with its top
    for who in ('suit', 'canopy'):
        near, far = viewpoints(reach(who, exits, ground), ground, exits, views)
        seen = [np.full((n, n), np.inf, np.float32) for n in (2048, 4096, 4096)]
        march(near, 1200, 5000.0, (h1, h2, h3), tuple(seen))
        march(far, 14400, 190000.0, (h1, h2, h3), tuple(seen))
        # The gaps between the rays, then blocks.
        s1, s2, s3 = (pool(minimum_filter(s, k), n, np.min) for s, k, n in zip(seen, (7, 3, 3), (512, 256, 256)))
        # Along the rim of a finer level the coarser one shines through.
        for coarse, fine in ((s2, s1), (s3, s2)):
            inside = pool(fine, 64, np.min)
            inside[2:-2, 2:-2] = np.inf
            coarse[96:160, 96:160] = inside
        for name, s in zip(('L1', 'L2', 'L3'), (s1, s2, s3)):
            np.save(out / f'{who}_{name}.npy', s)
            print(f'{who:7} {name}: seen {np.isfinite(s).mean():.3f}, nearer than ' + ', '.join(f'{k} m {(s < k).mean():.3f}' for k in (200, 1000, 5000, 20000)), flush=True)
