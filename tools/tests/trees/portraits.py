"""Finds free standing surveyed trees of every species and prints camera arguments for tools/shot/shot.mjs.
usage: portraits.py <public/world dir> <distance as a multiple of the height> [views.json for bench.mjs --poses]"""
import gzip
import json
import math
import sys
import numpy as np
from scipy.spatial import cKDTree
W, K = sys.argv[1], float(sys.argv[2])
t = np.frombuffer(gzip.open(f'{W}/trees.bin.gz').read(), dtype=[('x', '<f4'), ('z', '<f4'), ('h', 'u1'), ('r', 'u1'), ('s', 'u1'), ('seed', 'u1')])
L = json.load(open(f'{W}/heights.json'))['levels']['L0']
tiles = {}


def ground(x, z):
    i, j = int(x + 4608), int(z + 4096)
    k = (i >> 11, j >> 11)
    if k not in tiles:
        raw = np.frombuffer(gzip.open(f'{W}/height_L0_{k[0]}_{k[1]}.hz').read(), np.uint8)
        n = 2048
        q = raw[:n * n].astype(np.uint16) | raw[n * n:].astype(np.uint16) << 8
        r = ((q >> 1) ^ (0 - (q & 1)).astype(np.uint16)).reshape(n, n)
        tiles[k] = np.cumsum(np.cumsum(r, axis=1, dtype=np.uint16), axis=0, dtype=np.uint16)
    return L['min'] + tiles[k][j & 2047, i & 2047] * (L['max'] - L['min']) / 65535


surf = {}


def built(x, z, r=22):
    """Is a building within r metres? Surface class 9."""
    i, j = int(x + 4608), int(z + 4096)
    k = (i >> 11, j >> 11)
    if k not in surf:
        try:
            surf[k] = np.frombuffer(gzip.open(f'{W}/surf_L0_{k[0]}_{k[1]}.gz').read(), np.uint8).reshape(2048, 2048)
        except FileNotFoundError:
            surf[k] = np.zeros((2048, 2048), np.uint8)
    a, b = j & 2047, i & 2047
    return bool((surf[k][max(0, a - r):a + r, max(0, b - r):b + r] == 9).any())


P = np.stack([t['x'], t['z']], 1)
tree = cKDTree(P)
H = t['h'] * .25
# the sunny terrace of Muerren
near = np.nonzero((np.abs(P[:, 0] + 3250) < 900) & (np.abs(P[:, 1] - 550) < 1500))[0]
want = {'spruce-tall': (0, 24, 32), 'spruce-mid': (0, 13, 18), 'spruce-young': (0, 6, 8), 'larch': (1, 12, 30), 'broad-tall': (2, 17, 24), 'broad-small': (2, 9, 13), 'shrub': (3, 2, 3.6)}
rng = np.random.default_rng(2)
views = []
for name, (s, a, b) in want.items():
    c = near[(t['s'][near] == s) & (H[near] > a) & (H[near] < b)]
    if name == 'larch':
        c = np.nonzero((t['s'] == s) & (H > a) & (np.abs(P[:, 0]) < 4000) & (np.abs(P[:, 1]) < 3900))[0]
    if len(c) > 1500:
        c = rng.choice(c, 1500, replace=False)
    d, _ = tree.query(P[c], k=3)
    # not in a garden: the camera must not end up inside a house
    free = np.array([not built(*q) for q in P[c]])
    i = c[np.argmax((d[:, 1] + .3 * d[:, 2]) * free)]
    x, z, h = float(P[i, 0]), float(P[i, 1]), float(H[i])
    D = max(h * K, 2.5)
    # look at it from the south-east, from slightly below the middle
    yaw = -35.0
    cx, cz = x - math.sin(math.radians(yaw)) * D, z + math.cos(math.radians(yaw)) * D
    y0 = ground(x, z)
    cy = max(ground(cx, cz) + 1.7, y0 + h * .35)
    pitch = math.degrees(math.atan2(y0 + h * .5 - cy, D))
    fov = min(75, 2 * math.degrees(math.atan2(h * .56, math.hypot(D, y0 + h * .5 - cy))))
    views.append(dict(name=name, pos=[round(cx, 1), round(cy, 1), round(cz, 1)], yaw=yaw, pitch=round(pitch, 1), fov=round(fov)))
    print(f'{name} --pos {cx:.1f},{cy:.1f},{cz:.1f} --yaw {yaw:.0f} --pitch {pitch:.1f} --fov {fov:.0f}  # height {h} m, crown {t["r"][i] / 10} m, next tree {d[list(c).index(i)][1]:.0f} m')
if len(sys.argv) > 3:
    json.dump(views, open(sys.argv[3], 'w'))
