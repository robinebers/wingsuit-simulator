"""Finds free standing surveyed trees of every species and prints camera arguments for tools/shot/shot.mjs.
usage: portraits.py <public/world dir> <distance as a multiple of the height> [views.json for bench.mjs --poses]"""
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
W, K = sys.argv[1], float(sys.argv[2])
# Only the game's own code knows how the file is packed.
unpack = "import('../sim/load.mjs').then(({ packed }) => process.stdout.write(packed('trees', 'trees.bin.gz').records))"
raw = subprocess.run(['node', '-e', unpack], cwd=Path(__file__).parent, stdout=subprocess.PIPE, check=True).stdout
t = np.frombuffer(raw, dtype=[('x', '<f4'), ('z', '<f4'), ('h', 'u1'), ('r', 'u1'), ('s', 'u1'), ('seed', 'u1')])
sys.path.insert(0, str(Path(__file__).parents[2] / 'geo/world'))
import rasters  # noqa: E402

heights, classes = rasters.metres(W, 'L0'), rasters.classes(W, 'L0')


def ground(x, z):
    return float(heights[int(z + 4096), int(x + 4608)])


def built(x, z, r=22):
    """Is a building within r metres? Surface class 9."""
    i, j = int(x + 4608), int(z + 4096)
    return bool((classes[max(0, j - r):j + r, max(0, i - r):i + r] == 9).any())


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
