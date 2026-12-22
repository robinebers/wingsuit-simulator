"""Places for cows, hikers and spectators on the real ground, and the paths that walkers follow.

Cows go to open grass: gentle slope, no trees, houses, roads or water nearby, green on the aerial photo. A herd is a few loose
clumps; the animals keep their distance and mostly stand along the slope, as cattle do. A few walk in file along a round trip.
Hikers walk on real paths from OpenStreetMap, people watch from the edge of the landing meadows.

usage: python -I ground.py <scratch dir> <public/world> <out.npz>
"""
import json
import sys
import time

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, gaussian_filter1d, maximum_filter

X0, Z0 = -4608.0, -4096.0
# name, x, z, animals, share of the brown breed, spread (m)
HERDS = [
    ('wengernalp', 660, -1880, 17, 0.25, 60), ('wengernalp west', 330, -1560, 9, 0.2, 42), ('mettlen', -300, -1010, 11, 0.6, 45), ('biglen', 1010, -1250, 8, 0.5, 40), ('scheidegg', 1560, -2150, 12, 0.35, 60),
    ('winteregg', -3424, -1408, 14, 0.3, 60), ('blumental', -4000, 240, 13, 0.75, 55), ('allmend', -3690, -560, 9, 0.4, 45), ('gimmelwald', -3420, 1680, 10, 0.5, 42), ('gimmeln', -3900, 1010, 9, 0.8, 50), ('spielboden', -4200, 1500, 8, 0.4, 45),
    ('stechelberg', -2400, 1500, 9, 0.35, 34), ('matten', -2330, 450, 8, 0.3, 34), ('sichellauenen', -1950, -150, 9, 0.6, 38), ('sandbach', -1900, -1480, 10, 0.25, 40), ('ruetti', -2070, -2250, 7, 0.5, 30),
]
# Files of walking cows: herd, animals, way points (x, z) of the round trip
FILES = [('wengernalp', 4, [(560, -1830), (690, -1760), (800, -1830), (740, -1940), (600, -1950)]), ('winteregg', 3, [(-3480, -1330), (-3390, -1290), (-3330, -1380), (-3400, -1470), (-3490, -1430)])]
# Paths worth walking: (x, z) near the start and the end, number of groups
TREKS = [
    ('muerren trail', (-2990, -60), (-3010, -2050), 5), ('northface trail', (-3560, 60), (-3700, -780), 3), ('gimmelwald', (-3180, 760), (-3330, 1760), 3),
    ('valley path', (-2620, 1150), (-2460, 470), 3), ('valley path north', (-1870, -1180), (-1820, -2300), 4), ('wengernalp', (560, -1420), (1650, -2020), 5), ('mettlen', (-420, -1120), (940, -1260), 3), ('allmendhubel', (-3560, -60), (-3010, -330), 2),
]


def load(S):
    dtm = np.asarray(np.load(S + '/raw/shared/dtm_L0_1m.npy', mmap_mode='r'), np.float32); dsm = np.asarray(np.load(S + '/raw/shared/dsm_L0_1m.npy', mmap_mode='r'), np.float32)
    foot = np.asarray(np.load(S + '/raw/shared/footprints_L0.npy', mmap_mode='r')) > 0
    rgb = np.load(S + '/raw/shared/ortho_L0_rgb.npy', mmap_mode='r'); k = rgb.shape[0] // 4096
    rgb = np.asarray(rgb[::k, ::k], np.float32)                                         # 2 m
    return dtm, dsm, foot, rgb


def pasture(dtm, dsm, foot, rgb, W):
    """Suitability on a 2 m grid, and the distance to the nearest road, house, tree or water in metres."""
    h = dtm.reshape(4096, 2, 4096, 2).mean((1, 3)); s = gaussian_filter(h, 2.0); gz, gx = np.gradient(s, 2.0); slope = np.hypot(gx, gz)
    veg = (dsm - dtm).reshape(4096, 2, 4096, 2).max((1, 3)); tree = veg > 0.9
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]; green = gaussian_filter(((g > r * 1.02) & (g > b * 1.10) & (g > 40)).astype(np.float32), 2.0) > 0.7
    block = foot.reshape(4096, 2, 4096, 2).any((1, 3)) | tree
    from PIL import Image, ImageDraw
    im = Image.new('L', (4096, 4096)); d = ImageDraw.Draw(im); v = json.load(open(W + '/vectors.json')); px = lambda p: [((p[i] - X0) / 2, (p[i + 2] - Z0) / 2) for i in range(0, len(p), 3)]
    for q in v['roads'] + v['rails']:
        if not q.get('t'): d.line(px(q['p']), fill=255, width=max(2, int(q.get('w', 2) / 2) + 1))
    for q in json.load(open(W + '/hydro.json'))['lakes']:
        for ring in q['rings'][:1]: d.polygon([((x - X0) / 2, (z - Z0) / 2) for x, z in ring], fill=255)
    road = np.asarray(im) > 0
    far = distance_transform_edt(~(block | road)) * 2
    return green & (slope < 0.42) & (far > 5), far, slope, gx, gz


def herd(rng, ok, far, slope, gx, gz, x, z, n, spread):
    """Clumps with a minimum distance between animals, facing along the slope and roughly the same way."""
    yy, xx = np.mgrid[0:4096, 0:4096][:, max(int((z - Z0) / 2) - 90, 0):int((z - Z0) / 2) + 90, max(int((x - X0) / 2) - 90, 0):int((x - X0) / 2) + 90]
    wx, wz = X0 + xx * 2 + 1, Z0 + yy * 2 + 1; m = ok[yy, xx]
    score = np.exp(-((wx - x) ** 2 + (wz - z) ** 2) / (2 * (spread * 1.6) ** 2)) * m * np.clip(far[yy, xx] / 14, 0.2, 1) * np.clip(1.3 - slope[yy, xx] * 2.6, 0.05, 1)
    if score.max() <= 0: return None
    # Move to the best open spot nearby.
    s = gaussian_filter(score, 6); i, j = np.unravel_index(s.argmax(), s.shape); cx, cz = wx[i, j], wz[i, j]; out = []; clumps = [(cx, cz)]
    while len(clumps) < max(2, n // 5): clumps.append((cx + rng.normal(0, spread * 0.55), cz + rng.normal(0, spread * 0.55)))
    a0 = rng.uniform(0, 2 * np.pi); tries = 0
    while len(out) < n and tries < 6000:
        tries += 1; c = clumps[rng.integers(len(clumps))]; r = abs(rng.normal(0, spread * (0.24 + tries / 9000))); a = rng.uniform(0, 2 * np.pi); px, pz = c[0] + r * np.cos(a), c[1] + r * np.sin(a)
        i, j = int((pz - Z0) / 2), int((px - X0) / 2)
        if not (0 <= i < 4096 and 0 <= j < 4096) or not ok[i, j] or far[i, j] < 6: continue
        if any((px - q[0]) ** 2 + (pz - q[1]) ** 2 < 4.2 ** 2 for q in out): continue
        # Heading along the contour, one of the two ways, most of the herd the same one.
        t = np.arctan2(-gz[i, j], gx[i, j]) if slope[i, j] > 0.05 else a0; t = np.pi / 2 - np.arctan2(gz[i, j], gx[i, j]) if slope[i, j] > 0.05 else a0
        if np.cos(t - a0) < 0: t += np.pi
        if rng.random() < 0.22: t += np.pi
        out.append((px, pz, float((t + rng.normal(0, 0.55)) % (2 * np.pi))))
    return (cx, cz), out


def route(net, a, b):
    """Shortest way along the path network between the nodes closest to two points."""
    import heapq
    nodes, adj = net; P = np.array(nodes)
    ia = int(np.hypot(P[:, 0] - a[0], P[:, 2] - a[1]).argmin()); ib = int(np.hypot(P[:, 0] - b[0], P[:, 2] - b[1]).argmin())
    best = {ia: 0.0}; prev = {}; q = [(0.0, ia)]
    while q:
        d, i = heapq.heappop(q)
        if i == ib: break
        if d > best[i]: continue
        for j, w in adj[i]:
            if d + w < best.get(j, 1e18): best[j] = d + w; prev[j] = i; heapq.heappush(q, (d + w, j))
    if ib not in best: return None
    out = [ib]
    while out[-1] != ia: out.append(prev[out[-1]])
    return P[out[::-1]]


def network(v):
    """Paths and tracks as a graph; ends that lie within 3 m of each other are joined."""
    nodes, adj, cell = [], [], {}
    def node(p):
        k = (round(p[0] / 3), round(p[2] / 3))
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for i in cell.get((k[0] + dx, k[1] + dz), ()):
                    if (nodes[i][0] - p[0]) ** 2 + (nodes[i][2] - p[2]) ** 2 < 9: return i
        nodes.append(p); adj.append([]); cell.setdefault(k, []).append(len(nodes) - 1); return len(nodes) - 1
    prefer = dict(path=1.0, footway=1.0, track=1.05, service=1.4, unclassified=1.8, residential=1.8, steps=1.3, pedestrian=1.1, living_street=1.5)
    for r in v['roads']:
        if r['k'] not in prefer or r.get('t'): continue
        p = np.array(r['p']).reshape(-1, 3); ids = [node(tuple(q)) for q in p]
        for i, j in zip(ids[:-1], ids[1:]):
            if i != j: w = np.linalg.norm(np.subtract(nodes[i], nodes[j])) * prefer[r['k']]; adj[i].append((j, w)); adj[j].append((i, w))
    return nodes, adj


def even(p, step, soft=2.0, closed=False):
    """Evenly spaced points with rounded corners."""
    p = np.asarray(p, float)
    if closed: p = np.concatenate([p, p[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, [0, -1]], axis=0).T))]; s = np.arange(0, d[-1], step); q = np.stack([np.interp(s, d, p[:, k]) for k in range(p.shape[1])], 1)
    return gaussian_filter1d(q, soft / step, axis=0, mode='wrap' if closed else 'nearest')


def main():
    t0 = time.time(); S, W, dst = sys.argv[1:4]; rng = np.random.default_rng(12); dtm, dsm, foot, rgb = load(S)
    ok, far, slope, gx, gz = pasture(dtm, dsm, foot, rgb, W); ground = lambda x, z: float(dtm[int(np.clip(z - Z0, 0, 8191)), int(np.clip(x - X0, 0, 8191))])
    print('pasture', round(ok.mean() * 100, 1), '% of L0', round(time.time() - t0, 1), 's', flush=True)
    herds, out, arrays = [], dict(herds=[], people=[], paths=[]), {}
    for name, x, z, n, brown, spread in HERDS:
        r = herd(rng, ok, far, slope, gx, gz, x, z, n, spread)
        if r is None: print('no pasture at', name); continue
        (cx, cz), cows = r; dist = np.hypot(cx - x, cz - z)
        print(f'{name:16s} {len(cows):2d}/{n} cows at {cx:6.0f} {cz:6.0f} ({dist:4.0f} m from the plan), {ground(cx, cz):.0f} m, slope {np.mean([slope[int((q[1] - Z0) / 2), int((q[0] - X0) / 2)] for q in cows]) if cows else 0:.2f}')
        # x, z, heading, time offset, seed, breed (1 brown)
        out['herds'].append(dict(name=name, center=[round(float(cx), 1), round(ground(cx, cz), 1), round(float(cz), 1)],
                                 cows=[[round(float(a), 2), round(float(b), 2), round(float(c), 3), round(float(rng.random()), 3), round(float(rng.random()), 4), int(rng.random() < brown)] for a, b, c in cows]))
    k = 0
    def add(name, kind, p, extra):
        nonlocal k; arrays[f'p{k}'] = p.astype(np.float32); out['paths'].append(dict(name=name, kind=kind, step=2.0, index=k, count=len(p), length=round(2.0 * len(p), 1), **extra)); k += 1
    for name, n, way in FILES:
        q = even([(a, b) for a, b in way], 2.0, 9.0, closed=True); q = np.stack([q[:, 0], [ground(*c) for c in q], q[:, 1]], 1); add(name + ' file', 'cows', q, dict(n=n, closed=True))
    net = network(json.load(open(W + '/vectors.json')))
    for name, a, b, groups in TREKS:
        p = route(net, a, b)
        if p is None: print('no way for', name); continue
        q = even(p, 2.0, 1.5); g = np.array([ground(c[0], c[2]) for c in q]); steep = np.abs(np.diff(gaussian_filter1d(g, 2))) / 2.0
        print(f'{name:18s} {2 * len(q):5d} m, {q[0, 1]:.0f} to {q[-1, 1]:.0f} m, steepest {steep.max():.2f}, start off by {np.hypot(q[0, 0] - a[0], q[0, 2] - a[1]):.0f} m, end {np.hypot(q[-1, 0] - b[0], q[-1, 2] - b[1]):.0f} m')
        add(name, 'hikers', q, dict(groups=groups))
    # Spectators at the edge of the meadows people land on, in loose groups facing the middle.
    for l in json.load(open(W + '/exits.json'))['landings']:
        if l['id'] not in ('stechelberg', 'stechelberg-south', 'stechelberg-station', 'staubbach', 'sandbach', 'truemmelbach-north', 'aegertenbach'): continue
        best = None
        for _ in range(500):
            a = rng.uniform(0, 2 * np.pi); r = l['radius'] * rng.uniform(0.62, 1.05); x, z = l['x'] + r * np.cos(a), l['z'] + r * np.sin(a); i, j = int((z - Z0) / 2), int((x - X0) / 2)
            if not ok[i, j] or not 5 < far[i, j] < 22: continue
            s = -abs(far[i, j] - 9) - 20 * slope[i, j]
            if best is None or s > best[0]: best = (s, x, z)
        if best is None: print('no place to watch at', l['id']); continue
        _, x, z = best; who = []
        for _ in range({'stechelberg': 5, 'staubbach': 4}.get(l['id'], 3)):
            for _ in range(60):
                px, pz = x + rng.normal(0, 2.2), z + rng.normal(0, 2.2)
                if all(np.hypot(px - q[0], pz - q[1]) > 1.1 for q in who) and ok[int((pz - Z0) / 2), int((px - X0) / 2)]: break
            who.append([round(px, 2), round(pz, 2), round(float(np.arctan2(l['x'] - px, -(l['z'] - pz)) % (2 * np.pi)), 3), round(float(rng.random()), 3), round(float(rng.random()), 4), int(rng.integers(0, 3))])
        out['people'].append(dict(name=l['id'], center=[round(x, 1), round(ground(x, z), 1), round(z, 1)], meadow=[l['x'], l['y'], l['z'], l['radius']], list=who)); print('watching at', l['id'], [round(x), round(z)], len(who))
    np.savez_compressed(dst, info=json.dumps(out), **arrays); print(sum(len(h['cows']) for h in out['herds']), 'cows,', round(time.time() - t0, 1), 's')
    if len(sys.argv) > 4:
        from PIL import Image, ImageDraw
        o = np.clip(rgb[::2, ::2] * 1.25, 0, 255).astype(np.uint8); o = np.where(ok[::2, ::2, None], (o * 0.7 + np.array([0, 60, 0])).astype(np.uint8), o); im = Image.fromarray(o); d = ImageDraw.Draw(im); q = lambda x, z: ((x - X0) / 4, (z - Z0) / 4)
        for p in out['paths']: a = arrays[f"p{p['index']}"]; d.line([q(c[0], c[2]) for c in a], fill=(255, 60, 200) if p['kind'] == 'hikers' else (255, 160, 0), width=2)
        for h in out['herds']:
            for c in h['cows']: x, z = q(c[0], c[1]); d.rectangle((x - 1, z - 1, x + 1, z + 1), fill=(255, 255, 0))
            d.text(q(h['center'][0] + 20, h['center'][2]), h['name'], fill=(255, 255, 255))
        for h in out['people']: x, z = q(h['center'][0], h['center'][2]); d.ellipse((x - 5, z - 5, x + 5, z + 5), outline=(0, 255, 255), width=2)
        im.save(sys.argv[4])


if __name__ == '__main__':
    main()
