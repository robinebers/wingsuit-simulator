"""Railway and road lines as evenly spaced points, routed over the real tracks and streets of public/world/vectors.json.

usage: python -I lines.py <scratch dir> <public/world> <out.npz> [picture.png]
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ground import X0, Z0, even

STEP = 3.0
# name, gauge, livery, from, to (x, z), cars per train, speed m/s, seconds in the station
RAILS = [
    ('wab lower', 0.8, 'wab', (-2010, -3560), (-1040, -4640), 2, 5.0, 45), ('wab middle', 0.8, 'wab', (-960, -4560), (430, -1408), 2, 5.4, 50), ('wab upper', 0.8, 'wab', (640, -1408), (1950, -2420), 2, 5.4, 50),
    ('blm north', 1.0, 'blm', (-3355, -3730), (-2985, -2150), 1, 7.2, 55), ('blm south', 1.0, 'blm', (-2950, -1960), (-2850, -75), 1, 7.2, 55), ('jb', 1.0, 'jb', (2070, -2390), (2700, -1390), 2, 6.5, 60),
]
ROAD = ('valley road', (-1985, -3330), (-2412, 1985))


def graph(items, snap=2.5, cost=lambda r: 1.0):
    nodes, adj, cell = [], [], {}
    def node(p):
        k = (round(p[0] / snap), round(p[2] / snap))
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for i in cell.get((k[0] + dx, k[1] + dz), ()):
                    if (nodes[i][0] - p[0]) ** 2 + (nodes[i][2] - p[2]) ** 2 < snap * snap: return i
        nodes.append(tuple(p)); adj.append([]); cell.setdefault(k, []).append(len(nodes) - 1); return len(nodes) - 1
    for r in items:
        p = np.array(r['p']).reshape(-1, 3); ids = [node(q) for q in p]; flag = 1 if r.get('t') else 0
        for i, j in zip(ids[:-1], ids[1:]):
            if i != j: w = float(np.linalg.norm(np.subtract(nodes[i], nodes[j]))) * cost(r); adj[i].append((j, w, flag)); adj[j].append((i, w, flag))
    return nodes, adj


def route(net, a, b):
    import heapq
    nodes, adj = net; P = np.array(nodes); ia, ib = (int(np.hypot(P[:, 0] - q[0], P[:, 2] - q[1]).argmin()) for q in (a, b)); best = {ia: 0.0}; prev = {}; q = [(0.0, ia)]
    while q:
        d, i = heapq.heappop(q)
        if i == ib: break
        if d > best[i]: continue
        for j, w, fl in adj[i]:
            if d + w < best.get(j, 1e18): best[j] = d + w; prev[j] = (i, fl); heapq.heappush(q, (d + w, j))
    if ib not in best: return None, None
    out, tun = [ib], []
    while out[-1] != ia: i, fl = prev[out[-1]]; out.append(i); tun.append(fl)
    return P[out[::-1]], np.array(tun[::-1] + [0])


def main():
    t0 = time.time(); S, W, dst = sys.argv[1:4]; v = json.load(open(W + '/vectors.json')); info = dict(list=[]); arrays = {}
    dtm0 = np.load(S + '/raw/shared/dtm_L0_1m.npy', mmap_mode='r'); dtm1 = np.load(S + '/raw/shared/dtm_L1_2m.npy', mmap_mode='r')
    def ground(x, z):
        if X0 + 1 < x < X0 + 8191 and Z0 + 1 < z < Z0 + 8191: return float(dtm0[int(z - Z0), int(x - X0)])
        return float(dtm1[int((z + 8192) / 2), int((x + 8192) / 2)])
    def add(name, kind, p, tunnel, lift, sigma, extra):
        """p: raw route with the elevation of the survey (bridges span straight), smoothed to what a train or car can follow."""
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, [0, 2]], axis=0).T))]; q = even(p, STEP, 4.0); n = len(q); s = np.arange(n) * STEP; tun = np.interp(s, d, tunnel) > 0.5
        g = np.array([ground(a, c) for a, _, c in q]); y = np.interp(s, d, p[:, 1])
        if tun.any(): y[tun] = np.interp(s[tun], s[~tun], y[~tun])
        y = median_filter(y, int(2.2 * sigma / STEP) | 1, mode='nearest'); q[:, 1] = gaussian_filter1d(y, sigma / STEP, mode='nearest') + lift
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        arrays[f"p{len(info['list'])}"] = q; info['list'].append(dict(name=name, kind=kind, step=STEP, **extra)); grade = np.abs(np.diff(q[:, 1])) / STEP
        print(f"{name:12s} {L[-1]:6.0f} m, {q[0, 1]:5.0f} to {q[-1, 1]:5.0f} m, steepest {grade.max() * 100:3.0f} %, over the ground {' '.join(f'{k:.2f}' for k in np.percentile((q[:, 1] - g)[~tun], (2, 10, 50, 90, 98)))} m (2 10 50 90 98 %), tunnel {tun.mean() * 100:.0f} %"
              f", ends off by {np.hypot(q[0, 0] - extra['a'][0], q[0, 2] - extra['a'][1]):.0f} / {np.hypot(q[-1, 0] - extra['b'][0], q[-1, 2] - extra['b'][1]):.0f} m")
        info['list'][-1]['tunnels'] = spans(tun)
        for k in 'ab': del info['list'][-1][k]
    def spans(m):
        e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])); return [[int(a * STEP), int(b * STEP)] for a, b in zip(e[::2], e[1::2])]
    nets = {g: graph([r for r in v['rails'] if r['k'] == 'narrow_gauge' and abs(r.get('gauge', 1.0) - g) < 0.05]) for g in (0.8, 1.0)}
    for name, gauge, livery, a, b, cars, speed, dwell in RAILS:
        p, t = route(nets[gauge], a, b)
        if p is None: print('no track for', name); continue
        add(name, 'rail', p, t, 0.22, 18.0, dict(livery=livery, cars=cars, speed=speed, dwell=dwell, a=a, b=b))
    pref = dict(secondary=1.0, tertiary=1.0, unclassified=1.25, residential=1.6, service=4.0); net = graph([r for r in v['roads'] if r['k'] in pref], cost=lambda r: pref[r['k']]); p, t = route(net, ROAD[1], ROAD[2])
    add(ROAD[0], 'road', p, t, 0.03, 5.0, dict(a=ROAD[1], b=ROAD[2]))
    # Speed along the road: slow in bends and among the houses.
    q = arrays[f"p{len(info['list']) - 1}"]; h = np.unwrap(np.arctan2(np.gradient(gaussian_filter1d(q[:, 0], 2)), np.gradient(gaussian_filter1d(q[:, 2], 2)))); bend = np.abs(gaussian_filter1d(np.gradient(h) / STEP, 2)); vmax = np.minimum(np.sqrt(1.9 / np.maximum(bend, 1e-4)), 15.5)
    foot = np.load(S + '/raw/shared/footprints_L0.npy', mmap_mode='r')
    for i, (x, _, z) in enumerate(q):
        a, b = int(z - Z0), int(x - X0)
        if 0 < a < 8191 and 0 < b < 8191: vmax[i] = min(vmax[i], 15.5 - 6.0 * min(np.asarray(foot[max(a - 25, 0):a + 25, max(b - 25, 0):b + 25]).mean() * 6, 1))
    vmax = np.maximum(gaussian_filter1d(vmax, 6), 4.0); clock = np.r_[0, np.cumsum(STEP / (0.5 * (vmax[1:] + vmax[:-1])))]; arrays['road_clock'] = clock.astype(np.float32)
    print(f'driving time {clock[-1]:.0f} s, {vmax.min() * 3.6:.0f} to {vmax.max() * 3.6:.0f} km/h')
    np.savez_compressed(dst, info=json.dumps(info), **{k: a.astype(np.float32) for k, a in arrays.items()}); print(round(time.time() - t0, 1), 's')
    if len(sys.argv) > 4:
        from PIL import Image, ImageDraw
        o = np.load(S + '/raw/shared/ortho_L1_rgb.npy', mmap_mode='r'); im = Image.fromarray(np.clip(np.asarray(o[::4, ::4]).astype(float) * 1.2, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
        for i, l in enumerate(info['list']): c = dict(wab=(0, 255, 0), blm=(255, 0, 255), jb=(255, 0, 0)).get(l.get('livery'), (255, 200, 0)); a = arrays[f'p{i}']; d.line([((x + 8192) / 8, (z + 8192) / 8) for x, _, z in a], fill=c, width=2); d.ellipse([(a[0, 0] + 8192) / 8 - 4, (a[0, 2] + 8192) / 8 - 4, (a[0, 0] + 8192) / 8 + 4, (a[0, 2] + 8192) / 8 + 4], outline=(255, 255, 255))
        im.crop((560, 380, 1420, 1360)).save(sys.argv[4])


if __name__ == '__main__':
    main()
