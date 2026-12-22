"""Plans the scripted flights: the lowest path a wingsuit can fly over ground and trees along a hand-drawn track.

The track is drawn on the map as (x, z, clearance in metres). Along it a linear program finds the lowest height profile that
keeps the clearance and stays flyable: never flatter than the glide, never steeper than a dive, with limited pull-ups and
push-overs. tools/tests/sim/lines.test.mjs then flies the result with the real physics.

usage: python -I plan-lines.py <public_world_dir> <starts.json> <out.json>
Needs numpy and scipy. starts.json comes from make-lines.mjs (the first seconds of a hands-off exit).
"""
import gzip, json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, eye, hstack, vstack

W, STARTS, OUT = sys.argv[1:4]
STEP = 5.0

# Every line: exit, control points after the exit as (x, z, clearance), distance to the ground at which to throw the
# parachute, and the meadow. An optional fourth number lifts the path to at least this elevation.
LINES = {
    'expert': dict(
        title='Glacier and gorge', alias=['base', 'full', 'glacier', 'gorge'], exit='jungfrau', light=(260, 1100),
        track=[(2120, 2280, 60), (2060, 1960, 40), (1980, 1700, 16), (1800, 1530, 15), (1560, 1330, 15), (1290, 1070, 15), (1000, 770, 20), (690, 440, 40), (360, 120, 60), (20, -90, 60),
               (-330, -190, 55), (-700, -300, 55), (-1080, -420, 60), (-1430, -600, 90), (-1740, -740, 200), (-1950, -850, 215)],
        land=(-1970, -1058)),
    'valley': dict(
        title='Jungfrau to Staubbachfall', alias=['long', 'glide'], exit='jungfrau',
        track=[(1980, 1900, 120), (1700, 1350, 40), (1330, 820, 40), (880, 180, 60), (380, -480, 60), (-130, -1130, 40), (-640, -1780, 25), (-1130, -2380, 25), (-1560, -2780, 150),
               (-1880, -2940, 210), (-2070, -2900, 215), (-2125, -2810, 215)],
        land=(-2026, -2722)),
    'slabs': dict(
        title='Silberhorn to Mürrenbachfall', alias=['silberhorn'], exit='silberhorn',
        track=[(1000, 2890, 40), (520, 2860, 25), (60, 2790, 18), (-400, 2640, 14), (-860, 2480, 12), (-1270, 2300, 18), (-1620, 2080, 60),
               (-2050, 1700, 150), (-2480, 1290, 200), (-2748, 975, 200), (-2778, 790, 200), (-2680, 560, 215)],
        land=(-2348, 584)),
    # Along the wall above the valley: x follows the rock at flying height, `hug` metres away from it.
    'wall': dict(
        title='Mürren wall', alias=['proximity', 'falls'], exit='muerren', hug=13, glide=0.42, z=(-1330, -1780), early=50,
        track=[(-2130, -1910, 140), (-1990, -2010, 210)], land=(-1762, -1810)),
    'trees': dict(
        title='Treetops of Wengen', alias=['forest', 'treetops'], exit='jungfrau',
        track=[(1960, 1880, 120), (1640, 1240, 60), (1220, 520, 60), (760, -160, 60), (260, -720, 60), (-230, -1110, 40), (-640, -1450, 18), (-820, -1830, 12), (-960, -2230, 11),
               (-1110, -2600, 11), (-1270, -2900, 14), (-1450, -3010, 60), (-1640, -2990, 165)],
        land=(-1714, -2730)),
}


def read_heights():
    m = json.load(open(f'{W}/heights.json'))['levels']['L0']
    n, t = m['size'], m['tile']
    H = np.empty((n, n), np.uint16)

    def one(e):
        b = np.frombuffer(gzip.decompress(open(f"{W}/{e['file']}", 'rb').read()), np.uint8)
        z = b[:t * t].astype(np.uint16) | (b[t * t:].astype(np.uint16) << 8)
        r = ((z >> 1) ^ (0 - (z & 1)).astype(np.uint16)).reshape(t, t)
        v = np.cumsum(np.cumsum(r, 0, dtype=np.uint16), 1, dtype=np.uint16)
        H[e['ty'] * t:e['ty'] * t + t, e['tx'] * t:e['tx'] * t + t] = v
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, m['tiles']))
    return H, m


def read_trees():
    m = json.load(open(f'{W}/trees.json'))
    a = np.frombuffer(gzip.decompress(open(f"{W}/{m['file']}", 'rb').read()), np.dtype([('x', '<f4'), ('z', '<f4'), ('h', 'u1'), ('r', 'u1'), ('s', 'u1'), ('q', 'u1')]))
    return a[a['s'] != 3]


H, M = read_heights()
T = read_trees()
SCALE = (M['max'] - M['min']) / 65535


def ground(x, z):
    u = np.clip(x - M['x0'] - .5, 0, M['size'] - 1.001)
    v = np.clip(z - M['z0'] - .5, 0, M['size'] - 1.001)
    i, j = u.astype(int), v.astype(int)
    a, b = u - i, v - j
    h = lambda q, p: H[q, p].astype(np.float64)
    return M['min'] + SCALE * ((h(j, i) * (1 - a) + h(j, i + 1) * a) * (1 - b) + (h(j + 1, i) * (1 - a) + h(j + 1, i + 1) * a) * b)


def shadow_top(x, z, azimuth=128.0, elevation=36.0):
    """Elevation above which a point is lit by the sun (default: the morning sun the game starts with)."""
    a, t = np.radians(azimuth), np.tan(np.radians(elevation))
    d = np.arange(4, 3000, 4.0)
    return np.max(ground(x[:, None] + np.sin(a) * d, z[:, None] - np.cos(a) * d) - d * t, 1)


def tops(x, z, near, reach=6.0):
    """Highest tree tip within reach of every path point, or the ground."""
    top = ground(x, z)
    cell = {}
    for i in range(len(x)):
        cell.setdefault((int(x[i] // 16), int(z[i] // 16)), []).append(i)
    ty = ground(near['x'].astype(float), near['z'].astype(float)) + near['h'] * .25
    for tx, tz, h, r in zip(near['x'], near['z'], ty, near['r'] * .1):
        a, b = int(tx // 16), int(tz // 16)
        for p in range(a - 1, a + 2):
            for q in range(b - 1, b + 2):
                for i in cell.get((p, q), ()):
                    if h > top[i] and (x[i] - tx) ** 2 + (z[i] - tz) ** 2 < (reach + r) ** 2:
                        top[i] = h
    return top


def hug_track(L, start):
    """Closest smooth track along the wall for a pilot who comes down at a steady glide: x as a function of z."""
    z0, z1 = L['z']
    z = np.arange(z0, z1, -5.0)
    y = start[-1][1] - 70 - (start[-1][2] - z) * L['glide']  # the start arc costs about 70 m more than the glide
    xs = np.arange(-2700, -1900, 1.0)
    G = ground(np.repeat(xs[None], len(z), 0), np.repeat(z[:, None], len(xs), 1))
    # Easternmost rock at flying height, with trees that stand on it counted as rock.
    near = T[(T['x'] > -2700) & (T['x'] < -1900) & (T['z'] < z0 + 20) & (T['z'] > z1 - 20)]
    ty = ground(near['x'].astype(float), near['z'].astype(float)) + near['h'] * .25
    wall = np.array([xs[np.nonzero(G[i] > y[i] - 6)[0].max()] for i in range(len(z))])
    for i in range(len(z)):
        t = (np.abs(near['z'] - z[i]) < 6) & (ty > y[i] - 5)
        if t.any():
            wall[i] = max(wall[i], (near['x'][t] + near['r'][t] * .1).max())
    want = maximum_filter1d(wall, 9) + L['hug']
    n = len(z)
    D2 = diags([1., -2., 1.], [0, 1, 2], (n - 2, n)) / 25
    r = linprog(np.ones(n), A_ub=vstack([D2, -D2]), b_ub=np.full(2 * (n - 2), 1 / 330), bounds=[(v, None) for v in want], method='highs')
    print(f'  wall track: distance to the rock median {np.median(r.x - wall):.0f} m, closest {np.min(r.x - wall):.0f} m')
    return [(a, b, 25.0) for a, b in zip(r.x[::10], z[::10])]


def plan(name, L, start):
    s0 = np.array(start)  # x, y, z every quarter second of the hands-off exit, from second 3
    fixed = s0[:, [0, 2]]
    if 'hug' in L:
        L = {**L, 'track': hug_track(L, start) + L['track']}
    pts = np.vstack([fixed[::4], [[p[0], p[1]] for p in L['track']]])
    clear = np.concatenate([np.full(len(fixed[::4]), 0.), [p[2] for p in L['track']]])
    floor = np.concatenate([np.full(len(fixed[::4]), -1e9), [p[3] if len(p) > 3 else -1e9 for p in L['track']]])
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    k = d ** 1.0
    cx, cz = CubicSpline(k, pts[:, 0]), CubicSpline(k, pts[:, 1])
    u = np.linspace(0, k[-1], int(k[-1] / 2))
    x, z = cx(u), cz(u)
    # Equal steps, then take the corners out of the turns without moving the start.
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
    n = int(s[-1] / STEP) + 1
    at = np.arange(n) * STEP
    x, z, uu = np.interp(at, s, x), np.interp(at, s, z), np.interp(at, s, u)
    keep = np.clip((at - 25) / 80, 0, 1)
    sx, sz = gaussian_filter1d(x, 9, mode='nearest'), gaussian_filter1d(z, 9, mode='nearest')
    x, z = x + (sx - x) * keep, z + (sz - z) * keep
    c, fl = np.interp(uu, k, clear), np.interp(uu, k, floor)

    # Ground and treetops under a strip as wide as the pilot plus some air.
    hx, hz = np.gradient(x), np.gradient(z)
    l = np.hypot(hx, hz)
    nx, nz = -hz / l, hx / l
    side = np.arange(-8, 8.1, 2)
    g = np.max([ground(x + nx * o, z + nz * o) for o in side], 0) if 'hug' not in L else ground(x, z)
    near = T[(T['x'] > x.min() - 12) & (T['x'] < x.max() + 12) & (T['z'] > z.min() - 12) & (T['z'] < z.max() + 12)]
    top = np.maximum(g, tops(x, z, near))
    env = maximum_filter1d(top, 3)

    # The linear program: heights y, as low as possible.
    y0 = np.interp(at, np.concatenate([[0], np.cumsum(np.hypot(*np.diff(fixed, axis=0).T))]), s0[:, 1])
    m0 = int(np.hypot(*np.diff(fixed, axis=0).T).sum() / STEP)  # samples that repeat the exit
    D1 = diags([-1., 1.], [0, 1], (n - 1, n)) / STEP
    D2 = diags([1., -2., 1.], [0, 1, 2], (n - 2, n)) / STEP ** 2
    # Pull-up and push-over in 1/m at about 65 m/s: 1.1 g more and 0.55 g less than straight flight.
    up, down = 1.1 * 9.81 / 65 ** 2, 0.55 * 9.81 / 65 ** 2
    ramp = np.clip((at[:-2] - (m0 - 2) * STEP) / 60, 0, 1)
    flat, steep = L.get('glide', 0.385), 1.25
    # Fresh off the rock the suit is slow and cannot glide yet.
    late = np.clip(at[:-1] - m0 * STEP, 0, None)
    sl = np.where(np.arange(n - 1) >= m0 - 1, -(flat + 0.55 * np.exp(-late / 130)), 9)
    st = np.where(np.arange(n - 1) > m0 + 20, -steep, -9)
    A = vstack([D1, -D1, D2, -D2])
    b = np.concatenate([sl, -st, np.where(ramp > 0, up, 9), np.where(ramp > 0, down, 9)])
    want = np.maximum(env + c * np.clip((at - m0 * STEP) / 150, 0, 1), fl)
    if 'light' in L:
        # The body in the sun, the ground below still in shade.
        a, e = L['light']
        lit = (at > a) & (at < e)
        want = np.where(lit, np.maximum(want, shadow_top(x, z) + 5), want)
    want[:m0 + 2] = -1e9
    miss = 200.0  # price for every metre below the wanted clearance, so that a tight spot shows up as a number
    A = vstack([A, -eye(n)])
    slack = vstack([csr_matrix((A.shape[0] - n, n)), -eye(n)])
    A = hstack([A, slack]).tocsr()
    b = np.concatenate([b, -want])
    bounds = [(y0[i], y0[i]) if i < m0 else (None, None) for i in range(n)] + [(0, None)] * n
    r = linprog(np.concatenate([np.ones(n), np.full(n, miss)]), A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if r.status:
        raise SystemExit(f'{name}: {r.message}')
    y, sk = r.x[:n], r.x[n:]
    y = np.where(at > m0 * STEP + 30, gaussian_filter1d(y, 3, mode='nearest'), y)
    slope = np.degrees(np.arctan(np.gradient(y, STEP)))
    turn = np.gradient(np.unwrap(np.arctan2(hz, hx)), STEP)
    print(f"{name:8s} {at[-1] / 1000:.2f} km, {y[0]:.0f} -> {y[-1]:.0f} m, mean 1:{at[-1] / (y[0] - y[-1]):.2f}, steepest {slope.min():.0f}, "
          f"tightest turn radius {1 / np.abs(turn[20:-5]).max():.0f} m, clearance over tops min {np.min((y - env)[m0 + 30:]):.0f} median {np.median((y - env)[m0 + 30:]):.0f}, "
          f"short of the wanted clearance by {sk.max():.0f} m at {at[sk.argmax()]:.0f} m ({x[sk.argmax()]:.0f}, {z[sk.argmax()]:.0f}), end {y[-1] - g[-1]:.0f} m above ground")
    pick = np.unique(np.concatenate([np.arange(0, n, 5), [n - 1]]))
    path = np.round(np.stack([x, y, z], 1)[pick], 1)
    return dict(name=name, title=L['title'], alias=L['alias'], exit=L['exit'], land=dict(x=L['land'][0], z=L['land'][1]), early=L.get('early', 45), path=path.ravel().tolist(),
                profile=dict(s=at[::4].tolist(), y=y[::4].round(1).tolist(), ground=g[::4].round(1).tolist(), top=env[::4].round(1).tolist()))


starts = json.load(open(STARTS))
with ThreadPoolExecutor(4) as ex:
    out = list(ex.map(lambda kv: plan(kv[0], kv[1], starts[kv[1]['exit']]), LINES.items()))
json.dump(out, open(OUT, 'w'))
