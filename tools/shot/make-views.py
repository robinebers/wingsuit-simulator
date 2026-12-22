"""Computes tools/shot/views.json from the real terrain, so that no camera is underground and every target is visible.

    $S/env/geo/bin/python -I tools/shot/make-views.py $S $P/tools/shot/views.json

Also writes $S/raw/shot/terrain.json + .bin (surface heights and aerial photo) for the reference pictures that
`shot.mjs --mock` renders from the same cameras.
"""
import json
import os
import sys
import numpy as np
from scipy import ndimage as nd

S, OUT = sys.argv[1], sys.argv[2]
SH = S + '/raw/shared/'
load = lambda n: np.load(SH + n, mmap_mode='r')
dtm, dsm = load('dtm_L0_1m.npy'), load('dsm_L0_1m.npy')      # 1 m, x0 -4608, z0 -4096
dtm1, dsm1 = load('dtm_L1_2m.npy'), load('dsm_L1_2m.npy')    # 2 m, x0 -8192, z0 -8192
foot = load('footprints_L0.npy')
photo = load('ortho_L0_rgb.npy')                              # 0.5 m, x0 -4608, z0 -4096


def sample(a0, a1, x, z):
    """Bilinear height. The inner raster where it exists, the outer one elsewhere. Works on arrays."""
    x, z = np.broadcast_arrays(np.asarray(x, 'f8'), np.asarray(z, 'f8'))
    out = np.empty(x.shape)
    inner = (x > -4607) & (x < 3583) & (z > -4095) & (z < 4095)
    for a, x0, z0, cell, m in ((a0, -4608, -4096, 1, inner), (a1, -8192, -8192, 2, ~inner)):
        if not m.any():
            continue
        u, v = np.clip((x[m] - x0) / cell - 0.5, 0, 8190.999), np.clip((z[m] - z0) / cell - 0.5, 0, 8190.999)
        i, j = u.astype(int), v.astype(int)
        f, g = u - i, v - j
        out[m] = (a[j, i] * (1 - f) + a[j, i + 1] * f) * (1 - g) + (a[j + 1, i] * (1 - f) + a[j + 1, i + 1] * f) * g
    return out if out.shape else float(out)


ground = lambda x, z: sample(dtm, dtm1, x, z)       # bare terrain
surface = lambda x, z: np.maximum(sample(dsm, dsm1, x, z), sample(dtm, dtm1, x, z))  # with trees and buildings


def look(p, t):
    d = np.subtract(t, p)
    return float(np.degrees(np.arctan2(d[0], -d[2])) % 360), float(np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2]))))


def clearance(p, r=60):
    """Distance from p to the nearest surface sample within r metres."""
    g = np.arange(-r, r + 1.0)
    X, Z = np.meshgrid(p[0] + g, p[2] + g)
    Y = surface(X, Z)
    return float(np.sqrt((X - p[0]) ** 2 + (Z - p[2]) ** 2 + np.minimum(0, Y - p[1]) ** 2).min())


def blocked(p, t, margin=0.0):
    """First distance along p->t that is under the surface, or None when the target is visible."""
    d = np.subtract(t, p)
    L = np.linalg.norm(d)
    s = np.arange(0.5, L - margin, 0.5)
    q = np.asarray(p)[None] + d[None] / L * s[:, None]
    hit = np.nonzero(surface(q[:, 0], q[:, 2]) > q[:, 1])[0]
    return None if not len(hit) else float(s[hit[0]])


def window(a, x0, x1, z0, z1):
    return np.asarray(a[z0 + 4096:z1 + 4096, x0 + 4608:x1 + 4608], 'f4')


def slope_dirs(h, cell=1.0):
    gz, gx = np.gradient(h, cell)
    return gx, gz, np.degrees(np.arctan(np.hypot(gx, gz)))


views = {}


def add(name, p, yaw, pitch, fov, what, **kw):
    p = [round(float(v), 1) for v in p]
    views[name] = dict(pos=p, yaw=yaw if isinstance(yaw, str) else round(float(yaw) % 360, 1),
                       pitch=pitch if isinstance(pitch, str) else round(float(pitch), 1), fov=fov, what=what, **kw)


def add_target(name, p, t, fov, what, margin=3.0, dyaw=0, dpitch=0, **kw):
    b = blocked(p, t, margin)
    if b is not None:
        print(f'  ! {name}: target hidden after {b:.0f} m of {np.linalg.norm(np.subtract(t, p)):.0f} m')
    y, a = look(p, t)
    add(name, p, y + dyaw, a + dpitch, fov, what, **kw)


# --- Summit -----------------------------------------------------------------------------------------------------------
w = window(dtm, 1900, 2500, 2700, 3200)
j, i = np.unravel_index(np.argmax(w), w.shape)
sx, sz, sy = 1900 + i + 0.5, 2700 + j + 0.5, float(w[j, i])
print(f'Jungfrau summit {sy:.1f} m at x {sx} z {sz}')
# The exit: of all places above 3,900 m near the summit the one where the ground falls away best towards the valley.
def drop_line(x, z, yaw, r):
    a_ = np.radians(yaw)
    return ground(np.asarray(x)[..., None] + np.sin(a_) * r, np.asarray(z)[..., None] - np.cos(a_) * r)


gx_, gz_ = np.meshgrid(np.arange(1500, 2600, 6.0), np.arange(2300, 3500, 6.0))
hh_ = ground(gx_, gz_)
r = np.array([10, 20, 40, 80, 150, 300, 600, 1000.0])
need = np.array([6, 25, 65, 130, 200, 290, 450, 650.0])      # metres a wingsuit has fallen after r metres, with reserve
best = None
for yaw in range(285, 326, 5):
    m = ((hh_[..., None] - drop_line(gx_, gz_, yaw, r)) / need).min(-1)
    m[hh_ < 3900] = 0
    j, i = np.unravel_index(np.argmax(m), m.shape)
    if best is None or m[j, i] > best[0]:
        best = (float(m[j, i]), float(gx_[j, i]), float(gz_[j, i]), yaw)
_, ex, ez, eyaw = best
print(f'exit at x {ex} z {ez}, {ground(ex, ez):.0f} m, heading {eyaw}: falls {np.round(ground(ex, ez) - drop_line(ex, ez, eyaw, r)).astype(int).tolist()} m after {r.astype(int).tolist()} m ({best[0]:.2f} of what a suit needs)')
# The game's own exits win over the calculated one.
exits_file = os.path.join(os.path.dirname(OUT), '../../public/world/exits.json')
game_exits = json.load(open(exits_file))['exits'] if os.path.exists(exits_file) else []
if game_exits:
    ex, ez, eyaw = game_exits[0]['x'], game_exits[0]['z'], game_exits[0]['heading']
add('jungfrau-exit', [ex, ground(ex, ez) + 2.0, ez], eyaw, -20, 75, 'exit on the Jungfrau, in the direction of the jump')
for g in game_exits[1:]:
    h_ = np.radians(g['heading'])
    for d_ in np.arange(0, 8, 0.5):              # a tree or rock may stand right beside the edge: step forward until the view is free
        p = [g['x'] + np.sin(h_) * d_, g['y'] + 2.0, g['z'] - np.cos(h_) * d_]
        if clearance(p, 20) >= 1.6:
            break
    add(f"exit-{g['id']}", p, g['heading'], -20, 75, f"exit {g['name']}, in the direction of the jump")
for n, yaw in (('n', 0), ('e', 90), ('s', 180), ('w', 270)):
    add(f'summit-{n}', [sx, sy + 12, sz], yaw, -6, 65, f'summit panorama, {dict(n="north", e="east", s="south", w="west")[n]}')

# --- Glacier: the most crevassed spot of the ice fall below the Jungfrau --------------------------------------------------
gx0, gx1, gz0, gz1 = 900, 2100, 750, 1900
h = window(dtm, gx0, gx1, gz0, gz1)
hs = nd.gaussian_filter(h, 20)
_, _, sl = slope_dirs(hs)
rgb = np.asarray(photo[(gz0 + 4096) * 2:(gz1 + 4096) * 2:2, (gx0 + 4608) * 2:(gx1 + 4608) * 2:2], 'f4')
ice = nd.uniform_filter(((rgb.min(-1) > 105) & (rgb.max(-1) - rgb.min(-1) < 45)).astype('f4'), 90)   # bright and grey: ice, not rock
rough = nd.uniform_filter(np.abs(h - nd.gaussian_filter(h, 6)), 70)
rough[(sl > 30) | (sl < 8) | (ice < 0.9)] = 0
rough[:110] = rough[-110:] = 0; rough[:, :110] = rough[:, -110:] = 0
j, i = np.unravel_index(np.argmax(rough), rough.shape)
cx, cz = gx0 + i, gz0 + j
dz, dx = np.gradient(hs)
dn = -np.array([dx[j, i], dz[j, i]]); dn /= np.linalg.norm(dn)
print(f'crevasses at {cx},{cz}, {h[j, i]:.0f} m, slope {sl[j, i]:.0f} deg, ice {ice[j, i] * 100:.0f} %, relief {rough[j, i]:.1f} m')
px, pz = cx - dn[0] * 55, cz - dn[1] * 55      # stand above the crevasses and look down across the ice fall
add('glacier-close', [px, surface(px, pz) + 16, pz], np.degrees(np.arctan2(dn[0], -dn[1])) + 25, -26, 65, 'crevasses of the ice fall from 16 m above the ice')


# --- Rock faces ---------------------------------------------------------------------------------------------------------
def wall(x0, x1, z0, z1, facing, min_h=120):
    """Finds the tallest clean step in a window. facing +1: the wall looks east, -1: west. Returns (x of the face, z, foot, top)."""
    h = window(dsm, x0, x1, z0, z1)
    best = None
    for zi in range(20, h.shape[0] - 20, 5):
        row = np.median(h[zi - 3:zi + 4], axis=0)
        drop = (row[:-60] - row[60:]) * facing
        k = int(np.argmax(drop))
        if drop[k] > min_h and (best is None or drop[k] > best[0]):
            best = (float(drop[k]), zi, k)
    if best is None:
        raise SystemExit('no wall found')
    _, zi, k = best
    row = h[zi]
    lo, hi = min(row[k], row[k + 60]), max(row[k], row[k + 60])
    return x0 + k, z0 + zi, float(lo), float(hi)


def face_x(z, y, x_from, step, limit=400):
    """Marches horizontally from open air until the surface is above y."""
    x = x_from + step * np.arange(0, limit, 0.25)
    hit = np.nonzero(surface(x, np.full_like(x, z)) >= y)[0]
    return None if not len(hit) else float(x[hit[0]])


def rock_view(names, x0, x1, z0, z1, facing, what, rise=0.55):
    """Cameras straight in front of a cliff, at the asked distances to the nearest rock."""
    kx, kz, lo, hi = wall(x0, x1, z0, z1, facing)
    y, start, n = lo + rise * (hi - lo), kx + (140 if facing > 0 else -60), 8.0
    fx, fa, fb = (face_x(z, y, start, -facing) for z in (kz, kz - n, kz + n))
    yaw = -90 * facing + facing * np.degrees(np.arctan2((fb or fx) - (fa or fx), 2 * n))
    f = np.array([np.sin(np.radians(yaw)), -np.cos(np.radians(yaw))])
    print(f'wall facing {"east" if facing > 0 else "west"} at z {kz}: {lo:.0f} .. {hi:.0f} m, face at x {fx:.1f}, yaw {yaw % 360:.0f}')
    for name, d in names:
        p = np.array([fx, kz]) - f * d
        for _ in range(40):                      # keep the asked distance to the nearest rock, ledges included
            c = clearance([p[0], y, p[1]], 45)
            if abs(c - d) < 0.3:
                break
            p -= f * (d - c) * 0.7
        add(name, [p[0], y, p[1]], yaw, 0, 65, f'{what} from {d} m')


rock_view([('rock-30m', 30), ('rock-5m', 5)], -3000, -2300, 150, 800, +1, 'sunlit limestone of the west wall')
rock_view([('rock-shade-20m', 20)], -1650, -1150, -2100, -1300, -1, 'shaded limestone of the east wall')

# West wall below Muerren: 15 m beside the rock, looking along it down the valley.
kx, kz, lo, hi = wall(-3000, -2350, -900, 100, +1)
y = lo + 0.62 * (hi - lo)
fx = face_x(kz, y, kx + 140, -1)
p = np.array([fx + 15, y, float(kz)])
for _ in range(40):
    c = clearance(p, 45)
    if abs(c - 15) < 0.3:
        break
    p[0] += (15 - c) * 0.7
print(f'west wall z {kz}: {lo:.0f} .. {hi:.0f} m, face at x {fx:.1f}')
add('west-wall-15m', p, 342, -6, 75, 'proximity flight 15 m beside the west wall, looking down the valley')

# --- Air ----------------------------------------------------------------------------------------------------------------
add_target('above-clouds', [150, 3150, 1450], [-2100, 1100, -1300], 70, 'high above the valley, looking down onto the cloud layer', margin=30)
vx, vz = -2250, 3300
add_target('valley-south', [vx, 1500, vz], [-2150, 1000, -400], 65, 'the whole U-shaped valley from its southern end', margin=30)

# --- Staubbach fall: from the middle of the valley floor -----------------------------------------------------------------------
fxz = (-2226.0, -2940.0)                         # OpenStreetMap node of the fall
line = np.linspace(fxz[0] - 250, fxz[0] + 60, 621)
prof = ground(line, np.full_like(line, fxz[1]))
top = float(prof[np.nonzero(prof[:-40] - prof[40:] > 15)[0][0]])
foot_y = float(ground(fxz[0] + 40, fxz[1]))
# Of the open ground in the middle of the valley, the spot with the most room around it and free sight to the fall.
gx_, gz_ = np.meshgrid(np.arange(-1960, -1800, 4.0), np.arange(-3020, -2700, 4.0))
obst = window(dsm, -2060, -1700, -3120, -2600) - window(dtm, -2060, -1700, -3120, -2600)
room = nd.distance_transform_edt(obst < 1.0)
best = None
for x_, z_ in zip(gx_.ravel(), gz_.ravel()):
    q = [x_, float(surface(x_, z_)) + 5, z_]
    score = min(float(room[int(z_ + 3120), int(x_ + 2060)]), 30) - abs(z_ - fxz[1]) * 0.05
    if (best is None or score > best[0]) and blocked(q, [fxz[0] - 20, foot_y + 0.3 * (top - foot_y), fxz[1]], 60) is None:
        best = (score, x_, z_)
_, mx, mz = best
print(f'Staubbach: rim {top:.0f} m, foot {foot_y:.0f} m')
add_target('staubbach', [mx, surface(mx, mz) + 5, mz], [fxz[0] - 20, foot_y + 0.42 * (top - foot_y), fxz[1]], 72, 'Staubbach fall from the middle of the valley', margin=60)

# --- Forest: 10 m above a closed canopy, looking along the slope --------------------------------------------------------------
tx0, tx1, tz0, tz1 = -3400, -2600, -1500, 0
veg = window(dsm, tx0, tx1, tz0, tz1) - window(dtm, tx0, tx1, tz0, tz1)
dens = nd.uniform_filter(((veg > 12) & (veg < 45)).astype('f4'), 90)
dens[:60] = dens[-60:] = 0; dens[:, :60] = dens[:, -60:] = 0
j, i = np.unravel_index(np.argmax(dens), dens.shape)
fx, fz = tx0 + i, tz0 + j
cr = window(dsm, fx - 6, fx + 7, fz - 6, fz + 7).max()
print(f'forest at {fx},{fz}: {dens[j, i] * 100:.0f} % closed')
add('treetops-10m', [fx, cr + 10, fz], 20, -18, 70, '10 m above the spruce tops')

# --- Villages ------------------------------------------------------------------------------------------------------------
add_target('muerren-air', [-2560, 1880, 120], [-3080, 1640, 400], 60, 'Muerren on its terrace above the cliff, from the air', margin=20)


def chalet(x0, x1, z0, z1):
    """A free-standing house of ordinary size on open ground, with free sight from 20 m on its downhill side."""
    lab, n = nd.label(window(foot, x0, x1, z0, z1) > 0)
    hd, hg = window(dsm, x0, x1, z0, z1), window(dtm, x0, x1, z0, z1)
    best = None
    for k, (sj, si) in enumerate(nd.find_objects(lab), 1):
        m = lab[sj, si] == k
        area = int(m.sum())
        if not 90 < area < 230:
            continue
        cj, ci = sj.start + np.nonzero(m)[0].mean(), si.start + np.nonzero(m)[1].mean()
        if min(cj, ci) < 45 or cj > lab.shape[0] - 45 or ci > lab.shape[1] - 45:
            continue
        hh = float((hd[sj, si] - hg[sj, si])[m].max())
        if not 7 < hh < 14:
            continue
        a, b = int(cj), int(ci)
        near = lab[a - 40:a + 41, b - 40:b + 41]
        others = ((near > 0) & (near != k)).mean()
        trees = ((hd - hg)[a - 25:a + 26, b - 25:b + 26][near[15:66, 15:66] == 0] > 3).mean()
        gz, gx = np.gradient(nd.uniform_filter(hg[a - 20:a + 21, b - 20:b + 21], 9))
        s = np.array([gx.mean(), gz.mean()]); tilt = np.linalg.norm(s)
        rj, ri = np.nonzero(m)
        roof = np.asarray(photo[(z0 + 4096 + sj.start + rj) * 2, (x0 + 4608 + si.start + ri) * 2], 'f4').mean(0)
        if roof[1] > roof[0] - 2:                    # a green roof is a tree in the photo
            continue
        score = others * 3 + trees * 4 + abs(tilt - 0.15) * 2
        if best is None or score < best[0]:
            best = (score, x0 + ci, z0 + cj, -s / (tilt + 1e-6), hh, area, others, trees)
    return best


_, hx, hz, d, hh, area, oth, tr = chalet(-3500, -2950, 1650, 2250)
print(f'chalet at {hx:.0f},{hz:.0f}: {area} m2, {hh:.1f} m high, neighbours {oth * 100:.1f} %, trees {tr * 100:.1f} %')
best = None
for ang in range(-90, 91, 10):                   # try directions around the downhill side for a free line of sight
    c, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    q = np.array([hx, hz]) + np.array([d[0] * c - d[1] * s_, d[0] * s_ + d[1] * c]) * 26   # 20 m from the facade
    p = [q[0], ground(*q) + 3.0, q[1]]
    t = [hx, ground(hx, hz) + 4.0, hz]
    L_ = np.linspace(0, 1, 40)[:26]
    clutter = float((surface(p[0] + (t[0] - p[0]) * L_, p[2] + (t[2] - p[2]) * L_) - ground(p[0] + (t[0] - p[0]) * L_, p[2] + (t[2] - p[2]) * L_)).max())
    rank = (round(clutter), abs(ang))
    if best is None or rank < best[0]:
        best = (rank, p, t)
print(f'  seen from {best[1][0]:.0f},{best[1][2]:.0f}, things in between up to {best[0][0]} m high')
y_, p_ = look(best[1], best[2])
add('chalet-20m', best[1], y_, p_, 60, 'a single chalet in Gimmelwald from 20 m')

# --- Landing meadow: the paragliding field near Stechelberg -----------------------------------------------------------------
lx, lz = -2451, 1682
h = window(dtm, lx - 80, lx + 81, lz - 80, lz + 81); v = window(dsm, lx - 80, lx + 81, lz - 80, lz + 81) - h
flat = nd.maximum_filter((v > 0.5).astype('f4'), 25) + nd.generic_gradient_magnitude(nd.gaussian_filter(h, 3), nd.sobel) / 8
j, i = np.unravel_index(np.argmin(flat), flat.shape)
lx, lz = lx - 80 + i, lz - 80 + j
print(f'landing meadow {ground(lx, lz):.1f} m at {lx},{lz}')
add('landing-meadow', [lx, ground(lx, lz) + 2, lz], 8, 6, 70, 'the landing meadow from 2 m, looking down the valley')

# --- Light and height ------------------------------------------------------------------------------------------------------
add('into-sun', [-1700, 2300, -300], 'sun', 'sun', 75, 'straight into the sun, which stands over the Jungfrau in the morning', pitchOffset=-12)
gx, gz = -2150, 100
add('down-1500m', [gx, float(ground(gx, gz)) + 1500, gz], 0, -85, 65, 'looking down on the valley from 1,500 m')
add('valley-flight', [-2150, float(surface(-2150, 700)) + 260, 700], 6, -7, 85, 'typical flight position between the walls, 260 m above the river')

# --- Camera paths for clip.mjs and perf.mjs: way points flown at constant speed --------------------------------------------------
flights = {}


def path_check(name, pts, need):
    """Raises way points until the straight lines between them keep `need` metres above everything."""
    pts = [list(map(float, p)) for p in pts]
    for _ in range(200):
        low = None
        for a in range(len(pts) - 1):
            s = np.linspace(0, 1, 200)[:, None]
            q = np.asarray(pts[a]) * (1 - s) + np.asarray(pts[a + 1]) * s
            m = q[:, 1] - surface(q[:, 0], q[:, 2])
            if m.min() < need and (low is None or m.min() < low[0]):
                low = (float(m.min()), a + int(s[int(np.argmin(m))][0] > 0.5))
        if low is None:
            return [[round(v, 1) for v in p] for p in pts]
        pts[low[1]][1] += max(1.0, need - low[0])
    raise SystemExit(f'{name}: no clear path')


# Beside the west wall: at every step 25 m from the rock at a height that sinks like a wingsuit does.
wp = []
for k, z in enumerate(np.arange(500, -1100, -80.0)):
    y = 1330 - k * 11.0
    fx = face_x(z, y, -1900, -1, 1100)
    wp.append([fx, y, z])
xs = nd.gaussian_filter1d(nd.maximum_filter1d(np.array([p[0] for p in wp]), 3), 1.0) + 25
for p, x in zip(wp, xs):
    p[0] = float(x)
for p in wp:                                      # never closer than 14 m to anything
    for _ in range(60):
        if clearance(p, 40) >= 14:
            break
        p[0] += 2.0
flights['wall'] = dict(speed=55, fov=85, what='proximity flight along the west wall', points=[[round(float(v), 1) for v in p] for p in wp])
e = views['jungfrau-exit']['pos']
a_ = np.radians(views['jungfrau-exit']['yaw'])
gl = [[e[0] + np.sin(a_) * d, ground(e[0] + np.sin(a_) * d, e[2] - np.cos(a_) * d) + h, e[2] - np.cos(a_) * d] for d, h in ((60, 60), (300, 70), (700, 45), (1100, 40), (1500, 50), (1900, 60))]
flights['glacier'] = dict(speed=60, fov=85, what='from the exit down over the glacier', points=path_check('glacier', gl, 25))
flights['valley'] = dict(speed=55, fov=85, what='through the middle of the valley, 220 m above the river',
                         points=path_check('valley', [[x, float(surface(x, z)) + 220, z] for x, z in ((-2300, 1300), (-2200, 800), (-2080, 300), (-1950, -200), (-1850, -700), (-1800, -1200), (-1790, -1700))], 120))
tr = views['treetops-10m']['pos']
flights['trees'] = dict(speed=45, fov=85, what='low over the forest on the terrace', points=path_check('trees', [[tr[0] + dx, float(surface(tr[0] + dx, tr[2] + dz)) + 14, tr[2] + dz] for dx, dz in ((-20, 260), (0, 130), (0, 0), (10, -130), (25, -260), (40, -390))], 9))
lm = views['landing-meadow']['pos']
flights['landing'] = dict(speed=11, fov=75, what='canopy approach to the landing meadow, down to 2 m', lookAhead=25,
                          points=[[lm[0] - 14, float(ground(lm[0], lm[2])) + 42, lm[2] + 105], [lm[0] - 8, float(ground(lm[0], lm[2])) + 22, lm[2] + 55], [lm[0] - 3, float(ground(lm[0], lm[2])) + 6, lm[2] + 18], [lm[0], float(ground(lm[0], lm[2])) + 2.2, lm[2]], [lm[0] + 2, float(ground(lm[0] + 2, lm[2] - 15)) + 2.0, lm[2] - 15]])
for k, f in flights.items():
    q = np.array(f['points']); L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
    s = np.concatenate([np.linspace(q[i], q[i + 1], 60) for i in range(len(q) - 1)])
    print(f'flight {k:8} {L:6.0f} m {L / f["speed"]:5.1f} s, lowest {(s[:, 1] - surface(s[:, 0], s[:, 2])).min():5.1f} m above the surface, nearest {min(clearance(p, 40) for p in s[::12]):5.1f} m')

# --- One camera for every weather preset, where that weather shows best -------------------------------------------------------------
sm = views['summit-w']['pos']
# From the open air south-west of the summit: the north-west wind blows the snow across the picture, half against the sun.
add_target('weather-sunny', [sm[0] - 139, sm[1] - 14, sm[2] + 98], [sm[0], sm[1] - 14, sm[2]], 50, 'windy and clear: spindrift blowing off the summit ridge', margin=30, weather='sunny')
add('weather-broken', [150, 3330, 1450], 318, -16, 72, 'just above a broken cloud layer, the valley in the gaps', weather='broken')
add('weather-flurries', views['jungfrau-exit']['pos'], 'sun', 6, 72, 'ice crystals glittering against the sun at the exit', weather='flurries')
add_target('weather-snow', [-2720, 1740, 330], [-3130, 1655, 450], 62, 'snow showers over Muerren, new snow on the terrace', margin=40, weather='snow')
add('weather-storm', [-1750, 2050, -500], 250, 6, 80, 'the front with its towers coming over the western ridge', weather='storm')
add('weather-clearing', [-1950, 1500, -300], 308, -14, 80, 'after the rain: wet walls, fog, rainbow opposite the sun', weather='clearing')
add('weather-golden', [-2900, 2050, 500], 112, 4, 62, 'last light on the Jungfrau, the valley already in shade', weather='golden')

# --- Check --------------------------------------------------------------------------------------------------------------
print(f'\n{"view":16}{"x":>9}{"y":>8}{"z":>9}{"yaw":>7}{"pitch":>7}{"above ground":>14}{"nearest":>9}')
bad = 0
for k, v in views.items():
    p = v['pos']
    agl = p[1] - float(surface(p[0], p[2])); c = clearance(p)
    v['agl'] = round(p[1] - float(ground(p[0], p[2])), 1)
    if agl < 1.5 or c < 1.2:
        bad += 1
    print(f'{k:16}{p[0]:9.1f}{p[1]:8.1f}{p[2]:9.1f}{v["yaw"]:>7}{v["pitch"]:>7}{agl:14.1f}{c:9.1f}{"  <-- TOO LOW" if agl < 1.5 or c < 1.2 else ""}')
if bad:
    raise SystemExit(f'{bad} cameras are too close to a surface, nothing written')

sets = {
    'weather': [k for k in views if k.startswith('weather-')],
    'exits': ['jungfrau-exit'] + [k for k in views if k.startswith('exit-')],
    'quick': ['jungfrau-exit', 'valley-flight', 'west-wall-15m', 'landing-meadow'],
    'perf': ['jungfrau-exit', 'glacier-close', 'above-clouds', 'valley-flight', 'west-wall-15m', 'treetops-10m', 'landing-meadow'],
    'near': ['glacier-close', 'rock-30m', 'rock-5m', 'rock-shade-20m', 'west-wall-15m', 'treetops-10m', 'chalet-20m', 'landing-meadow'],
}
with open(OUT, 'w') as f_:
    f_.write('{\n "note": "Written by make-views.py from the real terrain. pos = x east, y elevation, z south in metres; yaw clockwise from north, pitch up, fov vertical, all in degrees. \\"sun\\" follows the sun. agl = height above bare ground.",\n "views": {\n')
    f_.write(',\n'.join(f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in views.items()))
    f_.write('\n },\n "flights": {\n')
    f_.write(',\n'.join(f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in flights.items()))
    f_.write('\n },\n "sets": ' + json.dumps(sets) + '\n}\n')
print(f'\nwrote {len(views)} views to {OUT}')

# --- Terrain for the reference pictures: surface heights as u16 and the aerial photo, both levels -----------------------------
if '--terrain' in sys.argv:
    d_ = S + '/raw/shot/'
    os.makedirs(d_, exist_ok=True)
    lo, hi = 400.0, 4300.0
    head = dict(min=lo, max=hi, levels=[])
    for L, hname, cname, x0, z0, cell in (('L0', 'dsm_L0_1m.npy', 'ortho_L0_rgb.npy', -4608, -4096, 1), ('L1', 'dsm_L1_2m.npy', 'ortho_L1_rgb.npy', -8192, -8192, 2)):
        a = np.maximum(load(hname), load(hname.replace('dsm', 'dtm')))
        np.clip((a - lo) / (hi - lo) * 65535 + 0.5, 0, 65535).astype('<u2').tofile(d_ + f'height_{L}.bin')
        c = load(cname)
        if c.shape[0] == 16384:
            c = ((c[::2, ::2].astype('u2') + c[1::2, ::2] + c[::2, 1::2] + c[1::2, 1::2] + 2) >> 2).astype('u1')
        rgba = np.full(c.shape[:2] + (4,), 255, 'u1'); rgba[..., :3] = c
        rgba.tofile(d_ + f'color_{L}.bin')
        head['levels'].append(dict(size=int(a.shape[0]), cell=cell, x0=x0, z0=z0, height=f'height_{L}.bin', color=f'color_{L}.bin'))
    json.dump(head, open(d_ + 'terrain.json', 'w'))
    print('wrote', d_ + 'terrain.json')
