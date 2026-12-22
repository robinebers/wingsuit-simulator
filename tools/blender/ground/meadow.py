"""The meadow species, each as a function of the level of detail q (0 close, 1 a few metres away). Metres, root at the origin."""
import numpy as np
from plantkit import UP, Mesh, aim, bezier, blade, dome, norm, rot, spikes, total, tube

# Green parts are relative to the local leaf colour: 0.5 is exactly that colour.
LEAF, LEAF_DARK, LEAF_PALE, STEM = (0.46, 0.5, 0.42), (0.34, 0.40, 0.34), (0.62, 0.62, 0.52), (0.50, 0.50, 0.40)


def around(k, n, jitter, rng):
    return 360 * k / n + rng.uniform(-jitter, jitter)


def out(deg):
    a = np.radians(deg)
    return np.array([np.cos(a), 0, np.sin(a)])


def stem(root, tip, sway, q, rng, r=0.0011):
    mid = (np.asarray(root) + tip) / 2 + rng.normal(0, sway, 3) * [1, 0, 1] + [0, 0.12 * tip[1], 0]
    path = bezier(root, mid, tip, 6 if q == 0 else 3)
    return tube(path, r * 1.2, r * 0.8, 4 if q == 0 else 3, STEM, STEM, 1.0, trans=0.3), norm(path[-1] - path[-2])


def ray_head(at, axis, q, rng, n, length, width, c0, c1, rise, disc, disc_c, layers=1, notch=False):
    """Daisy-like flower: strap petals around a domed disc."""
    parts = []
    n = n if q == 0 else max(7, n // 3)
    grow = 1.0 if q == 0 else 2.4
    for l in range(layers):
        for k in range(n):
            a = around(k + 0.5 * l, n, 5, rng)
            d = out(a)
            r = rise + 16 * l + rng.uniform(-7, 7)
            L = length * rng.uniform(0.9, 1.06) * (1 - 0.18 * l)
            p0 = d * disc * 0.7 + UP * 0.0006 * l
            p2 = p0 + (d * np.cos(np.radians(r)) + UP * np.sin(np.radians(r))) * L
            p1 = (p0 + p2) / 2 + UP * L * 0.10
            w = np.array([0.45, 0.95, 1.0, 0.86, 0.45 if not notch else 0.6]) * width * grow
            parts.append(blade(bezier(p0, p1, p2, 4 if q == 0 else 2), w if q == 0 else w[[1, 3]], c0, c1, np.cross(UP, d), 0.18, 0.0, 0.55, (0.72, 1.0)))
    parts.append(dome(disc, disc * 0.55, 2 if q == 0 else 1, 9 if q == 0 else 5, np.multiply(disc_c, 0.62), disc_c, 0.1))
    # Green cup below.
    parts.append(dome(disc * 0.9, disc * 0.9, 1, 6 if q == 0 else 4, LEAF_DARK, LEAF_DARK, 0.1, 0.8, 1.0).turn(rot([1, 0, 0], 180)))
    return total(parts).turn(aim(axis, rng.uniform(0, 360))).move(at)


def trefoil(at, axis, size, q, rng, mark=True):
    """Clover leaf: three rounded leaflets with the pale chevron."""
    parts = []
    for k in range(3):
        d = out(120 * k + rng.uniform(-8, 8))
        p0, p2 = d * size * 0.06, d * size + UP * size * rng.uniform(0.02, 0.25)
        p1 = (p0 + p2) / 2 + UP * size * 0.12
        w = np.array([0.18, 0.62, 0.86, 0.80, 0.34]) * size
        c = np.array([LEAF_DARK, LEAF, LEAF, LEAF])
        m = blade(bezier(p0, p1, p2, 5 if q == 0 else 3), w if q == 0 else w[[0, 2, 4]], LEAF, LEAF, np.cross(UP, d), 0.22, 1.0, 0.7, (0.75, 1.0), cols=3 if q == 0 else 2)
        if mark and q == 0:
            m.c[6:9] = LEAF_PALE  # third row of vertices
        parts.append(m)
    return total(parts).turn(aim(axis, rng.uniform(0, 360))).move(at)


def leafstalk(at, q, rng, r=0.0007):
    p1 = np.asarray(at) * [0.35, 0.75, 0.35]
    return tube(bezier([0, 0, 0], p1, at, 4 if q == 0 else 2), r, r, 3, STEM, STEM, 1.0, 0.7, 0.3)


def rosette(n, length, width, lobes, rise, q, rng, c0=LEAF_DARK, c1=LEAF, fold=0.25, cols=3):
    """Ring of leaves on the ground. lobes > 0 gives the toothed outline of dandelion and thistle."""
    parts = []
    for k in range(n if q == 0 else max(4, n * 2 // 3)):
        d = out(around(k, n if q == 0 else max(4, n * 2 // 3), 14, rng))
        L = length * rng.uniform(0.7, 1.1)
        r = np.radians(rise * rng.uniform(0.5, 1.3))
        p2 = d * L * np.cos(r) + UP * L * np.sin(r) * 0.6
        p1 = d * L * 0.45 + UP * L * np.sin(r) * 0.85 + UP * 0.01
        rows = (2 * lobes + 3 if lobes else 6) if q == 0 else 3
        t = np.linspace(0, 1, rows)
        w = np.sin(np.pi * np.clip(t * 0.86 + 0.1, 0, 1)) ** 0.8 * width
        if lobes and q == 0:
            w = w * np.where(np.arange(rows) % 2 == 1, 1.25, 0.55)
        w[-1] = width * 0.12
        parts.append(blade(bezier([0, 0.004, 0], p1, p2, rows), w, c0, c1, np.cross(UP, d), fold, 1.0, 0.6, (0.45, 1.0), cols if q == 0 else 2))
    return total(parts)


def buttercup(q):
    rng = np.random.default_rng(11)
    parts = []
    fork = np.array([0.006, 0.17, -0.004])
    s, _ = stem([0, 0, 0], fork, 0.006, q, rng, 0.0014)
    parts.append(s)
    for tip in ([0.03, 0.34, 0.012], [-0.045, 0.295, 0.02], [0.012, 0.25, -0.05]):
        s, ax = stem(fork, np.array(tip), 0.004, q, rng, 0.0010)
        parts.append(s)
        ax = norm(ax + rng.normal(0, 0.25, 3))
        petals = []
        for k in range(5):
            d = out(72 * k + rng.uniform(-5, 5))
            L = 0.0135
            e = np.radians(rng.uniform(26, 40))
            p0 = d * 0.0015
            p2 = p0 + (d * np.cos(e) + UP * np.sin(e)) * L + UP * L * 0.12
            p1 = p0 + d * L * 0.62 + UP * L * 0.10
            w = np.array([0.25, 0.8, 1.06, 1.0, 0.55]) * L
            petals.append(blade(bezier(p0, p1, p2, 5 if q == 0 else 2), w if q == 0 else w[[1, 2]] * 1.05, (0.62, 0.38, 0.008), (0.86, 0.60, 0.012), np.cross(UP, d), 0.16, 0.0, 0.5, (0.7, 1.0), 3 if q == 0 else 2))
        petals.append(dome(0.0036, 0.0036, 2 if q == 0 else 1, 7 if q == 0 else 4, (0.62, 0.42, 0.01), (0.42, 0.45, 0.03)))
        parts.append(total(petals).turn(aim(ax, rng.uniform(0, 360))).move(tip))
    for k in range(4 if q == 0 else 2):
        d = out(around(k, 4, 25, rng))
        at = d * rng.uniform(0.035, 0.07) + UP * rng.uniform(0.05, 0.11)
        parts.append(leafstalk(at, q, rng, 0.0009))
        lobes = []
        for j in range(5 if q == 0 else 3):
            a = (j - (2 if q == 0 else 1)) * (38 if q == 0 else 60)
            u = out(a)
            L = 0.034 * (1 - 0.12 * abs(j - 2))
            lobes.append(blade(bezier([0, 0, 0], u * L * 0.5 + UP * 0.004, u * L, 4 if q == 0 else 2), np.array([0.25, 0.62, 0.9, 0.12]) * 0.015, LEAF, LEAF, np.cross(UP, u), 0.25, 1.0, 0.6, (0.7, 1.0)))
        parts.append(total(lobes).turn(aim(norm(UP + d * 0.35 + rng.normal(0, 0.12, 3)), rng.uniform(0, 360))).move(at))
    return total(parts)


def hawkbit(q):
    rng = np.random.default_rng(23)
    parts = [rosette(9, 0.105, 0.021, 3, 16, q, rng)]
    for tip in ([0.02, 0.205, 0.015], [-0.03, 0.165, -0.012]):
        s, ax = stem([0, 0, 0], np.array(tip), 0.012, q, rng, 0.0011)
        parts += [s, ray_head(tip, norm(ax + rng.normal(0, 0.18, 3)), q, rng, 17, 0.0125, 0.0036, (0.78, 0.44, 0.006), (0.88, 0.60, 0.01), 14, 0.0034, (0.82, 0.50, 0.01), 2)]
    return total(parts)


def clover_red(q):
    rng = np.random.default_rng(5)
    parts = []
    for tip in ([0.028, 0.215, 0.0], [-0.03, 0.185, 0.03], [0.0, 0.15, -0.045]):
        tip = np.array(tip)
        s, ax = stem([0, 0, 0], tip, 0.008, q, rng, 0.0012)
        head = dome(0.0085, 0.017, 2 if q == 0 else 1, 7 if q == 0 else 5, (0.18, 0.05, 0.10), (0.34, 0.07, 0.20), 0.2, 0.7).move([0, -0.002, 0])
        head = head + spikes(np.array([0, 0.007, 0]), 0.010, 54 if q == 0 else 13, 0.0095 if q == 0 else 0.013, 0.0032 if q == 0 else 0.0085, (0.42, 0.09, 0.24), (0.66, 0.26, 0.46), rng, 1.1, True)
        parts += [s, head.turn(aim(norm(ax + rng.normal(0, 0.12, 3)))).move(tip)]
        parts.append(trefoil(tip - UP * 0.012, UP + rng.normal(0, 0.25, 3), 0.021, q, rng))
    for k in range(6 if q == 0 else 4):
        d = out(around(k, 6, 25, rng))
        at = d * rng.uniform(0.03, 0.075) + UP * rng.uniform(0.045, 0.12)
        parts += [leafstalk(at, q, rng), trefoil(at, norm(UP + d * 0.4 + rng.normal(0, 0.15, 3)), rng.uniform(0.021, 0.029), q, rng)]
    return total(parts)


def daisy(q):
    rng = np.random.default_rng(31)
    parts = [rosette(6, 0.055, 0.014, 2, 30, q, rng)]
    for tip in ([0.022, 0.31, 0.01], [-0.035, 0.255, 0.02], [0.012, 0.215, -0.04]):
        s, ax = stem([0, 0, 0], np.array(tip), 0.012, q, rng, 0.0011)
        parts += [s, ray_head(tip, norm(ax + rng.normal(0, 0.22, 3)), q, rng, 20, 0.0165, 0.0050, (0.66, 0.68, 0.62), (0.82, 0.83, 0.80), 4, 0.0066, (0.80, 0.47, 0.012))]
        for k in range(3 if q == 0 else 1):
            h = tip[1] * rng.uniform(0.25, 0.7)
            d = out(rng.uniform(0, 360))
            b = np.array(tip) * h / tip[1]
            parts.append(blade(bezier(b, b + d * 0.014 + UP * 0.012, b + d * 0.026 + UP * 0.014, 3 if q == 0 else 2), [0.004, 0.0055, 0.001] if q == 0 else [0.006, 0.001], LEAF_DARK, LEAF, None, 0.3, 1.0))
    return total(parts)


def aster(q):
    rng = np.random.default_rng(47)
    parts = [rosette(8, 0.05, 0.011, 0, 42, q, rng, LEAF_DARK, LEAF_PALE)]
    for tip in ([0.012, 0.135, 0.0], [-0.04, 0.105, 0.018], [0.03, 0.09, -0.032]):
        s, ax = stem([0, 0, 0], np.array(tip), 0.006, q, rng, 0.0012)
        parts += [s, ray_head(tip, norm(ax + rng.normal(0, 0.2, 3)), q, rng, 25, 0.0150, 0.0031, (0.20, 0.12, 0.42), (0.33, 0.23, 0.62), 7, 0.0062, (0.80, 0.42, 0.02))]
    return total(parts)


def cottongrass(q):
    rng = np.random.default_rng(3)
    parts = []
    for k in range(6 if q == 0 else 4):
        d = out(around(k, 6 if q == 0 else 4, 30, rng))
        h = rng.uniform(0.2, 0.31)
        tip = d * rng.uniform(0.02, 0.06) + UP * h
        s, ax = stem(d * 0.012, tip, 0.012, q, rng, 0.0010)
        c = np.array([0, 0.008, 0])
        tuft = spikes(c, 0.006, 170 if q == 0 else 20, 0.0150 if q == 0 else 0.018, 0.0024 if q == 0 else 0.012, (0.66, 0.66, 0.64), (0.86, 0.86, 0.85), rng, 1.1, False, 0.75, 1.4)
        tuft.n = norm(tuft.v - c)
        tuft.v[:, 1] -= 9.0 * (tuft.v[:, 0] ** 2 + tuft.v[:, 2] ** 2)
        lean = norm(ax + np.array([0.35, 0, 0.1]))
        parts += [s, tuft.turn(aim(lean)).move(tip)]
    for k in range(16 if q == 0 else 7):
        d = out(rng.uniform(0, 360))
        L = rng.uniform(0.09, 0.19)
        parts.append(blade(bezier(d * 0.01, d * 0.02 + UP * L * 0.7, d * rng.uniform(0.03, 0.09) + UP * L, 4 if q == 0 else 2), [0.0026, 0.0022, 0.0014, 0.0003] if q == 0 else [0.004, 0.0006], LEAF_DARK, (0.62, 0.50, 0.34), None, 0.3, 1.0))
    return total(parts)


def thistle(q):
    rng = np.random.default_rng(8)
    parts = [rosette(8, 0.17, 0.05, 5, 22, q, rng, LEAF_DARK, LEAF_PALE, 0.5)]
    trunk = np.array([0.01, 0.30, 0.005])
    s, _ = stem([0, 0, 0], trunk, 0.01, q, rng, 0.0034)
    parts.append(s)
    for tip in ([0.02, 0.47, 0.01], [-0.075, 0.40, 0.03], [0.06, 0.375, -0.05]):
        tip = np.array(tip)
        s, ax = stem(trunk, tip, 0.01, q, rng, 0.0022)
        bulb = dome(0.0090, 0.013, 2 if q == 0 else 1, 8 if q == 0 else 5, LEAF_DARK, LEAF, 0.1, 0.85, 1.0) + dome(0.0090, 0.010, 1, 8 if q == 0 else 5, LEAF_DARK, LEAF_DARK, 0.1, 0.8, 1.0).turn(rot([1, 0, 0], 180))
        scales = spikes(np.zeros(3), 0.0095, 44 if q == 0 else 0, 0.009, 0.0026, LEAF_DARK, LEAF_PALE, rng, 1.1) if q == 0 else Mesh()
        scales.tint[:] = 1.0
        brush = spikes(np.array([0, 0.009, 0]), 0.008, 90 if q == 0 else 12, 0.022, 0.0020 if q == 0 else 0.009, (0.26, 0.035, 0.20), (0.50, 0.12, 0.42), rng, 1.0, True, 0.6, 0.25)
        brush.v[:, [0, 2]] *= 0.8
        parts += [s, (bulb + scales + brush).turn(aim(norm(ax + rng.normal(0, 0.1, 3)))).move(tip)]
    # Spiny leaves up the stem.
    for k in range(9 if q == 0 else 5):
        h = 0.05 + 0.27 * k / (9 if q == 0 else 5)
        d = out(137.5 * k + rng.uniform(-15, 15))
        L = 0.105 * (1.15 - h * 1.7)
        b = trunk * h / trunk[1]
        rows = 9 if q == 0 else 3
        w = np.where(np.arange(rows) % 2 == 1, 1.0, 0.35) * 0.036 * np.linspace(1, 0.35, rows)
        w[-1] = 0.001
        parts.append(blade(bezier(b, b + d * L * 0.5 + UP * L * 0.35, b + d * L + UP * L * 0.12, rows), w, LEAF, LEAF_PALE, np.cross(UP, d), 0.55, 1.0, 0.4, (0.6, 1.0), 3 if q == 0 else 2))
    return total(parts)


def clover_patch(q):
    """Low carpet of clover leaves with two white heads. Hides the floor between the grass."""
    rng = np.random.default_rng(77)
    parts = []
    n = 24 if q == 0 else 13
    for k in range(n):
        r = 0.125 * np.sqrt((k + 0.5) / n)
        d = out(137.508 * k)
        at = d * r + UP * rng.uniform(0.028, 0.068)
        parts.append(leafstalk(at * [0.9, 1, 0.9], q, rng, 0.0006) if q == 0 else Mesh())
        parts.append(trefoil(at, norm(UP + d * 0.2 + rng.normal(0, 0.2, 3)), rng.uniform(0.017, 0.026) * (1 if q == 0 else 1.3), q, rng))
    for tip in ([0.045, 0.095, 0.03], [-0.06, 0.08, -0.035]):
        s, ax = stem([tip[0] * 0.6, 0, tip[2] * 0.6], np.array(tip), 0.004, q, rng, 0.0009)
        head = spikes(np.array([0, 0.004, 0]), 0.007, 38 if q == 0 else 9, 0.0085 if q == 0 else 0.011, 0.0032 if q == 0 else 0.0085, (0.50, 0.42, 0.34), (0.80, 0.77, 0.72), rng, 0.9, True)
        parts += [s, head.move(tip)]
    return total(parts)


def plantain(q):
    """Rosette of broad ribbed leaves with brown flower spikes."""
    rng = np.random.default_rng(91)
    parts = [rosette(9, 0.125, 0.046, 0, 30, q, rng, LEAF_DARK, LEAF, 0.18, 5 if q == 0 else 2)]
    for k in range(4 if q == 0 else 2):
        d = out(around(k, 4, 30, rng))
        h = rng.uniform(0.13, 0.2)
        tip = d * 0.035 + UP * h
        s, ax = stem([0, 0, 0], tip, 0.008, q, rng, 0.0010)
        parts += [s, tube([tip, tip + ax * 0.012, tip + ax * 0.026, tip + ax * 0.034], 0.0034, 0.0012, 5 if q == 0 else 3, (0.16, 0.11, 0.06), (0.24, 0.17, 0.10))]
    return total(parts)


SPECIES = [buttercup, hawkbit, clover_red, daisy, aster, cottongrass, thistle, clover_patch, plantain]
