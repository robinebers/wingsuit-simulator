"""Dwarf shrubs, fern and dead wood in three levels of detail (q 0..2)."""
import numpy as np
from meadow import LEAF, LEAF_DARK, LEAF_PALE, STEM, around, out
from plantkit import UP, Mesh, aim, bezier, blade, dome, norm, rot, spikes, total, tube

BARK, BARK_GREY = (0.085, 0.055, 0.035), (0.20, 0.175, 0.15)


def crown_points(n, rx, ry, rng, low=0.12):
    """Evenly spread tips on a lumpy half ellipsoid."""
    i = np.arange(n) + 0.5
    y = low + (1 - low) * (1 - i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - y * y)
    lump = 1 + 0.16 * np.sin(3 * th + 1.7) * r + rng.uniform(-0.12, 0.08, n)
    return np.stack([r * np.cos(th) * rx * lump, y * ry * lump, r * np.sin(th) * rx * lump], 1)


def core(rx, ry, q, c, k=0.80):
    """Dark inside of a crown: a lumpy dome just below the leaves, so that nobody looks through the bush."""
    m = dome(rx * k, ry * k, (4, 3, 2)[q], (14, 10, 7)[q], c, np.multiply(c, 1.35), 0.0, 1.0, 1.0)
    th = np.arctan2(m.v[:, 2], m.v[:, 0])
    m.v[:, [0, 2]] *= (1 + 0.16 * np.sin(3 * th + 1.7))[:, None]
    m.v += np.sin(m.v[:, [1, 2, 0]] * 41) * 0.06 * ry
    m.ao = np.clip(0.18 + 0.5 * m.v[:, 1] / ry, 0.12, 0.6)
    return m


def shade(m, rx, ry):
    """Occlusion inside a crown: dark in the middle and at the foot, open at the surface."""
    d = np.sqrt((m.v[:, 0] / rx) ** 2 + (m.v[:, 1] / ry) ** 2 + (m.v[:, 2] / rx) ** 2)
    m.ao = np.clip(m.ao * np.clip(0.12 + 0.95 * d ** 1.6, 0.1, 1) * np.clip(0.45 + m.v[:, 1] / ry, 0.3, 1), 0, 1)
    # Leaves at the surface share the light of the crown they belong to.
    crown = norm(m.v / np.array([rx, ry, rx]) + UP * 0.15)
    m.n = norm(m.n * 0.6 + crown * 0.55)
    return m


def whorl(at, axis, n, length, width, tilt, q, rng, c0, c1):
    parts = []
    for k in range(n):
        d = out(around(k, n, 14, rng))
        e = np.radians(tilt + rng.uniform(-16, 16))
        p2 = (d * np.cos(e) + UP * np.sin(e)) * length * rng.uniform(0.8, 1.1)
        p1 = p2 * 0.5 + UP * length * 0.10
        w = np.array([0.35, 1.0, 0.9, 0.12]) * width if q == 0 else np.array([1.1, 0.35]) * width
        parts.append(blade(bezier([0, 0, 0], p1, p2, 4 if q == 0 else 2), w, c0, c1, np.cross(UP, d), 0.22, 1.0, 0.35, (0.7, 1.0)))
    return total(parts).turn(aim(axis, rng.uniform(0, 360))).move(at)


def alpenrose(q):
    rng = np.random.default_rng(2)
    rx, ry = 0.46, 0.50
    n = (170, 130, 44)[q]
    dark, pale = (0.17, 0.25, 0.17), (0.32, 0.38, 0.24)
    parts = []
    for k, t in enumerate(crown_points(n, rx, ry, rng)):
        ax = norm(t / np.array([rx, ry, rx]) + UP * 0.9 + rng.normal(0, 0.18, 3))
        if q == 0:
            if k % 4 == 0:
                parts.append(tube(bezier(t * 0.55, t * np.array([0.8, 0.7, 0.8]), t, 3), 0.004, 0.0018, 3, BARK, BARK, 0.0, 0.6))
            parts.append(whorl(t, ax, 8, 0.050, 0.0185, 26, 0, rng, dark, pale))
            parts.append(whorl(t * 0.92, ax, 5, 0.050, 0.019, 2, 1, rng, dark, dark))
        elif q == 1:
            parts.append(whorl(t * 0.96, ax, 6, 0.070, 0.035, 14, 1, rng, dark, pale))
        else:
            parts.append(whorl(t * 0.95, ax, 4, 0.125, 0.080, 8, 1, rng, dark, pale))
        if (k * 170 // n) % 11 < 170 // n and k * 170 // n % 11 == 3 and t[1] > 0.2:  # late flowers
            c = t + ax * 0.018
            if q == 0:
                for j in range(9):
                    d = norm(ax + 0.9 * rng.normal(size=3))
                    parts.append(blade([c, c + d * 0.010, c + d * 0.021], [0.004, 0.009, 0.013], (0.42, 0.035, 0.09), (0.60, 0.10, 0.18), None, 0.5, 0.0, 0.6, (0.8, 1.0)))
            else:
                parts.append(spikes(c, 0.012, 5 if q == 1 else 3, 0.024, 0.022 if q == 1 else 0.034, (0.42, 0.04, 0.10), (0.56, 0.09, 0.16), rng, 1.0, True))
    return shade(total(parts), rx, ry) + core(rx, ry, q, (0.10, 0.14, 0.10), (0.80, 0.85, 0.88)[q])


def bilberry(q):
    rng = np.random.default_rng(14)
    rx, ry = 0.36, 0.20
    n = (150, 100, 40)[q]
    parts = []
    for k, t in enumerate(crown_points(n, rx, ry, rng, 0.15)):
        c1 = (0.58, 0.52, 0.30) if rng.uniform() < 0.82 else (0.85, 0.36, 0.24)
        ax = norm(t / np.array([rx, ry, rx]) + UP + rng.normal(0, 0.2, 3))
        if q == 0:
            foot = t - ax * 0.07
            parts.append(tube([foot, t], 0.0014, 0.0008, 3, (0.42, 0.42, 0.28), (0.5, 0.5, 0.3), 1.0, 0.5))
            for j in range(9):
                b = foot + (t - foot) * (0.15 + 0.85 * j / 8)
                d = norm(out(137.5 * j + rng.uniform(-20, 20)) + UP * rng.uniform(0.1, 0.7))
                L = rng.uniform(0.019, 0.027)
                parts.append(blade([b, b + d * L * 0.5 + UP * 0.002, b + d * L], [0.005, 0.0145, 0.003], LEAF, c1, None, 0.2, 1.0, 0.75, (0.8, 1.0)))
        else:
            parts.append(whorl(t * 0.97, ax, 5 if q == 1 else 4, 0.044 if q == 1 else 0.080, 0.026 if q == 1 else 0.054, 18, 1, rng, LEAF, c1))
    return shade(total(parts), rx * 1.05, ry * 1.1) + core(rx, ry, q, (0.20, 0.20, 0.13), 0.78)


def fern(q):
    rng = np.random.default_rng(6)
    parts = []
    fronds = (11, 9, 7)[q]
    for k in range(fronds):
        d = out(around(k, fronds, 12, rng))
        L = rng.uniform(0.62, 0.86)
        e = np.radians(rng.uniform(48, 68))
        p1 = d * L * 0.28 + UP * L * np.sin(e) * 0.95
        p2 = d * L * rng.uniform(0.80, 0.95) + UP * L * rng.uniform(0.36, 0.55)
        n = (23, 11, 5)[q]
        path = bezier(d * 0.015, p1, p2, n)
        tan = norm(np.gradient(path, axis=0))
        side = norm(np.cross(tan, UP))
        t = np.linspace(0, 1, n)
        reach = np.sin(np.pi * np.clip(t * 0.90 + 0.06, 0, 1)) ** 0.75 * 0.155 * L / 0.75
        if q == 2:
            parts.append(blade(path, reach * 1.35, LEAF_DARK, LEAF, np.cross(UP, d), -0.18, 1.0, 0.7, (0.4, 1.0)))
            continue
        parts.append(tube(path, 0.0035, 0.0009, 3, (0.42, 0.36, 0.22), (0.5, 0.5, 0.36), 1.0, 0.7))
        for i in range(2, n):
            for s in (-1, 1):
                v = side[i] * s
                b = path[i]
                w = reach[i]
                tip = b + v * w + tan[i] * w * 0.30 - UP * w * 0.14
                mid = b + v * w * 0.5 + tan[i] * w * 0.05
                gap = L / n
                if q == 0:
                    # Toothed outline: the pinna is a row of narrow and wide sections.
                    m = blade(bezier(b, mid, tip, 6), np.array([0.8, 1.25, 0.72, 1.05, 0.55, 0.1]) * gap, LEAF_DARK, LEAF_PALE, tan[i], 0.12, 1.0, 0.75, (0.6 + 0.25 * t[i], 1.0))
                else:
                    m = blade([b, mid, tip], np.array([1.0, 1.0, 0.15]) * gap, LEAF_DARK, LEAF, tan[i], 0.0, 1.0, 0.75, (0.6 + 0.25 * t[i], 1.0))
                parts.append(m)
    m = total(parts)
    m.ao = np.clip(m.ao * np.clip(0.3 + 1.6 * m.v[:, 1], 0.25, 1), 0, 1)
    return m


def branch(q):
    """A dead branch that has lain in the grass for years: grey, crooked, broken twigs. All levels share one skeleton."""
    rng = np.random.default_rng(19)
    parts = []

    def limb(p0, d, L, r, depth):
        n = 9 if depth == 0 else 6
        pts, u = [np.asarray(p0, float)], norm(d)
        for i in range(n - 1):
            u = norm(u + rng.normal(0, 0.16 if depth == 0 else 0.24, 3) * [1, 0.5, 1])
            pts.append(pts[-1] + u * L / (n - 1))
        pts = np.array(pts)
        g = rng.uniform(0.75, 1.2)
        grain = np.random.default_rng(int(L * 1e4))
        if depth <= 2 - q:
            keep = pts[:: (1, 2, 4)[q]] if depth == 0 else pts[[0, 1, 2, 3, 4, 5] if q == 0 else [0, 3, 5]]
            m = tube(keep, r, r * (0.45 if depth == 0 else 0.3), (7, 5, 3)[q] if depth == 0 else (4, 3, 3)[q], np.multiply(BARK_GREY, g), np.multiply(BARK_GREY, g * 1.25), 0.0, 0.9)
            m.c *= grain.uniform(0.7, 1.25, (len(m.c), 1))
            m.v += m.n * grain.uniform(-0.18, 0.18, (len(m.v), 1)) * r
            parts.append(m)
        if depth < 2:
            for j in range(5 if depth == 0 else 2):
                i = rng.integers(max(1, n // 3), n)
                u = norm(pts[i] - pts[i - 1])
                s = norm(np.cross(u, UP) * rng.choice([-1, 1]) + u * 0.7 + UP * rng.uniform(-0.1, 0.55))
                limb(pts[i - 1] * 0.4 + pts[i] * 0.6, s, L * rng.uniform(0.25, 0.45), r * rng.uniform(0.35, 0.55), depth + 1)

    limb([-0.75, 0.035, 0.0], [1, 0.03, 0.1], 1.5, 0.028, 0)
    m = total(parts)
    m.ao = np.clip(0.45 + 5.0 * m.v[:, 1], 0.35, 1)
    return m


SHRUBS = [alpenrose, bilberry, fern, branch]
