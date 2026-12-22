"""A small modeller for plants made of real triangles: tubes, leaves, petals and domes with vertex colours.

Axes: x right, y up, z towards the viewer; metres. Every part returns a Mesh. Colours are linear albedo. `tint` 1 marks
green parts whose colour follows the meadow they stand in, 0 keeps the vertex colour (petals, bark).
"""
import numpy as np

UP = np.array([0.0, 1.0, 0.0])


def norm(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Mesh:
    def __init__(self, v=None, n=None, c=None, tint=None, trans=None, ao=None, f=None):
        z = lambda *s: np.zeros(s)
        self.v = z(0, 3) if v is None else np.asarray(v, float)
        k = len(self.v)
        self.n = z(0, 3) if n is None else np.asarray(n, float)
        self.c = np.broadcast_to(np.asarray(c if c is not None else (0.5, 0.5, 0.5), float), (k, 3)).copy()
        self.tint = np.broadcast_to(np.asarray(0.0 if tint is None else tint, float), (k,)).copy()
        self.trans = np.broadcast_to(np.asarray(0.0 if trans is None else trans, float), (k,)).copy()
        self.ao = np.broadcast_to(np.asarray(1.0 if ao is None else ao, float), (k,)).copy()
        self.f = np.zeros((0, 3), int) if f is None else np.asarray(f, int)

    def __add__(self, o):
        m = Mesh()
        for a in ('v', 'n', 'c', 'tint', 'trans', 'ao'):
            setattr(m, a, np.concatenate([getattr(self, a), getattr(o, a)]))
        m.f = np.concatenate([self.f, o.f + len(self.v)])
        return m

    def move(self, t):
        self.v = self.v + np.asarray(t, float)
        return self

    def turn(self, r):
        self.v, self.n = self.v @ np.asarray(r).T, self.n @ np.asarray(r).T
        return self

    def scale(self, s):
        self.v = self.v * s
        return self


def total(parts):
    m = Mesh()
    for p in parts:
        m = m + p
    return m


def rot(axis, deg):
    a = np.radians(deg)
    x, y, z = norm(axis)
    c, s, t = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y], [t * x * y + s * z, t * y * y + c, t * y * z - s * x], [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def aim(direction, spin=0.0):
    """Rotation that takes +y to `direction`."""
    d = norm(direction)
    s = norm(np.cross(d, [0.3, 0.1, 0.95]))
    return np.stack([s, d, np.cross(s, d)], 1) @ rot(UP, spin)


def bezier(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0, float) + 2 * t * (1 - t) * np.asarray(p1, float) + t * t * np.asarray(p2, float)


def grid_faces(rows, cols, wrap=False):
    f = []
    for j in range(rows - 1):
        for i in range(cols if wrap else cols - 1):
            a, b = j * cols + i, j * cols + (i + 1) % cols
            f += [(a, b, a + cols), (b, b + cols, a + cols)]
    return f


def tube(path, r0, r1, sides, c0, c1=None, tint=0.0, ao=1.0, trans=0.0):
    """Stem along a path. The last ring closes to a point when r1 is 0."""
    path = np.asarray(path, float)
    n = len(path)
    tan = norm(np.gradient(path, axis=0))
    ref = np.array([1.0, 0.0, 0.17])
    s = norm(np.cross(tan, ref))
    b = np.cross(tan, s)
    a = np.arange(sides) / sides * 2 * np.pi
    ring = np.cos(a)[None, :, None] * s[:, None] + np.sin(a)[None, :, None] * b[:, None]
    r = np.linspace(r0, r1, n)[:, None, None]
    t = np.linspace(0, 1, n)[:, None, None]
    c = np.asarray(c0, float) * (1 - t) + np.asarray(c1 if c1 is not None else c0, float) * t
    return Mesh((path[:, None] + ring * r).reshape(-1, 3), ring.reshape(-1, 3), np.broadcast_to(c, (n, sides, 3)).reshape(-1, 3), tint, trans, ao, grid_faces(n, sides, True))


def blade(path, widths, c0, c1=None, side=None, fold=0.0, tint=0.0, trans=0.6, ao=(0.6, 1.0), cols=2, curl=0.0, rim=None):
    """A leaf or petal along a path. widths per path point, fold lifts the edges (V shape), curl bends them down.
    `side` is the width direction at the root. rim: colour of the edge."""
    path = np.asarray(path, float)
    n = len(path)
    w = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(widths)), widths)
    tan = norm(np.gradient(path, axis=0))
    s = np.asarray(side if side is not None else np.cross(UP, path[-1] - path[0] + [1e-4, 0, 1e-4]), float)
    s = norm(s - tan * (tan * s).sum(-1, keepdims=True))
    up = norm(np.cross(tan, s))
    up *= np.where((up[:, 1:2].mean() >= 0), 1.0, -1.0)
    x = np.linspace(-1, 1, cols)[None, :, None]
    lift = (np.abs(x) * fold - x * x * curl)
    v = path[:, None] + s[:, None] * x * w[:, None, None] / 2 + up[:, None] * lift * w[:, None, None] / 2
    nn = norm(up[:, None] - s[:, None] * np.sign(x) * (fold - 2 * np.abs(x) * curl) * 0.8)
    t = np.linspace(0, 1, n)[:, None, None]
    c = np.asarray(c0, float) * (1 - t) + np.asarray(c1 if c1 is not None else c0, float) * t
    c = np.broadcast_to(c, (n, cols, 3)).copy()
    if rim is not None:
        c[:, [0, -1]] = c[:, [0, -1]] * 0.4 + np.asarray(rim) * 0.6
    a = np.broadcast_to((ao[0] + (ao[1] - ao[0]) * t)[..., 0], (n, cols))
    m = Mesh(v.reshape(-1, 3), nn.reshape(-1, 3), c.reshape(-1, 3), tint, trans, a.reshape(-1), grid_faces(n, cols))
    return tidy(m)


def tidy(m):
    """Drops zero-area triangles that appear where a blade comes to a point."""
    a, b, c = (m.v[m.f[:, i]] for i in range(3))
    keep = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10
    m.f = m.f[keep]
    return m


def dome(r, h, rings, sides, c0, c1, trans=0.2, ao=1.0, tint=0.0):
    """Half ellipsoid on the ground plane, colour from rim c0 to top c1."""
    t = np.linspace(0, 1, rings + 1)
    a = np.arange(sides) / sides * 2 * np.pi
    e = t * np.pi / 2
    v = np.stack([np.cos(e)[:, None] * np.cos(a) * r, np.broadcast_to((np.sin(e) * h)[:, None], (rings + 1, sides)), np.cos(e)[:, None] * np.sin(a) * r], -1)
    n = norm(v * np.array([1 / r ** 2, 1 / h ** 2, 1 / r ** 2]))
    k = t[:, None, None]
    c = np.broadcast_to(np.asarray(c0, float) * (1 - k) + np.asarray(c1, float) * k, (rings + 1, sides, 3))
    return tidy(Mesh(v.reshape(-1, 3), n.reshape(-1, 3), c.reshape(-1, 3), tint, trans, ao, grid_faces(rings + 1, sides, True)))


def spikes(center, radius, count, length, width, c0, c1, rng, squash=1.0, up_only=False, trans=0.5, spread=0.35, segs=1):
    """Florets, hairs or bristles that point away from a centre. One kite each."""
    i = np.arange(count) + 0.5
    phi = np.arccos(1 - (1.15 if up_only else 1.85) * i / count)
    th = np.pi * (1 + 5 ** 0.5) * i
    d = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], -1)
    d = norm(d + rng.normal(0, spread * 0.3, d.shape))
    parts = []
    for k in range(count):
        u = d[k]
        s = norm(np.cross(u, rng.normal(size=3)))
        b = center + u * radius * np.array([1, squash, 1]) * 0.55
        L = length * rng.uniform(0.8, 1.15)
        tip = b + u * L
        mid = b + u * L * 0.62
        v = np.array([b, mid - s * width / 2, mid + s * width / 2, tip])
        nn = norm(np.stack([u * 0.8 + np.cross(u, s) * 0.3] * 4))
        parts.append(Mesh(v, nn, np.array([c0, np.add(c0, c1) / 2, np.add(c0, c1) / 2, c1]), 0.0, trans, np.array([0.5, 0.85, 0.85, 1.0]), [(0, 1, 2), (1, 3, 2)]))
    return total(parts)
