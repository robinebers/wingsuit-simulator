"""Skeleton, poses and skinning of the people. numpy only: used inside Blender and outside.

Body coordinates are those of the CC0 base meshes (metres, z up, facing -y, +x = the character's left).
Game coordinates: -Z forward, +Y up, +X right.
Every bone keeps a global rotation R that maps rest vectors to posed vectors: p = R (p_rest - j_rest) + j.
"""
import numpy as np

# name: (parent, head, tail) of the male body, left side (+x).
_C = {
    'hips': (None, (0, 0.009, 0.897), (0, 0.000, 0.995)),
    'spine': ('hips', (0, 0.000, 0.995), (0, 0.009, 1.127)),
    'chest': ('spine', (0, 0.009, 1.127), (0, 0.023, 1.380)),
    'neck': ('chest', (0, 0.023, 1.404), (0, -0.009, 1.502)),
    'head': ('neck', (0, -0.009, 1.502), (0, -0.028, 1.681)),
}
_L = {
    'clavicle': ('chest', (0.023, -0.019, 1.366), (0.174, 0.019, 1.347)),
    'upperarm': ('clavicle', (0.181, 0.021, 1.331), (0.289, 0.003, 1.094)),
    'forearm': ('upperarm', (0.289, 0.003, 1.094), (0.376, -0.062, 0.875)),
    'hand': ('forearm', (0.376, -0.062, 0.875), (0.430, -0.125, 0.740)),
    'thigh': ('hips', (0.089, 0.005, 0.868), (0.133, 0.014, 0.474)),
    'shin': ('thigh', (0.133, 0.014, 0.474), (0.177, 0.047, 0.080)),
    'foot': ('shin', (0.177, 0.047, 0.080), (0.225, -0.120, 0.020)),
}
BONES, PARENT, _HEAD, _TAIL = [], {}, {}, {}
for _n, (_p, _h, _t) in _C.items():
    BONES.append(_n); PARENT[_n] = _p; _HEAD[_n] = np.array(_h, float); _TAIL[_n] = np.array(_t, float)
for _s, _x in (('L', 1), ('R', -1)):
    for _n, (_p, _h, _t) in _L.items():
        _b = f'{_n}_{_s}'; BONES.append(_b); PARENT[_b] = _p if _p in _C else f'{_p}_{_s}'
        _HEAD[_b] = np.array(_h) * (_x, 1, 1); _TAIL[_b] = np.array(_t) * (_x, 1, 1)
INDEX = {b: i for i, b in enumerate(BONES)}


def joints(male, body):
    """Joint positions of `body`, which shares its vertex order with the male mesh: every joint moves with the ring of
    vertices around it."""
    out = {}
    for b in BONES:
        ends = []
        for j in (_HEAD[b], _TAIL[b]):
            d = np.linalg.norm(male - j, axis=1)
            k = np.argsort(d)[:80]
            a, c = male[k], body[k]
            size = np.linalg.norm(c - c.mean(0), axis=1).mean() / np.linalg.norm(a - a.mean(0), axis=1).mean()
            ends.append(c.mean(0) + (j - a.mean(0)) * size)
        out[b] = ends
    return out


def b2g(p):
    p = np.asarray(p, float)
    return np.stack([-p[..., 0], p[..., 2], p[..., 1]], -1)


def rot(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def rx(d): return rot((1, 0, 0), d)
def ry(d): return rot((0, 1, 0), d)
def rz(d): return rot((0, 0, 1), d)


def between(a, b):
    """Shortest rotation that turns direction a into direction b."""
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); c = a @ b
    if c < -0.9999: return rot(np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0]), 180)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


class Skeleton:
    """Rest pose in game coordinates with the soles at y = 0."""

    def __init__(self, male, body, scale=1.0):
        j = joints(male, body)
        self.scale = scale
        self.floor = body[:, 2].min()
        g = lambda p: b2g((np.asarray(p) - (0, 0, self.floor)) * scale)
        self.head = {b: g(j[b][0]) for b in BONES}
        self.tail = {b: g(j[b][1]) for b in BONES}
        self.verts = g(body)

    def dir(self, b):
        d = self.tail[b] - self.head[b]
        return d / np.linalg.norm(d)

    def solve(self, local=None, world=None, aim=None, root=np.eye(3), move=(0, 0, 0)):
        """local: rotation on top of the parent, in rest axes. world: rotation that replaces everything above it.
        aim: direction in game axes the bone points to, by the shortest turn from where its parent leaves it."""
        local, world, aim = local or {}, world or {}, aim or {}
        R, J = {}, {}
        for b in BONES:
            p = PARENT[b]; Rp = root if p is None else R[p]
            if b in world: R[b] = world[b]
            elif b in aim: R[b] = between(Rp @ self.dir(b), aim[b]) @ Rp @ local.get(b, np.eye(3))
            else: R[b] = Rp @ local.get(b, np.eye(3))
            J[b] = self.head[b] + np.asarray(move, float) if p is None else R[p] @ (self.head[b] - self.head[p]) + J[p]
        return R, J

    def skin(self, W, R, J, verts=None):
        """Linear blend skinning of the rest vertices."""
        v = self.verts if verts is None else verts
        out = np.zeros_like(v)
        for b in BONES:
            w = W[:, INDEX[b]:INDEX[b] + 1]
            if w.max() > 0: out += w * ((v - self.head[b]) @ R[b].T + J[b])
        return out

    def transforms(self, R, J, R0=None, J0=None):
        """Skinning rotation and translation per bone, relative to a bind pose (default: the rest pose)."""
        q, t = np.zeros((len(BONES), 4)), np.zeros((len(BONES), 3))
        for i, b in enumerate(BONES):
            A = R[b] if R0 is None else R[b] @ R0[b].T
            o = self.head[b] if J0 is None else J0[b]
            q[i] = mat_quat(A); t[i] = J[b] - A @ o
        return q, t


def mat_quat(m):
    """Rotation matrix to quaternion x, y, z, w."""
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4])
    i = int(np.argmax(np.diag(m))); j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = np.zeros(4); q[i] = s / 4; q[j] = (m[j, i] + m[i, j]) / s; q[k] = (m[k, i] + m[i, k]) / s; q[3] = (m[k, j] - m[j, k]) / s
    return q


def continuous(q):
    """Flips signs so that neighbouring frames never take the long way round. q: (frames, bones, 4)."""
    q = q.copy()
    for f in range(1, len(q)):
        flip = (q[f] * q[f - 1]).sum(-1) < 0
        q[f][flip] *= -1
    return q
