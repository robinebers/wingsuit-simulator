"""Skeleton, forward kinematics and key poses of the wingsuit pilot. numpy only: used inside Blender and outside.

Game root frame: -Z forward, +Y up, +X right, metres. Origin = pelvis centre.
Rest pose = the standing A-pose of the CC0 base body, scaled to 1.80 m, facing -Z.
Every bone keeps a GLOBAL rotation R that maps rest-pose vectors to posed vectors:  p = R @ (p_rest - j_rest) + j
"""
import numpy as np

SCALE = 1.80 / 1.69
ORIGIN_B = np.array([0.0, 0.005, 0.970])  # pelvis centre in (scaled) Blender body coordinates


def b2g(p):
    """Blender body coordinates (z up, facing -y, +x = the character's left) -> game root frame."""
    p = np.asarray(p, float) - ORIGIN_B
    return np.stack([-p[..., 0], p[..., 2], p[..., 1]], -1)


def g2b(p):
    p = np.asarray(p, float)
    return np.stack([-p[..., 0], p[..., 2], p[..., 1]], -1) + ORIGIN_B


# name: (parent, head, tail) in scaled Blender body coordinates, left side (+x)
_C = {
    'hips': (None, (0, 0.010, 0.955), (0, 0.000, 1.060)),
    'spine1': ('hips', (0, 0.000, 1.060), (0, 0.010, 1.200)),
    'spine2': ('spine1', (0, 0.010, 1.200), (0, 0.025, 1.470)),
    'neck': ('spine2', (0, 0.025, 1.495), (0, -0.010, 1.600)),
    'head': ('neck', (0, -0.010, 1.600), (0, -0.030, 1.790)),
}
_L = {
    'clavicle': ('spine2', (0.025, -0.020, 1.455), (0.185, 0.020, 1.435)),
    'upperarm': ('clavicle', (0.193, 0.022, 1.418), (0.308, 0.003, 1.165)),
    'forearm': ('upperarm', (0.308, 0.003, 1.165), (0.400, -0.066, 0.932)),
    'hand': ('forearm', (0.400, -0.066, 0.932), (0.441, -0.108, 0.845)),
    'thumb1': ('hand', (0.396, -0.108, 0.902), (0.393, -0.152, 0.880)),
    'thumb2': ('thumb1', (0.393, -0.152, 0.880), (0.394, -0.190, 0.856)),
    'index1': ('hand', (0.436, -0.138, 0.852), (0.446, -0.160, 0.829)),
    'index2': ('index1', (0.446, -0.160, 0.829), (0.447, -0.172, 0.807)),
    'index3': ('index2', (0.447, -0.172, 0.807), (0.447, -0.181, 0.785)),
    'middle1': ('hand', (0.441, -0.114, 0.846), (0.456, -0.133, 0.816)),
    'middle2': ('middle1', (0.456, -0.133, 0.816), (0.459, -0.145, 0.790)),
    'middle3': ('middle2', (0.459, -0.145, 0.790), (0.462, -0.156, 0.762)),
    'ring1': ('hand', (0.441, -0.091, 0.844), (0.456, -0.105, 0.810)),
    'ring2': ('ring1', (0.456, -0.105, 0.810), (0.458, -0.114, 0.782)),
    'ring3': ('ring2', (0.458, -0.114, 0.782), (0.455, -0.123, 0.758)),
    'pinky1': ('hand', (0.436, -0.068, 0.842), (0.448, -0.067, 0.810)),
    'pinky2': ('pinky1', (0.448, -0.067, 0.810), (0.452, -0.067, 0.788)),
    'pinky3': ('pinky2', (0.452, -0.067, 0.788), (0.454, -0.067, 0.766)),
    'thigh': ('hips', (0.095, 0.005, 0.925), (0.142, 0.015, 0.505)),
    'shin': ('thigh', (0.142, 0.015, 0.505), (0.188, 0.050, 0.085)),
    'foot': ('shin', (0.188, 0.050, 0.085), (0.222, -0.075, 0.025)),
    'toe': ('foot', (0.222, -0.075, 0.025), (0.245, -0.140, 0.020)),
}
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')

BONES, PARENT, HEAD, TAIL = [], {}, {}, {}
for n, (p, h, t) in _C.items():
    BONES.append(n); PARENT[n] = p; HEAD[n] = b2g(h); TAIL[n] = b2g(t)
for side, sx in (('L', 1), ('R', -1)):
    for n, (p, h, t) in _L.items():
        nn = f'{n}_{side}'
        BONES.append(nn)
        PARENT[nn] = p if p in _C else f'{p}_{side}'
        HEAD[nn] = b2g(np.array(h) * (sx, 1, 1)); TAIL[nn] = b2g(np.array(t) * (sx, 1, 1))
BODY_BONES = list(BONES)      # bones that carry the body skin (heat weights)
# helpers: sleeve = forearm without its twist (carries the suit), grip = gripper bar in the wing tip, pack = container
for side, sx in (('L', 1), ('R', -1)):
    for n, p, h, t in (('sleeve', 'upperarm', _L['forearm'][1], _L['forearm'][2]),
                       ('grip', 'hand', (0.430, -0.150, 0.840), (0.440, 0.080, 0.820))):
        nn = f'{n}_{side}'; BONES.append(nn); PARENT[nn] = f'{p}_{side}'
        HEAD[nn] = b2g(np.array(h) * (sx, 1, 1)); TAIL[nn] = b2g(np.array(t) * (sx, 1, 1))
BONES.append('pack'); PARENT['pack'] = 'spine2'; HEAD['pack'] = b2g((0, 0.13, 1.25)); TAIL['pack'] = b2g((0, 0.13, 1.45))
BONES.append('needle'); PARENT['needle'] = 'hand_L'; HEAD['needle'] = HEAD['hand_L'].copy(); TAIL['needle'] = TAIL['hand_L'].copy()   # altimeter needle, moved by the runtime
BONES.append('pc'); PARENT['pc'] = 'pack'; HEAD['pc'] = HEAD['pack'].copy(); TAIL['pc'] = TAIL['pack'].copy()             # pilot chute handle, hidden after the throw
BINDEX = {n: i for i, n in enumerate(BONES)}


def norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot(axis, ang):
    a = norm(axis); c, s = np.cos(ang), np.sin(ang)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def rx(d): return rot((1, 0, 0), np.radians(d))
def ry(d): return rot((0, 1, 0), np.radians(d))
def rz(d): return rot((0, 0, 1), np.radians(d))


def frame(d, n):
    """Orthonormal frame with x along d and y as close as possible to n."""
    x = norm(d); y = np.asarray(n, float) - x * np.dot(n, x); y = norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def aim(d0, n0, d1, n1):
    return frame(d1, n1) @ frame(d0, n0).T


def bone_dir(b):
    return norm(TAIL[b] - HEAD[b])


class Pose:
    """Global rotation per bone. Unset bones follow their parent rigidly."""

    def __init__(self, root=None, trans=(0, 0, 0)):
        self.G = {}
        self.local = {}
        self.root = np.eye(3) if root is None else root
        self.trans = np.asarray(trans, float)

    def set(self, b, R):  # global rotation
        self.G[b] = R; return self

    def loc(self, b, R):  # rotation applied on top of the parent, expressed in rest axes
        self.local[b] = R; return self

    def solve(self):
        R, J = {}, {}
        for b in BONES:
            p = PARENT[b]
            Rp = self.root if p is None else R[p]
            if b in self.G: R[b] = self.G[b]
            elif b in self.local: R[b] = Rp @ self.local[b]
            else: R[b] = Rp
            if p is None: J[b] = self.root @ HEAD[b] + self.trans
            else: J[b] = R[p] @ (HEAD[b] - HEAD[p]) + J[p]
        self.R, self.J = R, J
        return self

    def mats(self):
        """(n,3,4) skinning matrices rest -> posed."""
        M = np.zeros((len(BONES), 3, 4))
        for i, b in enumerate(BONES):
            M[i, :, :3] = self.R[b]; M[i, :, 3] = self.J[b] - self.R[b] @ HEAD[b]
        return M

    def point(self, b, p_rest):
        return self.R[b] @ (np.asarray(p_rest) - HEAD[b]) + self.J[b]

    def tail(self, b):
        return self.point(b, TAIL[b])


# ------------------------------------------------------------------------------------------------ hand helpers
def hand_axes(side):
    """Rest-pose hand frame: d = along the hand, n = back of the hand (dorsal), w = towards the thumb."""
    s = 'L' if side == 'L' else 'R'
    d = norm(HEAD[f'middle1_{s}'] - HEAD[f'hand_{s}'])
    w = HEAD[f'index1_{s}'] - HEAD[f'pinky1_{s}']; w = norm(w - d * np.dot(w, d))
    n = np.cross(d, w) if s == 'R' else np.cross(w, d)
    return d, norm(n), w


def curl_fingers(P, side, amount, thumb=0.6, spread=0.0, per=None):
    """Curl angles in degrees for the three joints: amount = (mcp, pip, dip)."""
    d, n, w = hand_axes(side)
    sg = 1.0 if side == 'R' else -1.0
    # curling turns d towards -n (palm); axis = w x ... chosen so that +angle closes the hand
    ax = np.cross(d, -n)
    for f in ('index', 'middle', 'ring', 'pinky'):
        a = per[f] if per and f in per else amount
        sp = {'index': 1, 'middle': 0.2, 'ring': -0.6, 'pinky': -1.2}[f] * spread
        P.loc(f'{f}1_{side}', rot(ax, np.radians(a[0])) @ rot(n, np.radians(sp) * sg))
        P.loc(f'{f}2_{side}', rot(ax, np.radians(a[1])))
        P.loc(f'{f}3_{side}', rot(ax, np.radians(a[2])))
    if isinstance(thumb, (int, float)): thumb = (35 * thumb, 40 * thumb, 30 * thumb)
    # thumb: oppose (roll around the hand axis) then flex
    ta = norm(TAIL[f'thumb1_{side}'] - HEAD[f'thumb1_{side}'])
    P.loc(f'thumb1_{side}', rot(d, -sg * np.radians(thumb[0])) @ rot(ax, np.radians(thumb[1] * 0.5)))
    P.loc(f'thumb2_{side}', rot(np.cross(ta, -n), np.radians(thumb[2])))
    return P


def limb(P, side, bone, d1, n0, n1):
    P.set(f'{bone}_{side}', aim(bone_dir(f'{bone}_{side}'), n0, d1, n1))


def arm(P, side, upper, fore, hand, elbow_axis, palm_n, clav=0.0, clav_fwd=0.0):
    """Directions are given for the RIGHT side in root space and mirrored for the left.
    elbow_axis: hinge axis of the elbow (root space). palm_n: direction the back of the hand faces."""
    m = np.array([1, 1, 1.0]) if side == 'R' else np.array([-1, 1, 1.0])
    ma = np.array([1, 1, 1.0]) if side == 'R' else np.array([1, -1, -1.0])  # axes are pseudovectors
    upper, fore, hand = [norm(np.asarray(v, float) * m) for v in (upper, fore, hand)]
    ea = np.asarray(elbow_axis, float) * ma; pn = np.asarray(palm_n, float) * m
    s = side
    # rest hinge axis: normal of the plane upper arm / forearm
    e0 = norm(np.cross(bone_dir(f'upperarm_{s}'), bone_dir(f'forearm_{s}')))
    d, n, w = hand_axes(s)
    chest = P.G.get('spine2')
    if chest is None:
        chest = P.root
        for b in ('hips', 'spine1', 'spine2'):
            chest = P.G[b] if b in P.G else (chest @ P.local[b] if b in P.local else chest)
    sg = 1.0 if s == 'R' else -1.0
    P.set(f'clavicle_{s}', chest @ rot((0, 0, 1), np.radians(clav) * sg) @ rot((0, 1, 0), np.radians(clav_fwd) * sg))
    P.set(f'upperarm_{s}', aim(bone_dir(f'upperarm_{s}'), e0, upper, ea))
    P.set(f'hand_{s}', aim(d, n, hand, pn))
    # forearm: hinge axis at the elbow, half of the wrist twist (pronation) spread into it
    Rf = aim(bone_dir(f'forearm_{s}'), e0, fore, ea)
    nh = Rf.T @ (P.G[f'hand_{s}'] @ n)       # where the dorsal direction ended up, in forearm rest axes
    fd = bone_dir(f'forearm_{s}')
    a0 = n - fd * np.dot(n, fd); a1 = nh - fd * np.dot(nh, fd)
    tw = np.arctan2(np.dot(np.cross(a0, a1), fd), np.dot(a0, a1))
    P.set(f'forearm_{s}', Rf @ rot(fd, tw * 0.55)); P.set(f'sleeve_{s}', Rf)
    P.twist = getattr(P, 'twist', {}); P.twist[s] = np.degrees(tw)
    return P


def leg(P, side, thigh, shin, foot, knee_axis=(-1, 0, 0), toe=0.0):
    m = np.array([1, 1, 1.0]) if side == 'R' else np.array([-1, 1, 1.0])
    ma = np.array([1, 1, 1.0]) if side == 'R' else np.array([1, -1, -1.0])
    s = side
    ka = np.asarray(knee_axis, float) * ma
    k0 = np.array([-1.0, 0, 0])
    P.set(f'thigh_{s}', aim(bone_dir(f'thigh_{s}'), k0, np.asarray(thigh, float) * m, ka))
    P.set(f'shin_{s}', aim(bone_dir(f'shin_{s}'), k0, np.asarray(shin, float) * m, ka))
    fd = np.asarray(foot, float) * m
    P.set(f'foot_{s}', aim(bone_dir(f'foot_{s}'), k0, fd, ka))
    P.loc(f'toe_{s}', rx(toe))
    return P


GRIP = dict(amount=(62, 78, 45), thumb=(38, 30, 42))


def fly_pose(torso=(0, -0.02, -1), upper=(0.975, -0.06, 0.19), fore=(0.935, -0.17, 0.31), hand=(0.95, -0.12, 0.28),
             leg_spread=25.0, leg_drop=3.5, knee=4.0, head_up=68.0, clav=16.0, clav_fwd=6.0, twist=0.0, chest_pitch=0.0,
             left=None, right=None, grip=GRIP, spine_side=0.0, legL=None, legR=None, foot_point=1.0):
    """Prone flight pose. head_up = how far the head is lifted out of the body axis."""
    t = norm(torso)
    pitch = np.degrees(np.arcsin(t[1]))
    P = Pose(root=rx(-90))
    P.set('hips', rx(-90))
    P.set('spine1', rz(twist * 0.3) @ ry(spine_side * 0.4) @ rx(-90 + pitch * 0.5 + chest_pitch * 0.4))
    P.set('spine2', rz(twist) @ ry(spine_side) @ rx(-90 + pitch + chest_pitch))
    C = P.G['spine2']
    P.set('neck', C @ rx(head_up * 0.40))
    P.set('head', C @ rx(head_up))
    for s, o in (('L', left), ('R', right)):
        a = dict(upper=upper, fore=fore, hand=hand, clav=clav, clav_fwd=clav_fwd)
        if o: a.update(o)
        arm(P, s, a['upper'], a['fore'], a['hand'], a.get('hinge', (0.05, -0.75, -0.65)), a.get('back', (0.0, 1.0, -0.30)), a['clav'], a['clav_fwd'])
        curl_fingers(P, s, **grip)
    for s, o in (('L', legL), ('R', legR)):
        sp, dr, kn = (leg_spread, leg_drop, knee) if o is None else o
        a, b = np.radians(sp), np.radians(dr)
        th = np.array([np.sin(a) * np.cos(b), -np.sin(b), np.cos(a) * np.cos(b)])
        a2, b2 = np.radians(sp - 1.5), np.radians(dr - kn)   # the knee bends the shin upwards (towards the back)
        sh = np.array([np.sin(a2) * np.cos(b2), -np.sin(b2), np.cos(a2) * np.cos(b2)])
        ft = np.array([np.sin(a + 0.08), -0.60 + 0.36 * foot_point, 1.0])
        leg(P, s, th, sh, ft, knee_axis=(-np.cos(a), 0.0, np.sin(a)), toe=12)
    return P.solve()


def fly_neutral():
    return fly_pose()


def skin(v, W, M):
    """Linear blend skinning. v (n,3), W (n,b), M (b,3,4). W may cover only the first bones."""
    M = M[:W.shape[1]]
    T = np.tensordot(W, M, axes=(1, 0))
    return np.einsum('nij,nj->ni', T[:, :, :3], v) + T[:, :, 3], T


# the altimeter needle turns around the dorsal axis of the left hand, at the centre of the dial (see worn.altimeter)
_d, _n, _w = hand_axes('L'); HEAD['needle'] = HEAD['hand_L'] + _d * .040 + _n * .0345; TAIL['needle'] = HEAD['needle'] + _n * .01
