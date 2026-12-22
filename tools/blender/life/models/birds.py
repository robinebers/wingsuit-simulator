"""Alpine chough (Pyrrhocorax graculus) and alpine swift (Tachymarptis melba).

Plan forms and proportions follow photographs: choughs have broad wings with five open "fingers", a full tail and a yellow bill;
swifts are a cigar with two stiff sickles, brown above, white throat and belly. Bones: body, arm, hand and tip of each wing, tail,
head. Clips: glide, beat (one wing beat), fold (wings drawn in for a dive). The shader mixes them.

usage: python -I birds.py <out dir>
"""
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from human import continuous, mat_quat, rot, rx, ry, rz
from meshkit import CLOTH, FEATHER, PLASTIC, SKIN, Part, ellipsoid, join, loft, occlusion, save, superring, tube

BONES = ['body', 'arm_R', 'hand_R', 'tip_R', 'arm_L', 'hand_L', 'tip_L', 'tail', 'head']
NB = len(BONES); I = {b: i for i, b in enumerate(BONES)}


def feather(root, tip, width, up=0.0, bow=0.012, rows=6, blunt=0.75, lift=(0, 1, 0)):
    """One flight feather: a slightly arched strip with a rounded tip, three points across."""
    root, tip = np.asarray(root, float), np.asarray(tip, float); d = tip - root; L = np.linalg.norm(d); d /= L
    side = np.cross(d, lift); side /= np.linalg.norm(side); n = np.cross(side, d)
    t = np.r_[np.linspace(0, 0.8, rows - 2), 0.93, 1.0]
    w = width * np.interp(t, [0, 0.15, 0.6, 0.8, 0.93, 1.0], [0.45, 0.8, 1.0, 0.95, blunt * 0.78, 0.18])
    mid = root + np.outer(t * L, d) + n * (bow * np.sin(np.pi * t) * L * 4)[:, None] * 0.25 + n * up
    P = np.stack([mid - side * (w * 0.62)[:, None] - n * 0.0010, mid + n * 0.0014, mid + side * (w * 0.38)[:, None] - n * 0.0010], 1)
    p, f = loft(P, cap=False, close=False)
    return p, f, t


def wing_weights(x, z, wrist, tip_from, tip_to, blend=0.03):
    """Arm, hand and tip shares by span."""
    h = np.clip((x - (wrist - blend)) / (2 * blend), 0, 1); h = h * h * (3 - 2 * h)
    t = np.clip((x - tip_from) / (tip_to - tip_from), 0, 1) ** 1.3
    b = np.clip((x - 0.012) / 0.028, 0, 1)
    w = np.zeros((len(x), NB)); w[:, I['tip_R']] = b * h * t; w[:, I['hand_R']] = b * h * (1 - t); w[:, I['arm_R']] = b * (1 - h); w[:, 0] = 1 - b
    return w


def both(parts):
    """Adds the left wing."""
    out = list(parts); swap = [I[b.replace('_R', '_X').replace('_L', '_R').replace('_X', '_L')] for b in BONES]
    for q in parts:
        m = q.mirror(); m.w = m.w[:, swap]; out.append(m)
    return out


def body_loft(stations, n, color, upper=None):
    """Body of revolution-ish: stations (z, half width, half height, centre y)."""
    R = np.array([superring((0, y, z), (1, 0, 0), (0, 1, 0), a, b, n, 2.0) for z, a, b, y in stations]); p, f = loft(R)
    c = np.array([color(q) for q in p])
    return p, f, c


# Chough -------------------------------------------------------------------------------------------------------------------

BLACK = np.array([0.0125, 0.0125, 0.0145]); DARK = np.array([0.021, 0.019, 0.018])


def chough(level):
    nose = [(-0.150, .002, .002, .004), (-0.128, .008, .009, .006), (-0.112, .0165, .018, .008), (-0.092, .0195, .021, .008), (-0.072, .021, .022, .004), (-0.045, .031, .031, 0),
            (-0.010, .038, .037, -.004), (0.030, .036, .035, -.004), (0.065, .025, .025, -.001), (0.095, .015, .013, .002), (0.115, .008, .005, .002)]
    if level == 0: st, n = nose, 14
    elif level == 1: st, n = nose[::2], 8
    elif level == 2: st, n = [nose[0], nose[3], nose[6], nose[-1]], 5
    else: st, n = [nose[0], nose[6], nose[-1]], 3
    p, f, c = body_loft(st, n, lambda q: BLACK)
    w = np.zeros((len(p), NB)); k = np.clip((-0.055 - p[:, 2]) / 0.03, 0, 1); w[:, I['head']] = k; w[:, 0] = 1 - k
    parts = [Part(p, f, c, 0, FEATHER, w=w)]
    if level < 2:
        # Bill, a little down-curved; feet tucked under the tail.
        p, f = tube([(0, .006, -.140), (0, .005, -.152), (0, .002, -.163), (0, -.003, -.171)], [.0062, .0052, .0036, .0010], 7 if level == 0 else 4)
        parts.append(Part(p, f, (0.60, 0.40, 0.035), 0, PLASTIC, bone=I['head'], nb=NB))
        for x in (-1, 1):
            p, f = tube([(0.012 * x, -.036, .020), (0.013 * x, -.040, .052), (0.013 * x, -.036, .078)], [.0045, .0036, .0050], 5 if level == 0 else 3)
            parts.append(Part(p, f, (0.50, 0.075, 0.02), 0, SKIN, bone=0, nb=NB))
    if level == 0:
        for x in (-1, 1):
            p, f = ellipsoid((0.0165 * x, .013, -.113), (.0030, .0036, .0036), 8, 5); parts.append(Part(p, f, (0.004, 0.004, 0.004), 0, PLASTIC, bone=I['head'], nb=NB))
    wing = []
    tips = np.array([(.385, -.008), (.404, .016), (.407, .044), (.396, .070), (.372, .093), (.345, .104), (.315, .108), (.286, .107), (.260, .104), (.236, .101)])[::-1]
    if level == 0:
        # Primaries fan out from the hand, secondaries from the forearm, tertials close the gap to the body.
        for i, (x, z) in enumerate(tips):
            k = i / 9; root = (0.193 + 0.060 * k, 0.002, -0.052 - 0.014 * np.sin(np.pi * k)); q = feather(root, (x, 0.003, z), 0.027 - 0.004 * k, up=0.0011 * (9 - i) * 0.5, blunt=0.7, rows=7)
            wing.append((q[0], q[1], DARK * (1.0 + 0.10 * (i % 2))))
        for i in range(9):
            k = i / 8; q = feather((0.100 + 0.092 * k, 0.003, -0.012 - 0.044 * k), (0.098 + 0.122 * k, 0.001, 0.104 - 0.004 * k), 0.030, up=0.0006 * (9 - i) + 0.004, rows=5, blunt=0.9)
            wing.append((q[0], q[1], DARK * (1.0 + 0.10 * (i % 2))))
        for i in range(4):
            k = i / 3; q = feather((0.030 + 0.060 * k, 0.006, -0.018), (0.026 + 0.064 * k, 0.004, 0.106 - 0.010 * (1 - k)), 0.034, up=0.009 - 0.001 * i, rows=5, blunt=0.95)
            wing.append((q[0], q[1], DARK))
        # The feathered arm: thick at the front, covering the quills.
        xs = np.array([.010, .045, .085, .125, .165, .195, .222, .248, .266]); le = np.array([-.046, -.052, -.057, -.067, -.079, -.083, -.080, -.070, -.060]); ch = np.array([.110, .105, .098, .096, .092, .080, .062, .042, .016]); th = np.array([.017, .014, .012, .011, .010, .009, .007, .005, .002])
        R = []
        for x, l, c, t in zip(xs, le, ch, th):
            a = np.arange(12) / 12 * 2 * np.pi; u = 0.5 - 0.5 * np.cos(a); y = np.sin(a) * t * 1.9 * np.sqrt(np.maximum(u, 0)) * (1 - u) ** 0.8 + 0.004
            R.append(np.stack([np.full(12, x), y, l + c * u], 1))
        p, f = loft(np.array(R)); wing.append((p, f, BLACK * 1.1))
    else:
        m = {1: 9, 2: 4, 3: 2}[level]; x = np.linspace(0.012, 0.335 if level == 1 else 0.40, m)
        le = np.interp(x, [.01, .085, .165, .195, .25, .30, .36, .40], [-.046, -.057, -.079, -.083, -.068, -.048, -.020, .012]); te = np.interp(x, [.01, .10, .20, .26, .32, .36, .40], [.100, .105, .101, .104, .106, .094, .034])
        P = np.stack([np.stack([x, np.full(m, .004), le], 1), np.stack([x, np.full(m, .012), le * 0.6 + te * 0.4], 1), np.stack([x, np.full(m, .001), te], 1)], 1) if level == 1 else np.stack([np.stack([x, np.full(m, .004), le], 1), np.stack([x, np.full(m, .001), te], 1)], 1)
        p, f = loft(P, cap=False, close=False); wing.append((p, f, DARK))
        if level == 1:
            for x, z in tips[3:]:
                a = np.array([0.27 + 0.35 * (x - 0.31), .003, -0.055 + 0.55 * (z + .008)]); b = np.array([x, .003, z]); d = b - a; s = np.array([-d[2], 0, d[0]]) / np.linalg.norm(d) * 0.0085
                p = np.array([a - s, a + s, b + s * 0.6, b - s * 0.6]); wing.append((p, np.array([[0, 1, 2], [0, 2, 3]]), DARK))
    for p, f, c in wing:
        parts += both([Part(p, f, c, 0, FEATHER, w=wing_weights(p[:, 0], p[:, 2], 0.185, 0.27, 0.42))])
    # Tail: twelve feathers in a round fan.
    if level == 0:
        for i in range(12):
            a = np.radians(-25 + 50 * i / 11); q = feather((0.010 * np.sin(a) * 3, 0.004, 0.085), (0.150 * np.sin(a) * 1.02, 0.003, 0.085 + 0.142 * np.cos(a)), 0.029, up=0.0008 * (6 - abs(i - 5.5)), rows=5, blunt=0.95)
            parts.append(Part(q[0], q[1], DARK * (0.9 + 0.12 * (i % 2)), 0, FEATHER, bone=I['tail'], nb=NB))
    else:
        a = np.radians(np.linspace(-29, 29, {1: 7, 2: 3, 3: 2}[level])); r = np.stack([0.150 * np.sin(a), np.full(len(a), .003), 0.085 + 0.142 * np.cos(a)], 1); h = np.stack([0.020 * np.sin(a) * 2, np.full(len(a), .004), np.full(len(a), 0.080)], 1)
        p, f = loft(np.stack([h, r]), cap=False, close=False); parts.append(Part(p, f, DARK, 0, FEATHER, bone=I['tail'], nb=NB))
    return join(parts)


# Swift --------------------------------------------------------------------------------------------------------------------

BROWN = np.array([0.055, 0.041, 0.030]); WHITE = np.array([0.60, 0.57, 0.52])


def swift(level):
    st = [(-0.088, .001, .001, .001), (-0.080, .008, .008, .001), (-0.066, .0150, .0150, .001), (-0.045, .0185, .0185, .001), (-0.015, .0225, .0215, -.001), (0.020, .0205, .0195, -.001), (0.050, .0130, .0120, .001), (0.075, .0070, .0055, .002), (0.090, .003, .002, .002)]
    n = {0: 14, 1: 8, 2: 5, 3: 3}[level]; st = {0: st, 1: st[::2], 2: [st[0], st[3], st[5], st[-1]], 3: [st[0], st[4], st[-1]]}[level]

    def col(q):
        x, y, z = q
        if y > -0.004 - 0.10 * max(z - 0.03, 0): return BROWN
        if -0.076 < z < -0.050: return WHITE                                     # throat
        if -0.028 < z < 0.040: return WHITE                                      # belly
        return BROWN * 1.05
    p, f, c = body_loft(st, n, col)
    w = np.zeros((len(p), NB)); w[:, 0] = 1
    parts = [Part(p, f, c, 0, FEATHER, w=w)]
    m = {0: 15, 1: 8, 2: 4, 3: 3}[level]; s = np.linspace(0, 1, m) ** 0.92
    key = np.linspace(0, 1, 8)
    X = PchipInterpolator(key, [.010, .050, .092, .142, .192, .236, .268, .283])(s)
    LE = PchipInterpolator(key, [-.030, -.047, -.047, -.027, .010, .055, .102, .137])(s); TE = PchipInterpolator(key, [.030, .021, .017, .030, .057, .092, .124, .139])(s)
    if level < 2:
        prof = [(0, 0.0), (0.10, .0055), (0.35, .0058), (0.7, .0025), (1.0, 0.0)] if level == 0 else [(0, 0.0), (0.3, .0055), (1.0, 0.0)]
        P = np.stack([np.stack([X, h * np.interp(s, [0, .2, 1], [1.6, 1.0, .25]) + 0.004, LE + (TE - LE) * u], 1) for u, h in prof], 1)
    else: P = np.stack([np.stack([X, np.full(m, .004), LE], 1), np.stack([X, np.full(m, .003), TE], 1)], 1)
    p, f = loft(P, cap=False, close=False)
    c = BROWN * (0.85 + 0.25 * np.clip((p[:, 0] - 0.02) / 0.2, 0, 1))[:, None] * 0.9
    parts += both([Part(p, f, c, 0, FEATHER, w=wing_weights(p[:, 0], p[:, 2], 0.052, 0.12, 0.29, 0.02))])
    # Short forked tail.
    for x in (-1, 1):
        q = np.array([[0.002 * x, .002, .068], [0.009 * x, .002, .066], [0.027 * x, .002, .118], [0.013 * x, .002, .108], [0.001 * x, .002, .099]]); f = np.array([[0, 1, 4], [1, 3, 4], [1, 2, 3]])
        parts.append(Part(q, f if x > 0 else f[:, ::-1], BROWN * 0.9, 0, FEATHER, bone=I['tail'], nb=NB))
    return join(parts)


# Motion -------------------------------------------------------------------------------------------------------------------

def rig(kind):
    if kind == 'chough': J = dict(arm=(0.024, 0.006, -0.020), hand=(0.185, 0.004, -0.060), tip=(0.285, 0.003, -0.030), tail=(0, 0.002, 0.080), head=(0, 0, -0.055))
    else: J = dict(arm=(0.012, 0.004, -0.010), hand=(0.052, 0.004, -0.030), tip=(0.150, 0.004, 0.010), tail=(0, 0.002, 0.065), head=(0, 0, -0.045))
    j = {'body': np.zeros(3), 'tail': np.array(J['tail']), 'head': np.array(J['head'])}
    for b in ('arm', 'hand', 'tip'):
        j[f'{b}_R'] = np.array(J[b]); j[f'{b}_L'] = np.array(J[b]) * (-1, 1, 1)
    return j


def pose(j, up=0, sweep=0, twist=0, hup=0, hsweep=0, htwist=0, tup=0, tail=0, fan=0, head=0, heave=0, skew=0.0):
    """Angles in degrees for the right wing, mirrored for the left. up: dihedral, sweep: backwards, twist: leading edge down."""
    G = {'body': np.eye(3)}; P = {'body': np.array([0, heave, 0.0])}; par = {'tail': 'body', 'head': 'body'}
    for sd, x in (('R', 1), ('L', -1)):
        k = 1 + skew * x
        L = {f'arm_{sd}': rz(x * up * k) @ ry(-x * sweep) @ rx(-twist), f'hand_{sd}': rz(x * hup) @ ry(-x * hsweep) @ rx(-htwist), f'tip_{sd}': rz(x * tup)}
        par.update({f'arm_{sd}': 'body', f'hand_{sd}': f'arm_{sd}', f'tip_{sd}': f'hand_{sd}'})
        for b, R in L.items(): q = par[b]; G[b] = G[q] @ R; P[b] = G[q] @ (j[b] - j[q]) + P[q]
    for b, R in (('tail', rx(-tail)), ('head', rx(head))): G[b] = R; P[b] = j[b] + P['body']
    return np.array([mat_quat(G[b]) for b in BONES]), np.array([P[b] - G[b] @ j[b] for b in BONES])


def clips(kind):
    j = rig(kind); out = {}; W = 2 * np.pi
    big = kind == 'chough'
    n = 24; F = []
    for k in range(n + 1):
        t = (k % n) / n                                                 # 0 top of the stroke, 0.5 bottom
        # Down in the first 52 %, up a little faster.
        ph = W * t; c = np.cos(ph); s = np.sin(ph); rise = max(-s, 0)
        if big: F.append(pose(j, up=12 + 38 * c, sweep=4 + 14 * rise - 6 * max(s, 0), twist=9 * s - 10 * rise, hup=20 * s - 14 * rise, hsweep=6 + 44 * rise ** 1.2, htwist=6 * s, tup=16 * s, tail=3 * np.cos(ph - 0.8), head=2.5 * c, heave=-0.010 * c))
        else: F.append(pose(j, up=6 + 40 * c, sweep=2 + 6 * rise, twist=8 * s, hup=9 * s, hsweep=2 + 14 * rise, htwist=5 * s, tup=11 * s, tail=0, head=0, heave=-0.004 * c))
    out['beat'] = F
    G = []; m = 40
    for k in range(m + 1):
        a = W * (k % m) / m; q = np.sin(a); r = np.sin(3 * a + 1); u = np.sin(2 * a + 2)
        if big: G.append(pose(j, up=9 + 1.6 * q, sweep=2 + 1.5 * r, twist=1.5 * u, hup=-3 + 2 * r, hsweep=7 + 2.5 * u, tup=9 + 2.5 * q, tail=2 * r, head=2 * u, skew=0.10 * r))
        else: G.append(pose(j, up=-4 + 1.5 * q, sweep=0 + r, hup=-5 + 1.5 * r, hsweep=2 + 2 * u, tup=3 + 1.5 * q, skew=0.12 * r))
    out['glide'] = G
    out['fold'] = [pose(j, up=8, sweep=30, twist=4, hup=-16, hsweep=62, tup=2, tail=-3)] * 2 if big else [pose(j, up=-6, sweep=16, hup=-6, hsweep=34, tup=0)] * 2
    fps = dict(beat=1, glide=8, fold=1)
    return {k: (fps[k], continuous(np.array([q for q, _ in v])), np.array([t for _, t in v])) for k, v in out.items()}


def main():
    for name, make in (('chough', chough), ('swift', swift)):
        lods = [make(i) for i in range(4)]
        for q in lods: q.c[:, 3] = 1
        a = lods[0]; a.c[:, 3] = 0.45 + 0.55 * occlusion((a.p, a.f), a.p, a.n, cell=0.004, reach=0.05, strength=0.6)
        j = rig(name); save(f'{sys.argv[1]}/mesh_{name}.npz', lods, clips(name), None, [j[b] for b in BONES])


if __name__ == '__main__':
    main()
