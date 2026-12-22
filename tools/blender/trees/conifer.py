"""Conifer skeletons: Norway spruce, European larch and mountain pine.

grow() returns plain arrays. Primaries are the branches on the trunk, secondaries are the branchlets that hang from
them, and shoots are the needle covered twigs that make up nearly everything one sees.
Shoot kinds: 0 needles, 1 bare or dead twig, 2 cone.
"""
import math
from collections import namedtuple
import numpy as np
from numba import njit
from core import interp1, smooth, norm3, cross3, seed_rng, D2R

PP = 8   # points per primary
SP = 5   # points per secondary

Params = namedtuple('Params', [
    'H', 'R', 'base',              # height, crown radius, crown base height (metres)
    'prof_x', 'prof_y',            # crown outline: depth below the top 0..1 -> radius fraction
    'spacing', 'whorl', 'inter',   # metres between whorls, branches per whorl, extra branches between whorls
    'el_x', 'el_y',                # depth -> elevation angle where the branch leaves the trunk (degrees)
    'tip_y',                       # depth -> change of that angle towards the tip (degrees)
    'sag',                         # extra gravity sag in the middle (degrees)
    'hang_y',                      # depth -> how much branchlets hang, 0 flat .. 1 vertical
    'bare_y',                      # depth -> bare inner fraction of the branch
    'sec_step', 'sec_len', 'sec_max', 'sec_ang',
    'ter_step', 'ter_len', 'ter_max', 'ter_ang', 'shoot_w',
    'jitter',                      # branch length noise
    'gap',                         # chance that a branch is missing
    'lump',                        # low frequency crown irregularity
    'dead_n', 'dead_len',          # dead branches below the crown
    'dead_in',                     # bare twigs on the shaded inner part, per metre
    'cones', 'leader', 'sway', 'r0', 'lean', 'kx',
])


@njit(cache=True)
def trunk_at(y, H, sway, ph):
    t = y / H
    a = math.sin(t * 5.1 + ph) * 0.6 + math.sin(t * 11.3 + ph * 2.1) * 0.25
    b = math.sin(t * 4.3 + ph * 1.7) * 0.6 + math.sin(t * 9.7 + ph * 0.6) * 0.25
    e = math.sin(ph) * 0.6
    f = math.sin(ph * 1.7) * 0.6
    k = min(1.0, t * 3.0)
    return (a - e) * sway * k, (b - f) * sway * k


@njit(cache=True)
def trunk_radius(y, H, r0):
    t = min(1.0, max(0.0, y / H))
    return r0 * ((1 - t) ** 0.9 * 0.93 + 0.012) + r0 * 0.32 * math.exp(-max(y, 0.0) / 0.45)


@njit(cache=True)
def _gauss():
    return np.random.normal(0.0, 1.0)


@njit(cache=True)
def grow(p, seed):
    seed_rng(seed)
    ph = np.random.uniform(0, 6.28)
    MP, MS, MT = 3000, 90000, 1200000
    prP = np.zeros((MP, PP, 3))
    prR = np.zeros(MP)
    prL = np.zeros(MP)
    prT = np.zeros(MP)
    prK = np.zeros(MP, np.int32)       # 0 live, 1 dead
    seP = np.zeros((MS, SP, 3))
    seL = np.zeros(MS)
    seI = np.zeros(MS, np.int32)
    seS = np.zeros(MS)
    seK = np.zeros(MS, np.int32)
    shA = np.zeros((MT, 3), np.float32)
    shB = np.zeros((MT, 3), np.float32)
    shW = np.zeros(MT, np.float32)
    shC = np.zeros((MT, 2), np.float32)
    shS = np.zeros(MT, np.int32)
    shK = np.zeros(MT, np.int8)
    nP = nS = nT = 0

    # low frequency crown lumps: a few cosine lobes over azimuth and height
    la = np.random.uniform(0, 6.28, 6)
    lb = np.random.uniform(0, 6.28, 6)
    crown = p.H - p.base

    # collect branch attachment points from the top down
    ay = np.zeros(MP)
    aa = np.zeros(MP)
    al = np.zeros(MP)
    ak = np.zeros(MP, np.int32)
    n = 0
    y = p.H - p.leader
    az0 = np.random.uniform(0, 6.28)
    while y > p.base and n < MP - 40:
        t = (p.H - y) / crown
        k = int(p.whorl + np.random.uniform(-0.8, 1.8))
        az0 += np.random.uniform(0.3, 1.2)
        for i in range(k):
            ay[n] = y + _gauss() * 0.05
            aa[n] = az0 + 6.2832 * i / k + _gauss() * 0.22
            al[n] = 1.0
            n += 1
        sp = p.spacing * np.random.uniform(0.75, 1.25) * (0.75 + 0.35 * smooth(0.0, 0.3, t))
        m = int(p.inter + np.random.uniform(0, 1))
        for i in range(m):
            ay[n] = y - np.random.uniform(0.15, 0.85) * sp
            aa[n] = np.random.uniform(0, 6.28)
            al[n] = np.random.uniform(0.4, 0.85)
            n += 1
        y -= sp
    live = n
    for i in range(int(p.dead_n)):
        u = np.random.uniform(0, 1) ** 0.7
        ay[n] = p.base * (0.12 + 0.88 * u) + 0.3
        aa[n] = np.random.uniform(0, 6.28)
        al[n] = np.random.uniform(0.35, 1.0) * (0.45 + 0.55 * u)
        ak[n] = 1
        n += 1

    for b in range(n):
        y = ay[b]
        if y <= 0.2 or y >= p.H:
            continue
        t = (p.H - y) / crown
        az = aa[b]
        dead = ak[b] == 1
        if not dead and np.random.uniform(0, 1) < p.gap * smooth(0.12, 0.4, t):
            continue
        lump = 1.0
        for i in range(6):
            lump += p.lump * 0.42 * math.cos(az * (1 + i % 3) + la[i]) * math.cos(y * (0.5 + 0.23 * i) + lb[i])
        if dead:
            L = p.dead_len * al[b]
        else:
            L = p.R * interp1(t, p.prof_x, p.prof_y) * al[b] * math.exp(_gauss() * p.jitter) * lump
        L = max(L, 0.12)
        el0 = (interp1(t, p.el_x, p.el_y) + _gauss() * 6.0) * D2R
        tip = (interp1(t, p.el_x, p.tip_y) + _gauss() * 5.0) * D2R
        if dead:
            el0 = np.random.uniform(-38, 4) * D2R
            tip = np.random.uniform(-10, 25) * D2R
        sag = p.sag * D2R * min(1.0, L / 3.0)
        if not dead:
            L = L / max(0.6, math.cos(el0 + tip * 0.35))
        tx, tz = trunk_at(y, p.H, p.sway, ph)
        r = trunk_radius(y, p.H, p.r0)
        q = np.array([tx + math.sin(az) * r * 0.6, y, tz + math.cos(az) * r * 0.6])
        prP[nP, 0] = q
        ds = L / (PP - 1)
        da = _gauss() * 0.13
        for i in range(1, PP):
            s = (i - 0.5) / (PP - 1)
            e = el0 + tip * s ** 1.6 - sag * math.sin(math.pi * min(1.0, s * 1.15))
            a = az + da * s * 2 + _gauss() * (0.09 if dead else 0.035)
            q = q + np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)]) * ds
            prP[nP, i] = q
        prL[nP] = L
        prT[nP] = t
        prR[nP] = max(0.006, (0.0095 if not dead else 0.0085) * L ** 0.9)
        prK[nP] = 1 if dead else 0

        # ---- branchlets
        hang = interp1(t, p.el_x, p.hang_y)
        bare = interp1(t, p.el_x, p.bare_y) * np.random.uniform(0.8, 1.2)
        side = 1.0
        s = 0.04 if dead else 0.02
        step = p.sec_step / L
        if dead:
            step *= 2.6
        while s < 0.985 and nS < MS - 2 and nT < MT - 200:
            f = s * (PP - 1)
            i = min(PP - 2, int(f))
            f -= i
            o = prP[nP, i] * (1 - f) + prP[nP, i + 1] * f
            d1 = norm3(prP[nP, i + 1] - prP[nP, i])
            lat = norm3(np.array([d1[2], 0.0, -d1[0]])) * side
            side = -side
            upv = cross3(d1, lat) * side
            foli = (not dead) and s > bare
            if not foli:
                s += step * np.random.uniform(0.6, 1.4)
                # sparse bare twigs in the shaded inside
                if np.random.uniform(0, 1) > p.dead_in * p.sec_step * (1.6 if dead else 1.0):
                    continue
                l2 = np.random.uniform(0.12, 0.5) * min(1.0, 0.35 + L * 0.3)
                d2 = norm3(d1 * 0.6 + lat * np.random.uniform(0.3, 1.0) + np.array([0.0, np.random.uniform(-1.4, 0.15), 0.0]))
                m = 1 + int(np.random.uniform(0, 2.6))
                for j in range(m):
                    u0 = o + d2 * l2 * (0.25 * j)
                    dd = norm3(d2 + np.array([_gauss(), _gauss() - 0.35, _gauss()]) * 0.32 * (1 if j else 0.3))
                    e2 = u0 + dd * l2 * (1.0 if j == 0 else 0.55)
                    for c in range(3):
                        shA[nT, c] = u0[c]
                        shB[nT, c] = e2[c]
                    shW[nT] = 0.011 if j == 0 else 0.007
                    shC[nT, 0] = 0.25
                    shC[nT, 1] = 0.6
                    shS[nT] = -1 - nP
                    shK[nT] = 1
                    nT += 1
                continue
            # length: short where shaded near the trunk, longest around the middle, short at the tip
            sh = (1 - s ** 2.4) ** 0.8 * (0.45 + 0.55 * smooth(bare, bare + 0.22, s))
            l2 = min(p.sec_max, p.sec_len * L * sh + 0.07) * math.exp(_gauss() * 0.22)
            ang = p.sec_ang * D2R * np.random.uniform(0.8, 1.2)
            roll = _gauss() * 0.25 + (1 - smooth(0.05, 0.3, t)) * np.random.uniform(-0.9, 0.9)
            d2 = norm3(d1 * math.cos(ang) + (lat * math.cos(roll) + upv * math.sin(roll)) * math.sin(ang))
            q = o.copy()
            seP[nS, 0] = q
            h = hang * np.random.uniform(0.75, 1.2) * min(1.0, 0.35 + l2 * 2.2)
            for i in range(1, SP):
                u = i / (SP - 1)
                w = min(0.94, h * (0.35 + 0.85 * u))
                dn = norm3(d2 * (1 - w) + np.array([0.0, -1.0, 0.0]) * w)
                q = q + dn * (l2 / (SP - 1))
                seP[nS, i] = q
            seL[nS] = l2
            seI[nS] = nP
            seS[nS] = s
            tipness = smooth(0.55, 1.0, s)

            # ---- needle shoots along the branchlet
            u = p.ter_step * 0.6 / l2
            sd = 1.0
            du = p.ter_step / l2
            while u < 1.0 and nT < MT - 4:
                f = u * (SP - 1)
                i = min(SP - 2, int(f))
                f -= i
                o2 = seP[nS, i] * (1 - f) + seP[nS, i + 1] * f
                ax = norm3(seP[nS, i + 1] - seP[nS, i])
                lt = d1 - ax * (d1[0] * ax[0] + d1[1] * ax[1] + d1[2] * ax[2])
                lt = norm3(lt + np.array([_gauss(), _gauss(), _gauss()]) * 0.30) * sd
                sd = -sd
                l3 = min(p.ter_max, p.ter_len * l2 * (1 - u) ** 0.6 + 0.03) * math.exp(_gauss() * 0.25)
                an = p.ter_ang * D2R * np.random.uniform(0.75, 1.25)
                d3 = norm3(ax * math.cos(an) + lt * math.sin(an) + np.array([0.0, -0.18 * hang, 0.0]))
                e3 = o2 + d3 * l3
                for c in range(3):
                    shA[nT, c] = o2[c]
                    shB[nT, c] = e3[c]
                shW[nT] = p.shoot_w * np.random.uniform(0.85, 1.15)
                c0 = 0.10 + 0.22 * u + 0.12 * tipness
                shC[nT, 0] = c0
                shC[nT, 1] = min(1.0, c0 + 0.26 + 0.22 * u * u + 0.16 * tipness)
                shS[nT] = nS
                shK[nT] = 0
                nT += 1
                u += du * np.random.uniform(0.7, 1.3)
            # terminal shoot, carrying the freshest needles
            ax = norm3(seP[nS, SP - 1] - seP[nS, SP - 2])
            a0 = seP[nS, SP - 1] - ax * l2 * 0.22
            e3 = seP[nS, SP - 1] + ax * min(p.ter_max * 0.8, 0.05 + 0.12 * l2)
            for c in range(3):
                shA[nT, c] = a0[c]
                shB[nT, c] = e3[c]
            shW[nT] = p.shoot_w * 1.1
            shC[nT, 0] = 0.42
            shC[nT, 1] = 0.92
            shS[nT] = nS
            shK[nT] = 0
            nT += 1
            nS += 1
            s += step * np.random.uniform(0.7, 1.3)
        if not dead:
            # the branch's own leading shoot
            ax = norm3(prP[nP, PP - 1] - prP[nP, PP - 2])
            a0 = prP[nP, PP - 1] - ax * min(0.2, 0.2 * L)
            e3 = prP[nP, PP - 1] + ax * min(0.16, 0.05 + 0.05 * L)
            for c in range(3):
                shA[nT, c] = a0[c]
                shB[nT, c] = e3[c]
            shW[nT] = p.shoot_w * 1.25
            shC[nT, 0] = 0.5
            shC[nT, 1] = 1.0
            shS[nT] = -1 - nP
            shK[nT] = 0
            nT += 1
        nP += 1

    # ---- the leading shoot at the very top
    for i in range(14):
        yy = p.H - p.leader * (i / 14.0) * 1.0
        tx, tz = trunk_at(yy, p.H, p.sway, ph)
        a = np.random.uniform(0, 6.28)
        l3 = 0.05 + 0.10 * (i / 14.0)
        shA[nT] = np.array([tx, yy - 0.10, tz], np.float32)
        if i == 0:
            shB[nT] = np.array([tx, p.H + 0.06, tz], np.float32)
        else:
            shB[nT] = np.array([tx + math.sin(a) * l3, yy + 0.05, tz + math.cos(a) * l3], np.float32)
        shW[nT] = p.shoot_w * 1.2
        shC[nT, 0] = 0.4
        shC[nT, 1] = 1.0
        shS[nT] = -1
        shK[nT] = 0
        nT += 1

    # ---- cones hang from the ends of branchlets in the top quarter
    if p.cones > 0 and nS > 0:
        made = 0
        tries = 0
        while made < p.cones and tries < 40000 and nT < MT - 2:
            tries += 1
            j = int(np.random.uniform(0, nS))
            t = prT[seI[j]]
            if t > 0.34 or seS[j] < 0.45 or np.random.uniform(0, 1) > 1.15 - t * 2.6:
                continue
            o = seP[j, SP - 1]
            l3 = np.random.uniform(0.10, 0.145)
            shA[nT] = o.astype(np.float32)
            shB[nT] = np.array([o[0] + _gauss() * 0.012, o[1] - l3, o[2] + _gauss() * 0.012], np.float32)
            shW[nT] = 0.034
            shC[nT, 0] = np.random.uniform(0.2, 0.9)
            shC[nT, 1] = shC[nT, 0]
            shS[nT] = j
            shK[nT] = 2
            nT += 1
            made += 1

    return (ph, prP[:nP].copy(), prR[:nP].copy(), prL[:nP].copy(), prT[:nP].copy(), prK[:nP].copy(),
            seP[:nS].copy(), seL[:nS].copy(), seI[:nS].copy(), seS[:nS].copy(),
            shA[:nT].copy(), shB[:nT].copy(), shW[:nT].copy(), shC[:nT].copy(), shS[:nT].copy(), shK[:nT].copy())


def _a(*v):
    return np.array(v, np.float64)


def spruce(H, R, base, **over):
    """Alpine Norway spruce. Upper branches rise, lower ones droop and lift their tips, branchlets hang like a comb."""
    d = dict(
        H=H, R=R, base=base,
        prof_x=_a(0, .03, .10, .22, .40, .62, .85, 1.0), prof_y=_a(.03, .075, .21, .43, .69, .91, 1.0, .76),
        spacing=0.40, whorl=5, inter=2.2,
        el_x=_a(0, .06, .18, .35, .60, .85, 1.0), el_y=_a(62, 46, 22, 2, -16, -27, -32),
        tip_y=_a(4, 2, 2, 8, 22, 34, 38), sag=9,
        hang_y=_a(.02, .10, .38, .66, .80, .86, .86), bare_y=_a(.0, .02, .05, .09, .15, .22, .30),
        sec_step=0.042, sec_len=0.30, sec_max=0.70, sec_ang=62,
        ter_step=0.030, ter_len=0.36, ter_max=0.15, ter_ang=48, shoot_w=0.031,
        jitter=0.15, gap=0.08, lump=0.11, dead_n=44, dead_len=1.6, dead_in=5.0,
        cones=60, leader=0.55, sway=0.16, r0=H * 0.0084, lean=0.0, kx=1.0)
    d.update(over)
    return Params(**{k: (v if isinstance(v, np.ndarray) else float(v)) for k, v in d.items()})


def larch(H, R, base, **over):
    """European larch. Thin, irregular, wide spaced branches with long pendulous twigs set with light green tufts."""
    d = dict(
        H=H, R=R, base=base,
        prof_x=_a(0, .04, .12, .25, .45, .70, .90, 1.0), prof_y=_a(.05, .14, .33, .56, .82, 1.0, .96, .62),
        spacing=0.36, whorl=4, inter=3.4,
        el_x=_a(0, .06, .18, .35, .60, .85, 1.0), el_y=_a(58, 44, 26, 10, -4, -14, -20),
        tip_y=_a(8, 6, 6, 12, 22, 30, 34), sag=12,
        hang_y=_a(.05, .15, .45, .72, .85, .90, .90), bare_y=_a(.02, .05, .10, .16, .22, .30, .36),
        sec_step=0.050, sec_len=0.27, sec_max=0.90, sec_ang=66,
        ter_step=0.034, ter_len=0.22, ter_max=0.12, ter_ang=58, shoot_w=0.034,
        jitter=0.20, gap=0.12, lump=0.13, dead_n=22, dead_len=1.3, dead_in=2.0,
        cones=0, leader=0.7, sway=0.26, r0=H * 0.0088, lean=0.0, kx=1.0)
    d.update(over)
    return Params(**{k: (v if isinstance(v, np.ndarray) else float(v)) for k, v in d.items()})
