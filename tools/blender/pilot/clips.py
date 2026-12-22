"""Animation clips: key poses in time, small life-like motion, morph weights. All clips share one root frame."""
import numpy as np
import rig, poses
from rig import rot, rx, ry, rz

# morph targets in file order. 'inflate' takes the slack suit to the pressurised one, the others correct it per pose.
TARGETS = ['inflate', 'fly_dive', 'fly_flare', 'fly_left', 'fly_right', 'deploy_reach', 'deploy_throw', 'stand_idle', 'exit_crouch',
           'exit_push', 'canopy_sit', 'land_flare', 'stand_land', 'fly_pov']
FPS = 30


def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def wobble(P, t, amp=1.0, period=4.0, seed=0, bones=None):
    """Looping low-amplitude motion so nothing is ever frozen. Degrees per bone."""
    bones = bones or dict(spine1=.5, spine2=.7, neck=.6, head=.8, clavicle_R=.7, clavicle_L=.7, upperarm_R=1.1, upperarm_L=1.1, forearm_R=.8, forearm_L=.8,
                          hand_R=1.4, hand_L=1.4, thigh_R=.7, thigh_L=.7, shin_R=.6, shin_L=.6, foot_R=1.2, foot_L=1.2)
    rng = np.random.default_rng(seed); Q = {}
    for b, a in bones.items():
        v = np.zeros(3)
        for h in (1, 2, 3):
            ph = rng.uniform(0, 2 * np.pi, 3); v += np.sin(2 * np.pi * h * t / period + ph) * rng.normal(size=3) / h
        ang = np.linalg.norm(v); Q[b] = rot(v / (ang + 1e-9), np.radians(ang * a * amp * .6))
    N = rig.Pose(); N.root = np.eye(3); N.trans = P.trans.copy(); R = {}
    for b in rig.BONES:
        p = rig.PARENT[b]; L = P.R[b] if p is None else P.R[p].T @ P.R[b]
        L = L @ Q[b] if b in Q else L
        R[b] = L if p is None else R[p] @ L; N.G[b] = R[b]
    N.solve(); N.trans = N.trans + (P.J['hips'] - N.J['hips']); return N.solve()


def sequence(keys, dur, loop=False):
    """keys: [(time, pose function name or Pose, {morph: weight})]. Returns list of (Pose, weights) sampled at FPS."""
    K = [(t, poses.ALL[p]() if isinstance(p, str) else p, dict(m)) for t, p, m in keys]; out = []
    n = int(round(dur * FPS)) + 1
    for i in range(n):
        t = i / FPS; a = K[0]; b = K[-1]
        for u, v in zip(K[:-1], K[1:]):
            if u[0] <= t <= v[0]: a, b = u, v
        s = 0 if b[0] == a[0] else ease((t - a[0]) / (b[0] - a[0]))
        if t >= K[-1][0]: a = b = K[-1]; s = 0
        P = a[1] if s == 0 else b[1] if s == 1 else poses.lerp(a[1], b[1], s)
        w = {k: a[2].get(k, 0) * (1 - s) + b[2].get(k, 0) * s for k in set(a[2]) | set(b[2])}
        out.append((P, w))
    return out


def looped(name, dur, amp, seed, morph=None, base=None):
    P = base or poses.ALL[name](); n = int(round(dur * FPS)) + 1
    w = {'inflate': 1.0}
    if morph: w[morph] = 1.0
    return [(wobble(P, i / FPS, amp, dur, seed), w) for i in range(n)]


def stand_loop(fn, name, dur, seed):
    out = []; n = int(round(dur * FPS)) + 1
    for i in range(n):
        a = 2 * np.pi * i / (n - 1); sw = .75 * np.sin(a) + .35 * np.sin(2 * a + .9)
        P = fn(np.sin(a)) if name == 'stand_land' else fn(sway=sw, breathe=np.sin(3 * a + .6), look=.7 * np.sin(a + 2.1) + .5 * np.sin(2 * a))
        out.append((wobble(P, i / FPS, .55, dur, seed, dict(neck=1.2, head=1.6, hand_R=2.4, hand_L=2.4, forearm_R=1.4, forearm_L=1.4, upperarm_R=1.0, upperarm_L=1.0, spine2=.6)), {'inflate': 1.0, name: 1.0}))
    return out


def all_clips():
    I = {'inflate': 1.0}; m = lambda k, **e: {**I, k: 1.0, **e}
    C = {}
    C['stand_idle'] = (True, stand_loop(poses.stand_idle, 'stand_idle', 9.0, 3))
    # 0 .. 0.5 s play at the end of the countdown (CROUCH in src/render/pilot/anim.ts), the push comes with the jump
    C['exit_push'] = (False, sequence([(0, 'stand_idle', m('stand_idle')), (.40, 'exit_crouch', m('exit_crouch')), (.50, 'exit_crouch', m('exit_crouch')),
                                       (.78, 'exit_push', m('exit_push')), (1.25, 'exit_push', m('exit_push')), (2.4, 'fly_neutral', I)], 2.4))
    for k, (d, a, s) in dict(fly_neutral=(4.0, .55, 1), fly_left=(4.0, .55, 2), fly_right=(4.0, .55, 4), fly_dive=(3.0, .7, 5), fly_flare=(3.0, .6, 6), fly_pov=(4.0, .55, 10)).items():
        C[k] = (True, looped(k, d, a, s, None if k == 'fly_neutral' else k))
    # the hand lets go of the pilot chute at 0.62 s, see THROW in src/render/pilot/canopy.ts
    C['deploy'] = (False, sequence([(0, 'fly_neutral', I), (.34, 'deploy_reach', m('deploy_reach')), (.42, 'deploy_reach', m('deploy_reach')), (.66, 'deploy_throw', m('deploy_throw')),
                                    (1.05, 'deploy_throw', m('deploy_throw')), (1.6, 'fly_flare', m('fly_flare')), (2.5, 'canopy_sit', m('canopy_sit'))], 2.5))
    C['canopy_sit'] = (True, looped('canopy_sit', 5.0, .8, 7, 'canopy_sit'))
    C['canopy_brake'] = (True, looped('canopy_brake', 5.0, .8, 8, 'canopy_sit'))
    C['land_flare'] = (False, sequence([(0, 'canopy_sit', m('canopy_sit')), (.55, 'land_flare', m('land_flare')), (1.2, 'land_flare', m('land_flare'))], 1.2))
    C['stand_land'] = (True, stand_loop(poses.stand_land, 'stand_land', 6.0, 9))
    return C
