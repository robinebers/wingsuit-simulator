"""Key poses of all clips. Everything is in the root frame (see rig.py)."""
import numpy as np
import rig
from rig import Pose, rx, ry, rz, rot, norm, arm, leg, curl_fingers

OPEN = dict(amount=(14, 18, 10), thumb=(12, 10, 10))
LOOSE = dict(amount=(28, 38, 22), thumb=(20, 18, 18))
FIST = dict(amount=(72, 88, 55), thumb=(42, 38, 46))


def ik(S, W, pole, l1, l2):
    """Two-bone IK: returns directions of the upper and lower bone."""
    d = np.asarray(W, float) - S; L = np.linalg.norm(d); d /= L
    L = min(L, (l1 + l2) * 0.9995)
    a = np.clip((l1 * l1 + L * L - l2 * l2) / (2 * l1 * L), -1, 1); a = np.arccos(a)
    p = np.asarray(pole, float); p = norm(p - d * np.dot(p, d))
    e = d * np.cos(a) * l1 + p * np.sin(a) * l1
    return norm(e), norm(d * L - e)


def reach(P, side, target, pole, hand, back, clav=0, clav_fwd=0, grip=FIST):
    """Put the wrist at target (root space, not mirrored). pole = where the elbow points. back = where the back of the hand faces."""
    m = np.array([1, 1, 1.0]) if side == 'R' else np.array([-1, 1, 1.0])
    l1 = np.linalg.norm(rig.TAIL[f'upperarm_{side}'] - rig.HEAD[f'upperarm_{side}'])
    l2 = np.linalg.norm(rig.TAIL[f'forearm_{side}'] - rig.HEAD[f'forearm_{side}'])
    P.solve(); C = P.R['spine2']; sg = 1 if side == 'R' else -1
    Rc = C @ rz(clav * sg) @ ry(clav_fwd * sg)
    ch = rig.HEAD[f'clavicle_{side}']; jc = P.R['spine2'] @ (ch - rig.HEAD['spine2']) + P.J['spine2']
    S = Rc @ (rig.HEAD[f'upperarm_{side}'] - ch) + jc
    u, f = ik(S, target, pole, l1, l2)
    h = norm(np.cross(u, f)) if np.linalg.norm(np.cross(u, f)) > 1e-3 else norm(np.cross(pole, u))
    # arm() mirrors its input for the left side, so mirror it here once more
    ma = np.array([1, 1, 1.0]) if side == 'R' else np.array([1, -1, -1.0])
    arm(P, side, u * m, f * m, np.asarray(hand, float) * m, h * ma, np.asarray(back, float) * m, clav, clav_fwd)
    curl_fingers(P, side, **grip)
    return P


def body(pelvis=np.eye(3), lean=0.0, chest=0.0, side=0.0, twist=0.0, head=(0, 0, 0), trans=(0, 0, 0)):
    """Upright torso. lean = pitch of the spine relative to the pelvis (positive = forward), degrees."""
    P = Pose(root=pelvis, trans=trans)
    P.set('hips', pelvis)
    P.set('spine1', pelvis @ ry(twist * .4) @ rz(side * .5) @ rx(-lean * 0.5))
    P.set('spine2', pelvis @ ry(twist) @ rz(side) @ rx(-lean - chest))
    C = P.G['spine2']; hp, hy, hr = head
    P.set('neck', C @ ry(hy * .4) @ rz(hr * .4) @ rx(-hp * .4)); P.set('head', C @ ry(hy) @ rz(hr) @ rx(-hp))
    return P


def legs(P, side, hip_fwd, spread, knee, foot_down=0.0, turn=8.0):
    """hip_fwd: thigh forward angle, spread outwards, knee flexion, in degrees, relative to the pelvis."""
    R = P.G['hips']; a, b, k = np.radians(hip_fwd), np.radians(spread), np.radians(knee)
    th = np.array([np.sin(b), -np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b)])
    s2 = a - k; sh = np.array([np.sin(b) * 0.85, -np.cos(s2) * np.cos(b), -np.sin(s2) * np.cos(b)])
    f = s2 + np.radians(90 - 24 - foot_down)
    t = np.radians(turn)
    ft = np.array([np.sin(t) + np.sin(b) * .4, -np.cos(f), -np.sin(f)])
    M = np.array([1, 1, 1.0]) if side == 'R' else np.array([-1, 1, 1.0])
    iv = lambda v: (R @ (np.asarray(v) * M)) * M      # leg() mirrors again
    leg(P, side, iv(th), iv(sh), iv(ft), knee_axis=(R @ np.array([-1.0, 0, 0])))
    return P


# --------------------------------------------------------------------------------------------------- flight
def fly_neutral(): return rig.fly_pose()


def fly_dive():
    return rig.fly_pose(torso=(0, -0.05, -1), upper=(0.905, -0.055, 0.42), fore=(0.80, -0.13, 0.585), hand=(0.86, -0.09, 0.50),
                        leg_spread=20.0, leg_drop=2.0, knee=1.5, head_up=60, clav=12, clav_fwd=8)


def fly_flare():
    return rig.fly_pose(torso=(0, 0.10, -1), upper=(0.99, 0.02, 0.05), fore=(0.965, -0.07, 0.20), hand=(0.97, -0.10, 0.17),
                        leg_spread=28.5, leg_drop=6.0, knee=9.0, head_up=60, clav=19, clav_fwd=0, chest_pitch=5)


def _turn(sg):
    """sg = +1 right turn: right wing low and swept, left wing reaching out, torso twisted into the turn."""
    lo = dict(upper=(0.955, -0.17, 0.27), fore=(0.90, -0.27, 0.36), hand=(0.92, -0.22, 0.33), clav=13, clav_fwd=10)
    hi = dict(upper=(0.985, 0.035, 0.11), fore=(0.955, -0.065, 0.25), hand=(0.965, -0.05, 0.22), clav=18, clav_fwd=1)
    a, b = (24, 6.0, 5.0), (26, 0.5, 4.0)
    return rig.fly_pose(right=lo if sg > 0 else hi, left=hi if sg > 0 else lo, twist=-7.0 * sg, spine_side=-5.0 * sg,
                        legR=a if sg > 0 else b, legL=b if sg > 0 else a)


def fly_right(): return _turn(1)
def fly_left(): return _turn(-1)


def fly_pov():
    """Arms a little further forward: used while the camera sits on the helmet, so that the hands enter the picture."""
    return rig.fly_pose(upper=(0.93, -0.10, -0.27), fore=(0.90, -0.17, -0.35), hand=(0.93, 0.16, -0.30), clav=19, clav_fwd=10, right=dict(back=(-.10, 1.0, -.10)), left=dict(back=(-.10, 1.0, -.10)))


def deploy_reach():
    """Both arms sweep back, the right hand closes on the pilot chute handle under the pack."""
    P = rig.fly_pose(torso=(0, 0.02, -1), leg_spread=20, leg_drop=3, knee=7, head_up=64)
    reach(P, 'R', (0.205, 0.170, -0.035), (0.75, 0.55, -0.15), (-0.62, 0.02, 0.62), (0.45, 0.80, 0.20), clav=2, clav_fwd=-10, grip=FIST)
    reach(P, 'L', (-0.46, 0.00, -0.06), (-0.85, 0.35, -0.1), (-0.35, -0.10, 0.95), (-0.3, 0.95, 0.0), clav=4, clav_fwd=-2, grip=LOOSE)
    return P.solve()


def deploy_throw():
    P = rig.fly_pose(torso=(0, 0.05, -1), leg_spread=22, leg_drop=5, knee=12, head_up=64)
    reach(P, 'R', (0.66, 0.13, -0.12), (0.2, 0.5, -0.9), (0.86, 0.22, 0.44), (-0.3, 0.55, -0.75), clav=12, clav_fwd=-6, grip=OPEN)
    reach(P, 'L', (-0.62, 0.02, -0.22), (-0.3, 0.4, -0.9), (-0.86, -0.05, 0.45), (-0.2, 0.95, -0.2), clav=10, clav_fwd=0, grip=LOOSE)
    return P.solve()


# --------------------------------------------------------------------------------------------------- standing
GROUND = -0.98          # soles in every standing clip, the same as HIPS in src/sim/sim.ts


SOLE = [rig.b2g((sx * -.186, .108, -.034)) for sx in (1, -1)], [rig.b2g((sx * -.222, -.075, -.034)) for sx in (1, -1)]      # heel, ball (rest pose; right, left)


def _plant(P):
    """Shift the pose so that the lower shoe sole touches GROUND."""
    P.solve(); lo = min(P.point(f'foot_{s}', q[k])[1] for k, s in enumerate('RL') for q in SOLE)
    P.trans = P.trans + np.array([0, GROUND - lo, 0])
    return P.solve()


def stand_idle(sway=0.0, breathe=0.0, look=0.0):
    """On the ledge: weight on the back leg, one foot forward, leaning into the updraft, wings half open and never still."""
    P = body(rx(-7) @ ry(-7 + 1.5 * sway), lean=9 + 1.2 * breathe + 1.5 * sway, chest=3, side=2.0 - 1.6 * sway, twist=5 + 2.0 * sway, head=(1 - 2 * breathe, 3 + 9 * look, 2 * look),
             trans=(.012 * sway, 0, .010 * sway))
    legs(P, 'R', 19 + 1.2 * sway, 9.5, 21 + 2.0 * sway, turn=13)
    legs(P, 'L', 2 - 1.2 * sway, 12.5, 12 - 1.6 * sway, turn=17)
    for s in 'LR':
        m = 1 if s == 'R' else -1; q = 1 + .04 * sway * m
        x, y, z = (.555, .125, -.115) if s == 'R' else (.520, .045, -.045)
        reach(P, s, (m * x * q, y + .020 * breathe + .018 * sway * m, z - .012 * breathe), (m * 0.45, -0.15, 1.0), (m * 0.66, -0.74, -0.16), (m * 0.70, 0.62, 0.34), clav=4, clav_fwd=8, grip=rig.GRIP)
    return _plant(P)


def exit_crouch():
    P = body(rx(-26), lean=20, chest=6, head=(-26, 0, 0), trans=(0, 0, -0.03))
    for s in 'LR':
        m = 1 if s == 'R' else -1
        legs(P, s, 62, 9, 84, turn=8)
        reach(P, s, (m * 0.50, 0.13, 0.20), (m * 0.6, 0.6, 0.6), (m * 0.55, -0.62, 0.55), (m * 0.55, 0.70, -0.45), clav=4, clav_fwd=-6, grip=rig.GRIP)
    return _plant(P)


def exit_push():
    """Leaving the edge: legs extended behind, body falling forward, arms opening."""
    P = body(rx(-46), lean=10, chest=0, head=(-30, 0, 0), trans=(0, 0.02, -0.34))
    for s in 'LR':
        m = 1 if s == 'R' else -1
        legs(P, s, 3, 10, 7, foot_down=34, turn=6)
        reach(P, s, (m * 0.60, 0.16, -0.36), (m * 0.3, 0.7, 0.5), (m * 0.83, -0.25, 0.10), (m * 0.25, 0.90, 0.30), clav=8, clav_fwd=2, grip=rig.GRIP)
    return P.solve()


def canopy_sit(sway=0.0):
    P = body(rx(7), lean=8, chest=2, head=(14, 3 * sway, 0))
    for s in 'LR':
        m = 1 if s == 'R' else -1
        legs(P, s, 30 + 2.5 * sway * m, 9, 42 + 3 * sway, foot_down=16, turn=8)
        reach(P, s, (m * 0.265, 0.660 + 0.01 * sway * m, -0.055), (m * 0.95, -0.35, 0.10), (m * -0.10, 0.92, -0.32), (m * 0.55, 0.10, 0.80),
              clav=16, clav_fwd=0, grip=FIST)
    return P.solve()


def canopy_brake():
    """Toggles pulled to chest height."""
    P = body(rx(8), lean=8, chest=2, head=(18, 0, 0))
    for s in 'LR':
        m = 1 if s == 'R' else -1
        legs(P, s, 34, 8, 40, foot_down=10, turn=8)
        reach(P, s, (m * 0.300, 0.36, -0.13), (m * 0.90, -0.30, 0.45), (m * -0.12, 0.60, -0.55), (m * 0.6, 0.45, 0.45), clav=6, clav_fwd=0, grip=FIST)
    return P.solve()


def land_flare():
    """Full flare: toggles at the hips, legs reaching for the ground."""
    P = body(rx(6), lean=12, chest=3, head=(16, 0, 0))
    for s in 'LR':
        m = 1 if s == 'R' else -1
        legs(P, s, 26 if s == 'R' else 14, 7, 20 if s == 'R' else 26, foot_down=2, turn=7)
        reach(P, s, (m * 0.315, -0.005, -0.115), (m * 0.45, 0.10, 0.9), (m * 0.02, -0.80, -0.45), (m * 0.85, 0.35, -0.25), clav=0, clav_fwd=3, grip=FIST)
    return P.solve()


def stand_land(sway=0.0):
    P = body(rx(-1), lean=4 + sway, chest=0, side=-1.0 * sway, twist=3, head=(-3, -6 + 4 * sway, 0))
    for s in 'LR':
        m = 1 if s == 'R' else -1
        legs(P, s, 5 if s == 'R' else 2, 9.0, 5 if s == 'R' else 9, turn=10)
        reach(P, s, (m * 0.345, -0.035, -0.045), (m * 0.55, 0.0, 0.85), (m * 0.10, -0.96, -0.18), (m * 0.93, 0.05, 0.30), clav=0, clav_fwd=2, grip=LOOSE)
    return _plant(P)


def lerp(A, B, t):
    """Blend two solved poses: local rotations by slerp, root linearly."""
    P = Pose(); P.root = np.eye(3); P.trans = A.trans * (1 - t) + B.trans * t
    R = {}
    def sl(Ra, Rb):
        D = Ra.T @ Rb; c = np.clip((np.trace(D) - 1) / 2, -1, 1); a = np.arccos(c)
        if a < 1e-6: return Ra
        ax = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
        if np.linalg.norm(ax) < 1e-6: return Ra if t < .5 else Rb
        return Ra @ rot(ax, a * t)
    for b in rig.BONES:
        p = rig.PARENT[b]
        if p is None: R[b] = sl(A.R[b], B.R[b])
        else: R[b] = R[p] @ sl(A.R[p].T @ A.R[b], B.R[p].T @ B.R[b])
        P.G[b] = R[b]
    P.solve()
    # keep the pelvis path: solve() placed it with root = identity
    ja = A.J['hips'] * (1 - t) + B.J['hips'] * t
    d = ja - P.J['hips']; P.trans = P.trans + d
    return P.solve()


ALL = dict(fly_neutral=fly_neutral, fly_dive=fly_dive, fly_flare=fly_flare, fly_left=fly_left, fly_right=fly_right, fly_pov=fly_pov, deploy_reach=deploy_reach,
           deploy_throw=deploy_throw, stand_idle=stand_idle, exit_crouch=exit_crouch, exit_push=exit_push, canopy_sit=canopy_sit,
           canopy_brake=canopy_brake, land_flare=land_flare, stand_land=stand_land)
