"""Falling clumps of water, simulated: droplets two-way coupled to the air they drag along (Lagrangian drops, FFT-projected air).

Dense clumps outrun the spray they shed, which is what gives tall waterfalls their comets. Each run follows one clump in a
frame that moves with its head and stores front views at several ages. comet_atlas.py packs the runs into the sprite atlas.
usage: python -I comet_sim.py <out_dir> <seed> [threads]
"""
import sys, time
from pathlib import Path
import numpy as np
import numba as nb
from numba import njit, prange
import scipy.fft as sfft

H = 0.125                         # air cell, metres
NX, NY, NZ = 48, 256, 48          # x across, y up, z depth: 6 x 32 x 6 m
HEAD = 4.0                        # height of the clump's head above the bottom of the box
RHO, G = 1.2, 9.81
AGES = [0.35, 0.8, 1.35, 2.0, 2.8, 3.7]
IMG = (512, 128)                  # rows (y, 24 m) x columns (x, 6 m): 4.7 cm per texel


@njit(parallel=True, fastmath=True, cache=True)
def gather(P, V, W, M, u, y0, dt, nth):
    """Implicit drag. Returns what every cell receives: sum(m K) and sum(m K v*)."""
    n = P.shape[0]
    S = np.zeros((nth, 4, NX * NY * NZ), np.float32)
    K = np.empty(n, np.float32)
    for t in prange(nth):
        s = S[t]
        for i in range(t * n // nth, (t + 1) * n // nth):
            a = P[i, 0] / H - .5; b = (P[i, 1] - y0) / H - .5; c = P[i, 2] / H - .5
            if a < 0 or c < 0 or b < 0 or a >= NX - 1.01 or b >= NY - 1.01 or c >= NZ - 1.01:
                K[i] = -1; continue
            ia, ib, ic = int(a), int(b), int(c); fa, fb, fc = a - ia, b - ib, c - ic
            ux = uy = uz = 0.0
            for q in range(8):
                da, db, dc = q & 1, (q >> 1) & 1, q >> 2
                w = (fa if da else 1 - fa) * (fb if db else 1 - fb) * (fc if dc else 1 - fc)
                ux += w * u[0, ia + da, ib + db, ic + dc]; uy += w * u[1, ia + da, ib + db, ic + dc]; uz += w * u[2, ia + da, ib + db, ic + dc]
            rx, ry, rz = V[i, 0] - ux, V[i, 1] - uy, V[i, 2] - uz
            it = G / W[i] * (.3 + .7 * np.sqrt(rx * rx + ry * ry + rz * rz) / W[i])
            k = dt * it / (1 + dt * it); K[i] = k
            for q in range(8):
                da, db, dc = q & 1, (q >> 1) & 1, q >> 2
                w = (fa if da else 1 - fa) * (fb if db else 1 - fb) * (fc if dc else 1 - fc) * M[i] * k
                j = ((ia + da) * NY + ib + db) * NZ + ic + dc
                s[0, j] += w; s[1, j] += w * V[i, 0]; s[2, j] += w * (V[i, 1] - G * dt); s[3, j] += w * V[i, 2]
    out = np.zeros((4, NX * NY * NZ), np.float32)
    for j in prange(NX * NY * NZ):
        for c in range(4):
            x = 0.0
            for t in range(nth):
                x += S[t, c, j]
            out[c, j] = x
    return out.reshape((4, NX, NY, NZ)), K


@njit(parallel=True, fastmath=True, cache=True)
def push(P, V, K, u, y0, dt):
    for i in prange(P.shape[0]):
        k = K[i]
        if k < 0:                                    # left the box: fall out of the picture
            P[i, 1] = 1e6; continue
        a = P[i, 0] / H - .5; b = (P[i, 1] - y0) / H - .5; c = P[i, 2] / H - .5
        ia, ib, ic = int(a), int(b), int(c); fa, fb, fc = a - ia, b - ib, c - ic
        g0 = g1 = g2 = 0.0
        for q in range(8):
            da, db, dc = q & 1, (q >> 1) & 1, q >> 2
            w = (fa if da else 1 - fa) * (fb if db else 1 - fb) * (fc if dc else 1 - fc)
            g0 += w * u[0, ia + da, ib + db, ic + dc]; g1 += w * u[1, ia + da, ib + db, ic + dc]; g2 += w * u[2, ia + da, ib + db, ic + dc]
        V[i, 0] = V[i, 0] * (1 - k) + k * g0
        V[i, 1] = (V[i, 1] - G * dt) * (1 - k) + k * g1
        V[i, 2] = V[i, 2] * (1 - k) + k * g2
        P[i, 0] += V[i, 0] * dt; P[i, 1] += V[i, 1] * dt; P[i, 2] += V[i, 2] * dt


@njit(parallel=True, fastmath=True, cache=True)
def advect(u, vf, dt, bg):
    """Semi-Lagrangian step in the moving frame, plus a sponge towards the background downdraft at the box ends."""
    o = np.empty_like(u)
    for i in prange(NX):
        for j in range(NY):
            edge = min(j, NY - 1 - j) * H
            sp = 0.0 if edge > 2.5 else (1 - edge / 2.5) * .25
            for k in range(NZ):
                a = i - u[0, i, j, k] * dt / H; b = j - (u[1, i, j, k] - vf) * dt / H; c = k - u[2, i, j, k] * dt / H
                b = min(max(b, 0.0), NY - 1.001)
                fa0 = np.floor(a); fc0 = np.floor(c)
                ia, ib, ic = int(fa0), int(b), int(fc0); fa, fb, fc = a - fa0, b - ib, c - fc0
                for d in range(3):
                    v = 0.0
                    for q in range(8):
                        da, db, dc = q & 1, (q >> 1) & 1, q >> 2
                        w = (fa if da else 1 - fa) * (fb if db else 1 - fb) * (fc if dc else 1 - fc)
                        v += w * u[d, (ia + da) % NX, ib + db, (ic + dc) % NZ]
                    o[d, i, j, k] = v * (1 - sp) + sp * (bg if d == 1 else 0.0)
    return o


def project(u, kx, ky, kz, k2, workers):
    f = sfft.rfftn(u, axes=(1, 2, 3), workers=workers)
    div = (f[0] * kx + f[1] * ky + f[2] * kz) / k2
    f[0] -= div * kx; f[1] -= div * ky; f[2] -= div * kz
    return sfft.irfftn(f, s=(NX, NY, NZ), axes=(1, 2, 3), workers=workers).astype(np.float32)


@njit(fastmath=True, cache=True)
def splat(P, M, y0, img, soft):
    r, c = img.shape
    sx, sy = c / (NX * H), r / 24.0
    for i in range(P.shape[0]):
        a = P[i, 0] * sx - .5; b = (P[i, 1] - y0 - HEAD + 1.5) * sy - .5      # row 0 is 1.5 m below the head
        ia, ib = int(np.floor(a)), int(np.floor(b))
        if ia < 0 or ib < 0 or ia >= c - 1 or ib >= r - 1:
            continue
        fa, fb = a - ia, b - ib
        img[ib, ia] += M[i] * (1 - fa) * (1 - fb); img[ib, ia + 1] += M[i] * fa * (1 - fb)
        img[ib + 1, ia] += M[i] * (1 - fa) * fb; img[ib + 1, ia + 1] += M[i] * fa * fb


def main():
    out, seed = Path(sys.argv[1]), int(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    nth = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    nb.set_num_threads(nth)
    rng = np.random.default_rng(seed)
    n = 520_000
    # A ragged clump: a few overlapping lumps strung along the fall line.
    lumps = rng.integers(9, 17)
    yl = np.sort(rng.uniform(0, 1, lumps) ** 1.6) * rng.uniform(2.2, 5.0); mass = rng.lognormal(0, .8, lumps); mass[:3] *= 1.7
    which = rng.choice(lumps, n, p=mass / mass.sum())
    cen = np.stack([rng.normal(0, .30, lumps), yl, rng.normal(0, .30, lumps)], 1)
    rad = np.stack([rng.uniform(.08, .34, lumps), rng.uniform(.18, .75, lumps), rng.uniform(.08, .34, lumps)], 1)
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; d *= rng.uniform(0, 1, (n, 1)) ** (1 / 2.2)
    P = (cen[which] + d * rad[which]).astype(np.float64)
    P[:, 0] += NX * H / 2; P[:, 2] += NZ * H / 2; P[:, 1] -= P[:, 1].min()
    # Drop sizes as still-air fall speeds: most of the mass in big drops, a tail of fine spray.
    W = np.where(rng.random(n) < .75, rng.uniform(5.5, 9.3, n), rng.uniform(1.2, 5.5, n)).astype(np.float32)
    total = rng.uniform(7, 16)                       # kg of water in the clump
    M = np.full(n, total / n, np.float32)
    V = np.zeros((n, 3), np.float32); V[:, 1] = -5.0; V[:, 0] = rng.normal(0, .15); V += rng.normal(0, .12, V.shape).astype(np.float32)

    kx = (2 * np.pi * np.fft.fftfreq(NX, H))[:, None, None]; ky = (2 * np.pi * np.fft.fftfreq(NY, H))[None, :, None]
    kz = (2 * np.pi * np.fft.rfftfreq(NZ, H))[None, None, :]; k2 = kx ** 2 + ky ** 2 + kz ** 2; k2[0, 0, 0] = 1
    kx, ky, kz, k2 = [a.astype(np.float32) for a in (kx, ky, kz, k2)]
    # The air of a waterfall is never calm: every earlier clump has stirred it. Eddies of 0.5 to 2 m, kept alive by a random push.
    def eddies(scale, rms):
        nf = sfft.rfftn(rng.normal(0, 1, (3, NX, NY, NZ)).astype(np.float32), axes=(1, 2, 3), workers=nth) * np.exp(-k2 * scale ** 2)
        e = sfft.irfftn(nf, s=(NX, NY, NZ), axes=(1, 2, 3), workers=nth).astype(np.float32)
        return e * (rms / e.std())
    u = eddies(.32, .8) + eddies(.12, .6); u[1] -= 1.5
    pool = [eddies(.26, 1.0) + eddies(.10, .9) for _ in range(5)]; step = 0

    dt, t, y0, vf = .006, 0.0, -HEAD, -5.0
    cell = RHO * H ** 3
    imgs, meta, t0, k = [], [], time.time(), 0
    while k < len(AGES):
        S, K = gather(P, V, W, M, u, y0, dt, nth)
        u = ((cell * u + S[1:]) / (cell + S[0]))
        push(P, V, K, u, y0, dt)
        # About 2.3 m/s2 rms of stirring that lasts 0.15 s, shifted at random so that no pattern repeats.
        if step % 25 == 0:
            push_f = np.roll(pool[rng.integers(5)], (rng.integers(NX), rng.integers(NY), rng.integers(NZ)), (1, 2, 3)) * rng.choice([-1., 1.])
        u = u + push_f.astype(np.float32) * (1.7 * dt * min(1, .35 + t * .4)); step += 1
        bg = .3 * vf
        u = project(advect(u, vf, dt, bg), kx, ky, kz, k2, nth)
        t += dt; y0 += vf * dt
        live = P[:, 1] < 1e5
        # The head is the lowest dense part of the clump. Steer the box so that it stays put.
        y = P[live, 1]; front = np.partition(y[::50], max(1, len(y[::50]) // 40))[max(1, len(y[::50]) // 40)]
        vh = float(V[live, 1][y < front + 1.2].mean())
        vf = vh + np.clip((front - y0 - HEAD) * 1.5, -4, 4)
        if t >= AGES[k]:
            img = np.zeros(IMG, np.float32); splat(P[live], M[live], y0, img, 0)
            imgs.append(img); meta.append((t, vh, live.mean()))
            print(f"seed {seed} age {t:4.2f} s  head {vh:6.1f} m/s  drop {-(y0 + HEAD):6.1f} m  in box {live.mean():.2f}  width {np.std(P[live, 0]):.2f} m  {time.time() - t0:.0f} s", flush=True)
            k += 1
    np.savez(out / f"comet_{seed:02d}.npz", img=np.array(imgs), meta=np.array(meta), total=total)


main()
