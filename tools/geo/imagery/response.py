"""Measure how photo brightness depends on light, per material, from the same ground seen in different years.

usage: python -I response.py <imagery_dir> <shared_dir>
Every open pixel is seen under three different suns. For each pair of light states (direct light S = N.L * visibility,
or full shadow with sky openness O) the median log ratio of the two photos is taken, and one curve per material and
channel is solved from all pairs. Albedo cancels, so no assumption about the ground colour is needed.
Writes <imagery_dir>/response.json: {"S": [...], "O": [...], material: {"lit": [3][nS], "shadow": [3][nO]}}, 1 at S = 0.65.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter, zoom

SB = np.array([1e-6, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.01])
OB = np.array([0, .35, .5, .62, .74, .86, 1.01])
ST = (slice(None, None, 2), slice(None, None, 2))


def lin(a):
    f = a.astype(np.float32) / 255
    return np.where(f <= .04045, f / 12.92, ((f + .055) / 1.055) ** 2.4)


def box(a, k=3):
    return uniform_filter(a.astype(np.float32), k)[ST]


def main():
    src, shared = Path(sys.argv[1]), Path(sys.argv[2]); D = src / "l1"; t0 = time.time()
    E = "ABC"
    L = {e: np.stack([box(lin(np.load(D / f"{e}_rgb.npy", mmap_mode="r")[..., c])) for c in range(3)], -1) for e in E}
    op = np.load(D / "open.npy", mmap_mode="r")[ST] / 255.0
    nO, nS = len(OB) - 1, len(SB) - 1
    state, lit = {}, {}
    for e in E:
        v = box(np.load(D / f"{e}_vis.npy") / np.float32(255), 5); n = box(np.load(D / f"{e}_nl.npy") / np.float32(255))
        s = n * v; k = nO + np.clip(np.digitize(s, SB) - 1, 0, nS - 1)
        k = np.where(v <= .02, np.clip(np.digitize(op, OB) - 1, 0, nO - 1), k)
        k = np.where((v > .02) & (v < .98), 255, k); k[np.load(D / f"{e}_seam.npy", mmap_mode="r")[ST] < 30] = 255
        state[e] = k.astype(np.uint8); lit[e] = np.where(k == 255, 0, s)
    sc = zoom(np.load(src / "sun_2024.npz")["score"], 4, order=1); state["C"][sc < .72] = 255
    dtm = np.load(shared / "dtm_L1_2m.npy", mmap_mode="r")
    can = uniform_filter(np.asarray(np.load(shared / "dsm_L1_2m.npy", mmap_mode="r") - dtm), 5)[ST]
    sa = np.stack([lit[e] for e in E], -1); k = sa.argmax(-1)
    best = np.take_along_axis(np.stack([L[e] for e in E], -2), k[..., None, None], -2)[..., 0, :]
    g = best[..., 1]; ex = (2 * g - best[..., 0] - best[..., 2]) / (best.sum(-1) + 1e-4)
    cls = np.full(g.shape, 9); ok = sa.max(-1) > .3
    cls[ok & (g > .5)] = 2; cls[ok & (ex > .06) & (g < .35)] = 0; cls[ok & (ex < .03) & (g > .1) & (g < .45)] = 1
    cls[can > 3] = 3; cls[(can > .7) & (can <= 3)] = 9
    N = nO + nS; res = {"S": [float(v) for v in (SB[:-1] + SB[1:]) / 2], "O": [float(v) for v in (OB[:-1] + OB[1:]) / 2]}
    for c, name in enumerate(("grass", "rock", "snow", "forest")):
        obs = []
        for e, f in (("A", "B"), ("A", "C"), ("B", "C")):
            m = (cls == c) & (state[e] < 255) & (state[f] < 255)
            if c == 2:
                m &= (L[e][..., 1] > .08) & (L[f][..., 1] > .08)
            a, b = state[e][m].astype(int), state[f][m].astype(int)
            y = np.log(L[e][m] + .002) - np.log(L[f][m] + .002)
            y -= np.median(y[(a == b) & (a >= nO + 3)], 0)            # exposure difference of the two years
            key = a * N + b; o = np.argsort(key, kind="stable"); key, y = key[o], y[o]
            u, i0, n = np.unique(key, return_index=True, return_counts=True)
            obs += [(q // N, q % N, np.median(y[i:i + cn], 0), min(cn, 20000) ** .5) for q, i, cn in zip(u, i0, n) if cn >= 300 and q // N != q % N]
        A = np.zeros((len(obs) + 1 + N, N)); w = np.zeros(len(A)); rhs = np.zeros((len(A), 3))
        for r, (i, j, md, ww) in enumerate(obs):
            A[r, i] = 1; A[r, j] = -1; rhs[r] = md; w[r] = ww
        r = len(obs); A[r, nO + 6] = 1; w[r] = 1e3
        for i in list(range(0, nO - 2)) + list(range(nO, N - 2)):
            r += 1; A[r, i:i + 3] = (1, -2, 1); w[r] = 12
        x = np.linalg.lstsq(A * w[:, None], rhs * w[:, None], rcond=None)[0]
        x = np.exp(x.T)
        res[name] = {"lit": np.maximum.accumulate(x[:, nO:], 1).tolist(), "shadow": x[:, :nO].tolist()}
        print(name, int((cls == c).sum()), "pixels,", len(obs), "pairs of states")
        for ch in range(3):
            print("  ", "RGB"[ch], "shadow by openness", np.round(x[ch, :nO], 3), "lit", np.round(x[ch, nO:], 2))
    (src / "response.json").write_text(json.dumps(res, indent=1))
    print(round(time.time() - t0, 1), "s")


main()
