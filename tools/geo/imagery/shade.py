"""Exact shade corrections where another year shows the same ground in sunlight, interpolated into ground that never is.

usage: python -I shade.py <imagery_dir> <shared_dir> [procs]
Runs the fusion on L1 without shade offsets, takes delta_e = log(fused albedo) - log(albedo of epoch e if shaded) on all
pixels that are shaded in e and sunlit elsewhere, and fills the rest by push-pull interpolation: next to a shadow border
the local value counts, deep inside large shadows a wide average. Shadow borders therefore match on both sides.
Also writes snow_top.npy, the snow brightness on glaciers that apply.py needs. A 4th argument stops after that.
Writes <imagery_dir>/delta_<e>.npy (float16, 4096x4096x3, 4 m on the L1 square).
"""
import sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import apply as AP  # noqa: E402

E = "ABC"
N, PAD = 1024, 48


def init(src, shared):
    AP.load(src, shared, "L1"); AP._c["raw_shade"] = True


def job(a):
    r, c = a
    n = N + 2 * PAD
    v, el, can, forest = AP.views(-8192 + (c - PAD) * 2., -8192 + (r - PAD) * 2., n, 2.)
    lin, conf, H, aux = AP.fuse(v, el, can, forest, 2.)
    ref = np.log(np.maximum(lin, 1e-4)); out = []
    good = AP.ss(.12, .45, conf) * AP.ss(.1, .5, aux[0]) * (1 - aux[1])
    for e in E:
        sh = cv2.erode(1 - H[e], np.ones((3, 3), np.uint8)) * good * (.15 + .85 * (1 - forest))
        d = np.clip(ref - v[e]["P0"], -1.6, 1.6)
        # snow that came or went between the years says nothing about light. 2018 and 2021 always had more snow than 2024:
        # ground that is rock in them is rock in 2024, and what is snow in 2024 was snow in them.
        w = sh * np.exp(-(np.abs(d[..., 1]) / 1.1) ** 4)
        ry, py = ref[..., 1], v[e]["P0"][..., 1]; alp = AP.ss(1900, 2300, el)
        rock = 1 - AP.ss(np.log(.36), np.log(.46), ry); snow = AP.ss(np.log(.5), np.log(.58), ry)
        same = rock + snow * AP.ss(np.log(.7), np.log(.95), py) if e == "C" else snow + rock * (1 - AP.ss(np.log(.36), np.log(.5), py))
        w = w * (1 - alp + alp * np.clip(same, 0, 1))
        x = np.concatenate([d * w[..., None], w[..., None]], -1)[PAD:-PAD, PAD:-PAD]
        out.append(cv2.resize(x, (N // 2, N // 2), interpolation=cv2.INTER_AREA).astype(np.float32))
    return r // 2, c // 2, np.stack(out)


def init_meter(src, shared):
    AP.load(src, shared, "L1"); AP._c["raw_shade"] = AP._c["meter"] = True


def meter(a):
    """85th percentile of brightness in 16 m blocks of glacier: sunlit (log albedo) and shaded (log photo brightness)."""
    r, c = a; n = N + 2 * PAD
    y1, y0, ice, V = AP.views(-8192 + (c - PAD) * 2., -8192 + (r - PAD) * 2., n, 2.)
    ker = np.ones((13, 13), np.uint8); out = np.zeros((3, N // 8, N // 8, 4), np.float32)      # 12 m away from the shadow border
    for i, (y, m) in enumerate(((y1, V > .95), (y0, V < .05))):
        m = (cv2.erode(m.astype(np.uint8), ker) > 0) & (ice > .5); k = slice(PAD, -PAD)
        blk = lambda q: q[k, k].reshape(N // 8, 8, N // 8, 8).transpose(0, 2, 1, 3).reshape(N // 8, N // 8, 64)
        mb = blk(m); cnt = mb.sum(-1); v = np.sort(np.where(mb, blk(cv2.blur(y, (3, 3))), -99.), -1)     # valid ones at the end
        out[i, ..., 0] = np.take_along_axis(v, np.clip(63 - (cnt * .15).astype(int), 0, 63)[..., None], -1)[..., 0]; out[i, ..., 1] = cnt >= 32
    k = slice(PAD, -PAD); lit, shd = ((V > .9) & (ice > .5)).astype(np.float32), ((V < .1) & (ice > .5)).astype(np.float32)
    out[2] = cv2.resize(np.stack([y0 * lit, lit, y0 * shd, shd], -1)[k, k], (N // 8, N // 8), interpolation=cv2.INTER_AREA)
    return r // 8, c // 8, out


def snow_top(src, shared, procs):
    """Brightness of the snow on glaciers in the 2024 photo: soft maximum of the blocks within about 150 m (16 m, L1 square)."""
    acc = np.zeros((3, 1024, 1024, 4), np.float32); ice = np.load(src / "vt" / "lc_ice_glacier.npy", mmap_mode="r")
    jobs = [(r, c) for r in range(0, 8192, N) for c in range(0, 8192, N) if ice[r:r + N:8, c:c + N:8].any()]
    with get_context("spawn").Pool(procs, initializer=init_meter, initargs=(src, shared)) as ex:
        for r, c, x in ex.imap_unordered(meter, jobs):
            acc[:, r:r + N // 8, c:c + N // 8] = x
    top = np.zeros((1024, 1024, 3), np.float32)
    for i, none in enumerate((np.log(.3), np.log(.02))):               # without samples: no correction
        p, w = acc[i, ..., 0], acc[i, ..., 1]; p = np.where(w > 0, p, 0); k = np.exp(5 * p) * w; f = lambda v: cv2.GaussianBlur(v, (0, 0), 4.5)
        top[..., i] = (f(k * p) + 1e-6 * none) / (f(k) + 1e-6)
    # shade the terrain predicts but the photo does not show: as bright inside as on the lit ice around it
    a = acc[2]; f = lambda v, q: cv2.GaussianBlur(v, (0, 0), q)
    drop = f(a[..., 0], 2.) / (f(a[..., 1], 2.) + 1e-5) - f(a[..., 2], .7) / (f(a[..., 3], .7) + 1e-5)
    top[..., 2] = (1 - AP.ss(.35, .6, drop)) * AP.ss(.02, .1, f(a[..., 1], 2.)) * AP.ss(.0, .03, f(a[..., 3], .7))
    np.save(src / "snow_top.npy", top)


def push_pull(num, w):
    """num (H, W, 3) = value * weight, w (H, W). Smooth fill that respects dense data."""
    lv = [(num, w)]
    while min(lv[-1][1].shape) > 4:
        a, b = lv[-1]
        a = cv2.GaussianBlur(a, (0, 0), .9); b = cv2.GaussianBlur(b, (0, 0), .9)
        h, k = b.shape
        lv.append((cv2.resize(a, (k // 2, h // 2), interpolation=cv2.INTER_AREA) * 2.2, cv2.resize(b, (k // 2, h // 2), interpolation=cv2.INTER_AREA) * 2.2))
    a, b = lv[-1]; v = a / np.maximum(b, 1e-6)[..., None]
    for a, b in lv[-2::-1]:
        h, k = b.shape
        u = cv2.resize(v, (k, h), interpolation=cv2.INTER_LINEAR)
        t = np.clip(b * 1.5, 0, 1)[..., None]
        v = u * (1 - t) + a / np.maximum(b, 1e-6)[..., None] * t
    return v


def main():
    src, shared = Path(sys.argv[1]), Path(sys.argv[2]); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    t0 = time.time(); snow_top(src, shared, procs); print("snow level", round(time.time() - t0, 1), "s", flush=True)
    if len(sys.argv) > 4:
        return
    acc = np.zeros((3, 4096, 4096, 4), np.float32)
    jobs = [(r, c) for r in range(0, 8192, N) for c in range(0, 8192, N)]
    with get_context("spawn").Pool(procs, initializer=init, initargs=(src, shared)) as ex:
        for r, c, x in ex.imap_unordered(job, jobs):
            acc[:, r:r + N // 2, c:c + N // 2] = x
    print("fused", round(time.time() - t0, 1), "s", flush=True)
    for i, e in enumerate(E):
        a, w = acc[i, ..., :3].copy(), acc[i, ..., 3].copy()
        # robust: drop samples that differ strongly from their surroundings, then smooth a little
        for _ in range(2):
            s = 1e-4 + cv2.GaussianBlur(w, (0, 0), 6); m = cv2.GaussianBlur(a, (0, 0), 6) / s[..., None]
            d = np.abs(a / np.maximum(w, 1e-4)[..., None] - m).max(-1)
            k = 1 / (1 + (d / .35) ** 4); a *= k[..., None]; w = w * k
        a = cv2.GaussianBlur(a, (0, 0), 1.2); w = cv2.GaussianBlur(w, (0, 0), 1.2)
        v = push_pull(a, w)
        np.save(src / f"delta_{e}.npy", v.astype(np.float16))
        print(e, "known share %.3f" % float((w > .2).mean()), "delta pct 5/50/95", np.round(np.percentile(v[::8, ::8, 1], [5, 50, 95]), 2), flush=True)
    print(round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
