"""Find when each part of an orthophoto mosaic was exposed.

usage: python -I fit_sun.py <imagery_dir> <shared_dir> <year> [step_min]
For every flight day of that year the sun moves along a known track. Shading and ray-cast shadows are computed for
many times on those tracks and correlated with the photo in a sliding window. Writes <imagery_dir>/sun_<year>.npz:
  best (index into cand), score, second (best score at a clearly different sun), cand [[day, minute, az, el], ...] at 16 m.
"""
import json, math, os, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import numba
sys.path.insert(0, str(Path(__file__).resolve().parent))
numba.set_num_threads(int(os.environ.get("NT", "3")))
from numba import njit, prange  # noqa: E402
import relief as R  # noqa: E402
from sunpos import sun, to_wgs  # noqa: E402


@njit(parallel=True, fastmath=True, cache=True)
def block_stats(img, mdl, mask, B, out):
    """Sums per BxB block: n, x, y, xx, yy, xy."""
    H, W = img.shape
    for a in prange(H // B):
        for b in range(W // B):
            n = sx = sy = xx = yy = xy = 0.0
            for i in range(a * B, a * B + B):
                for j in range(b * B, b * B + B):
                    if mask[i, j]:
                        x = img[i, j]; y = mdl[i, j]
                        n += 1; sx += x; sy += y; xx += x * x; yy += y * y; xy += x * y
            out[a, b, 0] = n; out[a, b, 1] = sx; out[a, b, 2] = sy; out[a, b, 3] = xx; out[a, b, 4] = yy; out[a, b, 5] = xy


def smooth(s, r):
    """Gaussian-like window over blocks."""
    from scipy.ndimage import gaussian_filter
    return np.stack([gaussian_filter(s[..., k], r, mode="constant") for k in range(6)], -1)


def corr(s):
    n = np.maximum(s[..., 0], 1e-3)
    mx, my = s[..., 1] / n, s[..., 2] / n
    vx = s[..., 3] / n - mx * mx; vy = s[..., 4] / n - my * my; c = s[..., 5] / n - mx * my
    return np.where(s[..., 0] > 4, c / np.sqrt(np.maximum(vx, 1e-7) * np.maximum(vy, 1e-7)), 0)


def half(a):
    a = a.astype(np.float32)
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4


def main():
    src, shared, year = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    step = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
    t0 = time.time()
    strips = [s for s in json.loads((src / "index" / "strips.json").read_text()) if s["date"][:4] == year]
    slots = set()
    for s in strips:
        t = datetime.strptime(s["date"] + s["utc"], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        for k in range(int(26 / step) + 1):
            m = (t.hour * 60 + t.minute) + k * step
            slots.add((s["date"], round(m / step) * step))
    lon, lat = to_wgs(2638000, 1157000)
    cand = []
    for d, m in sorted(slots):
        az, el = sun(datetime.strptime(d, "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(minutes=m), lon, lat)
        cand.append((int(d), m, az, el))
    a = np.load(src / f"m2_{year}.npy", mmap_mode="r")
    img = half(np.asarray(a[..., 0]) * 0.3 + np.asarray(a[..., 1]) * 0.6 + np.asarray(a[..., 2]) * 0.1)
    valid = half((np.asarray(a[..., 1]) > 0)) > 0.99
    img = np.sqrt(img / 255)                                   # compresses snow against rock
    dsm = half(np.load(shared / "dsm_L1_2m.npy"))
    rel = R.Relief(dsm, 4.0); nrm = R.normals(dsm, 4.0)
    B, G = 4, 512
    best = np.full((G * 2, G * 2), -1, np.int16); score = np.full((G * 2, G * 2), -1, np.float32)
    allc = np.zeros((len(cand), G // 2, G // 2), np.float32)
    st = np.zeros((4096 // B, 4096 // B, 6), np.float64)
    for k, (d, m, az, el) in enumerate(cand):
        mdl = rel.sun(az, el) * R.ndotl(nrm, R.sun_vec(az, el))
        mdl = np.sqrt(0.12 + 0.88 * mdl)
        block_stats(img, mdl, valid, B, st)
        c = corr(smooth(st, 8.0))                              # window sigma 128 m
        up = c > score
        best[up] = k; score[up] = c[up]
        allc[k] = c[2::4, 2::4]
    # how unique is the optimum: best score among suns more than 6 degrees away
    cs = np.array([R.sun_vec(c[2], c[3]) for c in cand]); far = (cs @ cs.T) < math.cos(math.radians(6))
    b4 = best[2::4, 2::4]; sec = np.full(b4.shape, -1, np.float32)
    for k in range(len(cand)):
        w = b4 == k
        if w.any() and far[k].any():
            sec[w] = allc[far[k]][:, w].max(0)
    np.savez(src / f"sun_{year}.npz", best=best, score=score, second=sec, allc=allc.astype(np.float16), cand=np.array(cand, np.float64))
    print(year, len(cand), "candidates", round(time.time() - t0, 1), "s, median score", float(np.median(score[valid[::4, ::4]])))


if __name__ == "__main__":
    main()
