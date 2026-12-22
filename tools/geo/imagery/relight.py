"""Perspective check renders: terrain with our albedo under a new sun, next to the raw photo draped on the same terrain.

usage: python -I relight.py <imagery_dir> <shared_dir> <out_prefix> [az el] [view ...]
Ray-marches the 1 m L0 and 2 m L1 terrain, lights it with sun, cast shadows and sky, adds light haze. For each named view it
writes <prefix>_<view>.jpg: relit albedo on top, the raw 2024 photo (its own baked light) below.
"""
import math, os, sys, time
from pathlib import Path
import numpy as np
import numba
sys.path.insert(0, str(Path(__file__).resolve().parent))
numba.set_num_threads(int(os.environ.get("NT", "3")))
import cv2  # noqa: E402
from numba import njit, prange  # noqa: E402
import light as LT  # noqa: E402
import relief as R  # noqa: E402

# eye x, height above ground, eye z, target x, target height above ground, target z, vertical fov
VIEWS = {
    "valley": (-2150, 420, -3000, -2500, 40, 1500, 55), "stechelberg": (-2350, 160, 1500, -2480, 5, 2350, 60),
    "meadow": (-2560, 25, 1700, -2450, 0, 2200, 65), "mwall": (-1500, 250, -300, -2900, 200, -300, 60),
    "jungfrau": (900, 700, 1500, 2050, 60, 2650, 60), "exit": (2020, 60, 3000, 700, 0, 1300, 75), "jf_near": (1650, 200, 2150, 2050, 80, 2600, 65),
    "silberhorn": (200, 900, 400, 1500, 100, 2300, 55), "eiger": (3300, 900, -3500, 5200, 200, -1300, 55), "muerren": (-2300, 350, 900, -3300, 20, 500, 60),
    "rottal": (-900, 700, 3000, 1200, 200, 3300, 60), "forest": (-1300, 300, -1200, -900, 0, 200, 60), "grindel": (1500, 700, -3800, 5500, 0, -5500, 60),
}


@njit(parallel=True, fastmath=True, cache=True)
def march(h0, m0, h1, m1, eye, fwd, right, up, tx, ty, W, H, maxd, hmax):
    """Distance along each ray to the terrain, or -1. h0: L0 at 1 m, h1: L1 at 2 m, m*: maxima of 16 cell blocks."""
    out = np.empty((H, W), np.float32)
    for j in prange(H):
        for i in range(W):
            a = (2 * (i + .5) / W - 1) * tx; b = (1 - 2 * (j + .5) / H) * ty
            dx, dy, dz = fwd[0] + a * right[0] + b * up[0], fwd[1] + a * right[1] + b * up[1], fwd[2] + a * right[2] + b * up[2]
            n = 1 / math.sqrt(dx * dx + dy * dy + dz * dz); dx *= n; dy *= n; dz *= n
            t = 2.0; pt = 0.0; hit = -1.0
            while t < maxd:
                x = eye[0] + dx * t; y = eye[1] + dy * t; z = eye[2] + dz * t
                if y > hmax and dy >= 0:
                    break
                u, v = x + 4608 - .5, z + 4096 - .5
                if 2 < u < 8189 and 2 < v < 8189:
                    iu, iv = int(u), int(v)
                    if y > m0[iv >> 4, iu >> 4] and t > 40:
                        pt = t; t += 14.0; continue
                    fu, fv = u - iu, v - iv
                    g = (h0[iv, iu] * (1 - fu) + h0[iv, iu + 1] * fu) * (1 - fv) + (h0[iv + 1, iu] * (1 - fu) + h0[iv + 1, iu + 1] * fu) * fv
                    step = .8
                else:
                    u, v = (x + 8192) / 2 - .5, (z + 8192) / 2 - .5
                    if not (2 < u < 8189 and 2 < v < 8189):
                        break
                    iu, iv = int(u), int(v)
                    if y > m1[iv >> 4, iu >> 4]:
                        pt = t; t += 28.0; continue
                    fu, fv = u - iu, v - iv
                    g = (h1[iv, iu] * (1 - fu) + h1[iv, iu + 1] * fu) * (1 - fv) + (h1[iv + 1, iu] * (1 - fu) + h1[iv + 1, iu + 1] * fu) * fv
                    step = 1.6
                if y < g:
                    lo, hi = pt, t                                     # bisection
                    for _ in range(7):
                        m = .5 * (lo + hi); x = eye[0] + dx * m; y = eye[1] + dy * m; z = eye[2] + dz * m
                        u, v = x + 4608 - .5, z + 4096 - .5
                        if 2 < u < 8189 and 2 < v < 8189:
                            q = h0
                        else:
                            u, v = (x + 8192) / 2 - .5, (z + 8192) / 2 - .5; q = h1
                        iu, iv = int(u), int(v); fu, fv = u - iu, v - iv
                        g = (q[iv, iu] * (1 - fu) + q[iv, iu + 1] * fu) * (1 - fv) + (q[iv + 1, iu] * (1 - fu) + q[iv + 1, iu + 1] * fu) * fv
                        if y < g:
                            hi = m
                        else:
                            lo = m
                    hit = .5 * (lo + hi); break
                pt = t; t += max(step, min((y - g) * .35, 40.0), t * .0009)
            out[j, i] = hit
    return out


def sample(a, u, v, interp=cv2.INTER_LINEAR):
    return cv2.remap(a, u.astype(np.float32), v.astype(np.float32), interp, borderMode=cv2.BORDER_REPLICATE)


def big(a, u, v):
    """remap only takes sources below 32767 px and in memory: cut the needed part, reduce where the view is coarse."""
    ok = (u >= 0) & (v >= 0) & (u < a.shape[1]) & (v < a.shape[0])
    if not ok.any():
        return np.zeros(u.shape + a.shape[2:], np.float32), ok
    x0, x1 = int(max(u[ok].min() - 2, 0)), int(min(u[ok].max() + 3, a.shape[1])); y0, y1 = int(max(v[ok].min() - 2, 0)), int(min(v[ok].max() + 3, a.shape[0]))
    s = np.asarray(a[y0:y1, x0:x1])
    # mip levels by local footprint
    du = np.maximum(np.abs(np.gradient(u, axis=1)) + np.abs(np.gradient(v, axis=1)), np.abs(np.gradient(u, axis=0)) + np.abs(np.gradient(v, axis=0)))
    lod = np.clip(np.log2(np.maximum(du * .6, 1)), 0, 6); out = np.zeros(u.shape + a.shape[2:], np.float32); wsum = np.zeros(u.shape, np.float32)
    m = s.astype(np.float32)
    for k in range(7):
        w = np.clip(1 - np.abs(lod - k), 0, 1)
        if w.max() > 0:
            f = 2 ** k; q = sample(m, (u - x0 + .5) / f - .5, (v - y0 + .5) / f - .5)
            out += q * (w[..., None] if q.ndim == 3 else w); wsum += w
        if lod.max() <= k:
            break
        m = cv2.resize(m, (max(m.shape[1] // 2, 1), max(m.shape[0] // 2, 1)), interpolation=cv2.INTER_AREA)
    return out / np.maximum(wsum, 1e-6)[..., None] if out.ndim == 3 else out / np.maximum(wsum, 1e-6), ok


def main():
    src, shared, pre = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    rest = sys.argv[4:]; az, el = 255., 32.
    if len(rest) >= 2 and rest[0].replace(".", "").isdigit():
        az, el = float(rest[0]), float(rest[1]); rest = rest[2:]
    names = rest or list(VIEWS); t0 = time.time()
    h0 = np.load(shared / "dtm_L0_1m.npy"); h1 = np.load(shared / "dtm_L1_2m.npy")
    r0, r1 = R.Relief(h0, 1.), R.Relief(h1, 2.); L = R.sun_vec(az, el)
    v1 = r1.sun(az, el); v0 = cv2.resize(v1[2048:6144, 1792:5888], (8192, 8192), interpolation=cv2.INTER_LINEAR) * 1.0
    v0 = np.minimum(v0, r0.sun(az, el, maxd=2500.))
    op = np.load(src / "l1" / "open_t.npy").astype(np.float32) / 255
    A0, A1 = np.load(src / "L0_albedo.npy", mmap_mode="r"), np.load(src / "L1_albedo.npy", mmap_mode="r")
    P0, P1 = np.load(src / "l0" / "C_rgb.npy", mmap_mode="r"), np.load(src / "l1" / "C_rgb.npy", mmap_mode="r")
    print("light ready", round(time.time() - t0, 1), "s", flush=True)
    W, H = 1280, 720; hmax = float(h1.max()) + 1
    for nm in names:
        ex, eh, ez, tx, th, tz, fov = VIEWS[nm]
        gh = lambda x, z: float(h0[int(z + 4096), int(x + 4608)]) if -4600 < x < 3580 and -4090 < z < 4090 else float(h1[int((z + 8192) / 2), int((x + 8192) / 2)])
        eye = np.array([ex, gh(ex, ez) + eh, ez], np.float64); tgt = np.array([tx, gh(tx, tz) + th, tz], np.float64)
        f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 1., 0]); r /= np.linalg.norm(r); up = np.cross(r, f)
        ty = math.tan(math.radians(fov / 2)); d = march(h0, r0.m16, h1, r1.m16, eye, f, r, up, ty * W / H, ty, W, H, 16000., hmax)
        a = (2 * (np.arange(W) + .5) / W - 1) * ty * W / H; b = (1 - 2 * (np.arange(H) + .5) / H) * ty
        D = f + a[None, :, None] * r + b[:, None, None] * up; D /= np.linalg.norm(D, axis=-1, keepdims=True)
        p = eye + D * np.maximum(d, 0)[..., None]; hit = d > 0; x, z = p[..., 0], p[..., 2]
        in0 = (x > -4600) & (x < 3576) & (z > -4088) & (z < 4088) & hit; rows = []
        def both(a0, c0, a1, c1):
            q0, _ = big(a0, np.where(in0, (x + 4608) / c0 - .5, -9), np.where(in0, (z + 4096) / c0 - .5, -9)); q1, _ = big(a1, (x + 8192) / c1 - .5, (z + 8192) / c1 - .5)
            m = in0 if q0.ndim == 2 else in0[..., None]
            return np.where(m, q0, q1)
        alb = LT.srgb_to_lin(both(A0, .5, A1, 2.)); photo = both(P0, .5, P1, 2.)
        hh = both(h0, 1., h1, 2.)
        # smooth normals from the rasters
        g = {}
        for k, (dx, dz) in {"e": (1, 0), "w": (-1, 0), "s": (0, 1), "n": (0, -1)}.items():
            q0 = sample(h0, x + dx + 4608 - .5, z + dz + 4096 - .5); q1 = sample(h1, (x + dx * 2 + 8192) / 2 - .5, (z + dz * 2 + 8192) / 2 - .5)
            g[k] = (q0, q1)
        gx = np.where(in0, (g["e"][0] - g["w"][0]) / 2, (g["e"][1] - g["w"][1]) / 4); gz = np.where(in0, (g["s"][0] - g["n"][0]) / 2, (g["s"][1] - g["n"][1]) / 4)
        n = np.stack([-gx, np.ones_like(gx), -gz], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
        V = np.where(in0, sample(v0, x + 4608 - .5, z + 4096 - .5), sample(v1, (x + 8192) / 2 - .5, (z + 8192) / 2 - .5))
        O = sample(op, (x + 8192) / 2 - .5, (z + 8192) / 2 - .5)
        E = np.maximum(n @ L, 0)[..., None] * V[..., None] * np.array([2.95, 2.75, 2.45]) + O[..., None] * np.array([.30, .42, .66]) + (1 - O)[..., None] * np.array([.16, .16, .15])
        c = alb * E * .62
        sky = np.array([.32, .48, .78]) * (1 - .45 * np.clip(D[..., 1:2], 0, 1)); T = np.exp(-np.maximum(d, 0) / np.array([42000., 36000., 27000.])[:, None, None]).transpose(1, 2, 0)
        c = np.where(hit[..., None], c * T + sky * .8 * (1 - T), sky)
        c = np.clip((c * (2.51 * c + .03)) / (c * (2.43 * c + .59) + .14), 0, 1)
        top = (LT.lin_to_srgb(c) * 255).astype(np.uint8); bot = np.where(hit[..., None], np.clip(photo, 0, 255), 150).astype(np.uint8)
        cv2.imwrite(f"{pre}_{nm}.jpg", np.concatenate([top, bot], 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(nm, round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
