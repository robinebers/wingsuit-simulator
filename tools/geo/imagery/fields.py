"""Solve the light of every epoch on the L1 square at 4 m.

usage: python -I fields.py <imagery_dir> <shared_dir>

Model per channel:  photo = albedo * (sun * visibility * lit(N.L) + sky * openness^NU) * exp(gain) [* exp(shade) in shade]
  A (2018/17) and B (2021/20) were flown in clear air: sun and sky come from the measured response.
  C (2024/23) was partly under cloud: sun and sky are fitted per 160 m window against the albedo known from A and B.
  gain, shade: smooth log offsets per epoch and channel, from ground that is lit differently in the other years.
  Snow in shade is brighter than ground in shade (light bounced from snow around it), so it has its own shade level.
The reference look is the sunlit photo at N.L = 0.65.
Writes fields.npz (16 m grid: gain_<e> [3], shade_<e> [3], sun_C, sky_C [3]) and rho4_*.npy / w4_*.npy (4 m previews).
"""
import os, sys, time
from pathlib import Path
import numpy as np
import numba
sys.path.insert(0, str(Path(__file__).resolve().parent))
numba.set_num_threads(int(os.environ.get("NT", "3")))
import cv2  # noqa: E402
import light as LT  # noqa: E402
import relief as R  # noqa: E402

cv2.setNumThreads(int(os.environ.get("NT", "3")))
E = "ABC"
NU = LT.NU


def half(a):
    return cv2.resize(a, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


def G(a, s):
    """Gaussian blur; large kernels run on a reduced grid."""
    k = 1
    while s / k > 6:
        k *= 2
    if k == 1:
        return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)
    h, w = a.shape[:2]
    r = cv2.resize(a, (w // k, h // k), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(r, (0, 0), s / k, borderType=cv2.BORDER_REFLECT), (w, h), interpolation=cv2.INTER_LINEAR)


def wmean(v, w, s, prior, lam):
    """Windowed mean of v (H, W, 3) with weight w, pulled to prior where support is thin."""
    n = G(w, s)[..., None]
    return (G(v * w[..., None], s) + lam * prior) / (n + lam)


def main():
    src, shared = Path(sys.argv[1]), Path(sys.argv[2]); D = src / "l1"; t0 = time.time()
    lit, shd = LT.load_response(src / "response.json")
    L, V, N, sm = {}, {}, {}, {}
    for e in E:
        L[e] = np.log(half(LT.srgb_to_lin(np.load(D / f"{e}_rgb.npy"))) + .002)
        V[e] = half(np.load(D / f"{e}_vis.npy").astype(np.float32) / 255); N[e] = half(np.load(D / f"{e}_nl.npy").astype(np.float32) / 255)
        sm[e] = np.load(D / f"{e}_seam.npy", mmap_mode="r")[::2, ::2].astype(np.float32)
    op = half(np.load(D / "open.npy").astype(np.float32) / 255)
    dtm = np.load(shared / "dtm_L1_2m.npy"); can = half(np.load(shared / "dsm_L1_2m.npy") - dtm); el = half(dtm)
    shape = op.shape; ON = np.maximum(op, .1) ** NU
    forest = half(R.forest_mask(np.load(shared / "dsm_L1_2m.npy") - dtm, 2.0))
    print("loaded", round(time.time() - t0, 1), flush=True)

    x = np.linspace(0, 1, LT.NL_N)
    gl = (lit[0] + lit[1]) / 2                                          # grass and rock agree; forest is flatter
    def flit(n):
        o = np.stack([np.interp(n, x, gl[c]) * (1 - forest) + np.interp(n, x, lit[3, c]) * forest for c in range(3)], -1)
        return np.maximum(o, .15).astype(np.float32)
    FL = {e: flit(N[e]) for e in E}
    SKY0 = LT.SKY0
    sun = {e: np.ones(shape, np.float32) for e in E}
    sky = {e: np.broadcast_to(SKY0, shape + (3,)).astype(np.float32).copy() for e in E}
    gain = {e: np.zeros(shape + (3,), np.float32) for e in E}
    shade = {e: np.zeros(shape + (3,), np.float32) for e in E}
    clean = {e: LT.smoothstep(4, 16, sm[e]) for e in E}

    def illum(e):
        s = (sun[e] * V[e])[..., None] * FL[e]
        k = sky[e] * ON[..., None]
        return s + k, s[..., 1] / (s[..., 1] + k[..., 1])

    def albedo(e):
        """log albedo seen by epoch e, and how directly lit it is (0 shade, 1 sun)."""
        I, d = illum(e)
        X = L[e] - np.log(I) - gain[e]
        w = (1 - LT.smoothstep(.35, .8, d))[..., None]                 # 0 sunlit look, 1 shade look
        X = X - w * shade[e]
        S0 = LT.snow_shade(X)
        return (X * (1 - w) + S0 * w).astype(np.float32), d, X

    def snowy(e, d, X):
        """Snow test, valid in sun and shade."""
        t = np.where(d > .5, np.log(.47), np.log(.8))
        return X[..., 1] > t

    P, dr, W, sn = {}, {}, {}, {}
    ground = can < .8
    for it in range(4):
        for e in E:
            P[e], dr[e], X = albedo(e); sn[e] = snowy(e, dr[e], X)
            W[e] = V[e] ** 3 * LT.smoothstep(.1, .4, N[e]) * clean[e]
        # ---- C: how much sun and sky did it get?
        den = W["A"] + W["B"] + .06
        both = np.minimum(W["A"], W["B"])[..., None]
        ref = (P["A"] * (W["A"] + .04)[..., None] + P["B"] * (W["B"] * np.where(el > 2100, .3, 1) + .02)[..., None]) / \
              ((W["A"] + .04) + (W["B"] * np.where(el > 2100, .3, 1) + .02))[..., None]
        conf = LT.smoothstep(.08, .5, den) * np.exp(-both[..., 0] * ((P["A"] - P["B"])[..., 1] / .35) ** 2)
        conf = np.maximum(conf, .06 if it else 0) * ground * (~sn["A"]) * (~sn["B"])
        rG = np.exp(ref[..., 1]); q = conf * ((V["C"] < .03) | (V["C"] > .97)) * (rG > .04) * (rG < .46) * (L["C"][..., 1] < np.log(.35))
        y = np.minimum(np.exp(L["C"][..., 1] - gain["C"][..., 1]) / np.maximum(rG, .03), 3)
        s, o = V["C"] * FL["C"][..., 1], ON
        ts, to = np.full(shape, .92, np.float32), np.full(shape, SKY0[1], np.float32)
        pts, pto = ts, to
        for Wd in (200., 40.):                                          # wide window first, it is the fallback of the narrow one
            for k in range(4):
                r = y - (ts * s + to * o); w = q / (1 + (r / (.1 + .25 * np.abs(ts * s + to * o))) ** 2)
                lam = .01
                a11 = G(w * s * s, Wd) + lam; a12 = G(w * s * o, Wd); a22 = G(w * o * o, Wd) + lam * 1.0
                b1 = G(w * s * y, Wd) + lam * pts; b2 = G(w * o * y, Wd) + lam * pto
                det = a11 * a22 - a12 * a12
                ts = np.clip((b1 * a22 - b2 * a12) / det, 0, 1.1); to = np.clip((b2 * a11 - b1 * a12) / det, .05, .6)
            pts, pto = ts, to
        sun["C"] = G(ts.astype(np.float32), 12)
        # colour of the diffuse light: mix of blue sky and grey cloud
        c = LT.smoothstep(.1, .3, G(to.astype(np.float32), 12))[..., None]
        base = SKY0 / SKY0[1]; sky["C"] = (G(to.astype(np.float32), 12)[..., None] * (base * (1 - c) + np.array([1., 1., 1.2], np.float32) * c)).astype(np.float32)
        W["C"] = V["C"] ** 3 * LT.smoothstep(.1, .4, N["C"]) * clean["C"] * LT.smoothstep(.6, .85, sun["C"])
        for e in E:
            P[e], dr[e], X = albedo(e); sn[e] = snowy(e, dr[e], X)
        # ---- smooth exposure differences between the years, colour included
        for e in E:
            o_ = [k for k in E if k != e]
            wt = {k: W[k] * (.3 if (k == "B") else 1) + (.05 if k != "C" else .05 + .5 * LT.smoothstep(.14, .24, sky["C"][..., 1])) for k in o_}
            tgt = sum(P[k] * wt[k][..., None] for k in o_) / sum(wt.values())[..., None]
            own = W[e] + (.03 if e != "C" else .03 + .6 * LT.smoothstep(.14, .24, sky["C"][..., 1]))
            same = 1.0 * (sn[e] == sn[o_[0]]) * (sn[e] == sn[o_[1]])
            r = P[e] - tgt; q = np.minimum(own, sum(wt.values())) * same * (.3 + .7 * ground)
            wide = wmean(r, q, 400., np.zeros(3, np.float32), 1e-3)
            for k in range(2):
                med = wmean(r, q, 48., wide, .03); q2 = q / (1 + ((np.abs(r - med).max(-1)) / .35) ** 2)
                nar = wmean(r, q2, 48., wide, .03)
            lim = .5 if e == "C" else .25
            gain[e] = np.clip(gain[e] + .8 * nar, -lim, lim).astype(np.float32)
            # what is left in full shade: colour and depth of the shadows, only judged against sunlit ground
            ws = 1 - LT.smoothstep(.1, .35, dr[e])
            strong = sum(W[k] * (.3 if k == "B" else 1) for k in o_)
            q = ws * LT.smoothstep(.2, .6, strong) * same * (V[e] < .04) * (.3 + .7 * ground)
            r = r - .8 * nar
            wide = wmean(r, q, 400., np.zeros(3, np.float32), 1e-3)
            for k in range(2):
                med = wmean(r, q, 60., wide, .02); q2 = q / (1 + ((np.abs(r - med).max(-1)) / .4) ** 2)
                nar = wmean(r, q2, 60., wide, .02)
            shade[e] = np.clip(shade[e] + .8 * nar, -.9, .9).astype(np.float32)
        m = (gain["A"] + gain["B"]) / 2
        for e in E:
            gain[e] -= m
        for e in E:
            P[e], dr[e], X = albedo(e); sn[e] = snowy(e, dr[e], X)
        print("iteration", it, "sun C", np.round(np.percentile(sun["C"][::8, ::8], [5, 25, 50, 75]), 2), "sky C", np.round(np.percentile(sky["C"][::8, ::8, 1], [5, 50, 95]), 2),
              "gain C", np.round(np.percentile(gain["C"][::8, ::8, 1], [5, 50, 95]), 2), round(time.time() - t0, 1), "s", flush=True)
    dn = lambda a: cv2.resize(a, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32)
    np.savez(src / "fields.npz", **{f"gain_{e}": dn(gain[e]) for e in E}, **{f"shade_{e}": dn(shade[e]) for e in E}, sun_C=dn(sun["C"]), sky_C=dn(sky["C"]))
    for e in E:
        np.save(src / f"rho4_{e}.npy", np.exp(P[e]).astype(np.float32)); np.save(src / f"w4_{e}.npy", W[e].astype(np.float32))
        np.save(src / f"snow4_{e}.npy", sn[e])


if __name__ == "__main__":
    main()
