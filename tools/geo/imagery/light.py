"""Shared photometric model of the de-lighting.

photo(e) = albedo * exp(g_e) * F(material, N.L, visibility, openness) ^ beta_e
F      measured response (response.py), 1 for open ground at N.L = 0.65
g_e    smooth log exposure per year and channel (haze, strip brightness, cloud shadow)
beta_e smooth directness per year: 1 clear sun, 0 fully diffuse light (cloud), so predicted shadows fade out where the
       photo does not show them
"""
import json
from pathlib import Path
import numpy as np
from numba import njit, prange

MATS = ("grass", "rock", "snow", "forest")
NL_N, O_N = 65, 33
NU = 0.8                                                         # shade brightness goes with openness ** NU
SKY0 = np.array([.085, .078, .15], np.float32)                   # clear-sky shade level at openness 1 (response.py)
SNOW_SHADE = np.log(np.array([.22, .25, .39], np.float32) / SKY0)  # how much brighter snow is in shade than ground


def srgb_to_lin(a):
    f = np.asarray(a, np.float32) / 255
    return np.where(f <= .04045, f / 12.92, ((f + .055) / 1.055) ** 2.4).astype(np.float32)


def lin_to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= .0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - .055)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def snow_shade(P):
    """Log albedo in shade, after compressing the bright end: snow gets extra light from snow around it. Strictly monotone,
    so texture never flips. P (H, W, 3) was computed with the shade level of bare ground."""
    x = P[..., 1]; a = np.log(.36)
    t = np.where(x > a, (x - a) * .62, 0) / SNOW_SHADE[1]
    return P - t[..., None] * SNOW_SHADE


def load_response(path):
    """Tables of log-free response: lit[mat][ch][NL], shadow[mat][ch][O]."""
    r = json.loads(Path(path).read_text())
    x, o = np.linspace(0, 1, NL_N), np.linspace(0, 1, O_N)
    lit = np.stack([[np.interp(x, r["S"], r[m]["lit"][c]) for c in range(3)] for m in MATS])
    sh = []
    for m in MATS:
        rows = []
        for c in range(3):
            v = np.array(r[m]["shadow"][c]); O = np.array(r["O"])
            # bins are noisy at the ends: fit a straight line in openness, clamped
            k = np.polyfit(O, v, 1, w=[1, 2, 2, 2, 2, 1]); rows.append(np.clip(np.polyval(k, o), v.min() * .8, v.max() * 1.1))
        sh.append(rows)
    return lit.astype(np.float32), np.array(sh, np.float32)


@njit(parallel=True, fastmath=True, cache=True)
def response(lit, sh, m, nl, v, op):
    """F for every pixel. m: (H, W, 4) material weights summing to 1. Returns (H, W, 3)."""
    H, W = nl.shape
    out = np.empty((H, W, 3), np.float32)
    for i in prange(H):
        for j in range(W):
            a = min(max(nl[i, j], 0.0), 1.0) * (NL_N - 1); ia = min(int(a), NL_N - 2); fa = a - ia
            b = min(max(op[i, j], 0.0), 1.0) * (O_N - 1); ib = min(int(b), O_N - 2); fb = b - ib
            vv = v[i, j]
            for c in range(3):
                s = 0.0
                for k in range(4):
                    w = m[i, j, k]
                    if w > 0.004:
                        l = lit[k, c, ia] * (1 - fa) + lit[k, c, ia + 1] * fa
                        d = sh[k, c, ib] * (1 - fb) + sh[k, c, ib + 1] * fb
                        s += w * (vv * l + (1 - vv) * d)
                out[i, j, c] = s
    return out


@njit(parallel=True, fastmath=True, cache=True)
def materials(rho, can):
    """Soft material weights from fused albedo (display-linear) and canopy height: grass, rock, snow, forest."""
    H, W = can.shape
    out = np.empty((H, W, 4), np.float32)
    for i in prange(H):
        for j in range(W):
            r, g, b = rho[i, j, 0], rho[i, j, 1], rho[i, j, 2]
            ex = (2 * g - r - b) / (r + g + b + 1e-4)
            y = 0.3 * r + 0.6 * g + 0.1 * b
            f = min(max((can[i, j] - 1.5) / 2.0, 0.0), 1.0)
            s = min(max((y - 0.42) / 0.16, 0.0), 1.0)
            q = min(max((ex - 0.02) / 0.05, 0.0), 1.0)
            s *= (1 - f)
            out[i, j, 3] = f
            out[i, j, 2] = s
            out[i, j, 0] = (1 - f - s) * q
            out[i, j, 1] = (1 - f - s) * (1 - q)
    return out


@njit(fastmath=True, cache=True)
def joint_costs(y1, y0, c1, c0, p1, p0, wt, cap):
    """Cost of all 8 sun/shade assignments of three epochs. Inputs (3, H, W): log luminance and log blue/red of the
    albedo under both hypotheses, prior costs and trust per epoch; cap (H, W): log albedo that is still ordinary here."""
    _, H, W = y1.shape
    out = np.empty((8, H, W), np.float32)
    for h in range(8):
        for i in range(H):
            for j in range(W):
                sw = sy = sc = syy = scc = pr = 0.0
                for e in range(3):
                    if (h >> e) & 1:
                        w = wt[e, i, j]; y = y1[e, i, j]; c = c1[e, i, j]; pr += p1[e, i, j]
                    else:
                        w = wt[e, i, j]; y = y0[e, i, j]; c = c0[e, i, j]; pr += p0[e, i, j]
                    sw += w; sy += w * y; sc += w * c; syy += w * y * y; scc += w * c * c
                x = max(sy / sw - cap[i, j], 0.0)                    # everything in shade would need glaring ground
                out[h, i, j] = pr + (syy - sy * sy / sw) * 4.0 + (scc - sc * sc / sw) * 2.0 + 5.0 * x * x
    return out

