"""How much does the most eye-catching single feature of a tile stand out? Repeats are noticed through such landmarks.

The tile is lit by raking suns with cast shadows at 1/8 resolution, then filtered with round, tall and wide blobs
of 2, 4 and 8 percent of the tile.
Score = strongest blob in units of a robust standard deviation. Gaussian noise gives about 4.

usage: python -I landmark.py <raw_dir> key [key ...]
       python -I landmark.py --seeds <raw_dir> <script> <key> <out.jpg> seed [seed ...]     try recipes with other seeds
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finish import *  # noqa: E402,F403


@njit(fastmath=True, cache=True)
def _shadow(h, px, sx, sy, tan_el, steps):
    """1 = lit, 0 = in shadow, with a soft edge. (sx, sy) unit vector to the sun, +y up."""
    n = h.shape[0]
    out = np.ones((n, n), np.float32)
    for y in range(n):
        for x in range(n):
            k = 1.0
            for i in range(1, steps):
                hh = h[(y - int(round(sy * i))) % n, (x + int(round(sx * i))) % n]
                k = min(k, 0.5 + (h[y, x] + tan_el * i * px - hh) / (0.6 * px))
                if k <= 0:
                    k = 0.0
                    break
            out[y, x] = min(max(k, 0.0), 1.0)
    return out


def lit(L, az, el):
    h = block_mean(L["h"], 8)
    px = L["size"] / h.shape[0]
    nx, ny = block_mean(L["nx"], 8), block_mean(L["ny"], 8)
    nz = np.sqrt(np.maximum(1 - nx * nx - ny * ny, 0.05))
    a, e = np.radians(az), np.radians(el)
    s = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], F)
    sh = _shadow(h.astype(F), F(px), F(np.cos(a)), F(np.sin(a)), F(np.tan(e)), 60)
    return (np.maximum(nx * s[0] + ny * s[1] + nz * s[2], 0) * sh + 0.18 * block_mean(L["ao"], 8)) * lum(block_mean(L["detail"], 8))


def score(L):
    best = (0, None)
    for az in (140, 40):
        g = np.log(lit(L, az, 26) + 0.05)
        n = g.shape[0]
        for f in (0.02, 0.04, 0.08):
            for kind, ax, ay in (("round", 1, 1), ("tall", 0.45, 2.2), ("wide", 2.2, 0.45)):
                w = f * n / 2.35
                b = gauss(g, w * ax, w * ay) - gauss(g, 2 * w * ax, 2 * w * ay)
                z = np.abs(b - np.median(b)) / (1.4826 * np.median(np.abs(b - np.median(b))))
                y, x = np.unravel_index(np.argmax(z), z.shape)
                if z[y, x] > best[0]:
                    best = (float(z[y, x]), f"{kind} {f:.0%} {'dark' if b[y, x] < 0 else 'bright'} at x {x / n * L['size']:.1f} m, y {y / n * L['size']:.1f} m from top")
    return best


if __name__ == "__main__":
    if sys.argv[1] == "--seeds":
        raw, script, key, out = sys.argv[2:6]
        mod = importlib.import_module(script)
        tiles = []
        for sd in sys.argv[6:]:
            L, _ = getattr(mod, key)(raw, seed=int(sd))
            s = score(L)
            print(f"{key} seed {sd}: {s[0]:.1f} {s[1]}", flush=True)
            g = lit(L, 140, 26)
            tiles.append(np.tile(np.clip(g / np.percentile(g, 99.5), 0, 1) ** (1 / 2.2), (2, 2)))
        save_png(out, np.concatenate(tiles, 1))
    else:
        for k in sys.argv[2:]:
            s = score(load_layer(sys.argv[1], k))
            print(f"{k:12s} {s[0]:4.1f} {s[1]}", flush=True)
