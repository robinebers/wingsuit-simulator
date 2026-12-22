"""Top-down rasteriser for small plants and litter: every blade, needle, leaf, petal and twig is a curved ribbon or an
ellipse with its own height, drawn into one periodic z-buffer. Colour is pure albedo, no shading is painted in."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matlib import *  # noqa: E402,F403


@njit(fastmath=True, cache=True)
def _ribbons(z, col, flag, R, G):
    """R rows: x y ang len wid bend z0 zmid z1 fold taper | rgb base, rgb tip | flag. Texels, heights in metres.
    G: ground height the ribbon stands on."""
    n = z.shape[0]
    for i in range(R.shape[0]):
        x = R[i, 0]; y = R[i, 1]; a = R[i, 2]; L = R[i, 3]; w = R[i, 4]; bend = R[i, 5]
        z0 = R[i, 6]; zm = R[i, 7]; z1 = R[i, 8]; fold = R[i, 9]; taper = R[i, 10]
        g = G[int(y) % n, int(x) % n]
        k = max(2, int(L * 1.6))
        for j in range(k + 1):
            t = j / k
            aa = a + bend * (t - 0.5)
            ca = np.cos(aa); sa = np.sin(aa)
            zz = g + (1 - t) * (1 - t) * z0 + 2 * t * (1 - t) * zm + t * t * z1
            # width profile: narrow foot, widest at a third, pointed tip
            prof = (min(1.0, 0.55 + 1.6 * t) if t < 0.3 else 1.0) * (1 - max(0.0, t - (1 - taper)) / max(taper, 1e-3) if t > 1 - taper else 1.0)
            hw = 0.5 * w * max(prof, 0.0)
            m = int(np.ceil(hw * 1.6)) if hw > 0.5 else 0
            for q in range(-m, m + 1):
                s = q * 0.62 if m > 0 else 0.0
                if abs(s) > hw + 0.3:
                    continue
                xx = int(np.floor(x - sa * s)) % n; yy = int(np.floor(y - (-ca) * -s)) % n
                u = abs(s) / max(hw, 0.5)
                v = zz + fold * u
                if v > z[yy, xx]:
                    z[yy, xx] = v
                    rib = 1.12 if (u < 0.22 and hw > 1.4) else 1.0
                    for c in range(3):
                        col[yy, xx, c] = (R[i, 11 + c] * (1 - t) + R[i, 14 + c] * t) * rib
                    flag[yy, xx] = int(R[i, 17])
            x += ca * L / k
            y -= sa * L / k


@njit(fastmath=True, cache=True)
def _leaves(z, col, flag, R, G):
    """R rows: x y ang a b(half axes) zc tilt cup notch | rgb centre, rgb rim | flag vein. Ellipse leaves and petals."""
    n = z.shape[0]
    for i in range(R.shape[0]):
        x0 = R[i, 0]; y0 = R[i, 1]; ca = np.cos(R[i, 2]); sa = np.sin(R[i, 2]); A = R[i, 3]; B = R[i, 4]
        zc = R[i, 5] + G[int(y0) % n, int(x0) % n]
        tilt = R[i, 6]; cup = R[i, 7]; notch = R[i, 8]
        r = int(np.ceil(max(A, B))) + 1
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                u = (dx * ca - dy * sa) / A; v = (dx * sa + dy * ca) / B
                e = u * u + v * v
                lim = 1.0
                if notch > 0 and u > 0:
                    lim = 1.0 - notch * max(0.0, 1 - abs(v) / 0.35) * u
                if e > lim:
                    continue
                h = zc + tilt * u + cup * e
                yy = (int(np.floor(y0)) + dy) % n; xx = (int(np.floor(x0)) + dx) % n
                if h > z[yy, xx]:
                    z[yy, xx] = h
                    k = np.sqrt(e)
                    f = 1.0
                    if R[i, 16] > 0:
                        if abs(v) * B < 0.45:
                            f = 1.15
                        elif R[i, 16] > 1 and abs(k - 0.55) < 0.10:
                            f = 1.35                 # pale chevron of white clover
                    for c in range(3):
                        col[yy, xx, c] = (R[i, 9 + c] * (1 - k) + R[i, 12 + c] * k) * f
                    flag[yy, xx] = int(R[i, 15])


class Bed:
    """A periodic patch of ground that plants are drawn on."""

    def __init__(self, n, px, ground, base_col, seed):
        self.n, self.px = n, px
        self.g = ground.astype(F)
        self.z = ground.astype(np.float32).copy()
        self.col = base_col.astype(np.float32).copy()
        self.flag = np.zeros((n, n), np.int32)
        self.r = np.random.default_rng(seed)

    def scatter(self, count, density=None):
        """Positions in texels, optionally thinned by a density image 0..1."""
        if density is None:
            return self.r.uniform(0, self.n, (count, 2))
        out = []
        have = 0
        while have < count:
            p = self.r.uniform(0, self.n, (count * 2, 2))
            k = density[p[:, 1].astype(int), p[:, 0].astype(int)] > self.r.random(len(p))
            out.append(p[k])
            have += int(k.sum())
        return np.concatenate(out)[:count]

    def even(self, count, tries=12):
        """Blue-noise-like positions for things that would otherwise become landmarks."""
        p = np.zeros((count, 2))
        for i in range(count):
            c = self.r.uniform(0, self.n, (tries, 2))
            if i:
                d = np.abs(c[:, None] - p[None, :i])
                d = np.minimum(d, self.n - d)
                c = c[np.argmax((d ** 2).sum(-1).min(1))][None]
            p[i] = c[0]
        return p

    def ribbons(self, pos, ang, length, width, bend, z0, zm, z1, fold, taper, c0, c1, flag=0):
        k = len(pos)
        m = lambda v: np.broadcast_to(np.asarray(v, np.float64), (k,))
        R = np.zeros((k, 18), np.float64)
        px = self.px
        R[:, 0:2] = pos
        for j, v in enumerate((ang, np.asarray(length) / px, np.asarray(width) / px, bend, z0, zm, z1, fold, taper)):
            R[:, 2 + j] = m(v)
        R[:, 11:14] = np.broadcast_to(c0, (k, 3))
        R[:, 14:17] = np.broadcast_to(c1, (k, 3))
        R[:, 17] = flag
        _ribbons(self.z, self.col, self.flag, R, self.g)

    def leaves(self, pos, ang, a, b, zc, tilt, cup, c0, c1, notch=0.0, flag=0, vein=0):
        k = len(pos)
        m = lambda v: np.broadcast_to(np.asarray(v, np.float64), (k,))
        R = np.zeros((k, 17), np.float64)
        R[:, 0:2] = pos
        for j, v in enumerate((ang, np.asarray(a) / self.px, np.asarray(b) / self.px, zc, tilt, cup, notch)):
            R[:, 2 + j] = m(v)
        R[:, 9:12] = np.broadcast_to(c0, (k, 3))
        R[:, 12:15] = np.broadcast_to(c1, (k, 3))
        R[:, 15] = flag
        R[:, 16] = vein
        _leaves(self.z, self.col, self.flag, R, self.g)

    def tint(self, base, count, var=0.18, hue=0.10):
        """Per-plant colour variation around a linear RGB base."""
        b = np.asarray(base, np.float64)
        l = np.exp(self.r.normal(0, var, (count, 1)))
        h = self.r.normal(0, hue, (count, 1))
        return b * l * np.concatenate([1 + h, np.ones_like(h), 1 - 0.8 * h], 1)

    def offset(self, pos, ang, dist):
        """Move positions by dist metres along ang (+Y up)."""
        d = np.asarray(dist) / self.px
        return pos + np.stack([np.cos(ang) * d, -np.sin(ang) * d], 1)
