"""Phase functions of cloud droplets and rain from Lorenz-Mie theory, as linear-sRGB curves for sunlight.

usage: python -I mie.py public/sky/phase.bin [preview.png]

Output: float16, 2 rows x 1024 samples x rgba. Sample i is the scattering angle pi * i / 1023.
Row 0: cloud droplets, effective radius 8.5 um, effective variance 0.07 (fogbow, glory, forward peak).
Row 1: rain, drop radii around 0.35 mm (rainbows). Each channel integrates to 1 over the sphere for white light.
Both are averaged over the solar disc.
"""
import sys
import numpy as np
import numba as nb
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import spectral as sp

N = 1024
LW = np.array([404.7, 435.8, 486.1, 546.1, 589.3, 632.8, 656.3, 706.5]); NW = np.array([1.34274, 1.34021, 1.33712, 1.33447, 1.33299, 1.33180, 1.33115, 1.33002])
def water(l): return np.interp(l, LW, NW)

@nb.njit(parallel=True, fastmath=True)
def mie(xs, w, m, mu):
    """Sum over sizes of w * (|S1|^2 + |S2|^2) / 2 for real refractive index m."""
    na = len(mu); out = np.zeros((nb.get_num_threads(), na))
    for j in nb.prange(len(xs)):
        x = xs[j]; nmax = int(x + 4.05 * x ** (1 / 3) + 2); mx = m * x
        nd = int(max(nmax, mx)) + 16
        D = np.zeros(nd + 1)
        for n in range(nd, 0, -1): D[n - 1] = n / mx - 1.0 / (D[n] + n / mx)
        a = np.zeros(nmax + 1, np.complex128); b = np.zeros(nmax + 1, np.complex128)
        p0, p1 = np.cos(x), np.sin(x); c0, c1 = -np.sin(x), np.cos(x)
        for n in range(1, nmax + 1):
            p = (2 * n - 1) / x * p1 - p0; c = (2 * n - 1) / x * c1 - c0
            xi, xi1 = complex(p, -c), complex(p1, -c1)
            da = D[n] / m + n / x; db = D[n] * m + n / x
            f = (2 * n + 1) / (n * (n + 1))
            a[n] = f * (da * p - p1) / (da * xi - xi1); b[n] = f * (db * p - p1) / (db * xi - xi1)
            p0, p1, c0, c1 = p1, p, c1, c
        t = nb.get_thread_id()
        for i in range(na):
            u = mu[i]; q0 = 0.0; q1 = 1.0; s1 = 0j; s2 = 0j
            for n in range(1, nmax + 1):
                ta = n * u * q1 - (n + 1) * q0
                s1 += a[n] * q1 + b[n] * ta; s2 += a[n] * ta + b[n] * q1
                q0, q1 = q1, ((2 * n + 1) * u * q1 - (n + 1) * q0) / n
            out[t, i] += w[j] * 0.5 * (s1.real ** 2 + s1.imag ** 2 + s2.real ** 2 + s2.imag ** 2)
    s = np.zeros(na)
    for t in range(out.shape[0]): s += out[t]
    return s

def curve(radii_um, weights, lams, fine):
    th = np.linspace(0, np.pi, fine); mu = np.cos(th)
    P = np.zeros((len(lams), fine))
    for k, l in enumerate(lams):
        x = 2 * np.pi * radii_um / (l * 1e-3)
        s = mie(x, weights / x ** 2 * x ** 2, water(l), mu) / (2 * np.pi / (l * 1e-3)) ** 2
        P[k] = s / np.trapezoid(s * np.sin(th) * 2 * np.pi, th)
    return th, P

def solar_disc(th, P):
    """Averages over the sun's 0.265 degree radius (limb darkened), which softens the rings."""
    r = np.radians(0.265); d = th[1] - th[0]; n = int(np.ceil(r / d)); o = np.arange(-n, n + 1) * d
    k = np.sqrt(np.maximum(0, 1 - (o / r) ** 2)) ** 1.4; k /= k.sum()
    Q = np.concatenate([P[:, n:0:-1], P, P[:, -2:-n - 2:-1]], 1)
    return np.stack([np.convolve(q, k, 'valid') for q in Q])

def to_rgb(P, lams):
    E = np.interp(lams, sp.LAM, sp.E0); W = np.stack([np.interp(lams, sp.LAM, sp.W[:, k]) for k in range(3)], 1)
    white = (E[:, None] * W).sum(0) @ sp.XYZ2RGB.T
    return ((P * E[:, None]).T @ W) @ sp.XYZ2RGB.T / white

def main(out, preview=None):
    nb.set_num_threads(6)
    lams = np.arange(395, 706, 10.0); fine = 7161; grid = np.linspace(0, np.pi, N)
    # Gamma distribution by effective radius and variance.
    reff, veff = 8.5, 0.07
    r = np.linspace(2.0, 22.0, 260); n = r ** ((1 - 3 * veff) / veff) * np.exp(-r / (reff * veff)); n /= n.sum()
    th, P = curve(r, n, lams, fine); cloud = to_rgb(solar_disc(th, P), lams)
    # Rain: log-normal around 0.35 mm. Large drops need few sizes per wavelength because the disc average hides the ripple.
    r = np.exp(np.linspace(np.log(200), np.log(620), 34)); n = np.exp(-0.5 * (np.log(r / 350) / 0.28) ** 2) * r ** 2; n /= n.sum()
    lr = np.arange(400, 701, 15.0); fr = 3581
    th2, P2 = curve(r, n / r ** 2 * r ** 0, lr, fr); rain = to_rgb(solar_disc(th2, P2), lr)
    rows = []
    for t, c in ((th, cloud), (th2, rain)):
        # Average into the 1024 bins, then make the table integrate to 1.
        q = np.stack([np.interp(grid, t, np.convolve(c[:, k], np.ones(5) / 5, 'same')) for k in range(3)], 1)
        q[0] = c[0]; q[-1] = c[-1]
        q /= np.trapezoid(q.mean(1) * np.sin(grid) * 2 * np.pi, grid)
        rows.append(np.concatenate([np.maximum(q, 0), np.ones((N, 1))], 1))
    np.array(rows).astype('<f2').tofile(out)
    for name, q in zip(('cloud', 'rain'), rows):
        g = np.trapezoid(q[:, 1] * np.cos(grid) * np.sin(grid) * 2 * np.pi, grid)
        print(name, 'g = %.3f' % g, 'P(0) = %.1f' % q[0, 1])
        for d in (5, 10, 20, 40, 60, 90, 120, 137, 138, 139, 140, 142, 150, 170, 174, 176, 177, 178, 179, 180): print('  %5.1f' % d, np.round(q[int(round(d / 180 * (N - 1))), :3], 4))
    if preview:
        from PIL import Image
        w = 700; y, x = np.mgrid[0:w, 0:2 * w]; im = np.zeros((w, 2 * w, 3))
        for k, (q, ext) in enumerate(((rows[0], 9.0), (rows[1], 58.0))):
            a = np.hypot(y - w / 2, (x - k * w) - w / 2) / (w / 2) * ext; m = (x // w) == k
            c = np.stack([np.interp(180 - a, grid * 180 / np.pi, q[:, j]) for j in range(3)], -1)
            im[m] = (c / np.percentile(c[m], 97))[m]
        Image.fromarray((np.clip(im, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(preview)

if __name__ == '__main__': main(*sys.argv[1:])
