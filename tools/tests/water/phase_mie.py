"""Scattering of sunlight by water drops, from Mie theory: forward glow, primary and secondary rainbow, Alexander's band.

Averages the phase function over a drop size distribution and the sun's disc for 40 wavelengths, converts to linear sRGB
relative to white sunlight, and writes a table over the scattering angle (0 = straight on, 180 = back towards the sun).
usage: python -I phase_mie.py <out.npy> [threads]
"""
import sys, time
import numpy as np
import numba as nb
from numba import njit, prange

NA = 1801                                            # 0.1 degree steps


def index_of_water(lam):                             # micrometres, 10 C, Daimon and Masumura 2007 style Sellmeier fit
    l2 = lam ** 2
    a = [(5.689093832e-1, 5.110301794e-3), (1.719708856e-1, 1.825180155e-2), (2.062501582e-2, 2.624158904e-2), (1.123965424e-1, 1.067505178e1)]
    return np.sqrt(1 + sum(p * l2 / (l2 - q) for p, q in a))


@njit(cache=True, fastmath=False)
def mie(x, m, mu, S):
    """|S1|^2 + |S2|^2 over the angles, added into S. Returns the scattering efficiency."""
    nmax = int(x + 4.05 * x ** (1 / 3) + 2)
    mx = m * x
    nmx = int(max(nmax, mx) + 16)
    D = np.zeros(nmx + 1)
    for n in range(nmx, 0, -1):                      # logarithmic derivative, downward
        D[n - 1] = n / mx - 1 / (D[n] + n / mx)
    psi0, psi1 = np.cos(x), np.sin(x)
    chi0, chi1 = -np.sin(x), np.cos(x)
    na = mu.size
    s1 = np.zeros(na, np.complex128); s2 = np.zeros(na, np.complex128)
    p0 = np.zeros(na); p1 = np.ones(na)
    q = 0.0
    for n in range(1, nmax + 1):
        psi = (2 * n - 1) * psi1 / x - psi0
        chi = (2 * n - 1) * chi1 / x - chi0
        xi = psi - 1j * chi; xi1 = psi1 - 1j * chi1
        da = D[n] / m + n / x; db = m * D[n] + n / x
        an = (da * psi - psi1) / (da * xi - xi1); bn = (db * psi - psi1) / (db * xi - xi1)
        q += (2 * n + 1) * (abs(an) ** 2 + abs(bn) ** 2)
        f = (2 * n + 1) / (n * (n + 1))
        for i in range(na):
            tau = n * mu[i] * p1[i] - (n + 1) * p0[i]
            s1[i] += f * (an * p1[i] + bn * tau); s2[i] += f * (an * tau + bn * p1[i])
            p0[i], p1[i] = p1[i], ((2 * n + 1) * mu[i] * p1[i] - (n + 1) * p0[i]) / n
        psi0, psi1 = psi1, psi; chi0, chi1 = chi1, chi
    for i in range(na):
        S[i] += abs(s1[i]) ** 2 + abs(s2[i]) ** 2
    return q



def cie(lam):                                        # Wyman, Sloan and Shirley 2013, multi-lobe fit, nanometres
    g = lambda x, a, m, s1, s2: a * np.exp(-.5 * ((x - m) / np.where(x < m, s1, s2)) ** 2)
    X = g(lam, 1.056, 599.8, 37.9, 31.0) + g(lam, .362, 442.0, 16.0, 26.7) + g(lam, -.065, 501.1, 20.4, 26.2)
    Y = g(lam, .821, 568.8, 46.9, 40.5) + g(lam, .286, 530.9, 16.3, 31.1)
    Z = g(lam, 1.217, 437.0, 11.8, 36.0) + g(lam, .681, 459.0, 26.0, 13.8)
    return np.stack([X, Y, Z], 1)


def main():
    nb.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    t0 = time.time()
    lam = np.linspace(400, 700, 41)
    mu = np.cos(np.radians(np.linspace(0, 180, NA)))
    res = {}
    for name, r0, sig in (("spray", 170.0, .42), ("mist", 45.0, .40)):       # median drop radius in micrometres, log-normal width
        rad = r0 * np.exp(np.linspace(-1.8, 1.8, 48) * sig)
        w = np.exp(-.5 * (np.log(rad / r0) / sig) ** 2)
        T = np.zeros((lam.size, NA))
        for l in range(lam.size):                    # one wavelength per call keeps the row sums free of races
            T[l] = sum_row(lam[l] / 1000, index_of_water(lam[l] / 1000), rad, w, mu)
        th = np.radians(np.linspace(0, 180, NA))
        T /= (np.trapezoid(T * np.sin(th), th, axis=1) * 2 * np.pi)[:, None]   # integrates to 1 over the sphere
        # Blur by the sun's disc (0.53 degrees across).
        k = np.sqrt(np.maximum(0, 1 - (np.arange(-3, 4) * .1 / .267) ** 2)); k /= k.sum()
        P = np.pad(T, ((0, 0), (3, 3)), mode="reflect"); T = np.stack([np.convolve(p, k, "valid") for p in P])
        c = cie(lam); wht = c.sum(0)
        XYZ = (T.T @ c) / wht                        # flat sunlight maps to X = Y = Z = P
        M = np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]])
        W = M @ np.ones(3)
        rgb = (XYZ @ M.T) / W                        # white in, white out
        res[name] = rgb
        y = XYZ[:, 1]; deg = np.linspace(0, 180, NA)
        m1 = (deg > 135) & (deg < 145); m2 = (deg > 120) & (deg < 132)
        print(name, f"primary bow peak at {180 - deg[m1][y[m1].argmax()]:.1f} deg from the antisolar point, secondary at {180 - deg[m2][y[m2].argmax()]:.1f};",
              "phase at 5/20/60/100/133/138.5/150/175 deg:", " ".join(f"{np.interp(a, deg, y):.4f}" for a in (5, 20, 60, 100, 133, 138.5, 150, 175)), f"{time.time() - t0:.0f} s", flush=True)
    np.save(sys.argv[1], np.stack([res["spray"], res["mist"]]).astype(np.float32))


@njit(parallel=True, cache=True)
def sum_row(lam, m, radii, wr, mu):
    rows = np.zeros((radii.size, mu.size))
    for r in prange(radii.size):
        S = np.zeros(mu.size)
        mie(2 * np.pi * radii[r] / lam, m, mu, S)
        rows[r] = S * wr[r] * lam ** 2
    out = np.zeros(mu.size)
    for r in range(radii.size):
        out += rows[r]
    return out


main()
