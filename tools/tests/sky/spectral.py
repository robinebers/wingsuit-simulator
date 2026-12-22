"""Spectral clear-sky reference (41 wavelengths) used to fit and check the RGB atmosphere of src/render/sky.

usage: python -I spectral.py fit            effective linear-sRGB coefficients
       python -I spectral.py table out.json sun illuminance and sky luminance for the checks in physics.mjs

Solar spectrum: ASTM G-173 (as tabulated in E. Bruneton's precomputed atmospheric scattering, BSD licence), ozone cross
sections: Bremen Serdyuchenko-Gorshelev data from the same source. Colour matching functions: CIE 1931 2 degrees.
"""
import json, sys
import numpy as np
import numba as nb
from scipy.optimize import least_squares

LAM = np.arange(360, 831, 10).astype(float)
E0 = np.array([1.11776, 1.14259, 1.01249, 1.14716, 1.72765, 1.73054, 1.6887, 1.61253, 1.91198, 2.03474, 2.02042, 2.02212, 1.93377, 1.95809,
  1.91686, 1.8298, 1.8685, 1.8931, 1.85149, 1.8504, 1.8341, 1.8345, 1.8147, 1.78158, 1.7533, 1.6965, 1.68194, 1.64654, 1.6048, 1.52143, 1.55622,
  1.5113, 1.474, 1.4482, 1.41018, 1.36775, 1.34188, 1.31429, 1.28303, 1.26758, 1.2367, 1.2082, 1.18737, 1.14683, 1.12362, 1.1058, 1.07124, 1.04992])
O3 = np.array([1.18e-27, 2.182e-28, 2.818e-28, 6.636e-28, 1.527e-27, 2.763e-27, 5.52e-27, 8.451e-27, 1.582e-26, 2.316e-26, 3.669e-26, 4.924e-26,
  7.752e-26, 9.016e-26, 1.48e-25, 1.602e-25, 2.139e-25, 2.755e-25, 3.091e-25, 3.5e-25, 4.266e-25, 4.672e-25, 4.398e-25, 4.701e-25, 5.019e-25,
  4.305e-25, 3.74e-25, 3.215e-25, 2.662e-25, 2.238e-25, 1.852e-25, 1.473e-25, 1.209e-25, 9.423e-26, 7.455e-26, 6.566e-26, 5.105e-26, 4.15e-26,
  4.228e-26, 3.237e-26, 2.451e-26, 2.801e-26, 2.534e-26, 1.624e-26, 1.465e-26, 2.078e-26, 1.383e-26, 7.105e-27])

RG, RT = 6360.0, 6460.0
HR, HM = 8.0, 1.35                       # km
OZONE_DU = 320.0
# Clean alpine summer air: aerosol optical depth 0.085 at sea level, 0.045 at 850 m, 0.004 above 4,000 m, plus the free troposphere.
AOD, ANGSTROM, SSA, G = 0.085, 1.3, 0.94, 0.74
BR = 1.24062e-3 * (LAM / 1000) ** -4     # 1/km at sea level
BM = AOD / HM * (LAM / 550) ** -ANGSTROM # extinction, 1/km
BO = O3 * (OZONE_DU * 2.687e20 / 15000.0) * 1000.0  # peak of a tent 10 .. 25 .. 40 km, 1/km
GROUND = 0.2

def cmf():
    import warnings; warnings.filterwarnings('ignore')
    import colour
    c = colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(colour.SpectralShape(360, 830, 1))
    # Average the 1 nm functions over each 10 nm bin.
    v = np.asarray(c.values); out = np.zeros((len(LAM), 3))
    for i, l in enumerate(LAM):
        lo, hi = max(0, int(l - 5 - 360)), min(len(v), int(l + 5 - 360) + 1)
        out[i] = v[lo:hi].mean(0)
    return out

XYZ2RGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])
W = 683.002 * 10 * cmf() / 1000.0        # spectral (W/m2/nm) to kilo-photometric XYZ
def to_rgb(s): return s @ W @ XYZ2RGB.T
def lum(s): return s @ W[:, 1]

@nb.njit(cache=False, fastmath=True)
def dens(h):
    h = max(h, 0.0)
    return np.exp(-h / 8.0), np.exp(-h / 1.35), max(0.0, 1.0 - abs(h - 25.0) / 15.0)

@nb.njit(fastmath=True)
def columns(r, mu, n):
    """Slant columns (km of sea-level density) to the top, or infinity when the ground is hit."""
    if mu < 0 and r * r * (mu * mu - 1) + 6360.0 ** 2 >= 0: return 1e9, 1e9, 1e9
    d = -r * mu + np.sqrt(max(0.0, r * r * (mu * mu - 1) + 6460.0 ** 2))
    a = b = c = 0.0
    for i in range(n):
        u0, u1 = i / n, (i + 1) / n
        t0, t1 = d * u0 * u0, d * u1 * u1
        t = 0.5 * (t0 + t1)
        h = np.sqrt(r * r + t * t + 2 * r * mu * t) - 6360.0
        x, y, z = dens(h)
        a += x * (t1 - t0); b += y * (t1 - t0); c += z * (t1 - t0)
    return a, b, c

def trans(h, mu, n=200):
    a, b, c = columns(RG + h, mu, n)
    return np.exp(-(BR * a + BM * b + BO * c))

def phase_r(c): return 3 / (16 * np.pi) * (1 + c * c)
def phase_m(c, g=G):
    # Two lobes: accumulation mode plus a little coarse dust that makes the aureole around the sun.
    hg = lambda q: (1 - q * q) / (4 * np.pi * (1 + q * q - 2 * q * c) ** 1.5)
    return 0.94 * hg(g - 0.06) + 0.06 * hg(0.93)

def ms_table(nh=24, nm=24, dirs=64, steps=24):
    """Hillaire's isotropic multiple scattering transfer, per wavelength."""
    hs = 100.0 * (np.linspace(0, 1, nh)) ** 2; mus = np.linspace(-0.2, 1, nm)
    T = {}
    Hq = 100.0 * np.linspace(0, 1, 40) ** 2; Mq = np.linspace(-0.25, 1, 60)
    tab = np.array([[trans(h, m, 60) for m in Mq] for h in Hq])
    def Tq(h, m):
        i = np.sqrt(np.clip(h, 0, 100) / 100) * 39; j = (np.clip(m, -0.25, 1) + 0.25) / 1.25 * 59
        i0 = np.minimum(i.astype(int), 38); j0 = np.minimum(j.astype(int), 58); a = (i - i0)[:, None]; b = (j - j0)[:, None]
        return (tab[i0, j0] * (1 - a) + tab[i0 + 1, j0] * a) * (1 - b) + (tab[i0, j0 + 1] * (1 - a) + tab[i0 + 1, j0 + 1] * a) * b
    k = np.arange(dirs) + 0.5
    ct = 1 - 2 * k / dirs; ph = np.pi * (1 + 5 ** 0.5) * k; st = np.sqrt(1 - ct ** 2)
    D = np.stack([st * np.cos(ph), ct, st * np.sin(ph)], 1)
    out = np.zeros((nh, nm, len(LAM)))
    for ih, h in enumerate(hs):
        r = RG + max(h, 1e-3)
        for im, ms in enumerate(mus):
            s = np.array([np.sqrt(1 - ms * ms), ms, 0.0])
            L = np.zeros((dirs, len(LAM))); F = np.zeros((dirs, len(LAM)))
            mu = D[:, 1]
            hit = (mu < 0) & (r * r * (mu * mu - 1) + RG ** 2 >= 0)
            dist = np.where(hit, -r * mu - np.sqrt(np.maximum(0, r * r * (mu * mu - 1) + RG ** 2)), -r * mu + np.sqrt(np.maximum(0, r * r * (mu * mu - 1) + RT ** 2)))
            tp = np.ones((dirs, len(LAM)))
            for i in range(steps):
                t = dist * ((i + 0.5) / steps) ; dt = dist / steps
                pos = np.stack([D[:, 0] * t, r + D[:, 1] * t, D[:, 2] * t], 1); rr = np.linalg.norm(pos, axis=1); hh = rr - RG
                dr, dm = np.exp(-np.maximum(hh, 0) / HR), np.exp(-np.maximum(hh, 0) / HM); do = np.maximum(0, 1 - np.abs(hh - 25) / 15)
                sca = BR * dr[:, None] + BM * SSA * dm[:, None]; ext = BR * dr[:, None] + BM * dm[:, None] + BO * do[:, None]
                seg = np.exp(-ext * dt[:, None]); wgt = np.where(ext > 1e-12, (1 - seg) / np.maximum(ext, 1e-12), dt[:, None])
                mus_l = (pos @ s) / rr
                L += tp * sca * Tq(hh, mus_l) / (4 * np.pi) * wgt
                F += tp * sca * wgt
                tp *= seg
            mug = np.where(hit, 1, 0)
            pos = np.stack([D[:, 0] * dist, r + D[:, 1] * dist, D[:, 2] * dist], 1); rr = np.linalg.norm(pos, axis=1)
            mg = (pos @ s) / rr
            L += (mug * np.maximum(mg, 0))[:, None] * tp * Tq(np.zeros(dirs), mg) * GROUND / np.pi
            out[ih, im] = L.mean(0) / (1 - F.mean(0))
    def q(h, m):
        i = np.sqrt(np.clip(h, 0, 100) / 100) * (nh - 1); j = (np.clip(m, -0.2, 1) + 0.2) / 1.2 * (nm - 1)
        i0 = min(int(i), nh - 2); j0 = min(int(j), nm - 2); a = i - i0; b = j - j0
        return (out[i0, j0] * (1 - a) + out[i0 + 1, j0] * a) * (1 - b) + (out[i0, j0 + 1] * (1 - a) + out[i0 + 1, j0 + 1] * a) * b
    return q

def sky(h, vz, az, sunel, MS, steps=120):
    """Spectral radiance (W/m2/nm/sr) for a view elevation vz and azimuth from the sun az, degrees."""
    v = np.radians(vz); a = np.radians(az); e = np.radians(sunel)
    d = np.array([np.cos(v) * np.cos(a), np.sin(v), np.cos(v) * np.sin(a)]); s = np.array([np.cos(e), np.sin(e), 0.0])
    r = RG + h; mu = d[1]
    dist = -r * mu + np.sqrt(r * r * (mu * mu - 1) + RT ** 2)
    c = d @ s; pr, pm = phase_r(c), phase_m(c)
    L = np.zeros(len(LAM)); tp = np.ones(len(LAM)); t0 = 0.0
    for i in range(steps):
        t1 = dist * ((i + 1) / steps) ** 2; t = 0.5 * (t0 + t1); dt = t1 - t0; t0 = t1
        p = np.array([d[0] * t, r + d[1] * t, d[2] * t]); rr = np.linalg.norm(p); hh = rr - RG
        dr, dm, do = np.exp(-hh / HR), np.exp(-hh / HM), max(0, 1 - abs(hh - 25) / 15)
        ext = BR * dr + BM * dm + BO * do; seg = np.exp(-ext * dt); w = (1 - seg) / ext
        ms = (p @ s) / rr
        L += tp * w * ((BR * dr * pr + BM * SSA * dm * pm) * trans(hh, ms, 60) + (BR * dr + BM * SSA * dm) * MS(hh, ms))
        tp *= seg
    return L * E0

def fit():
    rgb0 = to_rgb(E0)
    print('top of atmosphere, klux: RGB', rgb0.round(1), 'luminance', round(float(lum(E0)), 1))
    print('engine uses 128, 122, 114, ratio', (np.array([128, 122, 114]) / rgb0).round(3))
    # Scattering at zero optical depth: colour of the scattered light itself.
    eff = lambda b: to_rgb(E0 * b) / rgb0
    print('Rayleigh scattering seen by sRGB', (eff(BR) / 1000).round(8), ' aerosol', (eff(BM) / 1000).round(8), ' ozone', (eff(BO) / 1000).round(8))
    # Extinction: best exponential per channel over the air masses the game uses.
    rows = []
    for h in (0.8, 2.0, 4.1):
        for el in (4, 6, 10, 15, 25, 36, 60, 90):
            a, b, c = columns(RG + h, np.sin(np.radians(el)), 300)
            rows.append((a, b, c, to_rgb(E0 * np.exp(-(BR * a + BM * b + BO * c)))))
    X = np.array([r[:3] for r in rows]); Y = np.array([r[3] for r in rows])
    res = {}
    for k, n in enumerate('RGB'):
        f = lambda p: (rgb0[k] * np.exp(-X @ np.abs(p)) - Y[:, k]) / (Y[:, k] + 2.0)
        s = least_squares(f, [eff(BR)[k], eff(BM)[k], max(eff(BO)[k], 1e-5)], x_scale=[1e-2, 1e-2, 1e-3])
        res[n] = np.abs(s.x)
        print(n, 'extinction per m: rayleigh %.4e aerosol %.4e ozone %.4e' % tuple(np.abs(s.x) / 1000), ' rms rel err %.3f max %.3f' % (np.sqrt(np.mean(s.fun ** 2)), np.max(np.abs(s.fun))))
    print('monochromatic 680/550/440:', [round(float(1.24062e-6 * (l / 1000) ** -4), 8) for l in (680, 550, 440)])

def table(out):
    MS = ms_table()
    t = {'sun': [], 'sky': []}
    for h in (0.85, 4.1):
        for el in (5, 15, 36, 60):
            s = E0 * trans(h, np.sin(np.radians(el)), 400)
            t['sun'].append({'h': h * 1000, 'el': el, 'rgb': to_rgb(s).round(3).tolist(), 'klux': round(float(lum(s)), 2)})
            # Luminance towards the zenith, 45 degrees up at 90 degrees from the sun, and near the horizon opposite and beside the sun.
            for vz, az in ((90, 0), (45, 90), (45, 180), (10, 90), (10, 180), (3, 90), (3, 180), (20, 0)):
                L = sky(h, vz, az, el, MS)
                t['sky'].append({'h': h * 1000, 'el': el, 'view': vz, 'az': az, 'rgb': to_rgb(L).round(4).tolist(), 'kcd': round(float(lum(L)), 3)})
            # Diffuse horizontal illuminance.
            tot = np.zeros(len(LAM)); nz, na = 8, 8
            for i in range(nz):
                mu = (i + 0.5) / nz
                for j in range(na): tot += sky(h, np.degrees(np.arcsin(mu)), (j + 0.5) / na * 180, el, MS, 50) * mu * 2 * np.pi / (nz * na)
            t['sun'][-1]['diffuse_rgb'] = to_rgb(tot).round(3).tolist(); t['sun'][-1]['diffuse_klux'] = round(float(lum(tot)), 2)
            print(t['sun'][-1])
    json.dump(t, open(out, 'w'), indent=1)
    for r in t['sky']: print(r)

if __name__ == '__main__':
    if sys.argv[1] == 'fit': fit()
    else: table(sys.argv[2])
