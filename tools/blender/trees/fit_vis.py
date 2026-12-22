"""Which compact encoding of crown self shadowing predicts the path traced picture best?
usage: fit_vis.py mesh.npz sun_az sun_el ref.npy:az:el ..."""
import os
import sys
sys.dont_write_bytecode = True
import math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '3')
import numpy as np
import look
from core import raster_views, resolve, view_basis
import mesh as M
d = np.load(sys.argv[1])
m = {k: d[k] for k in d.files}
sun = look.sun_dir(float(sys.argv[2]), float(sys.argv[3]))
P, T = m['P'], m['T']
H = float(P[:, 1].max())
fol = m['K'] == 0
B, S, ao, TS = m['BENT'], M.unit(m['BENT']), m['A'], m['TS']

# crown outline measured from the foliage itself
yb = np.linspace(0, H, 17)
r = np.hypot(P[:, 0], P[:, 2])
prof = np.array([np.percentile(r[fol & (P[:, 1] > a) & (P[:, 1] <= b)], 92) if (fol & (P[:, 1] > a) & (P[:, 1] <= b)).sum() > 50 else 0 for a, b in zip(yb[:-1], yb[1:])])


def path(p, s, n=6):
    """Distance through the outline towards the sun, sampled at n growing steps."""
    out = np.zeros(len(p))
    t0 = 0.0
    for i in range(n):
        t1 = 0.35 * 1.75 ** i
        q = p + s * (t0 + t1) * .5
        rr = np.hypot(q[:, 0], q[:, 2])
        e = np.interp(q[:, 1], (yb[1:] + yb[:-1]) / 2, prof, right=0)
        out += (t1 - t0) * np.clip((e - rr) / 0.35 + 0.5, 0, 1)
        t0 = t1
    return out


L = path(P, sun)
best = min(((np.abs(np.exp(-k * L[fol]) - TS[fol]).mean(), k) for k in np.linspace(.3, 3, 28)))
print('outline extinction', best)
cand = {
    'raymarch': TS,
    'cone mixed N': look.sun_open((m['N'] * sun).sum(1), ao),
    'cone soft N': look.sun_open((S * sun).sum(1), ao),
    'sh L1': np.clip(ao + 3 * (B * sun).sum(1), 0, 1),
    'sh L1 exp': np.exp(-np.clip(-np.log(np.clip(ao + 2.2 * (B * sun).sum(1), 1e-3, 1)), 0, 9)),
    'outline': np.exp(-best[1] * L),
    'outline*cone': np.sqrt(np.exp(-best[1] * L) * look.sun_open((S * sun).sum(1), ao, .8)),
}
for k, v in cand.items():
    print(f'{k:14s} vertex corr {np.corrcoef(v[fol], TS[fol])[0, 1]:.3f} mean {v[fol].mean():.3f} (truth {TS[fol].mean():.3f})')
rows = {k: [] for k in cand}
for spec in sys.argv[4:]:
    f, az, el = spec.split(':')
    ref = np.load(f)
    R = view_basis(math.radians(float(az)), math.radians(float(el)))
    c = np.array([0, H * .5, 0], np.float32)
    q = (P - c) @ R.T
    hx, hy = float(np.abs(q[:, 0]).max()) * 1.04, float(np.abs(q[:, 1]).max()) * 1.03
    h, w = ref.shape[:2]
    ids, b1, b2, _ = raster_views(P, T, R[None], c, np.array([[hx, hy]], np.float32), w * 2, h * 2)
    keys = list(cand)
    A = np.concatenate([m['RGB'], m['N'], ao[:, None], m['Y'][:, None], m['K'][:, None].astype(np.float32)] + [cand[k][:, None] for k in keys], 1).astype(np.float32)
    at = resolve(ids, b1, b2, T, A)[0]
    cov = ids[0] >= 0

    def block(x, k):
        x = x[:h // 8 * 8 * k, :w // 8 * 8 * k]
        return x.reshape(h // 8, 8 * k, w // 8, 8 * k, *x.shape[2:]).mean((1, 3))
    use = block(ref[..., 3], 1) > 0.6
    y = block(ref[..., :3], 1)[use][:, 1]
    N = M.unit(at[..., 3:6])
    for i, k in enumerate(keys):
        col = look.shade_pixels(at[..., :3], N, at[..., 6], at[..., 7], at[..., 8], R[2], sun, at[..., 9 + i]) * cov[..., None]
        x = block(col, 2)[use][:, 1]
        rows[k].append((x.mean() / y.mean(), np.corrcoef(x, y)[0, 1]))
print('%-14s' % 'view', *[s.split('/')[-1].split('.')[0] for s in sys.argv[4:]])
for k, v in rows.items():
    print(f'{k:14s}', '  '.join(f'{a:.2f}/{b:.2f}' for a, b in v))
