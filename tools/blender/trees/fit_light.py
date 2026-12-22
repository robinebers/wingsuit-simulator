"""Checks the analytic light model against path traced references on 8x8 pixel blocks.
usage: fit_light.py mesh.npz sun_az sun_el  ref.npy:az:el ..."""
import os
import sys
sys.dont_write_bytecode = True
import math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '3')
import numpy as np
import look
from core import raster_views, resolve, view_basis, Volume
import mesh as M
d = np.load(sys.argv[1])
m = {k: d[k] for k in d.files}
sun = look.sun_dir(float(sys.argv[2]), float(sys.argv[3]))
P, T = m['P'], m['T']
H = float(P[:, 1].max())
tv = m['TS'] if 'TS' in m else None
for spec in sys.argv[4:]:
    f, az, el = spec.split(':')
    ref = np.load(f)
    R = view_basis(math.radians(float(az)), math.radians(float(el)))
    c = np.array([0, H * .5, 0], np.float32)
    q = (P - c) @ R.T
    hx, hy = float(np.abs(q[:, 0]).max()) * 1.04, float(np.abs(q[:, 1]).max()) * 1.03
    h, w = ref.shape[:2]
    ss = 3
    ids, b1, b2, _ = raster_views(P, T, R[None], c, np.array([[hx, hy]], np.float32), w * ss, h * ss)
    cols = [m['RGB'], m['N'], m['A'][:, None], m['Y'][:, None], m['K'][:, None].astype(np.float32)] + ([tv[:, None]] if tv is not None else [])
    at = resolve(ids, b1, b2, T, np.concatenate(cols, 1).astype(np.float32))[0]
    N = M.unit(at[..., 3:6])
    cov = (ids[0] >= 0)

    def block(x, k):
        x = x[:h // 8 * 8 * k, :w // 8 * 8 * k]
        return x.reshape(h // 8, 8 * k, w // 8, 8 * k, *x.shape[2:]).mean((1, 3))
    a_ref = block(ref[..., 3], 1)
    r = block(ref[..., :3], 1)
    use = a_ref > 0.6
    out = []
    todo = [('cone w=%.2f' % ww, None, ww) for ww in (0.35, 0.55, 0.8)] + ([('raymarch', at[..., 9], 0)] if tv is not None else [])
    for name, vis, ww in todo:
        col = look.shade_pixels(at[..., :3], N, at[..., 6], at[..., 7], at[..., 8], R[2], sun, vis, ww or .5) * cov[..., None]
        b = block(col, ss)
        x, y = b[use][:, 1], r[use][:, 1]
        print(f'{f.split("/")[-1]:14s} {name:12s} mean mine {x.mean():.4f} ref {y.mean():.4f} ratio {x.mean() / y.mean():.2f}  corr {np.corrcoef(x, y)[0, 1]:.3f}  sd mine {x.std():.4f} ref {y.std():.4f}')
