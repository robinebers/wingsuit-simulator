"""Puts look.py shading next to a Cycles reference. usage: compare_ref.py mesh.npz ref.npy az el out.png [exposure]"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '3')
import numpy as np
import look
d = np.load(sys.argv[1])
ref = np.load(sys.argv[2])
az, el = float(sys.argv[3]), float(sys.argv[4])
m = {k: d[k] for k in d.files}
H = float(m['P'][:, 1].max())
c, a = look.render(m, m['RGB'], az, el, H, 32, 3)
bg = np.array([.20, .27, .38])
rc = ref[..., :3] + bg * (1 - ref[..., 3:4])
ex = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
look.save(sys.argv[5], [c * ex, rc * ex])


def stats(col, al, name):
    fg = (col - bg * (1 - al[..., None]))
    s = al.sum()
    h = al.shape[0]
    print(name, 'mean', np.round(fg.sum((0, 1)) / s, 4), 'thirds', [np.round(fg[i * h // 3:(i + 1) * h // 3, :, 1].sum() / al[i * h // 3:(i + 1) * h // 3].sum(), 4) for i in range(3)])
    full = al > 0.95
    g = col[full][:, 1]
    print('   percentiles g', np.round(np.percentile(g, [5, 25, 50, 75, 95]), 4))


stats(c, a, 'mine')
stats(rc, ref[..., 3], 'ref ')
