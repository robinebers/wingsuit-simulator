"""Shape look-dev: grows one conifer and writes a sheet. usage: try_conifer.py out.png spruce|larch H R base seed"""
import os
import sys
sys.dont_write_bytecode = True
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '3')
import numpy as np
import conifer
import mesh as M
import look

out, kind = sys.argv[1], sys.argv[2]
H, R, base = (float(x) for x in sys.argv[3:6])
seed = int(sys.argv[6])
t0 = time.time()
p = getattr(conifer, kind)(H, R, base)
sk = conifer.grow(p, seed)
t1 = time.time()
vol = M.crown_volume(sk)
m = M.hero(sk, p, vol)
t2 = time.time()
l = np.linalg.norm(sk[11] - sk[10], axis=1)
print(f'{kind} primaries {len(sk[1])} branchlets {len(sk[6])} shoots {len(sk[10])} shoot area {float((l * sk[12])[sk[15] == 0].sum()) * .6:.0f} m2 tris {len(m["T"])} grow {t1 - t0:.1f}s mesh {t2 - t1:.1f}s')
alb = M.albedo(m, kind)
ims = []
for az, el in ((30, 4), (120, 32), (200, 84)):
    c, a = look.render(m, alb, az, el, H, 32, 3)
    ims.append(c)
    print(az, el, 'coverage', round(float(a.mean()), 3))
look.save(out, ims)
np.savez(out[:-4] + '.npz', P=m['P'], T=m['T'], RGB=alb, K=m['K'], N=m['N'], A=m['A'], Y=m['Y'], BENT=m['BENT'], TS=vol.transmit(m['P'], look.sun_dir(215, 38)))
print('total', round(time.time() - t0, 1))
