"""Builds all variants (or the named ones) with a few worker processes. usage: build_all.py <build_dir> [names...]"""
import os
import subprocess
import sys
import time
sys.dont_write_bytecode = True
os.nice(10)  # many people share this machine
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
# slow ones first, so that nothing big starts last
ORDER = ['maple', 'beech', 'larch_a', 'spruce_a', 'spruce_b', 'larch_b', 'spruce_c', 'ash', 'spruce_d', 'alder', 'mugo']


def one(name):
    env = dict(os.environ, NUMBA_NUM_THREADS='1')
    r = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'build.py'), name, os.path.join(out, 'var'), os.path.join(out, 'prev', name + '.png')],
                       env=env, capture_output=True, text=True)
    open(os.path.join(out, name + '.log'), 'w').write(r.stdout + r.stderr)
    print(('ok     ' if r.returncode == 0 else 'FAILED ') + name, (r.stdout + r.stderr).strip().split('\n')[0 if r.returncode == 0 else -1], flush=True)
    return r.returncode


if __name__ == '__main__':
    out = sys.argv[1]
    names = sys.argv[2:] or ORDER
    os.makedirs(os.path.join(out, 'prev'), exist_ok=True)
    t = time.time()
    with ThreadPoolExecutor(3) as ex:
        codes = list(ex.map(one, names))
    print(f'{len(names) - sum(map(bool, codes))} of {len(names)} built in {time.time() - t:.0f} s')
    sys.exit(any(codes))
