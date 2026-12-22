"""Measures our own renders with the same yardstick as the photographs (extract.py), because their camera is known exactly.

  python -I render_stats.py <project P> <scratch S> <out dir> [--sun az,el] [--weather sunny] [--only 7,11] [--off trees]

Renders the hero cameras that see terrain in clear air (weather "sunny" has almost no clouds) and prints display colours per survey material,
sun / shade and distance, ready to be compared with docs/LOOK.md.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import Survey, analyse

args = sys.argv[1:]
P, S, out = args[:3]


def opt(k, d=None):
    return args[args.index(k) + 1] if k in args else d


sun = [float(v) for v in opt('--sun', '128,36').split(',')]
only = {int(v) for v in opt('--only').split(',')} if opt('--only') else {1, 2, 3, 7, 8, 9, 10, 11, 12}
os.makedirs(out, exist_ok=True)
H = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heroes.json')))['shots']
sv = Survey(S)
res = {}
for h in H:
    if h['n'] not in only:
        continue
    name = f"{h['n']:02d}-{h['name']}"
    f = f'{out}/{name}.png'
    if '--keep' not in args or not os.path.exists(f):
        cmd = ['node', 'tools/shot/shot.mjs', '--pos=' + ','.join(str(v) for v in h['pos']), f"--yaw={h['yaw']}", f"--pitch={h['pitch']}", f"--fov={h['fov']}", '--name', name, '--out', out,
               '--sun', f'{sun[0]},{sun[1]}', '--query', f"weather={opt('--weather', 'sunny')}"]
        if opt('--off'):
            cmd += ['--off', opt('--off')]
        r = subprocess.run(cmd, cwd=P, capture_output=True, text=True, timeout=300)
        if not os.path.exists(f):
            print(name, 'no picture', r.stderr[-400:]); continue
    img = Image.open(f).convert('RGB')
    W, HH = img.size
    p = {'pos': h['pos'], 'yaw': h['yaw'], 'pitch': h['pitch'], 'roll': 0.0, 'f': HH / 2 / math.tan(math.radians(h['fov'] / 2)) / max(W, HH), 'sun': sun}
    res[name] = analyse(sv, {'id': h['n'], 'title': '     ' + name, 'exif': {}}, p, img)
json.dump(res, open(f'{out}/stats.json', 'w'), indent=0)
