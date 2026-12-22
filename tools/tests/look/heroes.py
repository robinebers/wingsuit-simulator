"""Renders the hero shots with tools/shot/shot.mjs and puts them next to their reference photographs.

  python -I heroes.py <project P> <scratch S> <out dir> [--only 1,7] [--sheet-only] [-- extra shot.mjs options]
"""
import json
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sheet import font

args = sys.argv[1:]
extra = args[args.index('--') + 1:] if '--' in args else []
args = args[:args.index('--')] if '--' in args else args
P, S, out = args[:3]
only = {int(v) for v in args[args.index('--only') + 1].split(',')} if '--only' in args else None
os.makedirs(out, exist_ok=True)
H = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heroes.json')))['shots']
idx = {}
if os.path.exists(f'{S}/reference/index.json'):
    idx = {e['code']: e for e in json.load(open(f'{S}/reference/index.json'))}
log = open(f'{out}/log.txt', 'a')

for h in H:
    if (only and h['n'] not in only) or '--sheet-only' in args:
        continue
    name = f"{h['n']:02d}-{h['name']}"
    cmd = ['node', 'tools/shot/shot.mjs', '--pos=' + ','.join(str(v) for v in h['pos']), f"--yaw={h['yaw']}", f"--pitch={h['pitch']}", f"--fov={h['fov']}", '--name', name, '--out', out, *extra]
    if h.get('sun'):
        cmd += ['--sun', ','.join(str(v) for v in h['sun'])]
    r = subprocess.run(cmd, cwd=P, capture_output=True, text=True, timeout=300)
    log.write(f'### {name} exit {r.returncode}\n{r.stdout}\n{r.stderr}\n')
    print(name, 'exit', r.returncode, [l for l in r.stderr.splitlines() if l.startswith(('ok', '!!', '--'))][:1], [l[:150] for l in r.stderr.splitlines() if 'ERROR' in l][:3], flush=True)

W = 900
fo = font(20)
for h in H:
    if only and h['n'] not in only:
        continue
    name = f"{h['n']:02d}-{h['name']}"
    f = f'{out}/{name}.png'
    if not os.path.exists(f):
        continue
    cells = [(f, f"{name}   ours")]
    for c in h['refs']:
        if c in idx:
            e = idx[c]
            cells.append((f"{S}/reference/{e['file']}", f"{c}  {e['note'][:80]}"))
    ch = int(W * 0.66)
    cols = 2
    rows = (len(cells) + 1) // 2
    im = Image.new('RGB', (cols * (W + 8), rows * (ch + 34)), (16, 16, 18))
    d = ImageDraw.Draw(im)
    for k, (p, label) in enumerate(cells):
        x, y = (k % cols) * (W + 8), (k // cols) * (ch + 34)
        a = ImageOps.contain(ImageOps.exif_transpose(Image.open(p)).convert('RGB'), (W, ch), Image.LANCZOS)
        im.paste(a, (x, y + 30))
        d.text((x + 4, y + 4), label, fill=(240, 240, 240), font=fo)
    im.save(f'{out}/cmp-{name}.jpg', quality=88)
