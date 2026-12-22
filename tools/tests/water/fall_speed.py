"""How fast does the pattern in a fall move down? Uses the stills that strip.mjs --views mid --crop 700,0,330,1117 wrote.
Removes everything that stands still (rock, rainbow), then finds the vertical shift between neighbouring frames.
usage: python -I fall_speed.py <dir> <seconds between frames> [metres per pixel, default for the view "mid"]
"""
import sys
import numpy as np
from PIL import Image
d, dt = sys.argv[1], float(sys.argv[2]); mpp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.184
G = []
for i in range(99):
    try: G.append(np.asarray(Image.open(f"{d}/mid_{i}.png").convert("L"), float)[:, 125:240])
    except FileNotFoundError: break
G = np.array(G); G -= G.mean(0)
ok = True
for y0, h in ((40, 220), (260, 220), (480, 220)):
    v = []
    for a, b in zip(G, G[1:]):
        A = a[y0:y0 + h]
        c = [np.corrcoef(A.ravel(), b[y0 + s:y0 + s + h].ravel())[0, 1] for s in range(-10, 45)]
        v.append((int(np.argmax(c)) - 10, max(c)))
    s = float(np.median([x[0] for x in v])); speed = s * mpp / dt
    good = 8 < speed < 32; ok &= good
    print(f"rows {y0:4d}..{y0 + h}: {s:5.1f} px per frame = {speed:5.1f} m/s, correlation {np.median([x[1] for x in v]):.2f} {'ok' if good else 'NOT PLAUSIBLE'}")
sys.exit(0 if ok else 1)
