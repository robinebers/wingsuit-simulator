"""Compares a picture from tools/shot (camera above -3500, -500 looking down, 1 km wide) with the survey photo of the same place.
usage: aerial.py photo_overview.jpg render.png"""
import sys
import numpy as np
from PIL import Image
lin = lambda a: np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
BOX = {'loose stand': (180, 520, 480, 740), 'dense stand': (330, 1000, 700, 1060), 'meadow': (610, 480, 760, 640)}
for name, f in (('photo ', sys.argv[1]), ('render', sys.argv[2])):
    im = Image.open(f).convert('RGB')
    a = lin(np.asarray(im, float) / 255)
    k = im.width / 1250
    v = {}
    for b, q in BOX.items():
        x0, y0, x1, y1 = (int(i * k) for i in q)
        c = a[y0:y1, x0:x1].reshape(-1, 3)
        l = c @ [.2126, .7152, .0722]
        v[b] = (l.mean(), np.percentile(l, [10, 50, 90]), c.mean(0) / c.mean(0)[1])
    m = v['meadow'][0]
    print(name, ' | '.join(f'{b} {x[0] / m:.2f} of meadow, 10/50/90 % {np.round(x[1] / m, 2)}, rgb {np.round(x[2], 2)}' for b, x in v.items() if b != 'meadow'))
