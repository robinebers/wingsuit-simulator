"""How much structure a rock wall has at each size, in a photograph and in our frame.

  python -I structure.py <image>:<metres per pixel>:<x0,y0,x1,y1>[:label] ...

Prints the contrast (standard deviation of brightness in stops) of details about 0.7, 1.5, 3, 6, 12 and 25 m large, separately for detail that
varies up the wall (ledges, blocks, bedding) and along it (streaks, joints), and how colour varies: share of blue-grey and of cream pixels.
"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

Image.MAX_IMAGE_PIXELS = None
SIZES = [0.7, 1.5, 3, 6, 12, 25]


def lin(a):
    a = a / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


print(f"{'':30s}" + ' '.join(f'{s:>9g} m' for s in SIZES) + '    blue-grey  cream  hue spread')
for arg in sys.argv[1:]:
    p, mpp, box, *lab = arg.split(':')
    mpp = float(mpp)
    im = Image.open(p).convert('RGB')
    x0, y0, x1, y1 = [float(v) for v in box.split(',')]
    W, H = im.size
    a = np.asarray(im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))).astype(np.float64)
    L = np.log2(lin(a) @ [0.2126, 0.7152, 0.0722] + 0.004)
    out = []
    for s in SIZES:
        sg = s / mpp / 3.2
        if sg < 0.45 or sg * 5 > min(L.shape):
            out.append('    -/-  '); continue
        up = gaussian_filter1d(L, sg, 0) - gaussian_filter1d(L, 2 * sg, 0)      # varies up the wall
        up = gaussian_filter1d(up, sg, 1)
        al = gaussian_filter1d(L, sg, 1) - gaussian_filter1d(L, 2 * sg, 1)      # varies along the wall
        al = gaussian_filter1d(al, sg, 0)
        out.append(f'{up.std():.2f}/{al.std():.2f}')
    b = np.stack([gaussian_filter(a[..., c], 1.5) for c in range(3)], -1)
    d = (b[..., 0] - b[..., 2]) / b.max(-1)
    print(f"{(lab[0] if lab else p.rsplit('/', 1)[-1])[:30]:30s}" + ' '.join(f'{o:>11s}' for o in out) + f"    {(d < 0.0).mean():8.0%} {(d > 0.08).mean():6.0%}   {np.percentile(d, 10):+.2f} .. {np.percentile(d, 90):+.2f}")
