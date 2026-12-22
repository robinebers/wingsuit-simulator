"""Light of the Staubbach against the sunlit wall beside it, in a picture of view hero8 (1728 x 1117).
Photographs: 0.93 in the upper half, 0.69 in the lower half (docs/LOOK.md). usage: python -I wall_ratio.py <png>
"""
import importlib.util, sys
from pathlib import Path
import numpy as np
from PIL import Image
sp = importlib.util.spec_from_file_location("m", Path(__file__).resolve().parents[1] / "look/measure.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
L = m.scene(m.lin(np.asarray(Image.open(sys.argv[1]).convert("RGB")))) @ m.LUM
for name, y0, y1 in (("upper", 180, 560), ("lower", 600, 800)):
    r = []
    for y in range(y0, y1):
        c = 877 + (y - 120) * .021; w = 8 + (y - 120) * .035
        r.append((L[y, int(c - w):int(c + w)].mean(), np.median(np.r_[L[y, int(c - w - 95):int(c - w - 35)], L[y, 1060:1160]])))
    r = np.array(r); print(f"{name}: water / wall = {r[:, 0].mean() / r[:, 1].mean():.2f}")
