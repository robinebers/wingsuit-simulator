"""Packs the simulated clumps and the Mie table into the two files the renderer loads.

comets.bin.gz  r8, 48 layers (8 clumps x 6 ages) of 128 x 512 texels = 6 x 24 m, all 8 mips, mip by mip. Row 0 is 1.5 m below
               the head. value = sqrt(optical depth / 12) for a clump of 10 kg.
phase.bin      f32 rgb, 1801 scattering angles (0..180 deg) x 2 drop sizes (spray, fine mist), per steradian, white = 1/(4 pi) mean
usage: python -I comet_atlas.py <comets_dir> <phase.npy> <out_dir>
"""
import gzip, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

src, phase, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
AREA = (6 / 128) * (24 / 512)
layers = []
for f in sorted(src.glob("comet_*.npz"))[:8]:
    z = np.load(f)
    for k in range(6):
        a = z["img"][k] / z["total"] * 10 / AREA                 # kg/m2 for a 10 kg clump
        a = gaussian_filter(a, .5 + .17 * k)                     # hides the grain of the finite number of drops
        edge = np.minimum(1, np.minimum(np.arange(128), np.arange(128)[::-1]) / 9.)      # never cut hard at the tile border
        top = np.minimum(1, np.arange(512)[::-1] / 60.)
        layers.append(a * .6 * edge[None] * top[:, None])        # optical depth of 2.5 mm drops
A = np.array(layers, np.float32)
assert A.shape == (48, 512, 128), A.shape
blob = []
m = A
for lv in range(8):
    blob.append(np.round(np.sqrt(np.clip(m / 12, 0, 1)) * 255).astype(np.uint8).tobytes())
    if lv < 7:
        m = m.reshape(48, m.shape[1] // 2, 2, m.shape[2] // 2, 2).mean((2, 4))
data = b"".join(blob)
with gzip.GzipFile(out / "comets.bin.gz", "wb", 9, mtime=0) as g:
    g.write(data)
ph = np.load(phase)
ph.astype("<f4").tofile(out / "phase.bin")
print("comets", len(data), "->", (out / "comets.bin.gz").stat().st_size, "bytes; clipped texels", f"{(A > 12).mean():.4%}", "max depth", A.max(axis=(1, 2)).reshape(8, 6).round(1)[0], "phase", ph.shape)
