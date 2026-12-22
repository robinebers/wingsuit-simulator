"""Lighting layers of one epoch on the L0 height grid (1 m, 8192x8192).

usage: python -I prep_l0.py <imagery_dir> <shared_dir> <A|B|C>
The 1 m surface model is framed with the 2 m L1 surface so that far ridges cast their shadows into the corridor.
Trees lean in the photo, so inside forest only the shadow of the bare terrain and the slope of the canopy as a whole count.
Writes <imagery_dir>/l0/<epoch>_vis.npy, _nl.npy (smoothed ground), _seam.npy: u8, same meaning as in prep_l1.py.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import numba
sys.path.insert(0, str(Path(__file__).resolve().parent))
numba.set_num_threads(int(os.environ.get("NT", "2")))
import cv2  # noqa: E402
import relief as R  # noqa: E402

cv2.setNumThreads(2)
OX, OZ = (8192 - 4608) // 2, (8192 - 4096) // 2       # L0 origin inside L1, in 2 m cells
M = 1024                                               # frame width in 2 m cells


def framed(l0, l1):
    """L0 at 1 m inside a 2 km frame of upsampled L1."""
    r0, c0 = OZ - M, OX - M; r1, c1 = OZ + 4096 + M, OX + 4096 + M
    a = np.asarray(l1[r0:r1, c0:c1])
    a = cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    a[2 * M:2 * M + 8192, 2 * M:2 * M + 8192] = l0
    return a


def u8(a):
    return np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)


def main():
    src, shared, ep = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out = src / "l0"; out.mkdir(exist_ok=True); t0 = time.time()
    lab = np.load(src / "l1" / f"{ep}_sun.npy", mmap_mode="r")[OZ:OZ + 4096, OX:OX + 4096]
    seam = np.load(src / "l1" / f"{ep}_seam.npy", mmap_mode="r")[OZ:OZ + 4096, OX:OX + 4096]
    lab = np.repeat(np.repeat(lab, 2, 0), 2, 1)
    suns = {int(k): v for k, v in json.loads((src / "l1" / f"suns_{ep}.json").read_text()).items()}
    dsm = framed(np.load(shared / "dsm_L0_1m.npy", mmap_mode="r"), np.load(shared / "dsm_L1_2m.npy", mmap_mode="r"))
    rel = R.Relief(dsm, 1.0)
    dtm = np.load(shared / "dtm_L0_1m.npy")
    relt = R.Relief(framed(dtm, np.load(shared / "dtm_L1_2m.npy", mmap_mode="r")), 1.0)
    n = R.normals(cv2.GaussianBlur(dtm, (0, 0), 1.8), 1.0)
    ds0 = np.load(shared / "dsm_L0_1m.npy"); f = R.forest_mask(ds0 - dtm, 1.0)
    n = n * (1 - f[..., None]) + R.normals(cv2.GaussianBlur(ds0, (0, 0), 9), 1.0) * f[..., None]
    vis = np.zeros(lab.shape, np.uint8); nl = np.zeros(lab.shape, np.uint8)
    for k, (az, el) in suns.items():
        m = lab == k
        if not m.any():
            continue
        r = np.flatnonzero(m.any(1)); a, b = int(r[0]), int(r[-1]) + 1
        w = (2 * M + a, 2 * M, b - a, 8192)
        v = rel.sun(az, el, blur=1.5, win=w) * (1 - f[a:b]) + relt.sun(az, el, blur=1.5, win=w) * f[a:b]
        vis[a:b][m[a:b]] = u8(v)[m[a:b]]
        nl[a:b][m[a:b]] = u8(R.ndotl(n[a:b], R.sun_vec(az, el)))[m[a:b]]
    np.save(out / f"{ep}_vis.npy", vis); np.save(out / f"{ep}_nl.npy", nl)
    np.save(out / f"{ep}_seam.npy", np.repeat(np.repeat(seam, 2, 0), 2, 1))
    print(ep, round(time.time() - t0, 1), "s")


main()
