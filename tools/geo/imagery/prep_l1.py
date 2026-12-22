"""Lighting layers of one epoch on the L1 grid (2 m, 8192x8192).

usage: python -I prep_l1.py <imagery_dir> <shared_dir> <A|B|C|sky>
Epochs: A = 2018 + 2017, B = 2021 + 2020, C = 2024 + 2023 (the second year fills the high alpine south east).
Writes <imagery_dir>/l1/<epoch>_rgb.npy u8, _vis.npy u8 (visible sun disc), _nl.npy u8 (N.L of the smoothed ground),
_nls.npy u8 (N.L of the surface model), _seam.npy u8 (metres to the nearest strip seam, capped at 255), _sun.npy u8 index,
suns_<epoch>.json; and for "sky": open.npy u8 (sky openness of the surface model), open_t.npy (terrain only).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import numba
sys.path.insert(0, str(Path(__file__).resolve().parent))
numba.set_num_threads(int(os.environ.get("NT", "2")))
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom  # noqa: E402
import relief as R  # noqa: E402

EPOCHS = {"A": ("2018", "2017"), "B": ("2021", "2020"), "C": ("2024", "2023")}


def u8(a):
    return np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)


def up2(a):
    return np.repeat(np.repeat(a, 2, 0), 2, 1)


def main():
    src, shared, ep = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out = src / "l1"; out.mkdir(exist_ok=True)
    t0 = time.time()
    if ep == "sky":
        from fit_sun import half
        for name, f in (("open", "dsm_L1_2m.npy"), ("open_t", "dtm_L1_2m.npy")):
            h = half(np.load(shared / f))
            o = R.openness(R.Relief(h, 4.0), R.normals(h, 4.0), 16, maxd=5000)
            np.save(out / f"{name}.npy", u8(np.clip(zoom(o, 2, order=1), 0, 1)))
            print(name, round(time.time() - t0, 1), "s", flush=True)
        return
    rgb = np.load(src / f"m2_{EPOCHS[ep][0]}.npy"); alt = np.load(src / f"m2_{EPOCHS[ep][1]}.npy", mmap_mode="r")
    hole = rgb.max(2) == 0
    rgb[hole] = alt[hole]
    z = np.load(src / f"labels_{ep}.npz"); lab = up2(z["label"])
    suns = {int(k): [float(v) for v in s] for k, s in enumerate(z["suns"])}
    dsm = np.load(shared / "dsm_L1_2m.npy"); dtm = np.load(shared / "dtm_L1_2m.npy")
    rel = R.Relief(dsm, 2.0); relt = R.Relief(dtm, 2.0); ns = R.normals(dsm, 2.0)
    f = R.forest_mask(dsm - dtm, 2.0)                            # inside forest only terrain shadows count, see prep_l0.py
    ng = R.normals(gaussian_filter(dtm, 1.2), 2.0) * (1 - f[..., None]) + R.normals(gaussian_filter(dsm, 4.5), 2.0) * f[..., None]
    vis = np.zeros(lab.shape, np.uint8); nl = np.zeros(lab.shape, np.uint8); nls = np.zeros(lab.shape, np.uint8)
    for k, (az, el) in suns.items():
        m = lab == k
        if not m.any():
            continue
        L = R.sun_vec(az, el)
        r = np.flatnonzero(m.any(1)); c = np.flatnonzero(m.any(0))
        a, b, p, q = int(r[0]), int(r[-1]) + 1, int(c[0]), int(c[-1]) + 1
        w = (a, p, b - a, q - p); s = (slice(a, b), slice(p, q)); k = m[s]
        v = rel.sun(az, el, blur=1.5, win=w) * (1 - f[s]) + relt.sun(az, el, blur=1.5, win=w) * f[s]
        vis[s][k] = u8(v)[k]
        nl[s][k] = u8(R.ndotl(np.ascontiguousarray(ng[s]), L))[k]; nls[s][k] = u8(R.ndotl(np.ascontiguousarray(ns[s]), L))[k]
    e = np.zeros(lab.shape, bool)
    e[1:] |= lab[1:] != lab[:-1]; e[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    seam = np.minimum(distance_transform_edt(~e) * 2, 255).astype(np.uint8)
    for n, a in (("rgb", rgb), ("vis", vis), ("nl", nl), ("nls", nls), ("seam", seam), ("sun", lab)):
        np.save(out / f"{ep}_{n}.npy", a)
    (out / f"suns_{ep}.json").write_text(json.dumps(suns))
    print(ep, len(suns), "suns", round(time.time() - t0, 1), "s")


main()
