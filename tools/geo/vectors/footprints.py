"""Building footprint masks for the other agents: uint8 1 inside a footprint dilated by 1 m, else 0.

usage: python -I footprints.py <parsed_dir> <shared_dir> <work_dir>
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np, shapely, rasterio.features
from affine import Affine

GRIDS = {"L0": (-4608, -4096, 1.0), "L1": (-8192, -8192, 2.0)}


def main():
    t0 = time.time()
    src, shared, work = map(Path, sys.argv[1:4])
    polys, ids, seen = [], [], set()
    for f in sorted(src.glob("*.npz")):
        z = np.load(f)
        meta = json.loads(f.with_suffix(".json").read_text())
        tri, b = z["tri"][:, :, [0, 2]], z["bidx"]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        ok = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-3  # skip vertical walls
        tri, b = tri[ok], b[ok]
        g = shapely.polygons(tri)
        order = np.argsort(b, kind="stable")
        g, b = g[order], b[order]
        starts = np.searchsorted(b, np.arange(len(meta) + 1))
        for i, m in enumerate(meta):
            if m["id"] in seen or starts[i] == starts[i + 1]:
                continue
            seen.add(m["id"])
            polys.append(shapely.union_all(g[starts[i]:starts[i + 1]], grid_size=0.01))
            ids.append(m["id"])
    pickle.dump(dict(zip(ids, shapely.to_wkb(polys))), open(work / "footprints.pkl", "wb"))
    buf = shapely.buffer(polys, 1.0, quad_segs=2)
    print("footprints", len(polys), "area", round(shapely.area(polys).sum()), "m2", round(time.time() - t0, 1), "s")
    for lv, (x0, z0, c) in GRIDS.items():
        m = rasterio.features.rasterize([(p, 1) for p in buf if not p.is_empty], out_shape=(8192, 8192),
                                        transform=Affine(c, 0, x0, 0, c, z0), fill=0, dtype="uint8")
        tmp = shared / f".footprints_{lv}.npy"
        np.save(tmp, m)
        tmp.rename(shared / f"footprints_{lv}.npy")
        print(lv, "covered m2", int(m.sum() * c * c), round(time.time() - t0, 1), "s", flush=True)


main()
