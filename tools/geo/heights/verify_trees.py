"""Check the shipped tree files the way a renderer reads them, and plot density over the aerial photo.

usage: python -I verify_trees.py <public_world_dir> <shared_dir> <vectors_dir> <out.png>
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

pub, shared, vec, png = (Path(v) for v in sys.argv[1:5])
man = json.loads((pub / "trees.json").read_text())
rec = np.frombuffer(gzip.decompress((pub / man["file"]).read_bytes()), np.dtype([("x", "<f4"), ("z", "<f4"), ("h", "u1"), ("r", "u1"), ("s", "u1"), ("k", "u1")]))
start = np.frombuffer(gzip.decompress((pub / man["cells"]["file"]).read_bytes()), "<u4").astype(np.int64)
c = man["cells"]
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, info)


check("record count", rec.size == man["count"] == start[-1], rec.size)
check("offset table", start.size == c["entries"] and start[0] == 0 and (np.diff(start) >= 0).all(), start.size)
own = ((rec["z"] - c["z0"]) // c["size"]).astype(int) * c["nx"] + ((rec["x"] - c["x0"]) // c["size"]).astype(int)
check("every record inside its cell", (own == np.repeat(np.arange(c["nx"] * c["nz"]), np.diff(start))).all())
check("value ranges", rec["s"].max() <= 3 and rec["h"].min() >= 4 and rec["r"].min() >= 3, f"height {rec['h'].min() / 4}..{rec['h'].max() / 4} m, radius {rec['r'].min() / 10}..{rec['r'].max() / 10} m")

# prefixes: tall first, and more even than a random draw (nearest neighbour distance against the random expectation)
rng = np.random.default_rng(1)
per = np.diff(start)
dense = np.flatnonzero(per > 50)
dense = rng.choice(dense, min(1500, dense.size), replace=False)
for share in (0.1, 0.25, 0.5):
    ev, er, hp, ha = [], [], [], []
    for q in dense:
        t = rec[start[q]:start[q + 1]]
        n = max(int(t.size * share), 4)
        for sel, acc in ((t[:n], ev), (t[rng.permutation(t.size)[:n]], er)):
            p = np.c_[(sel["x"] - c["x0"]) % 64, (sel["z"] - c["z0"]) % 64]
            acc.append(cKDTree(np.minimum(p, 63.9999), boxsize=64).query(p, k=2)[0][:, 1].mean() / (0.5 * 64 / np.sqrt(n)))
        hp.append(t["h"][:n].mean() / 4)
        ha.append(t["h"].mean() / 4)
    check(f"prefix {int(share * 100)} %", np.mean(ev) > 1.12 * np.mean(er) and np.mean(hp) > np.mean(ha), f"evenness {np.mean(ev):.2f} (random draw {np.mean(er):.2f}), mean height {np.mean(hp):.1f} m of {np.mean(ha):.1f} m")

for level, x0, z0, cell in (("L0", -4608, -4096, 1), ("L1", -8192, -8192, 2)):
    o = np.load(vec / f"overlay_{level}.npy", mmap_mode="r")
    u, v = ((rec["x"] - x0) // cell).astype(int), ((rec["z"] - z0) // cell).astype(int)
    m = (u >= 0) & (v >= 0) & (u < 8192) & (v < 8192)
    in0 = (rec["x"] > -4608) & (rec["x"] < 3584) & (rec["z"] > -4096) & (rec["z"] < 4096)
    m &= in0 if level == "L0" else ~in0
    k = np.asarray(o)[v[m], u[m]]
    check(f"{level} no stems on asphalt, water, buildings", ((k >= 7) & (k <= 9)).sum() == 0, {n: int((k == i).sum()) for i, n in ((6, "path"), (7, "asphalt"), (8, "water"), (9, "building"), (10, "riverbed"))})
    f = np.load(shared / f"footprints_{level}.npy", mmap_mode="r")
    check(f"{level} no stems on roofs", int(np.asarray(f)[v[m], u[m]].sum()) == 0)

dtm = np.load(shared / "dtm_L1_2m.npy", mmap_mode="r")
e = np.asarray(dtm)[((rec["z"] + 8192) // 2).astype(int), ((rec["x"] + 8192) // 2).astype(int)]
print("     elevation of plants: median %.0f m, 99.9 %% below %.0f m, max %.0f m" % (np.median(e), np.percentile(e, 99.9), e.max()))
check("nothing above 2210 m", e.max() < 2210)

# mapped glacier outlines (OpenStreetMap), rasterised on the 2 m grid
sys.path.insert(0, str(Path(__file__).resolve().parent))
import glaciers  # noqa: E402

ice, outlines = glaciers.mask(vec / "osm" / "water.json")
on = ice[((rec["z"] + 8192) // 2).astype(int), ((rec["x"] + 8192) // 2).astype(int)] > 0
check("mapped glaciers", ice.sum() > 1e6 and not on.any(), f"{int(on.sum())} plants on {ice.sum() * 4 / 1e6:.1f} km2 of ice in {outlines} outlines")

# named spots: x, z, half size, what is expected per hectare
SPOTS = {"spruce forest Wengwald": (-540, -3240, 60, 120, 400), "forest below Winteregg": (-3180, -790, 40, 40, 400),
         "Jungfrau summit": (2110, 3000, 400, 0, 0), "Jungfraufirn": (4200, 3200, 700, 0, 0), "Silberhorn": (1500, 2900, 300, 0, 0),
         "Giessen glacier": (900, 2050, 250, 0, 0), "Kleine Scheidegg pass": (2000, -2300, 80, 0, 5)}
for n, (x, z, w, lo, hi) in SPOTS.items():
    k = ((np.abs(rec["x"] - x) < w) & (np.abs(rec["z"] - z) < w)).sum() / (4 * w * w) * 1e4
    check(f"{n}", lo <= k <= hi, f"{k:.1f} plants/ha, expected {lo}..{hi}")

# density plot over the photo
rgb = np.load(shared / "ortho_L1_rgb.npy", mmap_mode="r")
base = np.asarray(rgb[::8, ::8]).astype(np.float32)
dens = np.zeros((1024, 1024), np.float32)
np.add.at(dens, (((rec["z"] + 8192) / 16).astype(int), ((rec["x"] + 8192) / 16).astype(int)), 1)
a = np.clip(dens / 8, 0, 1)[..., None]
col = np.dstack([np.ones_like(dens) * 255, 230 - 190 * a[..., 0], np.zeros_like(dens)])
im = np.concatenate([np.clip(base * 1.4, 0, 255), np.where(a > 0, base * 0.35 + col * 0.65, np.clip(base * 1.1, 0, 255))], 1)
o = Image.fromarray(im.astype(np.uint8))
g = ImageDraw.Draw(o)
for off in (0, 1024):
    g.rectangle((off + (8192 - 4608) / 16, (8192 - 4096) / 16, off + (8192 + 3584) / 16, (8192 + 4096) / 16), outline=(255, 255, 255))
o.save(png)
print(png, "failures:", bad)
sys.exit(bool(bad))
