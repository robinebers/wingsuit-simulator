"""Encode albedo and surface class rasters as game tiles and write the manifest last.

usage: python -I publish.py <imagery_dir> <public_world_dir> <color|surf|all> [q_L0] [q_L1]
A kind that is not written now keeps its entries from the manifest already there.
Every tile is written under a temporary name and renamed, then imagery.json is replaced in one step.
"""
import gzip, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

T = 2048
META = {"L0": dict(extent=[-4608, -4096, 3584, 4096], color=16384, surf=8192), "L1": dict(extent=[-8192, -8192, 8192, 8192], color=8192, surf=8192)}
CLASSES = ["rock", "scree", "snow", "glacier ice", "grass", "forest floor", "dirt or gravel road", "asphalt", "water", "building", "riverbed"]


def put(p, b):
    t = p.with_name(p.name + ".tmp"); t.write_bytes(b); os.replace(t, p)
    return len(b)


def main():
    import io
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    want = sys.argv[3]
    q = {"L0": int(sys.argv[4]) if len(sys.argv) > 4 else 90, "L1": int(sys.argv[5]) if len(sys.argv) > 5 else 90}
    t0 = time.time(); levels = {}
    old = json.loads((out / "imagery.json").read_text())["levels"] if (out / "imagery.json").exists() else {}

    def color(a):
        lv, arr, tx, ty = a
        b = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(arr[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T])).save(b, "WEBP", quality=q[lv], method=4)
        f = f"color_{lv}_{tx}_{ty}.webp"
        return {"tx": tx, "ty": ty, "file": f, "bytes": put(out / f, b.getvalue())}

    def surf(a):
        lv, arr, tx, ty = a
        f = f"surf_{lv}_{tx}_{ty}.gz"
        return {"tx": tx, "ty": ty, "file": f, "bytes": put(out / f, gzip.compress(arr[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T].tobytes(), 9, mtime=0))}

    with ThreadPoolExecutor(3) as ex:
        for lv, m in META.items():
            e = {"extent": m["extent"]}
            for kind, fn, name in (("color", color, f"{lv}_albedo.npy"), ("surf", surf, f"{lv}_surf.npy")):
                if want not in (kind, "all") or not (src / name).exists():
                    if kind in old.get(lv, {}):
                        e[kind] = old[lv][kind]
                    continue
                arr = np.load(src / name, mmap_mode="r"); n = arr.shape[0] // T
                tiles = list(ex.map(fn, [(lv, arr, x, y) for y in range(n) for x in range(n)]))
                e[kind] = {"size": arr.shape[0], "tile": T, "cell": (m["extent"][2] - m["extent"][0]) / arr.shape[0],
                           "bytes": sum(t["bytes"] for t in tiles), "tiles": tiles}
                print(lv, kind, len(tiles), "tiles", round(e[kind]["bytes"] / 1e6, 1), "MB", round(time.time() - t0, 1), "s", flush=True)
            if len(e) > 1:
                levels[lv] = e
    man = {"levels": levels, "color": {"format": "webp", "encoding": "sRGB", "content": "de-lit surface albedo"}, "classes": CLASSES,
           "tile_order": "tx east, ty south, row 0 north", "source": "swisstopo SWISSIMAGE 10 cm, 2017 to 2024"}
    put(out / "imagery.json", json.dumps(man, separators=(",", ":")).encode())
    print("manifest written", {k: [x for x in v if x != "extent"] for k, v in levels.items()})


main()
