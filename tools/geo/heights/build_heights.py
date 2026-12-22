"""Final terrain: couple L0 and L1, refresh the shared arrays, write .hz tiles and heights.json.

usage: python -I build_heights.py <raw_heights_dir> <shared_dir> <public_world_dir>
Reads the repaired mosaics made by repair.py.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hz  # noqa: E402

TILE = 2048
FEATHER = 48.0
LEVELS = {"L0": (-4608, -4096, 1), "L1": (-8192, -8192, 2)}


def edge_weight(n, cell):
    """1 on the outermost 2 m of L0, falling smoothly to 0 at FEATHER metres inside."""
    d = (np.minimum(np.arange(n), np.arange(n)[::-1]) + 0.5) * cell
    d = np.minimum(d[:, None], d[None, :])
    t = np.clip((d - 2.0) / (FEATHER - 2.0), 0, 1)
    return (1 - t * t * (3 - 2 * t)).astype(np.float32)


def l1_at_l0(l1):
    """Bilinear L1 on the centres of the L0 samples."""
    r0, c0 = (-4096 + 8192) // 2, (-4608 + 8192) // 2
    s = l1[r0 - 1:r0 + 4097, c0 - 1:c0 + 4097]
    # an L0 centre sits a quarter of an L1 cell away from the L1 centre it falls into
    up = np.empty((8192, 4098), np.float32)
    up[0::2] = 0.75 * s[1:-1] + 0.25 * s[:-2]
    up[1::2] = 0.75 * s[1:-1] + 0.25 * s[2:]
    out = np.empty((8192, 8192), np.float32)
    out[:, 0::2] = 0.75 * up[:, 1:-1] + 0.25 * up[:, :-2]
    out[:, 1::2] = 0.75 * up[:, 1:-1] + 0.25 * up[:, 2:]
    return out


def save(path, a):
    tmp = path.with_name("." + path.stem + ".part.npy")
    np.save(tmp, a)
    os.replace(tmp, path)


def job(args):
    src, out, level, tx, ty, lo, hi = args
    h = np.load(src, mmap_mode="r")[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE]
    v = hz.quantise(h, lo, hi)
    data = hz.encode(v)
    name = f"height_{level}_{tx}_{ty}.hz"
    tmp = out / f".{name}.part"
    tmp.write_bytes(data)
    os.replace(tmp, out / name)
    back = hz.decode((out / name).read_bytes())
    if not np.array_equal(back, v):
        raise RuntimeError(f"round trip failed for {name}")
    err = float(np.abs(lo + back.astype(np.float64) * (hi - lo) / 65535 - h).max())
    s, w = hz.checksum(v)
    return {"tx": tx, "ty": ty, "file": name, "bytes": len(data), "min": round(float(h.min()), 2), "max": round(float(h.max()), 2),
            "sum": s, "wsum": w}, err


def main():
    raw, shared, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    l0 = np.load(raw / "dtm_L0_1m.repaired.npy")
    l1 = np.load(raw / "dtm_L1_2m.repaired.npy")
    # inside L0 the coarse level is the mean of the fine one, so switching levels does not move the ground
    mean = l0.reshape(4096, 2, 4096, 2).mean((1, 3))
    w = edge_weight(4096, 2)
    r0, c0 = (-4096 + 8192) // 2, (-4608 + 8192) // 2
    v = l1[r0:r0 + 4096, c0:c0 + 4096]
    v[:] = mean + w * (v - mean)
    # and at its rim the fine level becomes the coarse one
    b = l1_at_l0(l1)
    w = edge_weight(8192, 1)
    l0 = l0 + w * (b - l0)
    rim = np.concatenate([np.abs(l0[0] - b[0]), np.abs(l0[-1] - b[-1]), np.abs(l0[:, 0] - b[:, 0]), np.abs(l0[:, -1] - b[:, -1])])
    print("L0 rim against bilinear L1: max", float(rim.max()), "m;", "L0 mean against L1 inside: max", float(np.abs(l0.reshape(4096, 2, 4096, 2).mean((1, 3)) - v)[24:-24, 24:-24].max()), "m")
    save(shared / "dtm_L0_1m.npy", l0)
    save(shared / "dtm_L1_2m.npy", l1)
    for name in ("dsm_L0_1m", "dsm_L1_2m"):
        save(shared / f"{name}.npy", np.load(raw / f"{name}.repaired.npy", mmap_mode="r"))
    print("shared arrays refreshed", round(time.time() - t, 1), "s", flush=True)
    man = {"about": "Bare-earth terrain from swisstopo swissALTI3D. Format in docs/assets/heights.md.", "levels": {}}
    jobs = []
    for level, a in (("L0", l0), ("L1", l1)):
        x0, z0, cell = LEVELS[level]
        lo, hi = float(np.floor(a.min())), float(np.ceil(a.max()))
        man["levels"][level] = {"x0": x0, "z0": z0, "x1": x0 + 8192 * cell, "z1": z0 + 8192 * cell, "cell": cell, "size": 8192, "tile": TILE,
                                "min": lo, "max": hi, "lsb": (hi - lo) / 65535, "bytes": 0, "tiles": []}
        jobs += [(shared / f"dtm_{level}_{cell}m.npy", out, level, x, y, lo, hi) for y in range(4) for x in range(4)]
    worst = 0
    with ProcessPoolExecutor(3) as ex:
        for j, (r, err) in zip(jobs, ex.map(job, jobs)):
            m = man["levels"][j[2]]
            m["tiles"].append(r)
            m["bytes"] += r["bytes"]
            worst = max(worst, err)
    tmp = out / ".heights.json.part"
    tmp.write_text(json.dumps(man, indent=1))
    os.replace(tmp, out / "heights.json")
    for k, m in man["levels"].items():
        print(k, "min", m["min"], "max", m["max"], "lsb", round(m["lsb"] * 100, 2), "cm", len(m["tiles"]), "tiles", round(m["bytes"] / 1e6, 1), "MB")
    print("bit-exact round trip on", len(jobs), "tiles, worst rounding error", round(worst * 100, 2), "cm,", round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
