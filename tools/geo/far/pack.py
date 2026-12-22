"""Write the shipped tiles and far.json, then read every file back and compare.
usage: python -I pack.py <raw/far dir> <public/world dir>
"""
import gzip
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
from PIL import Image

RANGE = {"L2": (460.0, 4280.0), "L3": (60.0, 4812.0)}
QUALITY = {"L2": 90, "L3": 93}


def checksum(v):
    """Same definition as tools/geo/heights/hz.py: plain sum and sum weighted by (index mod 65521) + 1, modulo 2^32."""
    f = v.ravel().astype(np.uint64)
    w = (np.arange(f.size, dtype=np.uint64) % 65521) + 1
    return int(f.sum() & 0xFFFFFFFF), int((f * w).sum() & 0xFFFFFFFF)


def write(path, data):
    tmp = path.with_name("." + path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def tile(job):
    raw, out, kind, lv, tx, ty = job
    raw, out, T = Path(raw), Path(out), C.TILE
    sl = (slice(ty * T, (ty + 1) * T), slice(tx * T, (tx + 1) * T))
    base = {"tx": tx, "ty": ty}
    if kind == "height":
        lo, hi = RANGE[lv]
        h = np.load(raw / f"work/h{lv[1]}.npy", mmap_mode="r")[sl].astype(np.float64)
        v = np.round((h - lo) * 65535 / (hi - lo))
        if v.min() < 0 or v.max() > 65535:
            raise RuntimeError(f"{lv} heights leave the range {lo}..{hi}")
        v = v.astype(np.uint16)
        data, name = C.hz_encode(v), f"height_{lv}_{tx}_{ty}.hz"
        write(out / name, data)
        back = C.hz_decode((out / name).read_bytes())
        if not np.array_equal(back, v):
            raise RuntimeError(f"{name}: round trip failed")
        s, w = checksum(v)
        err = float(np.abs(lo + back * (hi - lo) / 65535 - h).max())
        return kind, lv, {**base, "file": name, "bytes": len(data), "min": round(float(h.min()), 2), "max": round(float(h.max()), 2), "sum": s, "wsum": w}, err
    if kind == "surf":
        v = np.ascontiguousarray(np.load(raw / f"work/surf_{lv}.npy", mmap_mode="r")[sl])
        data, name = gzip.compress(v.tobytes(), 9, mtime=0), f"surf_{lv}_{tx}_{ty}.gz"
        write(out / name, data)
        if gzip.decompress((out / name).read_bytes()) != v.tobytes():
            raise RuntimeError(f"{name}: round trip failed")
        return kind, lv, {**base, "file": name, "bytes": len(data)}, 0.0
    a = np.load(raw / f"work/albedo_{lv}.npy", mmap_mode="r")[sl]
    v = (C.srgb_encode(np.asarray(a, np.float32)) * 255 + 0.5).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(v).save(b, "webp", quality=QUALITY[lv], method=6)
    name = f"color_{lv}_{tx}_{ty}.webp"
    write(out / name, b.getvalue())
    back = np.asarray(Image.open(out / name).convert("RGB")).astype(np.int16)
    err = float(np.sqrt(((back - v) ** 2).mean()))
    return kind, lv, {**base, "file": name, "bytes": b.tell()}, err


def main():
    raw, out = sys.argv[1], sys.argv[2]
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(raw, out, k, lv, x, y) for lv in ("L2", "L3") for k in ("color", "height", "surf")
            for y in range((C.N_COLOR if k == "color" else C.N_HEIGHT)[lv] // C.TILE)
            for x in range((C.N_COLOR if k == "color" else C.N_HEIGHT)[lv] // C.TILE)]
    res = {}
    with ProcessPoolExecutor(3) as ex:
        for kind, lv, t, err in ex.map(tile, jobs):
            res.setdefault((lv, kind), []).append((t, err))
    man = {"about": "Terrain beyond the play area: L2 65 km and L3 262 km square. Made by tools/geo/far. Format and sources in docs/assets/far.md.", "levels": {}}
    for lv in ("L2", "L3"):
        h = C.HALF[lv]
        e = {"x0": -h, "z0": -h, "x1": h, "z1": h}
        for kind in ("height", "color", "surf"):
            tiles = [t for t, _ in res[lv, kind]]
            n = (C.N_COLOR if kind == "color" else C.N_HEIGHT)[lv]
            d = {"cell": 2 * h / n, "size": n, "tile": C.TILE}
            if kind == "height":
                lo, hi = RANGE[lv]
                d |= {"min": lo, "max": hi, "lsb": (hi - lo) / 65535}
            d |= {"bytes": sum(t["bytes"] for t in tiles), "tiles": tiles}
            e[kind] = d
            print(f"{lv} {kind:6s} {len(tiles):2d} tiles {d['bytes'] / 1e6:6.2f} MB, worst difference after reading back {max(r for _, r in res[lv, kind]):.3f}")
        lakes = json.loads(Path(raw, f"work/lakes_{lv}.json").read_text())
        e["lakes"] = [{"x": round(x), "z": round(z), "level": round(l, 2), "km2": round(a, 2)} for a, l, _, x, z in lakes[:40]]
        man["levels"][lv] = e
    write(Path(out) / "far.json", json.dumps(man, indent=1).encode())


if __name__ == "__main__":
    main()
