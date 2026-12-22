"""Write the cliff files of docs/assets/cliffs.md from the finished fields of one or more zones.

usage: python -I cliff_pack.py <raw_heights_dir> <public_world_dir> <zone> [<zone> ...]
"""
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_common as C  # noqa: E402
from cliff_common import nb  # noqa: E402
import cliff_field as F  # noqa: E402
import cliff_view as V  # noqa: E402

PART = 60000                 # bricks per file at most
S2, STRIDE, REACH = 2.0, 7, 12.0


def write(path, raw, level=9):
    data = gzip.compress(raw, level, mtime=0)
    tmp = path.with_name("." + path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return len(data)


@nb.njit(nogil=True, cache=True)
def sign_at(P, key, val, cell, h):
    """Sign of the final solid at points: fine field where a brick exists, height raster elsewhere. True = air."""
    out = np.empty(len(P), np.bool_)
    B = 4 * cell
    for q in range(len(P)):
        i, j, k = np.floor(P[q, 0] / B), np.floor(P[q, 1] / B), np.floor(P[q, 2] / B)
        kk = ((np.int64(k) + 32768) << 32) | ((np.int64(j) + 32768) << 16) | (np.int64(i) + 32768)
        b = np.searchsorted(key, kk)
        if b < key.size and key[b] == kk:
            u, v, w = (P[q, 0] - i * B) / cell, (P[q, 1] - j * B) / cell, (P[q, 2] - k * B) / cell
            a, e, f = min(int(u), 3), min(int(v), 3), min(int(w), 3)
            u, v, w = u - a, v - e, w - f
            s = 0.0
            for c in range(8):
                x, y, z = c & 1, (c >> 1) & 1, c >> 2
                s += val[b, f + z, e + y, a + x] * (u if x else 1 - u) * (v if y else 1 - v) * (w if z else 1 - w)
            out[q] = s >= 0
        else:
            u, v = P[q, 0] - C.X0 - 0.5, P[q, 2] - C.Z0 - 0.5
            a, b2 = int(np.floor(u)), int(np.floor(v))
            u, v = u - a, v - b2
            g = (h[b2, a] * (1 - u) + h[b2, a + 1] * u) * (1 - v) + (h[b2 + 1, a] * (1 - u) + h[b2 + 1, a + 1] * u) * v
            out[q] = P[q, 1] >= g
    return out


def coarse(raw, ijk, val, m, H):
    """2 m field around the final surface: walls and the ground next to them."""
    import open3d as o3d
    G = S2 * STRIDE
    near = ndimage.distance_transform_edt(m == 0) <= REACH
    zz, xx = np.nonzero(near)
    cols = np.unique(np.c_[np.floor((zz + C.Z0 + .5) / G), np.floor((xx + C.X0 + .5) / G)].astype(int), axis=0)
    i0, k0 = cols[:, 1].min(), cols[:, 0].min()
    nx, nz = cols[:, 1].max() - i0 + 1, cols[:, 0].max() - k0 + 1
    o = np.argsort(C.pack(*ijk.T))
    key, sval = C.pack(*ijk.T)[o], val[o]
    # height range of the solid per column from the bricks and the raster
    table = {}
    bi, bk = np.floor(ijk[:, 0] * 4 / G).astype(int), np.floor(ijk[:, 2] * 4 / G).astype(int)
    lo, hi = {}, {}
    for a, c, y in zip(bi.tolist(), bk.tolist(), (ijk[:, 1] * 4).tolist()):
        q = (c, a)
        if y < lo.get(q, 1e9):
            lo[q] = y
        if y > hi.get(q, -1e9):
            hi[q] = y
    L = np.arange(8) * S2
    ox, oy, oz = np.tile(L, 64), np.tile(np.repeat(L, 8), 8), np.repeat(L, 64)
    todo = []
    for k, i in cols:
        h = C.window(H, max(i * G - 2, C.X0), min(i * G + G + 2, C.X0 + C.N), max(k * G - 2, C.Z0), min(k * G + G + 2, C.Z0 + C.N))
        a, b = float(h.min()), float(h.max())
        for dk in (-1, 0, 1):
            for di in (-1, 0, 1):
                a, b = min(a, lo.get((k + dk, i + di), 1e9)), max(b, hi.get((k + dk, i + di), -1e9) + 4)
        todo.append((k, i, int(np.floor((a - REACH) / G)), int(np.floor((b + REACH) / G))))
    # surface in chunks of columns, so the ray scenes stay small
    parts = {}
    for q in todo:
        parts.setdefault((q[0] // 24, q[1] // 24), []).append(q)

    def job(p):
        ks, is_ = [q[0] for q in p], [q[1] for q in p]
        box = [min(is_) * G - 20, max(is_) * G + G + 20, min(ks) * G - 20, max(ks) * G + G + 20]
        box = [max(box[0], C.X0 + 2), min(box[1], C.X0 + C.N - 2), max(box[2], C.Z0 + 2), min(box[3], C.Z0 + C.N - 2)]
        s = (ijk[:, 0] * 4 > box[0] - 4) & (ijk[:, 0] * 4 < box[1]) & (ijk[:, 2] * 4 > box[2] - 4) & (ijk[:, 2] * 4 < box[3])
        sc = o3d.t.geometry.RaycastingScene(nthreads=1)
        if s.any():
            v, t, _ = C.surface(ijk[s], val[s])
            if len(t):
                sc.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(t.astype(np.uint32)))
        rv, rt = V.raster_mesh(H, m, box)
        if len(rt):
            sc.add_triangles(o3d.core.Tensor(rv), o3d.core.Tensor(rt))
        res = []
        for k, i, j0, j1 in p:
            js = np.arange(j0, j1 + 1)
            P = np.stack([np.tile(i * G + ox, len(js)), (js[:, None] * G + oy[None]).ravel(), np.tile(k * G + oz, len(js))], 1)
            d = np.minimum(sc.compute_distance(o3d.core.Tensor(P.astype(np.float32)), nthreads=1).numpy(), REACH)
            air = sign_at(P.astype(np.float64), key, sval, 1.0, H)
            g = C.bilinear1(H, np.clip(P[:, 0], C.X0 + 1, C.X0 + C.N - 1), np.clip(P[:, 2], C.Z0 + 1, C.Z0 + C.N - 1))
            d, air, ras = (q.reshape(-1, 512) for q in (np.where(air, d, -d), air, P[:, 1] >= g))
            need = (np.abs(d) < REACH - 1e-3).any(1) | (air != ras).any(1)
            res.append((k, i, js, d, need, air))
        return res

    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(job, parts.values()):
            for k, i, js, d, need, air in r:
                table[(k, i)] = (js, d, need, air)
    column = np.zeros(nx * nz + 1, np.uint32)
    lowest = np.zeros(nx * nz, np.int32)
    slot, sam = [], []
    count = 0
    for c in range(nx * nz):
        column[c] = len(slot)
        e = table.get((c // nx + k0, c % nx + i0))
        if e is None:
            continue
        js, d, need, air = e
        w = np.flatnonzero(need)
        if not w.size:
            continue
        lowest[c] = js[w[0]]
        for a in range(w[0], w[-1] + 1):
            if need[a]:
                slot.append(count)
                sam.append(np.rint(d[a] / REACH * 127).astype(np.int8))
                count += 1
            else:
                slot.append(-1 if air[a].mean() > .5 else -2)
    column[-1] = len(slot)
    raw_ = column.tobytes() + lowest.tobytes() + np.array(slot, np.int32).tobytes() + np.array(sam, np.int8).tobytes()
    return raw_, {"cell": S2, "samples": 8, "stride": STRIDE, "range": REACH, "i0": int(i0), "k0": int(k0), "nx": int(nx), "nz": int(nz), "slots": len(slot), "count": count}


def main():
    raw, pub, zones = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3:]
    t = time.time()
    H = np.asarray(C.raster(raw))
    m = V.full_mask(raw, zones)
    parts, all_ = [], []
    seen = np.zeros(0, np.int64)
    for z in zones:
        ijk, d, fill = V.load(raw, z)
        ijk, d, fill, near = F.select(H, m, ijk, d, fill)
        key = C.pack(*ijk.T)
        new = ~np.isin(key, seen)
        seen = np.concatenate([seen, key[new]])
        ijk, d, fill = ijk[new], d[new], fill[new]
        print(f"{z}: {near} surface bricks, {len(ijk) - near} for the raster's mistakes", flush=True)
        # neighbours in space stay neighbours in the file: 256 m cells, then z, y, x
        o = np.lexsort((ijk[:, 0], ijk[:, 1], ijk[:, 2], ijk[:, 0] // 64, ijk[:, 2] // 64))
        ijk, d, fill = ijk[o], d[o], fill[o]
        all_.append((ijk, d, fill))
        n = max(1, int(np.ceil(len(ijk) / PART)))
        for a in range(n):
            s = slice(a * len(ijk) // n, (a + 1) * len(ijk) // n)
            parts.append((z, ijk[s], d[s], fill[s]))
    files = []

    def one(a):
        z, ijk, d, fill = parts[a]
        raw_ = ijk.astype("<i2").tobytes() + fill.astype(np.uint8).tobytes() + np.rint(np.clip(d / 3, -1, 1) * 127).astype(np.int8).tobytes()
        name = f"cliffs_{a}.bin.gz"
        b = write(pub / name, raw_)
        lo, hi = ijk.min(0) * 4, ijk.max(0) * 4 + 4
        return {"file": name, "name": z, "count": len(ijk), "bytes": b, "raw": len(raw_), "box": [int(v) for v in (*lo, *hi)]}

    with ThreadPoolExecutor(3) as ex:
        files = list(ex.map(one, range(len(parts))))
    box = np.array([f["box"] for f in files])
    tiles = []
    for ty in range(4):
        for tx in range(4):
            a = m[ty * 2048:ty * 2048 + 2048, tx * 2048:tx * 2048 + 2048]
            f = pub / f"cliffmask_L0_{tx}_{ty}.gz"
            if a.any():
                tiles.append({"tx": tx, "ty": ty, "file": f.name, "bytes": write(f, a.tobytes())})
            elif f.exists():
                f.unlink()
    print("fine field and mask written", round(time.time() - t, 1), "s", flush=True)
    ijk, val, fill, mm = V.composite(raw, zones, parts=[np.concatenate(q) for q in zip(*all_)])
    raw_, sdf = coarse(raw, ijk, val, m, H)
    sdf = {"file": "cliffs_sdf.bin.gz", "bytes": write(pub / "cliffs_sdf.bin.gz", raw_), "raw": len(raw_), **sdf}
    man = {"about": "Valley walls as signed distance fields, from swisstopo swissSURFACE3D laser points. Format in docs/assets/cliffs.md.",
           "version": 1, "zones": zones, "cell": 1, "brick": 4, "samples": 5, "range": 3, "count": int(sum(f["count"] for f in files)),
           "box": [int(v) for v in (*box[:, :3].min(0), *box[:, 3:].max(0))], "files": files,
           "mask": {"level": "L0", "tile": 2048, "tiles": tiles}, "sdf": sdf}
    tmp = pub / ".cliffs.json.part"
    tmp.write_text(json.dumps(man, indent=1))
    os.replace(tmp, pub / "cliffs.json")
    for f in pub.glob("cliffs_[0-9]*.bin.gz"):
        if f.name not in {q["file"] for q in files}:
            f.unlink()
    mb = lambda q: round(q / 1e6, 2)
    print(f"{man['count']} bricks in {len(files)} files, {mb(sum(f['bytes'] for f in files))} MB of {mb(sum(f['raw'] for f in files))}; mask {mb(sum(f['bytes'] for f in tiles))} MB in {len(tiles)} tiles; "
          f"coarse field {sdf['count']} bricks, {mb(sdf['bytes'])} MB of {mb(sdf['raw'])}; {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
