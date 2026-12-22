"""Check the published cliff files the way a consumer reads them. Uses nothing but public/world and heights.json tiles.

usage: python -I cliff_verify.py <public_world_dir>
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_common as C  # noqa: E402
import hz  # noqa: E402

pub = Path(sys.argv[1])
man = json.loads((pub / "cliffs.json").read_text())
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, info, flush=True)


# --- decode
ijk, fill, sam = [], [], []
for f in man["files"]:
    raw = gzip.decompress((pub / f["file"]).read_bytes())
    n = f["count"]
    assert len(raw) == f["raw"] == n * 132, f["file"]
    ijk.append(np.frombuffer(raw, "<i2", 3 * n).reshape(-1, 3).astype(np.int64))
    fill.append(np.frombuffer(raw, np.uint8, n, 6 * n))
    sam.append(np.frombuffer(raw, np.int8, 125 * n, 7 * n).reshape(-1, 5, 5, 5).astype(np.int16))  # z, y, x
ijk, fill, sam = np.concatenate(ijk), np.concatenate(fill), np.concatenate(sam)  # 16 bit, so arithmetic cannot overflow
key = C.pack(*ijk.T)
o = np.argsort(key)
ijk, fill, sam, key = ijk[o], fill[o], sam[o], key[o]
check("brick count", len(ijk) == man["count"], len(ijk))
check("every brick once", (np.diff(key) > 0).all())
mask = np.zeros((C.N, C.N), np.uint8)
for t in man["mask"]["tiles"]:
    mask[t["ty"] * 2048:t["ty"] * 2048 + 2048, t["tx"] * 2048:t["tx"] * 2048 + 2048] = np.frombuffer(gzip.decompress((pub / t["file"]).read_bytes()), np.uint8).reshape(2048, 2048)
h = json.loads((pub / "heights.json").read_text())["levels"]["L0"]
need = np.unique(np.c_[(ijk[:, 0] * 4 - C.X0) // 2048, (ijk[:, 2] * 4 - C.Z0) // 2048], axis=0)
H = np.full((C.N, C.N), np.nan, np.float32)
for t in h["tiles"]:
    if any(abs(t["tx"] - a) <= 1 and abs(t["ty"] - b) <= 1 for a, b in need):
        v = hz.decode((pub / t["file"]).read_bytes())
        H[t["ty"] * 2048:t["ty"] * 2048 + 2048, t["tx"] * 2048:t["tx"] * 2048 + 2048] = h["min"] + v * ((h["max"] - h["min"]) / 65535)
L = np.arange(5)


def raster_air(q, y):
    """Raster sign at lattice points of brick set q for sample rows y: [bricks, z, x]."""
    x, z = ijk[q, 0, None] * 4 + L, ijk[q, 2, None] * 4 + L
    xx, zz = np.broadcast_arrays(x[:, None, :], z[:, :, None])
    g = C.bilinear(H, xx.ravel().astype(np.float64), zz.ravel().astype(np.float64)).reshape(xx.shape)
    return g


# --- shared faces, and the rule for missing neighbours
faces = {0: (lambda s: s[:, :, :, 0], lambda s: s[:, :, :, 4]), 1: (lambda s: s[:, :, 0, :], lambda s: s[:, :, 4, :]), 2: (lambda s: s[:, 0], lambda s: s[:, 4])}
lone = near_edge = wrong = 0
worst = 0
where = []
for ax in range(3):
    step = np.eye(3, dtype=np.int64)[ax]
    p = np.searchsorted(key, C.pack(*(ijk + step).T))
    has = (p < len(key)) & (key[np.minimum(p, len(key) - 1)] == C.pack(*(ijk + step).T))
    a, b = faces[ax][1](sam[has]), faces[ax][0](sam[p[has]])
    worst = max(worst, int(np.abs(a.astype(int) - b).max()))
    for side in (0, 1):
        nb = ijk + (step if side else -step)
        p = np.searchsorted(key, C.pack(*nb.T))
        miss = ~((p < len(key)) & (key[np.minimum(p, len(key) - 1)] == C.pack(*nb.T)))
        # only neighbours in columns that touch the mask have to follow the rule
        u, v = nb[:, 0] * 4 - C.X0, nb[:, 2] * 4 - C.Z0
        inside = np.zeros(len(nb), bool)
        for da in (0, 3):
            for db in (0, 3):
                inside |= mask[np.clip(v + db, 0, C.N - 1), np.clip(u + da, 0, C.N - 1)] > 0
        q = np.flatnonzero(miss & inside)
        if not q.size:
            continue
        g = raster_air(q, None)                                   # [n, z, x]
        y = ijk[q, 1, None] * 4 + L                               # [n, y]
        air = y[:, None, :, None] > g[:, :, None, :]              # [n, z, y, x]
        f = faces[ax][side](sam[q])
        r = faces[ax][side](air)
        lone += q.size
        near_edge += int((np.abs(f) * 3 / 127 < 1.45).any(axis=(1, 2)).sum())
        w = ((f > 0) != r).any(axis=(1, 2)) & (np.abs(f) > 2).any(axis=(1, 2))
        wrong += int(w.sum())
        where += [tuple(int(v) for v in ijk[k] * 4) for k in q[w][:3]]
check("shared samples agree", worst == 0, f"largest difference {worst} steps")
check("no surface leaves the bricks", near_edge == 0, f"{near_edge} of {lone} open faces have a sample nearer than 1.45 m")
check("missing brick = raster is right", wrong == 0, f"{wrong} open faces disagree with the raster {where[:6]}")
real = (np.abs(sam) * 3 / 127 < 1.5).reshape(len(sam), -1).any(1)
print(f"     {real.sum()} surface bricks, {(~real).sum()} that correct the raster, filled in: {100 * np.mean(fill[real] > 127):.1f} % of the surface bricks")

# --- coarse field against the fine one
s = man["sdf"]
raw = gzip.decompress((pub / s["file"]).read_bytes())
c = s["nx"] * s["nz"]
column = np.frombuffer(raw, "<u4", c + 1)
lowest = np.frombuffer(raw, "<i4", c, 4 * (c + 1))
slot = np.frombuffer(raw, "<i4", s["slots"], 4 * (2 * c + 1))
cs = np.frombuffer(raw, np.int8, 512 * s["count"], 4 * (2 * c + 1 + s["slots"])).reshape(-1, 8, 8, 8)
check("coarse field size", len(raw) == 4 * (2 * c + 1 + s["slots"]) + 512 * s["count"] and column[-1] == s["slots"], f"{s['count']} bricks, {s['slots']} slots, {int((np.diff(column.astype(np.int64)) > 0).sum())} columns")


def coarse(P):
    S = 14.0
    i, j, k = (np.floor(P[:, a] / S).astype(int) for a in range(3))
    q = (k - s["k0"]) * s["nx"] + (i - s["i0"])
    first, n = column[q].astype(int), (column[q + 1] - column[q]).astype(int)
    r = j - lowest[q]
    out = np.where(r < 0, -12.0, 12.0)
    out[n == 0] = np.nan
    ok = (n > 0) & (r >= 0) & (r < n)
    b = np.full(len(P), -1)
    b[ok] = slot[(first + r)[ok]]
    out[ok & (b == -2)] = -12
    e = ok & (b >= 0)
    F = (P[e] - np.c_[i, j, k][e] * S) / 2
    a = np.minimum(F.astype(int), 6)
    t = F - a
    v = np.zeros(e.sum())
    for m in range(8):
        d = np.array([m & 1, (m >> 1) & 1, m >> 2])
        v += cs[b[e], a[:, 2] + d[2], a[:, 1] + d[1], a[:, 0] + d[0]] * np.prod(np.where(d, t, 1 - t), 1)
    out[e] = v * 12 / 127
    return out


rng = np.random.default_rng(3)
full = mask[np.clip(ijk[:, 2] * 4 - C.Z0 + 2, 0, C.N - 1), np.clip(ijk[:, 0] * 4 - C.X0 + 2, 0, C.N - 1)] == 255
q = rng.choice(np.flatnonzero(full), 60000)
f = rng.integers(0, 5, (len(q), 3))
P = (ijk[q] * 4 + f).astype(np.float64)
fine = sam[q, f[:, 2], f[:, 1], f[:, 0]] * 3 / 127
co = coarse(P)
m = np.abs(fine) < 2.5
e = co[m] - fine[m]
check("coarse field follows the fine one", np.isfinite(co).all() and np.percentile(np.abs(e), 95) < 0.8, f"median error {np.median(np.abs(e)):.2f} m, 95 % below {np.percentile(np.abs(e), 95):.2f} m, sign wrong at more than 0.5 m: {np.mean((np.sign(co[m]) != np.sign(fine[m])) & (np.abs(fine[m]) > .5)) * 100:.2f} %")
mb = sum(f["bytes"] for f in man["files"]) + sum(t["bytes"] for t in man["mask"]["tiles"]) + s["bytes"]
print(f"     total {mb / 1e6:.1f} MB, box {man['box']}, failures: {bad}")
sys.exit(bool(bad))
