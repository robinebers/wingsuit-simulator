"""Checks the files of the vectors area against each other and against the terrain, before tools/pack packs them. Takes about
10 seconds.

usage: python -I check_data.py <plain files>/world <shared_dir with dtm_*.npy>
"""
import gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "geo/vectors"))
import numpy as np
from numba import njit, prange
from common import Terrain

W = Path(sys.argv[1]); ter = Terrain(sys.argv[2]); bad = 0


def say(ok, text):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", text)


@njit(cache=True)
def back_pixels(T, back, c, top, size, view):
    """Pixels per view where the nearest surface shows its back, and all covered pixels above the ground line."""
    N = 72; z = np.full((N, N), -1e9); b = np.zeros((N, N), np.bool_); s = N / 2 / size
    for t in range(T.shape[0]):
        p = np.empty((3, 3))
        for k in range(3):
            q = T[t, k] - c
            for a in range(3):
                p[k, a] = q[0] * view[a, 0] + q[1] * view[a, 1] + q[2] * view[a, 2]
            p[k, 0] = N / 2 + p[k, 0] * s; p[k, 1] = N / 2 - p[k, 1] * s
        ar = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0])
        if abs(ar) < 1e-9:
            continue
        for y in range(max(0, int(p[:, 1].min())), min(N - 1, int(p[:, 1].max()) + 1) + 1):
            for x in range(max(0, int(p[:, 0].min())), min(N - 1, int(p[:, 0].max()) + 1) + 1):
                w0 = ((p[1, 0] - x - .5) * (p[2, 1] - y - .5) - (p[1, 1] - y - .5) * (p[2, 0] - x - .5)) / ar
                w1 = ((p[2, 0] - x - .5) * (p[0, 1] - y - .5) - (p[2, 1] - y - .5) * (p[0, 0] - x - .5)) / ar
                w2 = 1 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                if w0 * T[t, 0, 1] + w1 * T[t, 1, 1] + w2 * T[t, 2, 1] < top:
                    h = -1e8  # below the ground line: hides nothing, counts nothing
                    continue
                d = -(w0 * p[0, 2] + w1 * p[1, 2] + w2 * p[2, 2])
                if d > z[y, x]:
                    z[y, x] = d; b[y, x] = back[t]
    m = z > -1e9
    return (b & m).sum(), m.sum()


@njit(cache=True, parallel=True)
def closedness(T, g, st, ids, c, size, line, F, views):
    out = np.zeros(ids.size)
    for i in prange(ids.size):
        a, b = st[ids[i]], st[ids[i] + 1]; x = y = 0
        for v in range(views.shape[0]):
            back = np.empty(b - a, np.bool_)
            for k in range(b - a):
                back[k] = g[a + k, 0] * F[v, 0] + g[a + k, 1] * F[v, 1] + g[a + k, 2] * F[v, 2] > 1e-6
            p, q = back_pixels(T[a:b], back, c[i], line[i], size[i], views[v])
            x += p; y += q
        out[i] = x / max(y, 1)
    return out


# buildings ------------------------------------------------------------------------------------------------------------
j = json.loads((W / "buildings.json").read_text()); raw = gzip.decompress((W / j["bin"]).read_bytes()); S = j["sections"]
get = lambda k, t, w: np.frombuffer(raw, t, S[k]["bytes"] // np.dtype(t).itemsize, S[k]["offset"]).reshape(-1, w)
say(len(raw) == j["rawBytes"], f"buildings.bin.gz unpacks to {len(raw):,} bytes")
P, I, F, C = get("positions", "<f4", 3), get("indices", "<u4", 3), get("faces", "<u4", 8), get("cells", "<u4", 28)
fid = get("faceIds", "<u4", 1)[:, 0]; Cf = C.view("<f4"); H = get("buildings", "<u4", 16); Hf = H.view("<f4"); X = get("boxes", "<u4", 8)
say(I.max() < len(P) and (fid & 0xFFFFF).max() < len(F) and (F[:, 0] & 0xFFFF).max() < len(H) and np.isfinite(P).all(), f"indices valid: {len(H):,} buildings, {len(F):,} faces, {len(I):,} triangles, {len(X):,} boxes")
V = P.astype(np.float64) + Cf[fid >> 20, :3]
say(bool(((V >= Cf[fid >> 20, 4:7] - .02) & (V <= Cf[fid >> 20, 8:11] + .02)).all()), "all vertices inside the bounds of their cell")
o = get("normals", "<i2", 2) / 32767.; n = np.column_stack([o, 1 - np.abs(o).sum(1)]); t = np.maximum(-n[:, 2], 0); n[:, 0] += np.where(n[:, 0] >= 0, -t, t); n[:, 1] += np.where(n[:, 1] >= 0, -t, t)
n /= np.linalg.norm(n, axis=1)[:, None]
T = V[I]; g = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); longest = np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1); big = np.linalg.norm(g, axis=1) / np.maximum(longest, 1e-9) > .002  # slivers under 2 mm have no direction
wrong = ((g * n[I[:, 0]]).sum(1) < 0) & big
say(wrong.sum() == 0, f"winding agrees with the normals ({int(wrong.sum())} of {int(big.sum()):,} triangles do not)")
own = F[fid[I[:, 0]] & 0xFFFFF, 0] & 0xFFFF; order = np.argsort(own, kind="stable"); st = np.searchsorted(own[order], np.arange(len(H) + 1)); cat = H[:, 9] & 255
ids = np.nonzero((cat != 9) & (((H[:, 9] >> 24) & 2) == 0))[0]  # bridges and open roofs have no closed volume
h, half, height = Hf[ids, :3].astype(np.float64), Hf[ids, 6:8].astype(np.float64), Hf[ids, 3].astype(np.float64)
c = h + np.stack([0 * height, height / 2, 0 * height], 1); size = np.hypot(half[:, 0], half[:, 1]) + 2.5 + height * .3
gl = np.max([ter.h(h[:, 0] + a * half[:, 0], h[:, 2] + b * half[:, 0]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], axis=0) + .4
view, fwd = [], []
for az in range(20, 380, 60):
    a, e = np.radians(az), np.radians(22); f = -np.array([np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e)]); r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    view.append(np.stack([r, np.cross(r, f), f])); fwd.append(f)
share = closedness(T[order], g[order], st, ids, c, size, np.minimum(gl, h[:, 1] + height * .7), np.array(fwd), np.array(view))
say((share > .06).mean() < .002, f"closed from outside: {len(share):,} buildings, {int((share > .01).sum())} show more than 1 % back faces, {int((share > .06).sum())} more than 6 %")
# lines ----------------------------------------------------------------------------------------------------------------
L = json.loads((W / "lines.json").read_text()); low = []
for r in L["ropes"]:
    p = np.array(r["p"]).reshape(-1, 3); q = np.concatenate([p[:-1] + (p[1:] - p[:-1]) * s for s in (0, .25, .5, .75)]); low.append((q[:, 1] - ter.h(q[:, 0], q[:, 2])).min())
say(min(low) > .5, f"{len(low)} ropes clear the ground, lowest point {min(low):.1f} m")
D = np.array(L["collision"]["data"]).reshape(-1, 7); say(len(D) == L["collision"]["count"] and np.isfinite(D).all() and (D[:, 6] > 0).all(), f"{len(D):,} collision capsules")
# water ----------------------------------------------------------------------------------------------------------------
Y = json.loads((W / "hydro.json").read_text()); A = np.frombuffer(gzip.decompress((W / Y["bin"]).read_bytes()), "<f4").reshape(-1, 10).astype(np.float64)
Q = np.concatenate([A[f["start"]:f["start"] + f["count"]] for f in Y["falls"]]); d = Q[:, 1] - ter.h(Q[:, 0], Q[:, 2])
say(np.percentile(d, .5) > -1., f"{len(Y['falls'])} falls: water at most {-d.min():.1f} m inside the terrain raster, 99.5 % less than {-np.percentile(d, .5):.2f} m")
up = max((np.diff(A[s["start"]:s["start"] + s["count"], 1]).max() if s["count"] > 1 else 0) for s in Y["streams"]); say(up < 1e-3, f"{len(Y['streams'])} streams never run uphill")
# overlay --------------------------------------------------------------------------------------------------------------
v = json.loads((W / "vectors.json").read_text()); seen = set(); ok = True
for lv in v["overlay"]["levels"].values():
    for t in lv["tiles"]:
        a = np.frombuffer(gzip.decompress((W / t["file"]).read_bytes()), np.uint8); ok &= a.size == lv["tile"] ** 2 and (W / t["file"]).stat().st_size == t["bytes"]; seen |= set(np.unique(a).tolist())
say(ok and seen <= {6, 7, 8, 9, 10, 255}, f"overlay tiles complete, classes {sorted(seen)}")
print("all good" if not bad else f"{bad} checks failed"); sys.exit(bad > 0)
