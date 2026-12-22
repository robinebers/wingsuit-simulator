"""Roads, paths, rails and the class overlay rasters (ids 6 dirt, 7 asphalt, 8 water, 9 building, 10 riverbed, 255 none).

usage: python -I overlay.py <osm_dir> <shared_dir> <public_world_dir> <work_dir>
"""
import gzip, json, math, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, shapely, rasterio.features
from affine import Affine
from numba import njit
from scipy.ndimage import gaussian_filter1d, uniform_filter
from shapely.geometry import LineString, Polygon
from common import GRID, Osm, Terrain, parts

WIDTH = dict(motorway=10, trunk=8, primary=7.5, secondary=6.6, tertiary=5.6, unclassified=4.2, residential=4.2, living_street=4, pedestrian=4,
             service=3.6, track=2.9, bridleway=1.6, cycleway=2.4, footway=1.6, path=1.2, steps=1.6)
HARD = {"asphalt", "paved", "concrete", "sett", "paving_stones", "concrete:plates", "cobblestone", "metal", "metal_grid"}
SOFT = {"gravel", "fine_gravel", "compacted", "ground", "dirt", "unpaved", "pebblestone", "earth", "sand", "mud", "wood", "rock", "grass", "grass_paver", "stepping_stones", "wood;ground"}
SKIP = {"via_ferrata", "platform", "proposed", "construction", "elevator", "corridor"}


def hard(tg):
    s = tg.get("surface")
    if s in HARD:
        return True
    if s in SOFT:
        return False
    h = tg["highway"]
    if h == "track":
        return tg.get("tracktype") == "grade1"
    return h in ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "pedestrian", "service")


@njit(cache=True)
def align(C, off, wo, wt):
    """Best smooth lateral shift for each station given the image cost C[k, o]."""
    n, m = C.shape
    D = np.empty((n, m)); B = np.zeros((n, m), np.int32)
    for k in range(n):
        for o in range(m):
            c = C[k, o] + wo * off[o] ** 2
            if k == 0:
                D[k, o] = c; continue
            best = 1e18; bi = o
            for p in range(max(0, o - 1), min(m, o + 2)):
                v = D[k - 1, p] + wt * abs(off[o] - off[p])
                if v < best:
                    best = v; bi = p
            D[k, o] = best + c; B[k, o] = bi
    out = np.empty(n, np.int32); out[-1] = np.argmin(D[-1])
    for k in range(n - 1, 0, -1):
        out[k - 1] = B[k, out[k]]
    return out


class Snap:
    """Shifts road centre lines onto the road that is visible in the 0.5 m aerial photo (L0 only)."""

    def __init__(self, shared):
        f = Path(shared) / "ortho_L0_rgb.npy"
        self.im = np.load(f, mmap_mode="r") if f.exists() else None

    def __call__(self, p, w):
        if self.im is None or len(p) < 6:
            return p
        t = np.gradient(gaussian_filter1d(p, 1.5, axis=0, mode="nearest"), axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        nr = np.stack([-t[:, 1], t[:, 0]], 1)
        off = np.arange(-7, 7.01, .5)
        x = ((p[:, None, 0] + nr[:, None, 0] * off + 4608) / .5).astype(int); z = ((p[:, None, 1] + nr[:, None, 1] * off + 4096) / .5).astype(int)
        ok = (x >= 0) & (z >= 0) & (x < 16384) & (z < 16384)
        if not ok.all():
            return p
        c = np.asarray(self.im[z, x], np.float32)
        lum = c.mean(2); sat = (c[..., 1] - .5 * (c[..., 0] + c[..., 2])) / (lum + 12)  # how green
        # a road is grey and brighter than shadowed grass
        k = np.clip(sat * 6, -.4, 1.2) + np.clip((75 - lum) / 75, 0, 1) * .5
        r = max(int(round(w / 2 / .5)), 1)
        ker = np.ones(2 * r + 1) / (2 * r + 1)
        cost = np.apply_along_axis(lambda a: np.convolve(np.pad(a, r, mode="edge"), ker, "valid"), 1, k)
        edge = np.apply_along_axis(lambda a: np.convolve(np.pad(a, r + 2, mode="edge"), np.r_[1, 1, np.zeros(2 * r + 1), 1, 1] / 4, "valid"), 1, k)
        C = (cost - .35 * edge).astype(np.float64)
        sel = np.nonzero(np.abs(off) <= 3.01)[0]
        o = off[sel][align(C[:, sel], off[sel], .012, .22)]
        o = gaussian_filter1d(o.astype(float), 2, mode="nearest")
        return p + nr * o[:, None]


def dense(g, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
    if s[-1] < .5:
        return g
    q = np.unique(np.r_[s, np.linspace(0, s[-1], max(int(s[-1] / step), 1) + 1)])
    return np.column_stack([np.interp(q, s, g[:, 0]), np.interp(q, s, g[:, 1])])


def main():
    t0 = time.time()
    o = Osm(sys.argv[1]); shared = sys.argv[2]; pub, work = Path(sys.argv[3]), Path(sys.argv[4])
    ter = Terrain(shared); snap = Snap(shared)
    hy = pickle.load(open(work / "hydro.pkl", "rb"))
    foot = [shapely.from_wkb(r["b"]["foot"]) for r in pickle.load(open(work / "buildings.pkl", "rb")) if r["b"]["art"] != "Flugdach" and not r["b"]["open"]]
    roads, rails, areas = [], [], []
    moved = []
    # keep shared junction nodes together: a node used by several ways gets the mean shift
    ways = []
    for e, tg, g, ids in o.ways("infra", "highway"):
        if tg["highway"] in SKIP or not (np.abs(g) < 8185).all(1).any():
            continue
        if tg.get("area") == "yes" or (tg["highway"] in ("pedestrian", "footway") and ids[0] == ids[-1] and len(g) > 4 and tg.get("area") != "no" and tg["highway"] == "pedestrian"):
            if len(g) > 3 and ids[0] == ids[-1]:
                areas.append((Polygon(g).buffer(0), 7 if hard(tg) else 6))
            continue
        ways.append((e, tg, g, ids))
    shift = {}
    done = []
    for e, tg, g, ids in ways:
        w = WIDTH.get(tg["highway"], 2.5)
        if "width" in tg:
            try:
                w = min(max(float(tg["width"].split()[0].replace(",", ".")), 1), 12)
            except ValueError:
                pass
        br = tg.get("bridge") not in (None, "no"); tu = tg.get("tunnel") not in (None, "no") or tg.get("covered") == "yes" and float(tg.get("layer", "0").split(";")[0] or 0) < 0
        p = dense(g, 4.)
        q = p
        if w >= 2.4 and not br and not tu:
            q = snap(p, w)
        d = q - p
        moved.append(np.abs(np.linalg.norm(d, axis=1)).mean())
        j = [int(np.argmin(((p - v) ** 2).sum(1))) for v in g]
        for i, k in zip(ids, j):
            shift.setdefault(i, []).append((d[k], w))
        done.append([e, tg, ids, p, q, j, w, br, tu])
    fix = {i: np.average([a for a, _ in v], axis=0, weights=[b for _, b in v]) for i, v in shift.items() if len(v) > 1}
    for e, tg, ids, p, q, j, w, br, tu in done:
        corr = np.zeros_like(q); wt = np.zeros(len(q))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        for i, k in zip(ids, j):
            if i in fix:
                a = np.exp(-((s - s[k]) / 7.) ** 2)
                corr += a[:, None] * (fix[i] - (q[k] - p[k])); wt += a
        q = q + corr / np.maximum(wt, 1)[:, None]
        y = ter.h(q[:, 0], q[:, 1])
        if br:
            y = np.interp(s, [0, s[-1]], [y[0], y[-1]]) if s[-1] > 0 else y
        roads.append(dict(k=tg["highway"], n=tg.get("name"), w=w, s=7 if hard(tg) else 6, b=int(br), t=int(tu), p=np.column_stack([q[:, 0], y, q[:, 1]]), layer=tg.get("layer"), cov=tg.get("covered") == "yes" or tg.get("bridge") == "covered"))
    for e, tg, g, ids in o.ways("infra", "railway", ("narrow_gauge", "funicular", "rail")):
        if not (np.abs(g) < 8185).all(1).any():
            continue
        p = dense(g, 4.); br = tg.get("bridge") not in (None, "no"); tu = tg.get("tunnel") not in (None, "no")
        y = ter.h(p[:, 0], p[:, 1]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if br:
            y = np.interp(s, [0, s[-1]], [y[0], y[-1]])
        ga = float(tg.get("gauge", "1000").split(";")[0]) / 1000
        rails.append(dict(k=tg["railway"], n=tg.get("name") or ("Wengernalpbahn" if ga == .8 else None), gauge=ga, rack=tg.get("rack"), wire=tg.get("electrified") == "contact_line", w=3.0, b=int(br), t=int(tu), p=np.column_stack([p[:, 0], y, p[:, 1]])))
    for e in o.els["infra"]:
        tg = e.get("tags", {})
        if e["type"] == "way" and (tg.get("amenity") == "parking" or tg.get("aeroway") in ("helipad", "apron", "heliport")):
            for g, _ in parts(e["geometry"]):
                if len(g) > 3 and np.allclose(g[0], g[-1]) and tg.get("parking") not in ("underground", "multi-storey"):
                    areas.append((Polygon(g).buffer(0), 6 if tg.get("surface") in SOFT else 7))
    print("roads", len(roads), "rails", len(rails), "areas", len(areas), "mean photo shift m", round(float(np.mean(moved)), 2), round(time.time() - t0, 1), "s", flush=True)

    def shapes(level):
        c = GRID[level][2]; lo = c * .72
        bed, wet, soft, asph = [], [], [], []
        for q in hy["rpoly"]:
            q = shapely.from_wkb(q); bed.append(q.buffer(2.2)); wet.append(q.buffer(-.4))
        for r in hy["S"]:
            f = hy["flag"][r["k"]]
            if r["dry"] and c > 1:
                continue
            vis = (f < .5) & ~r["poly"]
            i = 0; n = len(vis)
            while i < n:
                if not vis[i]:
                    i += 1; continue
                j = i
                while j + 1 < n and vis[j + 1] and j - i < 24:
                    j += 1
                if j > i:
                    w = float(np.mean(r["w"][i:j + 1]))
                    if w > 1.1 * (c - .4):
                        ls = LineString(r["p"][i:j + 1])
                        wet.append(ls.buffer(max(w / 2, lo * .8), quad_segs=2)); bed.append(ls.buffer(max(w / 2, lo * .8) + .5 + .25 * w, quad_segs=2))
                i = j if j > i else i + 1
        for nm, kd, q in hy["lakes"]:
            q = shapely.from_wkb(q); wet.append(q); bed.append(q.buffer(1.))
        for q, k in areas:
            (asph if k == 7 else soft).append(q)
        for r in roads:
            if r["b"] or r["t"] or len(r["p"]) < 2 or (r["w"] < 2.4 and c > 1):
                continue
            (asph if r["s"] == 7 else soft).append(LineString(r["p"][:, [0, 2]]).buffer(max(r["w"] / 2, lo), quad_segs=2))
        for r in rails:
            if not r["b"] and not r["t"]:
                soft.append(LineString(r["p"][:, [0, 2]]).buffer(max(r["w"] / 2, lo), quad_segs=2))
        return [(10, bed), (8, wet), (6, soft), (7, asph), (9, [f.buffer(.35, join_style="mitre") for f in foot])]

    def raster(level):
        x0, z0, c, n = GRID[level]
        sh = [(g, k) for k, gs in shapes(level) for g in gs if not g.is_empty]
        return level, rasterio.features.rasterize(sh, out_shape=(n, n), transform=Affine(c, 0, x0, 0, c, z0), fill=255, dtype="uint8")

    with ThreadPoolExecutor(2) as ex:
        R = dict(ex.map(raster, ("L0", "L1")))
    # L1 inside L0 comes from the finer raster so both levels agree
    a = R["L0"].reshape(4096, 2, 4096, 2).transpose(0, 2, 1, 3).reshape(4096, 4096, 4)
    pick = a[..., 0].copy()
    for k in (10, 8, 6, 7, 9):
        pick = np.where((a == k).sum(2) >= 2, k, np.where(pick == k, 255, pick))
    j0, i0 = int((-4608 + 8192) / 2), int((-4096 + 8192) / 2)
    R["L1"][i0:i0 + 4096, j0:j0 + 4096] = pick
    # Yards, squares and station areas: the photo classifier sees bare ground there and calls it rock or scree, which would
    # strew boulders between the houses. Inside settlements bare ground next to buildings, roads and rails is paved or gravel.
    for lv in R:
        x0, z0, c, n = GRID[lv]
        tiles = [(tx, ty, pub / f"surf_{lv}_{tx}_{ty}.gz") for ty in range(4) for tx in range(4)]
        if not all(f.exists() for *_, f in tiles):
            print("no base classes for", lv); continue
        base = np.zeros((n, n), np.uint8)
        for tx, ty, f in tiles:
            base[ty * 2048:(ty + 1) * 2048, tx * 2048:(tx + 1) * 2048] = np.frombuffer(gzip.decompress(f.read_bytes()), np.uint8).reshape(2048, 2048)
        o_ = R[lv]; box = lambda m, metres: uniform_filter(m.astype(np.float32), int(metres / c) | 1)
        town = box(o_ == 9, 240) > .02
        near = box((o_ == 9) | (o_ == 7), 33) > 1e-5
        hard_ = box(o_ == 7, 25) > 1e-5
        for r in rails:
            i, j = ((r["p"][:, 2] - z0) / c).astype(int), ((r["p"][:, 0] - x0) / c).astype(int); k = (i > 8) & (j > 8) & (i < n - 8) & (j < n - 8)
            for a, b in zip(i[k], j[k]):
                near[a - 6:a + 7, b - 6:b + 7] = True
        wet = box((o_ == 8) | (o_ == 10), 9) > 1e-5
        h = np.asarray(ter.l0 if lv == "L0" else ter.l1, np.float32); gz_, gx = np.gradient(h, c); flat = gx * gx + gz_ * gz_ < .3
        m = (o_ == 255) & (base <= 1) & town & near & flat & ~wet
        o_[m & hard_] = 7; o_[m & ~hard_] = 6
        print(lv, "paved yards m2", int((m & hard_).sum() * c * c), "gravel yards m2", int((m & ~hard_).sum() * c * c), round(time.time() - t0, 1), "s", flush=True)
    files = {}

    def write(job):
        lv, tx, ty = job
        d = R[lv][ty * 2048:(ty + 1) * 2048, tx * 2048:(tx + 1) * 2048]
        f = pub / f"overlay_{lv}_{tx}_{ty}.gz"
        f.write_bytes(gzip.compress(d.tobytes(), 9, mtime=0))
        return lv, tx, ty, f.name, f.stat().st_size
    with ThreadPoolExecutor(3) as ex:
        for lv, tx, ty, nm, sz in ex.map(write, [(lv, tx, ty) for lv in R for ty in range(4) for tx in range(4)]):
            files.setdefault(lv, []).append(dict(tx=tx, ty=ty, file=nm, bytes=sz))
    for lv in R:
        np.save(work / f"overlay_{lv}.npy", R[lv])

    def pack(r, tol):
        p = r["p"]
        keep = np.isin(p[:, 0], np.asarray(LineString(p[:, [0, 2]]).simplify(tol).coords)[:, 0])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1))]
        last = 0.
        for i in range(1, len(p) - 1):  # never more than 14 m apart so y still follows the ground
            if keep[i]:
                last = s[i]
            elif s[i] - last > 14:
                keep[i] = True; last = s[i]
        return np.round(p[keep], 1).ravel().tolist()
    inside = lambda r: (np.abs(r["p"][:, [0, 2]]) < 8192).all()
    js = dict(version=1, source="OpenStreetMap contributors (ODbL), swissALTI3D (swisstopo)",
              fields="k kind, n name, w width m, s surface class (6 dirt, 7 asphalt), b bridge, t tunnel or gallery, p flat x,y,z",
              overlay=dict(classes={"6": "dirt or gravel", "7": "asphalt", "8": "water", "9": "building", "10": "riverbed", "255": "no override"},
                           levels={lv: dict(x0=GRID[lv][0], z0=GRID[lv][1], cell=GRID[lv][2], size=8192, tile=2048, bytes=sum(f["bytes"] for f in files[lv]), tiles=files[lv]) for lv in files}),
              roads=[{**{k: r[k] for k in ("k", "n", "w", "s", "b", "t") if r[k] not in (None, 0)}, "p": pack(r, .25)} for r in roads if inside(r)],
              rails=[{**{k: r[k] for k in ("k", "n", "gauge", "rack", "wire", "w", "b", "t") if r[k] not in (None, 0, False)}, "p": pack(r, .15)} for r in rails if inside(r)])
    (pub / "vectors.json").write_text(json.dumps(js, ensure_ascii=False, separators=(",", ":")))
    pickle.dump(dict(roads=roads, rails=rails), open(work / "roads.pkl", "wb"))
    for lv in R:
        u, n = np.unique(R[lv], return_counts=True)
        print(lv, {int(a): int(b * GRID[lv][2] ** 2) for a, b in zip(u, n)}, "bytes", sum(f["bytes"] for f in files[lv]))
    print("vectors.json", (pub / "vectors.json").stat().st_size, round(time.time() - t0, 1), "s")


main()
