"""Course of water: streams and rivers snapped to the terrain, waterfalls with simulated fall paths, lakes.

Writes public/world/hydro.json + hydro.bin.gz and a pickle for the overlay rasters.
usage: python -I hydro.py <osm_dir> <shared_dir> <flow.npz> <public_world_dir> <work_dir>
"""
import gzip, json, math, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, shapely
from numba import njit
from scipy.ndimage import gaussian_filter1d, median_filter
from shapely.geometry import LineString, Polygon
from common import GRID, Osm, Terrain, ll_to_world, parts

RUNOFF = 0.085      # m3/s per km2: a normal summer day with snow melt
LIMIT = 8180.0
G = {}


@njit(cache=True)
def viterbi(H, off, w_h, w_o, w_t):
    """Smooth path through cross-sections. H[k, o] terrain height at offset o of station k."""
    n, m = H.shape
    D = np.empty((n, m)); B = np.zeros((n, m), np.int32)
    for k in range(n):
        lo = H[k].min()
        for o in range(m):
            c = w_h * min(H[k, o] - lo, 6.0) + w_o * off[o] ** 2
            if k == 0:
                D[k, o] = c + w_o * 6 * off[o] ** 2
                continue
            best = 1e18; bi = 0
            for p in range(max(0, o - 3), min(m, o + 4)):
                v = D[k - 1, p] + w_t * (off[o] - off[p]) ** 2
                if v < best:
                    best = v; bi = p
            D[k, o] = best + c; B[k, o] = bi
    out = np.empty(n, np.int32)
    out[n - 1] = np.argmin(D[n - 1] + w_o * 6 * off ** 2)
    for k in range(n - 1, 0, -1):
        out[k - 1] = B[k, out[k]]
    return out


@njit(cache=True, fastmath=True)
def _h(a, x, z, x0, z0, c, n):
    fj = min(max((x - x0) / c - 0.5, 0.0), n - 1.001)
    fi = min(max((z - z0) / c - 0.5, 0.0), n - 1.001)
    j = int(fj); i = int(fi); u = fj - j; v = fi - i
    return (a[i, j] * (1 - u) + a[i, j + 1] * u) * (1 - v) + (a[i + 1, j] * (1 - u) + a[i + 1, j + 1] * u) * v


@njit(cache=True)
def fall(a, x0, z0, c, n, guide, start, stop, v0, vt, tmax, turn, steer):
    """Water parcel from the lip: ballistic flight with air drag, frictional sliding wherever it touches rock.

    guide: horizontal polyline of the stream (it steers the parcel only while it is in contact).
    Returns rows x, y, z, speed, contact flag, time.
    """
    m = guide.shape[0]
    k = start
    p0 = guide[max(k - 3, 0)]; p1 = guide[min(k + 3, m - 1)]
    dx = p1[0] - p0[0]; dz = p1[1] - p0[1]; l = math.hypot(dx, dz) + 1e-9
    x = guide[k, 0]; z = guide[k, 1]; y = _h(a, x, z, x0, z0, c, n) + 0.12
    ca = math.cos(turn); sa = math.sin(turn)
    vx = (dx * ca - dz * sa) / l * v0; vz = (dx * sa + dz * ca) / l * v0; vy = 0.0
    dt = 0.01; g = 9.81
    out = np.empty((60000, 6)); r = 0; t = 0.0
    y_end = 0.0
    q = k
    drag = g / (vt * vt)
    since = 0
    calm = 0.0
    for it in range(int(tmax / dt)):
        sp = math.sqrt(vx * vx + vy * vy + vz * vz)
        ax = -drag * sp * vx; ay = -g - drag * sp * vy; az = -drag * sp * vz
        gh = _h(a, x, z, x0, z0, c, n)
        hit = y <= gh + 0.13
        # nearest guide station ahead
        best = 1e18
        for s in range(max(q - 2, 0), min(q + 24, m)):
            d = (guide[s, 0] - x) ** 2 + (guide[s, 1] - z) ** 2
            if d < best:
                best = d; qs = s
        q = max(q, qs) if hit else qs
        if hit:
            e = 0.75
            hx = (_h(a, x + e, z, x0, z0, c, n) - _h(a, x - e, z, x0, z0, c, n)) / (2 * e)
            hz = (_h(a, x, z + e, x0, z0, c, n) - _h(a, x, z - e, x0, z0, c, n)) / (2 * e)
            il = 1 / math.sqrt(1 + hx * hx + hz * hz)
            nx = -hx * il; ny = il; nz = -hz * il
            vn = vx * nx + vy * ny + vz * nz
            if vn < 0:  # lose most of the normal velocity
                vx -= vn * nx * 1.04; vy -= vn * ny * 1.04; vz -= vn * nz * 1.04
            an = ax * nx + ay * ny + az * nz
            if an < 0:
                ax -= an * nx; ay -= an * ny; az -= an * nz
            sp = math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-9
            fr = 0.30 * max(-an, 0.0) + 0.045 * sp * sp + 0.25 * sp
            ax -= fr * vx / sp; ay -= fr * vy / sp; az -= fr * vz / sp
            tg = guide[min(q + 3, m - 1)]
            ex = tg[0] - x; ez = tg[1] - z; el = math.hypot(ex, ez) + 1e-6
            ax += steer * ex / el; az += steer * ez / el
            y = max(y, gh + 0.12)
        if it % 4 == 0 and r < out.shape[0]:
            out[r, 0] = x; out[r, 1] = y; out[r, 2] = z; out[r, 3] = math.sqrt(vx * vx + vy * vy + vz * vz); out[r, 4] = 1.0 if hit else 0.0; out[r, 5] = t
            r += 1
        vx += ax * dt; vy += ay * dt; vz += az * dt
        x += vx * dt; y += vy * dt; z += vz * dt
        gh = _h(a, x, z, x0, z0, c, n)
        if y < gh + 0.12:
            # inside a cliff cell: push out sideways first (steep rock), up only on gentle ground
            e = 0.75
            hx = (_h(a, x + e, z, x0, z0, c, n) - _h(a, x - e, z, x0, z0, c, n)) / (2 * e)
            hz = (_h(a, x, z + e, x0, z0, c, n) - _h(a, x, z - e, x0, z0, c, n)) / (2 * e)
            s2 = hx * hx + hz * hz
            pen = gh + 0.12 - y
            if s2 > 1.0:
                f = min(pen / s2, 0.6 / math.sqrt(s2))
                x -= hx * f; z -= hz * f
                gh = _h(a, x, z, x0, z0, c, n)
            y = max(y, gh + 0.12)
        t += dt
        if hit and q >= stop:
            break
    return out[:r]


def chains(o):
    """Join waterway ways into downstream chains; the largest tributary carries the chain on at a confluence."""
    acc = G["acc"]
    W = []
    for e, tg, g, ids in o.ways("water", "waterway", ("stream", "river", "canal", "ditch")):
        m = (np.abs(g) < LIMIT).all(1)
        if m.sum() < 2:
            continue
        i0, i1 = np.argmax(m), len(m) - np.argmax(m[::-1])
        g, ids = g[i0:i1], ids[i0:i1]
        if len(g) < 2:
            continue
        L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        if L < 1:
            continue
        hid = tg.get("tunnel") in ("culvert", "yes") or tg.get("covered") == "yes" or tg.get("location") == "underground"
        W.append(dict(g=g, a=ids[0], b=ids[-1], tg=tg, L=L, hid=hid, area=float(sample_acc(acc, g[len(g) // 2:len(g) // 2 + 1], 1)[0]), id=e["id"]))
    start = {}
    for i, w in enumerate(W):
        start.setdefault(w["a"], []).append(i)
    ends = {}
    for i, w in enumerate(W):
        ends.setdefault(w["b"], []).append(i)
    nxt, prev = {}, {}
    for node, inc in ends.items():
        outs = start.get(node, [])
        if not outs:
            continue
        ob = max(outs, key=lambda i: (W[i]["area"], W[i]["L"]))
        nm = W[ob]["tg"].get("name")
        ib = max(inc, key=lambda i: (nm is not None and W[i]["tg"].get("name") == nm, W[i]["area"], W[i]["L"]))
        nxt[ib] = ob; prev[ob] = ib
    used, out = set(), []
    for i in range(len(W)):
        if i in used:
            continue
        s = i; guard = {i}
        while s in prev and prev[s] not in guard:
            s = prev[s]; guard.add(s)
        run = []
        while s is not None and s not in used:
            used.add(s); run.append(s); s = nxt.get(s)
        pts, way = [], []
        for w in run:
            g = W[w]["g"]
            k = 1 if pts else 0
            pts.extend(g[k:]); way.extend([w] * (len(g) - k))
        out.append((np.array(pts), way, run))
    return W, out


def sample_acc(acc, p, r):
    j = np.clip(((p[:, 0] + 8192) / 8).astype(int), r, 2047 - r); i = np.clip(((p[:, 1] + 8192) / 8).astype(int), r, 2047 - r)
    return np.max([acc[i + a, j + b] for a in range(-r, r + 1) for b in range(-r, r + 1)], axis=0)


def resample(p, ds):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(int(math.ceil(s[-1] / ds)), 1) + 1
    q = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]), q, s


def in_l0(p, m=4):
    return (p[:, 0] > -4608 + m) & (p[:, 0] < 3584 - m) & (p[:, 1] > -4096 + m) & (p[:, 1] < 4096 - m)


def tangents(p):
    t = np.gradient(p, axis=0)
    return t / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]


def stream(job):
    """Snap one chain to the terrain and find its waterfalls."""
    k, pts, way_of, meta = job
    ter = G["ter"]
    inner = in_l0(pts).mean() > .5
    ds = 2. if inner else 4.
    p, s, sv = resample(pts, ds)
    n = len(p)
    seg = np.clip(np.searchsorted(sv, s, side="right") - 1, 0, len(way_of) - 1)
    ways = np.array(way_of)[np.minimum(seg + 1, len(way_of) - 1)]
    hid = np.array([meta[w]["hid"] for w in ways])
    dry = np.array([meta[w]["dry"] for w in ways])
    t = tangents(gaussian_filter1d(p, 2, axis=0, mode="nearest") if n > 6 else p)
    nr = np.stack([-t[:, 1], t[:, 0]], 1)
    width = np.zeros(n)
    # rivers mapped as areas: centre and width come from the polygon
    if G["rtree"] is not None:
        line = LineString(p) if n > 1 else None
        cand = G["rtree"].query(line)
        if len(cand):
            area = shapely.union_all([G["rpoly"][j] for j in cand])
            shapely.prepare(area)
            ins = shapely.contains_xy(area, p[:, 0], p[:, 1]) | (shapely.distance(area, shapely.points(p)) < 3)
            for i in np.nonzero(ins)[0]:
                c = LineString([p[i] - nr[i] * 40, p[i] + nr[i] * 40]).intersection(area)
                segs = [c] if c.geom_type == "LineString" else [q for q in getattr(c, "geoms", []) if q.geom_type == "LineString"]
                segs = [q for q in segs if q.length > .5]
                if not segs:
                    continue
                q = min(segs, key=lambda q: q.distance(shapely.Point(p[i])))
                if q.distance(shapely.Point(p[i])) > 4:
                    continue
                e = np.asarray(q.coords)
                width[i] = min(q.length, 45); p[i] = e.mean(0) if q.length < 45 else p[i]
            if ins.sum() > 5:
                p = gaussian_filter1d(p, 2.5, axis=0, mode="nearest") * (width > 0)[:, None] + p * (width == 0)[:, None]
                w2 = width.copy(); w2[width > 0] = gaussian_filter1d(width[width > 0], 3, mode="nearest"); width = w2
                t = tangents(gaussian_filter1d(p, 2, axis=0, mode="nearest")); nr = np.stack([-t[:, 1], t[:, 0]], 1)
    R = 7. if inner else 9.
    off = np.arange(-R, R + .1, 1.)
    X = p[:, None, 0] + nr[:, None, 0] * off; Z = p[:, None, 1] + nr[:, None, 1] * off
    H = ter.h(X, Z)
    if n > 2:
        o = off[viterbi(H, off, 1., .018, .5)].astype(float)
        o[width > 0] = 0
        o = gaussian_filter1d(o, 1.2, mode="nearest")
        p = p + nr * o[:, None]
    y = ter.h(p[:, 0], p[:, 1])
    raw = y.copy()
    y = np.minimum.accumulate(y)
    # catchment: the 8 m drainage grid can miss a gully by a cell or two, so take a robust running value
    area = sample_acc(G["acc"], p, 2)
    if n > 5:
        area = median_filter(area, size=min(int(120 / ds) | 1, (n // 2) * 2 - 1), mode="nearest")
        tail = max(1, n - int(60 / ds))
        area[tail:] = np.minimum(area[tail:], area[tail - 1])
    area = np.maximum.accumulate(area)
    Q = np.maximum(area, .03) * RUNOFF * np.where(dry, .25, 1.)
    w = np.where(width > 0, np.maximum(width * .8, 1.), np.clip(2.3 * np.sqrt(Q), .45, 14))
    w = gaussian_filter1d(w, 2, mode="nearest") if n > 6 else w
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    sl = np.maximum(-np.gradient(gaussian_filter1d(y, 2, mode="nearest"), np.maximum(d, np.arange(n) * 1e-3)), 1e-4) if n > 6 else np.full(n, max((y[0] - y[-1]) / max(d[-1], 1), 1e-4))
    v = 1.4 * .37 * 9.81 ** .33 * Q ** .34 * np.minimum(sl, 1.) ** .2 / .35 ** .35
    # cliffs along the profile
    falls = []
    ang = np.degrees(np.arctan2(y[:-1] - y[1:], np.diff(d)))
    steep = ang > 48
    i = 0
    while i < n - 1:
        if not steep[i] or hid[i]:
            i += 1; continue
        j = i; gap = 0; e = i
        while j < n - 1:
            if steep[j]:
                e = j; gap = 0
            else:
                gap += d[j + 1] - d[j]
                if gap > 9:
                    break
            j += 1
        a, b = i, e + 1
        drop = y[a] - y[b]
        cliff = (np.diff(-y[a:b + 1]) * (ang[a:b] > 62)).sum()
        if drop >= 14 and cliff > .45 * drop:
            falls.append((a, b, float(drop), float(cliff)))
        i = b + 1
    for q in G["nodes"]:
        dist = np.hypot(p[:, 0] - q[0], p[:, 1] - q[1])
        c = int(dist.argmin())
        if dist[c] > 45 or any(f[0] - 25 / ds <= c <= f[1] + 25 / ds for f in falls):
            continue
        lo, hi = max(c - int(70 / ds), 0), min(c + int(70 / ds), n - 1)
        best = None
        for a in range(lo, hi):
            for b in range(a + 1, min(a + int(80 / ds), hi) + 1):
                dy, dx = y[a] - y[b], d[b] - d[a]
                if dy >= 6 and dy > .9 * dx:
                    sc = dy - .55 * dx
                    if best is None or sc > best[0]:
                        best = (sc, a, b, dy)
        if best:
            falls.append((best[1], best[2], float(best[3]), float(best[3])))
    names = {}
    for w_ in dict.fromkeys(way_of):
        nm = meta[w_]["name"]
        if nm:
            names[nm] = names.get(nm, 0) + meta[w_]["L"]
    return dict(k=k, p=p, y=y, raw=raw, w=w, Q=Q, v=v, sl=sl, hid=hid, d=d, falls=falls, name=max(names, key=names.get) if names else None,
                wname=[meta[w_]["name"] for w_ in ways], area=area, river=bool((width > 0).mean() > .3), poly=width > 0, dry=bool(dry.mean() > .5), ds=ds)


def simulate(job):
    r, a, b = job
    ter = G["ter"]
    p = r["p"]
    i0 = max(a - 8, 0)
    guide = np.concatenate([p[i0:min(b + 12, len(p))]])
    # finer guide
    g2, _, sv = resample(guide, .8)
    s_of = lambda i: int(round(sv[i - i0] / sv[-1] * (len(g2) - 1)))
    inner = in_l0(guide, 30).all()
    arr, (x0, z0, c, n) = (ter.l0, GRID["L0"]) if inner else (ter.l1, GRID["L1"])
    lo = np.floor((guide.min(0) - [x0, z0]) / c - 80).astype(int).clip(0); hi = np.ceil((guide.max(0) - [x0, z0]) / c + 80).astype(int).clip(0, n)
    sub = np.asarray(arr[lo[1]:hi[1], lo[0]:hi[0]], np.float64)
    m = min(sub.shape)
    sub = sub[:, :] if sub.shape[0] == sub.shape[1] else np.pad(sub, ((0, max(sub.shape) - sub.shape[0]), (0, max(sub.shape) - sub.shape[1])), mode="edge")
    Q = float(np.median(r["Q"][a:b + 1]))
    vt = float(np.clip(13 + 7 * math.log10(max(Q, .02) / .02) / 2, 13, 27))
    v0 = float(np.clip(r["v"][max(a - 2, 0)] * 1.35, 1.1, 3.8))
    args = (sub, x0 + lo[0] * c, z0 + lo[1] * c, c, sub.shape[0])
    ia, ib = s_of(a), min(s_of(b) + 1, len(g2) - 1)
    out = [settle(fall(*args, g2, ia, ib, v0, vt, 90., 0., 5.))]
    drop = out[0][0, 1] - out[0][-1, 1]
    if drop > 35 and Q > .04:
        # side strands: parcels that leave the lip a little to the side and at another angle
        t = tangents(gaussian_filter1d(g2, 3, axis=0, mode="nearest")); nr = np.stack([-t[:, 1], t[:, 0]], 1)
        rng = np.random.default_rng(int(abs(p[a, 0] * 7 + p[a, 1] * 13)))
        w0 = 1.7 * math.sqrt(Q) + .35
        side = 1 if rng.random() < .5 else -1
        for i in range(6 if Q > .1 else 4):
            side = -side
            k = side * (i // 2 + 1) / 3
            ramp = np.clip((np.arange(len(g2)) - ia) / 30, .12, 1)[:, None]
            gs = g2 + nr * ramp * k * (w0 * .5 + drop * .035) * rng.uniform(.7, 1.3)
            q = settle(fall(*args, gs, ia, ib, v0 * rng.uniform(.65, 1.2), vt * rng.uniform(.8, 1.02), 90., k * rng.uniform(.15, .4), 2.5))
            if len(q) > 12 and q[0, 1] - q[-1, 1] > .6 * drop:
                out.append(q)
    return out


def settle(path):
    """Cut the path where the parcel has reached its lowest point (plunge pools trap it)."""
    y = path[:, 1]
    k = int(np.argmax(y - y.min() < .35))
    return path[:max(k, min(8, len(path))) + 1]


def post(path, Q, ter):
    """Resample the parcel path and measure how far it stands off the rock."""
    x, y, z, sp, hit, t = path.T
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1))]
    step = float(np.clip(s[-1] / 90, 1.2, 4.))
    q = np.linspace(0, s[-1], max(int(s[-1] / step), 4) + 1)
    P = np.column_stack([np.interp(q, s, c) for c in (x, y, z, sp, hit, t)])
    P[:, 0] = gaussian_filter1d(P[:, 0], .8, mode="nearest"); P[:, 2] = gaussian_filter1d(P[:, 2], .8, mode="nearest")
    # outward direction of the wall: smoothed downhill direction of the terrain, else the travel direction
    e = 3.
    gx = ter.h(P[:, 0] + e, P[:, 2]) - ter.h(P[:, 0] - e, P[:, 2]); gz = ter.h(P[:, 0], P[:, 2] + e) - ter.h(P[:, 0], P[:, 2] - e)
    trav = P[-1, [0, 2]] - P[0, [0, 2]]; trav = trav / max(np.hypot(*trav), 1e-6)
    o = -np.column_stack([gx, gz]); o = gaussian_filter1d(o, 4, axis=0, mode="nearest") + trav * .5
    o /= np.maximum(np.linalg.norm(o, axis=1), 1e-6)[:, None]
    back = np.arange(0, 45, .5)
    hb = ter.h(P[:, 0, None] - o[:, 0, None] * back, P[:, 2, None] - o[:, 1, None] * back)
    solid = hb >= P[:, 1, None] - .3
    stand = np.where(solid.any(1), back[solid.argmax(1)], 45.)
    free = (P[:, 4] < .5) & (stand > .6)
    fell = np.zeros(len(P)); acc = 0.
    for i in range(1, len(P)):
        acc = acc + (P[i - 1, 1] - P[i, 1]) if free[i] else max(acc - 3. * (q[i] - q[i - 1]), 0)
        fell[i] = acc
    w0 = float(np.clip(1.7 * math.sqrt(Q) + .35, .5, 9))
    w = w0 + np.where(free, .075 * fell, .05 * fell) + .012 * (P[0, 1] - P[:, 1])
    w = gaussian_filter1d(w, 1.5, mode="nearest")
    return np.column_stack([P[:, :3], w, P[:, 3], np.where(free, stand, np.minimum(stand, .5)), P[:, 5], free.astype(float), o])


def cls_of(Q):
    return int(np.searchsorted([.03, .12, .5, 2.], Q))


def init(shared, acc, rpoly, nodes):
    G["nodes"] = nodes; G["ter"] = Terrain(shared); G["acc"] = acc; G["rpoly"] = rpoly; G["rtree"] = shapely.STRtree(rpoly) if rpoly else None


def main():
    t0 = time.time()
    osmd, shared, flowf, pub, work = sys.argv[1:6]
    pub, work = Path(pub), Path(work)
    o = Osm(osmd)
    acc = np.load(flowf)["acc"]
    G["acc"] = acc
    ter = Terrain(shared)
    # water areas
    rpoly, lakes = [], []
    for e in o.els["water"]:
        tg = e.get("tags", {})
        if tg.get("natural") != "water":
            continue
        if e["type"] == "way":
            pg = [Polygon(g) for g, _ in parts(e["geometry"]) if len(g) > 3]
        else:
            ol = [LineString(g) for m in e["members"] if m.get("geometry") and m["role"] != "inner" for g, _ in parts(m["geometry"])]
            il = [LineString(g) for m in e["members"] if m.get("geometry") and m["role"] == "inner" for g, _ in parts(m["geometry"])]
            pg = list(shapely.polygonize(ol).geoms)
            hol = shapely.union_all(list(shapely.polygonize(il).geoms)) if il else None
            if hol is not None:
                pg = [q.difference(hol) for q in pg]
        for q in pg:
            q = q if q.is_valid else q.buffer(0)
            q = q.intersection(shapely.box(-LIMIT, -LIMIT, LIMIT, LIMIT))
            for u in ([q] if q.geom_type == "Polygon" else [v for v in getattr(q, "geoms", []) if v.geom_type == "Polygon"]):
                if u.area < 20:
                    continue
                if tg.get("water") in ("river", "stream", "canal"):
                    rpoly.append(u)
                else:
                    lakes.append((tg.get("name"), tg.get("water") or "water", u))
    W, ch = chains(o)
    meta = [dict(hid=w["hid"], dry=w["tg"].get("intermittent") == "yes", name=w["tg"].get("name"), L=w["L"], kind=w["tg"]["waterway"], id=w["id"]) for w in W]
    jobs = [(k, p, w, meta) for k, (p, w, r) in enumerate(ch)]
    print("ways", len(W), "chains", len(ch), "river areas", len(rpoly), "lakes", len(lakes), round(time.time() - t0, 1), "s", flush=True)
    nodes = [(tg.get("name"), tg.get("height"), p, e["id"]) for e, tg, p in o.pts("water", "waterway", ("waterfall",)) if (np.abs(p) < LIMIT).all()]
    with Pool(3, init, (shared, acc, rpoly, [q[2] for q in nodes])) as pool:
        S = pool.map(stream, jobs, chunksize=8)
        fj, fid = [], []
        for r in S:
            for a, b, drop, cliff in r["falls"]:
                fj.append((r, a, b)); fid.append((r["k"], a, b))
        paths = pool.map(simulate, fj, chunksize=4)
    print("streams", len(S), "fall candidates", len(fj), round(time.time() - t0, 1), "s", flush=True)
    falls = []
    for (r, a, b), bundle in zip(fj, paths):
        path = bundle[0]
        if len(path) < 8 or path[0, 1] - path[-1, 1] < 5:
            continue
        Q = float(np.median(r["Q"][a:b + 1]))
        P = post(path, Q, ter)
        strands = []
        for q in bundle[1:]:
            q = post(q, Q / 5, ter)
            strands.append(q)
        falls.append(dict(chain=r["k"], a=a, b=b, P=P, Q=Q, strands=strands, name=None, tag=None, nodes=[], sname=r["wname"][a] or r["wname"][b]))
    for nm, ht, p, i in nodes:
        best, bd = None, 70.
        for f in falls:
            d = np.hypot(f["P"][:, 0] - p[0], f["P"][:, 2] - p[1]).min()
            if d < bd:
                best, bd = f, d
        if best is None:
            print("  no cliff found for", nm, p.round().tolist(), ht)
            continue
        best["nodes"].append(i)
        if nm:
            best["name"] = nm; best["tag"] = ht
    falls.sort(key=lambda f: -(f["P"][0, 1] - f["P"][-1, 1]) * f["Q"] ** .4)
    # binary payload
    rows, meta_s, meta_f = [], [], []
    n = 0
    byk = {r["k"]: r for r in S}
    hidden = {k: r["hid"].copy() for k, r in byk.items()}
    for f in falls:
        hidden[f["chain"]] = hidden[f["chain"]].copy()
    flag = {k: np.where(r["hid"], 1., 0.) for k, r in byk.items()}
    for f in falls:
        flag[f["chain"]][f["a"] + 1:f["b"]] = 2.
    for r in S:
        k = r["k"]
        m = len(r["p"])
        # thin out straight, calm reaches
        t = tangents(r["p"])
        rows.append(np.column_stack([r["p"][:, 0], r["y"], r["p"][:, 1], r["w"], r["v"], r["sl"], r["d"], flag[k], t]))
        kind = "river" if r["river"] else "stream"
        meta_s.append(dict(id=k, name=r["name"], kind=kind, cls=cls_of(float(np.median(r["Q"]))), flow=round(float(r["Q"][-1]), 3), dry=r["dry"], start=n, count=m,
                           length=round(float(r["d"][-1]), 1), bbox=[round(float(v), 1) for v in (*r["p"].min(0), *r["p"].max(0))]))
        n += m
    for i, f in enumerate(falls):
        P = f["P"]
        rows.append(P)
        drop = float(P[0, 1] - P[-1, 1]); fr = P[:, 7] > .5
        fd = float(-(np.diff(P[:, 1]) * fr[1:]).sum())
        # longest single free drop
        run = best = 0.
        for q in range(1, len(P)):
            run = run + P[q - 1, 1] - P[q, 1] if fr[q] else 0.
            best = max(best, run)
        f.update(drop=drop, free=fd, best=best)
        nm = f["name"] or (f["sname"] + " fall" if f["sname"] else None)
        meta_f.append(dict(id=i, name=nm, stream=f["chain"], cls=cls_of(f["Q"]), flow=round(f["Q"], 3), drop=round(drop, 1), freeDrop=round(fd, 1), longestFree=round(best, 1),
                           lip=[round(float(v), 2) for v in P[0, :3]], foot=[round(float(v), 2) for v in P[-1, :3]], widthLip=round(float(P[0, 3]), 2), widthFoot=round(float(P[-1, 3]), 2),
                           maxStandoff=round(float(P[:, 5].max()), 1), fallTime=round(float(P[-1, 6]), 1), out=[round(float(v), 3) for v in P[:, 8:10].mean(0)], start=n, count=len(P), strands=[]))
        n += len(P)
        for q in f["strands"]:
            rows.append(q); meta_f[-1]["strands"].append([n, len(q)]); n += len(q)
    A = np.concatenate(rows).astype("<f4")
    with gzip.GzipFile(pub / "hydro.bin.gz", "wb", 9, mtime=0) as g:
        g.write(A.tobytes())
    lk = []
    for i, (nm, kd, q) in enumerate(lakes):
        ys = ter.h(*np.asarray(q.exterior.segmentize(4).coords).T)
        q2 = q.simplify(.4)
        lk.append(dict(id=i, name=nm, kind=kd, y=round(float(np.percentile(ys, 20)), 2), area=round(q.area), rings=[np.round(np.asarray(c.coords), 1).tolist() for c in (q2.exterior, *q2.interiors)]))
    js = dict(version=1, source="OpenStreetMap contributors (ODbL), swissALTI3D (swisstopo)", bin="hydro.bin.gz", stride=10,
              streamFields=["x", "y", "z", "width", "speed", "slope", "distance", "flag", "tx", "tz"],
              fallFields=["x", "y", "z", "width", "speed", "standoff", "time", "free", "nx", "nz"],
              flags={"0": "open water", "1": "culvert or tunnel", "2": "replaced by a waterfall"}, points=len(A),
              flowClasses=["trickle < 0.03 m3/s", "small < 0.12", "medium < 0.5", "large < 2", "very large"],
              falls=meta_f, streams=meta_s, lakes=lk)
    (pub / "hydro.json").write_text(json.dumps(js, ensure_ascii=False, separators=(",", ":")))
    pickle.dump(dict(S=S, falls=falls, rpoly=[shapely.to_wkb(q) for q in rpoly], lakes=[(a, b, shapely.to_wkb(q)) for a, b, q in lakes], flag=flag), open(work / "hydro.pkl", "wb"))
    print("falls", len(falls), "points", len(A), "json", (pub / "hydro.json").stat().st_size, "bin", (pub / "hydro.bin.gz").stat().st_size, round(time.time() - t0, 1), "s")
    for f, m in list(zip(falls, meta_f))[:400]:
        if f["name"] or m["drop"] > 90:
            print(f"{(m['name'] or '-'):28s} tag {str(f['tag']):5s} drop {m['drop']:6.1f} free {m['freeDrop']:6.1f} longest {m['longestFree']:6.1f} Q {m['flow']:.2f} cls {m['cls']} lip {m['lip']} foot {m['foot']} standoff {m['maxStandoff']} t {m['fallTime']}")


if __name__ == "__main__":
    main()
