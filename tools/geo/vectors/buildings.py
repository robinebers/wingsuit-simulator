"""Stage 1 of the building pipeline: clean planar faces with facade coordinates from swissBUILDINGS3D.

Every wall becomes one planar polygon with (u, v) = metres along the wall and metres above the building's ground.
Every roof plane becomes a closed slab: tiled top, wooden underside and fascia boards. Missing eaves are extruded.
usage: python -I buildings.py <parsed_dir> <osm_dir> <shared_dir> <out.pkl>
"""
import json, math, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, shapely
from shapely.geometry import Polygon, Point, LineString
from common import Osm, Terrain, parts

# surface types
ROOF, WALL, GABLE, FASCIA, SOFFIT, FLAT, FLOOR, POST = range(8)
# categories
CHALET, BARN, HOTEL, STATION, INFRA, CHURCH, HUT, TANK, SPECIAL, BRIDGE, RETAIN, GARAGE = range(12)
CAT_NAMES = ["chalet", "barn", "hotel", "station", "infrastructure", "church", "hut", "tank", "special", "bridge", "retaining_wall", "garage"]
SLAB = {CHALET: .24, BARN: .16, HOTEL: .30, STATION: .28, INFRA: .22, CHURCH: .16, HUT: .22, TANK: .05, SPECIAL: .3, BRIDGE: .2, RETAIN: .02, GARAGE: .16}
EAVE = {CHALET: 1.05, BARN: .8, HOTEL: .9, STATION: .8, INFRA: .35, CHURCH: .45, HUT: .8, TANK: 0., SPECIAL: 0., BRIDGE: .5, RETAIN: 0., GARAGE: .4}

G = {}


def normals(T):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    l = np.linalg.norm(n, axis=1)
    return n / np.maximum(l, 1e-12)[:, None], l / 2


def group(T, N, cosang, dist):
    """Connected components of nearly coplanar triangles that share an edge."""
    n = len(T)
    _, inv = np.unique(np.round(T.reshape(-1, 3) * 1000).astype(np.int64), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3).tolist()
    C = T.mean(1)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    edge = {}
    for t in range(n):
        f = F[t]
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            e = (a, b) if a < b else (b, a)
            lst = edge.setdefault(e, [])
            for s in lst:
                if N[t] @ N[s] > cosang and abs(N[s] @ (C[t] - C[s])) < dist and abs(N[t] @ (C[t] - C[s])) < dist:
                    ra, rb = find(t), find(s)
                    if ra != rb:
                        par[ra] = rb
            lst.append(t)
    lab = [find(i) for i in range(n)]
    u = {v: k for k, v in enumerate(dict.fromkeys(lab))}
    return np.array([u[v] for v in lab])


def polys_of(g):
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def triangulate(poly):
    """Vertex array (n,2) and CCW triangles of a polygon with holes."""
    ext = np.asarray(poly.exterior.coords)[:-1]
    if len(poly.interiors) == 0 and len(ext) <= 4:
        if not poly.exterior.is_ccw:
            ext = ext[::-1]
        if len(ext) == 3:
            return ext, np.array([[0, 1, 2]])
        # quad: pick the diagonal that keeps both halves positive
        def ar(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if ar(ext[0], ext[1], ext[2]) > 1e-9 and ar(ext[0], ext[2], ext[3]) > 1e-9:
            return ext, np.array([[0, 1, 2], [0, 2, 3]])
        if ar(ext[1], ext[2], ext[3]) > 1e-9 and ar(ext[1], ext[3], ext[0]) > 1e-9:
            return ext, np.array([[1, 2, 3], [1, 3, 0]])
    tr = [np.asarray(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(poly).geoms]
    if not tr:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    P = np.concatenate(tr)
    V, inv = np.unique(np.round(P, 6), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    F[cr < 0] = F[cr < 0][:, ::-1]
    return V, F[np.abs(cr) > 1e-9]


def clean_ring(r, tol=0.004):
    """Drop repeated and collinear points of an open ring."""
    keep = []
    n = len(r)
    for i in range(n):
        if not keep or np.hypot(*(r[i] - keep[-1])) > 1e-3:
            keep.append(r[i])
    if len(keep) > 2 and np.hypot(*(keep[0] - keep[-1])) < 1e-3:
        keep.pop()
    return np.array(keep)


def offset_ring(r, d):
    """Move every edge of a CCW ring outward by its own distance; corners are mitred."""
    n = len(r)
    e = np.roll(r, -1, 0) - r
    e /= np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]
    nrm = np.stack([e[:, 1], -e[:, 0]], 1)
    out = r.copy()
    for i in range(n):
        a, b = i - 1, i
        if d[a] == 0 and d[b] == 0:
            continue
        cr = e[a][0] * e[b][1] - e[a][1] * e[b][0]
        pa, pb = r[i] + nrm[a] * d[a], r[i] + nrm[b] * d[b]
        if abs(cr) < 0.08:
            out[i] = r[i] + (nrm[a] * d[a] + nrm[b] * d[b]) / 2
            continue
        t = ((pb[0] - pa[0]) * e[b][1] - (pb[1] - pa[1]) * e[b][0]) / cr
        q = pa + e[a] * t
        if np.hypot(*(q - r[i])) > 2.6 * max(d[a], d[b]):
            q = r[i] + nrm[a] * d[a] + nrm[b] * d[b]
        out[i] = q
    return out


class Out:
    """Face soup of one building: vertices carry position, normal, uv and a local face index."""

    def __init__(self):
        self.v, self.n, self.uv, self.f, self.tri, self.faces = [], [], [], [], [], []
        self.nv = 0

    def add(self, P, nrm, uv, tri, **face):
        if len(tri) == 0:
            return None
        k = len(self.faces)
        self.faces.append(face)
        self.v.append(P); self.uv.append(uv)
        self.n.append(np.broadcast_to(nrm, P.shape).copy())
        self.f.append(np.full(len(P), k))
        self.tri.append(np.asarray(tri) + self.nv)
        self.nv += len(P)
        return k

    def pack(self):
        return {"v": np.concatenate(self.v), "n": np.concatenate(self.n), "uv": np.concatenate(self.uv),
                "f": np.concatenate(self.f), "tri": np.concatenate(self.tri), "faces": self.faces}


def categorize(meta, tags, pois, area, height, flat):
    art = meta["OBJEKTART"]
    if meta.get("CAT"):
        return CAT_NAMES.index(meta["CAT"])
    if art == "Lagertank" or art == "Hochkamin":
        return TANK
    if art in ("Kapelle", "Sakrales Gebaeude"):
        return CHURCH if area < 650 else HOTEL  # one record in Wengen joins a chapel with the hotels around it
    if art == "Bruecke gedeckt":
        return BRIDGE
    if art == "Mauer gross":
        return RETAIN
    if art == "Treibhaus":
        return INFRA
    b = tags.get("building", "")
    if tags.get("aerialway") == "station" or tags.get("railway") == "station" or b in ("train_station", "transportation"):
        return STATION
    if art in ("Flugdach",):
        return STATION
    if b in ("church", "chapel"):
        return CHURCH
    poi = {p.get("tourism") for p in pois} | {tags.get("tourism")}
    if "alpine_hut" in poi or "wilderness_hut" in poi:
        return HUT
    if "hotel" in poi or b == "hotel" or ("hostel" in poi and area > 200):
        return HOTEL if (area > 220 or height > 11) else CHALET
    if b in ("barn", "farm_auxiliary", "sty", "stable", "cowshed"):
        return BARN
    if b in ("garage", "garages", "shed", "roof", "carport", "service", "kiosk", "toilets", "hut"):
        return GARAGE if area < 140 else INFRA
    if b in ("industrial", "warehouse", "commercial", "retail", "parking", "hangar", "sports_centre", "supermarket", "fire_station", "greenhouse"):
        return INFRA if (flat or area > 350) else CHALET
    if b in ("school", "civic", "public", "office", "hospital"):
        return HOTEL if area > 180 else CHALET
    if b in ("residential", "house", "detached", "apartments", "cabin", "farm", "chalet", "restaurant", "reception"):
        if area > 420 and height > 12:
            return HOTEL
        return CHALET if area > 22 else GARAGE
    if area < 32 or height < 2.8:
        return GARAGE
    if area > 600:
        return HOTEL if height > 12 else INFRA
    if area < 75 and height < 7.5:
        return BARN
    return CHALET


def process(job):
    key, i0, T, K, meta, tags, pois = job
    ter = G["ter"]
    N, A = normals(T)
    ok = A > 5e-4
    T, K, N, A = T[ok], K[ok], N[ok], A[ok]
    if len(T) == 0:
        return None
    seed = int(meta["id"].replace("ID_", "").replace("-", "")[:8] or "0", 16)
    rng = np.random.default_rng(seed)
    roofish = (K == 0) | (K == 3)
    R, RN = T[roofish & (np.abs(N[:, 1]) >= .05)], N[roofish & (np.abs(N[:, 1]) >= .05)]
    W = np.concatenate([T[K == 1], T[roofish & (np.abs(N[:, 1]) < .05)]])
    Gt = T[K == 2]
    if len(R) == 0:
        return None
    if (RN[:, 1] < 0).all():
        R, RN = R[:, ::-1], -RN
    up = RN[:, 1] > 0
    R, RN = R[up], RN[up]
    rp = shapely.union_all(shapely.polygons(R[:, :, [0, 2]]), grid_size=.001)
    if len(Gt):
        gp = shapely.union_all(shapely.polygons(Gt[:, :, [0, 2]]), grid_size=.001)
        if gp.area < 1 or gp.area < .3 * rp.area:
            gp = rp.buffer(-.5) if rp.buffer(-.5).area > 1 else rp
    else:
        gp = rp.buffer(-.4) if rp.buffer(-.4).area > 1 else rp
    c = rp.centroid
    # ground reference: terrain just outside the footprint
    ring = gp.buffer(.6)
    pts = np.concatenate([np.asarray(p.segmentize(1.).exterior.coords) for p in polys_of(ring)])
    th = ter.h(pts[:, 0], pts[:, 1])
    tmin, tmax = float(np.percentile(th, 3)), float(th.max())
    top = float(R[:, :, 1].max())
    if top < tmin + .8 or meta["OBJEKTART"] == "Unterirdisches Gebaeude":
        return None
    ground = tmin
    area = gp.area
    flat = float((A[roofish & (N[:, 1] > .995)]).sum() / max(A[roofish].sum(), 1e-6)) > .6
    cat = categorize(meta, tags, pois, area, top - ground, flat)
    no_walls = len(W) == 0
    slab, eave = SLAB[cat], EAVE[cat]
    if area < 28:
        slab, eave = min(slab, .12), min(eave, .4)
    out = Out()

    # ---- roofs -----------------------------------------------------------------------------------------------------
    lab = group(R, RN, math.cos(math.radians(3.)), .07)
    RA = normals(R)[1]
    planes = []
    for g in range(lab.max() + 1):
        m = lab == g
        tr = R[m]
        n = (RN[m] * RA[m][:, None]).sum(0)
        n /= np.linalg.norm(n)
        cen = (tr.mean(1) * RA[m][:, None]).sum(0) / RA[m].sum()
        a, b = -n[0] / n[1], -n[2] / n[1]
        cc = cen[1] - a * cen[0] - b * cen[2]
        P3 = tr.reshape(-1, 3)
        for p in polys_of(shapely.union_all(shapely.polygons(tr[:, :, [0, 2]]), grid_size=.001)):
            if p.area < .01:
                continue
            planes.append({"p": p, "n": n, "pl": (a, b, cc), "src": P3})
    if len(W):
        near = [pl for pl in planes if pl["p"].intersection(gp).area > .15 * pl["p"].area or pl["p"].distance(gp) < .3 and pl["p"].area < gp.area]
        planes = near
        gap = gp.buffer(-.12).difference(shapely.union_all([pl["p"].buffer(.12) for pl in planes])) if planes else gp
        wt = W.reshape(-1, 3)
        for q in polys_of(gap):
            q = q.buffer(.1, join_style="mitre").simplify(.05)
            if q.geom_type != "Polygon" or q.area < .6:
                continue
            # highest wall point at every plan position next to the gap
            close = wt[shapely.distance(q, shapely.points(wt[:, [0, 2]])) < .6]
            if len(close) < 3:
                continue
            _, inv = np.unique(np.round(close[:, [0, 2]], 1), axis=0, return_inverse=True)
            tops = np.array([close[inv == k][close[inv == k][:, 1].argmax()] for k in range(inv.max() + 1)])
            y0 = float(np.median(tops[:, 1]))
            sol = (0., 0., y0)
            if len(tops) >= 4:
                A3 = np.column_stack([tops[:, 0] - tops[0, 0], tops[:, 2] - tops[0, 2], np.ones(len(tops))])
                k, *_ = np.linalg.lstsq(A3, tops[:, 1], rcond=None)
                if np.hypot(k[0], k[1]) < 1.2 and np.abs(A3 @ k - tops[:, 1]).max() < 1.:
                    sol = (float(k[0]), float(k[1]), float(k[2] - k[0] * tops[0, 0] - k[1] * tops[0, 2]))
            nn = np.array([-sol[0], 1., -sol[1]]); nn /= np.linalg.norm(nn)
            planes.append({"p": q, "n": nn, "pl": sol, "src": np.full((1, 3), 1e9)})
        if not planes:
            return None
    edges = {}
    for pl in planes:
        rings = [np.asarray(pl["p"].exterior.coords)[:-1]] + [np.asarray(q.coords)[:-1] for q in pl["p"].interiors]
        rr = []
        for k, r in enumerate(rings):
            r = clean_ring(r)
            if len(r) < 3:
                if k == 0:
                    rr = []
                    break
                continue
            ccw = np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]) > 0
            if ccw != (k == 0):
                r = r[::-1]
            d2 = ((r[:, None, :] - pl["src"][None, :, [0, 2]]) ** 2).sum(2)
            j = d2.argmin(1)
            y = np.where(d2[np.arange(len(r)), j] < 4e-5, pl["src"][j, 1], pl["pl"][0] * r[:, 0] + pl["pl"][1] * r[:, 1] + pl["pl"][2])
            rr.append((r, y))
        pl["rings"] = rr
        for r, y in rr:
            q = np.round(np.column_stack([r, y]) * 50).astype(int)
            for a, b in zip(q, np.roll(q, -1, 0)):
                ka, kb = tuple(a), tuple(b)
                e = (ka, kb) if ka < kb else (kb, ka)
                edges[e] = edges.get(e, 0) + 1
    nb = G["tree"].query(rp.buffer(2.5))
    others = shapely.union_all([G["foot"][j] for j in nb if G["fid"][j] != meta["id"]])
    roof_faces = []
    n_ext = 0
    for pl in planes:
        if not pl["rings"]:
            continue
        n = pl["n"]
        slope = math.degrees(math.acos(min(1, n[1])))
        a, b, cc = pl["pl"]
        newr = []
        free = []
        for k, (r, y) in enumerate(pl["rings"]):
            q = np.round(np.column_stack([r, y]) * 50).astype(int)
            m = len(r)
            fr = np.zeros(m, bool); d = np.zeros(m)
            e = np.roll(r, -1, 0) - r
            L = np.linalg.norm(e, axis=1)
            nr = np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(L, 1e-9)[:, None]
            for i in range(m):
                ka, kb = tuple(q[i]), tuple(q[(i + 1) % m])
                fr[i] = edges[(ka, kb) if ka < kb else (kb, ka)] < 2
                if not fr[i] or k > 0 or eave <= 0 or L[i] < .35 or no_walls or slope > 62:
                    continue
                mid = r[i] + e[i] * .5
                if gp.contains(Point(mid + nr[i] * .3)):
                    continue  # a step inside the building, not an outer edge
                ov = min(gp.distance(Point(r[i] + e[i] * s)) for s in (.2, .5, .8))
                want = eave if slope > 4 else min(eave, .25)
                if ov > .45 * want:
                    continue
                ext = want - ov
                if not others.is_empty and others.intersects(LineString([r[i] + nr[i] * (ext + .3), r[i] + e[i] + nr[i] * (ext + .3)])):
                    ext = .04
                d[i] = max(ext, 0)
            r2, y2 = r, y
            if (d > 0).any():
                r2 = offset_ring(r, d)
                p2 = Polygon(r2)
                if p2.is_valid and p2.area >= Polygon(r).area:
                    moved = np.linalg.norm(r2 - r, axis=1) > 1e-6
                    y2 = np.where(moved, y + a * (r2[:, 0] - r[:, 0]) + b * (r2[:, 1] - r[:, 1]), y)
                    n_ext += 1
                else:
                    r2 = r
            newr.append((r2, y2)); free.append(fr)
        poly = Polygon(newr[0][0], [q[0] for q in newr[1:]])
        if not poly.is_valid:
            newr = [q for q in pl["rings"]]
            poly = Polygon(newr[0][0], [q[0] for q in newr[1:]])
            if not poly.is_valid:
                poly = poly.buffer(0)
                if poly.geom_type != "Polygon" or poly.is_empty:
                    continue
        V, F = triangulate(poly)
        if len(F) == 0:
            continue
        allr = np.concatenate([q[0] for q in newr]); ally = np.concatenate([q[1] for q in newr])
        d2 = ((V[:, None] - allr[None]) ** 2).sum(2); j = d2.argmin(1)
        Y = np.where(d2[np.arange(len(V)), j] < 1e-6, ally[j], a * V[:, 0] + b * V[:, 1] + cc)
        # in-plane axes: v up the slope, u to the right when looking at the roof from outside
        g2 = np.array([a, b])
        gl = np.hypot(*g2)
        if gl > .02:
            vh = g2 / gl; sl = math.sqrt(1 + gl * gl)
        else:
            w = G["yaw"](gp); vh = np.array([math.sin(w), -math.cos(w)]); sl = 1.
        uh = np.array([-vh[1], vh[0]])
        us, vs = V @ uh, V @ vh * sl
        u0, v0 = us.min(), vs.min()
        uv = np.stack([us - u0, vs - v0], 1)
        ty = FLAT if slope < 4 else ROOF
        fc = dict(type=ty, L=float(np.ptp(us)), H=float(np.ptp(vs)), slope=slope, area=float(poly.area / n[1]),
                  c=[poly.centroid.x, poly.centroid.y], dir=[float(vh[0]), float(vh[1])])
        P = np.column_stack([V[:, 0], Y, V[:, 1]])
        out.add(P, n, uv, F[:, ::-1], **fc)
        roof_faces.append((poly, a, b, cc, slope))
        tv = min(slab / max(n[1], .35), .45) if cat != RETAIN else 0
        if tv <= 0:
            continue
        out.add(P - [0, tv, 0], -n, uv, F, type=SOFFIT, L=fc["L"], H=fc["H"], slope=slope, area=fc["area"])
        for (r, y), fr in zip(newr, free):
            m = len(r)
            for i in range(m):
                if not fr[i]:
                    continue
                p, q2 = r[i], r[(i + 1) % m]
                L = float(np.hypot(*(q2 - p)))
                if L < .02:
                    continue
                ya, yb = y[i], y[(i + 1) % m]
                nn = np.array([(q2 - p)[1] / L, 0, -(q2 - p)[0] / L])
                Q = np.array([[p[0], ya - tv, p[1]], [q2[0], yb - tv, q2[1]], [q2[0], yb, q2[1]], [p[0], ya, p[1]]])
                # viewed from outside, a CCW ring in (x, z) runs from right to left
                out.add(Q, nn, np.array([[L, 0], [0, 0], [0, tv], [L, tv]]), [[0, 2, 1], [0, 3, 2]],
                        type=FASCIA, L=L, H=tv, rake=abs(ya - yb) / L > .08, eave=abs(ya - yb) / L <= .08 and slope > 6 and min(ya, yb) < y.min() + .15 * max(np.ptp(y), .1))

    # ---- walls -----------------------------------------------------------------------------------------------------
    walls = []
    floor_y = float(Gt[:, :, 1].min()) if len(Gt) else ground - 2
    if len(W):
        WN = normals(W)[0]
        lab = group(W, WN, math.cos(math.radians(3.5)), .12)
        for g in range(lab.max() + 1):
            tr = W[lab == g]
            nn, ar = normals(tr)
            n = (nn * ar[:, None]).sum(0); n[1] = 0
            ln = np.linalg.norm(n)
            if ln < 1e-9 or ar.sum() < .02:
                continue
            n /= ln
            P = tr.reshape(-1, 3)
            t = np.array([n[2], -n[0]])
            s = P[:, [0, 2]] @ t
            i0_, i1_ = s.argmin(), s.argmax()
            p0, p1 = P[i0_, [0, 2]], P[i1_, [0, 2]]
            L = float(np.hypot(*(p1 - p0)))
            sub = [tr]
            if L > .02:
                t = (p1 - p0) / L
                dev = np.abs((P[:, 0] - p0[0]) * -t[1] + (P[:, 2] - p0[1]) * t[0]).max()
                if dev > .15:
                    l2 = group(tr, nn, math.cos(math.radians(.6)), .02)
                    sub = [tr[l2 == q] for q in range(l2.max() + 1)]
            for tr in sub:
                P = tr.reshape(-1, 3)
                s = P[:, [0, 2]] @ np.array([n[2], -n[0]])
                p0, p1 = P[s.argmin(), [0, 2]], P[s.argmax(), [0, 2]]
                L = float(np.hypot(*(p1 - p0)))
                if L < .02:
                    continue
                t = (p1 - p0) / L
                n3 = np.array([-t[1], 0, t[0]])
                uy = np.stack([(tr[:, :, 0] - p0[0]) * t[0] + (tr[:, :, 2] - p0[1]) * t[1], tr[:, :, 1]], 2)
                for p in polys_of(shapely.union_all(shapely.polygons(uy), grid_size=.001)):
                    if p.area < .01:
                        continue
                    walls.append((p, p0, t, n3, L))
    for p, p0, t, n3, L in walls:
        ps = p.simplify(.008)
        if ps.geom_type == "Polygon" and ps.is_valid and ps.area > .01:
            p = ps
        ub = p.bounds
        us = np.linspace(ub[0], ub[2], max(3, int((ub[2] - ub[0]) / 1.5) + 2))
        gx, gz = p0[0] + t[0] * us + n3[0] * .5, p0[1] + t[1] * us + n3[2] * .5
        tw = ter.h(gx, gz)
        V, F = triangulate(p)
        if len(F) == 0:
            continue
        V = V.copy()
        to_ground = ub[1] < tmax + .5
        if to_ground:
            low = V[:, 1] < max(floor_y + .06, ub[1] + .03)
            base = min(float(tw.min()), tmin) - 2.
            V[low, 1] = np.minimum(V[low, 1], base)
        ext = np.asarray(p.exterior.coords)
        yt = ub[3]
        Lw = ub[2] - ub[0]

        def roofline(u):
            c = p.intersection(LineString([(u, ub[1] - 1), (u, ub[3] + 1)]))
            return c.bounds[3] if not c.is_empty else ub[1]
        e = min(.05, Lw * .1)
        hl, hr = roofline(ub[0] + e), roofline(ub[2] - e)
        ap = ext[ext[:, 1] > yt - .02]
        ua = float(ap[:, 0].mean())
        peaked = yt - max(hl, hr) > .35 and Lw > 2.2
        X = np.column_stack([p0[0] + t[0] * V[:, 0], V[:, 1], p0[1] + t[1] * V[:, 0]])
        mid = np.array([p0[0] + t[0] * (ub[0] + Lw / 2), p0[1] + t[1] * (ub[0] + Lw / 2)])
        blocked = 0.
        if not others.is_empty:
            blocked = np.mean([others.contains(Point(p0[0] + t[0] * u + n3[0] * .7, p0[1] + t[1] * u + n3[2] * .7)) for u in us])
        uv = np.stack([V[:, 0] - ub[0], V[:, 1] - ground], 1)
        out.add(X, n3, uv, F, type=GABLE if peaked else WALL, L=float(Lw), H=float(yt - ground), hl=float(hl - ground), hr=float(hr - ground),
                ua=ua - ub[0], g0=float(tw[0] - ground), g1=float(tw[-1] - ground), b0=float(ub[1] - ground), blocked=float(blocked),
                p0=[float(p0[0] + t[0] * ub[0]), float(p0[1] + t[1] * ub[0])], t=[float(t[0]), float(t[1])], n=[float(n3[0]), float(n3[2])],
                area=float(p.area), to_ground=bool(to_ground), down=float(tw.mean() - ter.h(mid[0] + n3[0] * 12, mid[1] + n3[2] * 12)))

    # ---- open roofs need posts ------------------------------------------------------------------------------------
    if no_walls:
        inner = rp.buffer(-.45)
        for p in polys_of(inner):
            r = np.asarray(p.simplify(.4).exterior.segmentize(5.).coords)[:-1]
            for x, z in r:
                y1 = min((a * x + b * z + cc for q, a, b, cc, _ in roof_faces if q.buffer(.05).contains(Point(x, z))), default=None)
                if y1 is None:
                    continue
                y0 = float(ter.h(x, z)) - .6
                if y1 - y0 > 14 or y1 - y0 < 1:
                    continue
                w = .11
                cs = np.array([[x - w, z - w], [x + w, z - w], [x + w, z + w], [x - w, z + w]])
                for i in range(4):
                    a2, b2 = cs[i], cs[(i + 1) % 4]
                    nn = np.array([(b2 - a2)[1], 0, -(b2 - a2)[0]]) / (2 * w)
                    Q = np.array([[a2[0], y0, a2[1]], [b2[0], y0, b2[1]], [b2[0], y1, b2[1]], [a2[0], y1, a2[1]]])
                    out.add(Q, nn, np.array([[2 * w, y0 - ground], [0, y0 - ground], [0, y1 - ground], [2 * w, y1 - ground]]), [[0, 2, 1], [0, 3, 2]],
                            type=POST, L=2 * w, H=y1 - y0)
    if not out.faces:
        return None
    # oriented box of the footprint
    rect = np.asarray(gp.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    l1, l2 = np.hypot(*e1), np.hypot(*e2)
    ax = e1 / l1 if l1 >= l2 else e2 / l2
    walls_f = [f for f in out.faces if f["type"] in (WALL, GABLE) and f["to_ground"]]
    eave_h = float(np.median([min(f["hl"], f["hr"]) for f in walls_f])) if walls_f else top - ground
    res = out.pack()
    res["b"] = dict(id=meta["id"], key=key, art=meta["OBJEKTART"], cat=cat, seed=seed, ground=ground, tmax=tmax, top=top, eave=ground + eave_h, area=area,
                    cx=float(rect[:, 0].mean()), cz=float(rect[:, 1].mean()), half=[max(l1, l2) / 2, min(l1, l2) / 2], ax=[float(ax[0]), float(ax[1])],
                    flat=flat, ext=n_ext, open=no_walls, name=tags.get("name") or next((p["name"] for p in pois if p.get("name")), None),
                    osm=tags.get("building"), levels=tags.get("building:levels"), modern=bool(meta.get("modern")), glass=bool(meta.get("glass")), foot=shapely.to_wkb(gp), roof=shapely.to_wkb(rp))
    return res


def yaw_of(p):
    r = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = r[1] - r[0], r[2] - r[1]
    e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    return math.atan2(e[1], e[0])


def init(shared, foot, fid):
    G["ter"] = Terrain(shared); G["foot"] = foot; G["fid"] = fid; G["tree"] = shapely.STRtree(foot); G["yaw"] = yaw_of


def main():
    t0 = time.time()
    src, osmd, shared, dst = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    o = Osm(osmd)
    og, ot = [], []
    for e in o.els["buildings"]:
        tg = e.get("tags", {})
        if e["type"] == "way" and ("building" in tg or "building:part" in tg):
            for g, _ in parts(e["geometry"]):
                if len(g) > 3:
                    p = Polygon(g)
                    og.append(p if p.is_valid else p.buffer(0)); ot.append(tg)
    otree = shapely.STRtree(og)
    pp, pt = [], []
    for e in o.els["buildings"]:
        tg = e.get("tags", {})
        if e["type"] == "node" and (tg.get("tourism") in ("hotel", "hostel", "guest_house", "alpine_hut", "wilderness_hut", "chalet", "museum") or tg.get("amenity") in ("restaurant", "place_of_worship", "cafe")):
            from common import ll_to_world
            pp.append(Point(*ll_to_world(e["lon"], e["lat"]))); pt.append(tg)
    ptree = shapely.STRtree(pp)
    jobs, seen, foot, fid = [], set(), [], []
    for f in sorted(src.glob("*.npz")):
        z = np.load(f); meta = json.loads(f.with_suffix(".json").read_text())
        o_ = np.argsort(z["bidx"], kind="stable")
        tri, kind, b = z["tri"][o_], z["kind"][o_], z["bidx"][o_]
        st = np.searchsorted(b, np.arange(len(meta) + 1))
        for i, m in enumerate(meta):
            T, K = tri[st[i]:st[i + 1]], kind[st[i]:st[i + 1]]
            if len(T) == 0 or m["id"] in seen:
                continue
            c = T.reshape(-1, 3).mean(0)
            if abs(c[0]) > 8185 or abs(c[2]) > 8185 or not m["parts"]:
                continue
            seen.add(m["id"])
            gt = T[K == 2] if (K == 2).any() else T[K == 0]
            pg = shapely.polygons(gt[:, :, [0, 2]])
            gp = shapely.union_all(pg[shapely.area(pg) > 1e-4], grid_size=.01)
            foot.append(gp); fid.append(m["id"])
            best, tags = 0, {}
            for j in otree.query(gp):
                a = og[j].intersection(gp).area
                if a > best:
                    best, tags = a, ot[j]
            if best < .25 * gp.area:
                tags = {}
            pois = [pt[j] for j in ptree.query(gp.buffer(2)) if gp.buffer(2).contains(pp[j])]
            jobs.append((f.stem, i, T, K, m, tags, pois))
    import extras
    ter = Terrain(shared); dsm = Terrain(shared, dsm=True); dsm.l1 = np.load(Path(shared) / "dsm_L1_2m.npy", mmap_mode="r")
    n0 = len(jobs)
    for T, K, m, tags in extras.synthetic(o, ter, dsm, list(foot), fid):
        gt = T[K == 2] if (K == 2).any() else T[K == 0]
        pg = shapely.polygons(gt[:, :, [0, 2]]); gp = shapely.union_all(pg[shapely.area(pg) > 1e-4], grid_size=.01)
        foot.append(gp); fid.append(m["id"]); jobs.append(("osm", n0, T, K, m, tags, []))
    print("survey", n0, "added", len(jobs) - n0, round(time.time() - t0, 1), "s", flush=True)
    with Pool(3, init, (shared, foot, fid)) as p:
        res = [r for r in p.imap(process, jobs, chunksize=24) if r]
    res.append(extras.sphinx())
    pickle.dump(res, open(dst, "wb"), protocol=5)
    cats = np.bincount([r["b"]["cat"] for r in res], minlength=12)
    print("buildings", len(res), {CAT_NAMES[i]: int(c) for i, c in enumerate(cats)})
    print("tris", sum(len(r["tri"]) for r in res), "verts", sum(len(r["v"]) for r in res), "faces", sum(len(r["faces"]) for r in res),
          "extended roofs", sum(r["b"]["ext"] > 0 for r in res), round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
