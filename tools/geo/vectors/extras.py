"""Buildings the 2021 survey does not contain: OSM-only sheds and barns, the new Schilthornbahn stations,
Top of Europe, the Jungfraujoch research station, Moenchsjochhuette and a hand-built Sphinx observatory.

Synthetic buildings are returned as plain triangles (same form as a CityGML record) so they run through the same
cleaning, eaves and facade steps. The Sphinx is returned finished.
"""
import hashlib, math
import numpy as np, shapely
from shapely.geometry import Point, Polygon, box
from common import Terrain, parts

ROOF, WALL, GABLE, FASCIA, SOFFIT, FLAT, FLOOR, POST = range(8)


def uid(*a):
    return "ID_" + hashlib.sha1(repr(a).encode()).hexdigest()[:32].upper()


def tris_of(poly, y, up=True):
    out = []
    for t in shapely.constrained_delaunay_triangles(poly).geoms:
        c = np.asarray(t.exterior.coords)[:3]
        q = np.column_stack([c[:, 0], [y(*p) for p in c], c[:, 1]])
        n = np.cross(q[1] - q[0], q[2] - q[0])
        out.append(q if (n[1] > 0) == up else q[::-1])
    return out


def prism(poly, y0, ytop):
    """Walls, roof and floor of a polygon. ytop(x, z) must be planar per polygon."""
    poly = shapely.geometry.polygon.orient(poly.simplify(.15), 1)
    T, K = [], []
    for ring in (poly.exterior, *poly.interiors):
        r = np.asarray(ring.coords)
        for a, b in zip(r[:-1], r[1:]):
            A, B = np.array([a[0], y0, a[1]]), np.array([b[0], y0, b[1]])
            C, D = np.array([b[0], ytop(*b), b[1]]), np.array([a[0], ytop(*a), a[1]])
            # exterior ring is CCW in (x, z): outward is to the right of travel
            T += [np.array([A, C, B]), np.array([A, D, C])]; K += [1, 1]
    R = tris_of(poly, ytop); F = tris_of(poly, lambda x, z: y0)
    return T + R + F, K + [0] * len(R) + [2] * len(F)


def gabled(rect, y0, eave, slope):
    """Rectangle with a gable roof, ridge along the long side."""
    r = np.asarray(shapely.geometry.polygon.orient(rect, 1).exterior.coords)[:4]
    if np.hypot(*(r[1] - r[0])) < np.hypot(*(r[2] - r[1])):
        r = np.roll(r, -1, 0)
    w = np.hypot(*(r[2] - r[1])); rh = eave + w / 2 * math.tan(math.radians(slope))
    m1, m2 = (r[1] + r[2]) / 2, (r[3] + r[0]) / 2
    P = lambda p, y: np.array([p[0], y, p[1]])
    T = []
    for a, b in ((r[0], r[1]), (r[2], r[3])):
        T += [np.array([P(a, y0), P(b, eave), P(b, y0)]), np.array([P(a, y0), P(a, eave), P(b, eave)])]
    for a, b, m in ((r[1], r[2], m1), (r[3], r[0], m2)):
        T += [np.array([P(a, y0), P(b, eave), P(b, y0)]), np.array([P(a, y0), P(a, eave), P(b, eave)]), np.array([P(a, eave), P(m, rh), P(b, eave)])]
    K = [1] * len(T)
    for q in ((P(r[0], eave), P(r[1], eave), P(m1, rh), P(m2, rh)), (P(r[2], eave), P(r[3], eave), P(m2, rh), P(m1, rh))):
        for t in (np.array([q[0], q[1], q[2]]), np.array([q[0], q[2], q[3]])):
            n = np.cross(t[1] - t[0], t[2] - t[0])
            T.append(t if n[1] > 0 else t[::-1]); K.append(0)
    F = tris_of(Polygon(r), lambda x, z: y0)
    return T + F, K + [2] * len(F)


def ground_range(ter, p, grow=.6):
    c = np.asarray(p.buffer(grow).exterior.segmentize(1.5).coords)
    h = ter.h(c[:, 0], c[:, 1])
    return float(np.percentile(h, 3)), float(np.percentile(h, 97))


# The new Schilthornbahn stations, outlines read off the 2024 aerial photo. height above the highest ground, category style
STATIONS = [
    # the ropes leave at 58 degrees: a tall hall behind, a low deck in front of its open side
    ("Stechelberg", [(-2473.5, 865.1), (-2452.5, 872.7), (-2457.2, 892), (-2477.6, 886.7)], 17.),
    ("Stechelberg deck", [(-2493, 858), (-2473.6, 865.1), (-2477.7, 886.7), (-2496.6, 881.8)], 3.6),
    ("Mürren", [(-3283.1, 588.1), (-3261.1, 593.6), (-3265.7, 614.7), (-3287.7, 608.3)], 13.),
    ("Mürren Birgbahn", [(-3319.8, 589), (-3295.9, 588.1), (-3296.8, 601.8), (-3318.8, 600)], 9.),
    ("Birg", [(-5858, 141), (-5836, 143), (-5837, 166), (-5859, 164)], 10.),
]


def synthetic(osm, ter, dsm, known, known_ids):
    """Yields (T, K, meta, tags) for everything missing in the survey."""
    tree = shapely.STRtree(known)
    out = []

    def emit(T, K, tags, cat=None, **m):
        out.append((np.array(T), np.array(K, np.uint8), dict(id=uid(np.round(T[0], 1).tolist(), len(T)), OBJEKTART="OSM", parts={"x": 1}, CAT=cat, **m), tags))
    placed = []
    for nm, pts, h in STATIONS:
        p = Polygon(pts); lo, hi = ground_range(ter, p)
        cut = p.difference(shapely.union_all([known[j].buffer(.4) for j in tree.query(p)]))
        cut = max(cut.geoms, key=lambda q: q.area) if cut.geom_type == "MultiPolygon" else cut
        T, K = prism(cut.simplify(.4), lo - 3, lambda x, z, y=hi + h: y)
        emit(T, K, {"building": "transportation", "aerialway": "station", "name": nm}, "station", modern=True)
        placed.append(p)
    # Top of Europe: five storeys stepping down the slope, roof heights from the surface model
    for e in osm.els["buildings"]:
        tg = e.get("tags", {})
        if e["type"] != "way" or not ("building" in tg):
            continue
        for g, _ in parts(e["geometry"]):
            if len(g) < 4 or (np.abs(g) > 8180).any():
                continue
            p = Polygon(g)
            p = p if p.is_valid else p.buffer(0)
            if p.is_empty or p.geom_type != "Polygon" or p.area < 6 or tg["building"] in ("ruins", "construction"):
                continue
            nm = tg.get("name", "")
            if nm == "Sphinx":
                continue
            if nm == "Top of Europe":
                for i, (y, z) in enumerate(((3477.5, 1748), (3473.6, 1754), (3469.8, 1760), (3466, 1766), (3461.8, 1782))):
                    q = p.buffer(-.18 * (4 - i)).intersection(box(3600, 1700, 3800, z))  # inset so the steps never share a wall plane
                    q = max(q.geoms, key=lambda a: a.area) if q.geom_type == "MultiPolygon" else q
                    if q.area > 30:
                        T, K = prism(q, 3436., lambda x, zz, y=y: y)
                        emit(T, K, tg, "special", glass=True)
                continue
            if sum(known[j].intersection(p).area for j in tree.query(p)) > .15 * p.area or any(p.intersects(q) for q in placed):
                continue
            lo, hi = ground_range(ter, p)
            c = np.asarray(p.buffer(-.8).exterior.segmentize(2).coords) if p.buffer(-.8).area > 2 and p.buffer(-.8).geom_type == "Polygon" else np.asarray(p.exterior.coords)
            above = float(np.median(dsm.h(c[:, 0], c[:, 1]) - ter.h(c[:, 0], c[:, 1])))
            rect = p.minimum_rotated_rectangle
            fill = p.area / max(rect.area, 1)
            kind = tg["building"]
            lev = tg.get("building:levels")
            rng = np.random.default_rng(e["id"] % (2 ** 32))
            if tg.get("tourism") == "alpine_hut":
                T, K = gabled(rect, lo - 3, lo + max(above, 7.) - 1.2, 26); emit(T, K, tg, "hut"); continue
            if "Forschungsstation" in nm:
                T, K = prism(p, lo - 3, lambda x, z, y=float(np.percentile(dsm.h(c[:, 0], c[:, 1]), 85)): y); emit(T, K, tg, "special", glass=False); continue
            if kind == "roof":
                y = hi + 3.4
                R = tris_of(p.simplify(.2), lambda x, z: y)
                emit(R, [0] * len(R), tg, "station" if p.area > 300 else None, canopy=True); continue
            if lev:
                try:
                    h = 2.8 * float(lev.split(";")[0]) + .6
                except ValueError:
                    h = 3.
            elif above > 2.4:
                h = above
            else:
                h = 9. if p.area > 600 else 6.5 if p.area > 160 else {"residential": 5.4, "farm": 5., "detached": 5.4, "cabin": 3., "garage": 2.6, "garages": 2.6, "shed": 2.3}.get(kind, 2.9 if p.area > 25 else 2.2)
            if fill > .8 and p.area < 420:
                T, K = gabled(rect.buffer(-.35 if p.area > 40 else -.1, join_style="mitre"), lo - 3, max(lo + h, hi + 1.7), float(rng.uniform(19, 27)))
            else:
                T, K = prism(p, lo - 3, lambda x, z, y=max(lo + h, hi + 2.6): y)
            emit(T, K, tg)
    return out


class Mesh:
    """Finished faces in the format of buildings.Out."""

    def __init__(self, ground):
        self.v, self.n, self.uv, self.f, self.tri, self.faces, self.k, self.g = [], [], [], [], [], [], 0, ground

    def quad(self, P, uv, **face):
        P = np.array(P, float); n = np.cross(P[1] - P[0], P[2] - P[0]); n /= np.linalg.norm(n)
        self.v.append(P); self.n.append(np.repeat(n[None], len(P), 0)); self.uv.append(np.array(uv, float)); self.f.append(np.full(len(P), len(self.faces)))
        self.tri.append(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]) + self.k); self.k += len(P); self.faces.append(face)

    def wall(self, a, b, y0, y1, **kw):
        """a to b runs left to right as seen from outside."""
        L = float(np.hypot(b[0] - a[0], b[1] - a[1])); t = ((b[0] - a[0]) / L, (b[1] - a[1]) / L); g = self.g
        self.quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], [(0, y0 - g), (L, y0 - g), (L, y1 - g), (0, y1 - g)],
                  type=WALL, L=L, H=y1 - g, hl=y1 - g, hr=y1 - g, ua=L / 2, g0=kw.pop("g0", 0.), g1=kw.pop("g1", 0.), b0=y0 - g, blocked=0., p0=[a[0], a[1]], t=list(t), n=[-t[1], t[0]],
                  area=L * (y1 - y0), to_ground=True, down=0., **kw)

    def ring(self, pts, y0, y1, **kw):
        """Closed wall around a polygon given CCW in (x, z), so seen from outside it runs right to left."""
        for a, b in zip(pts, np.roll(pts, -1, 0)):
            self.wall(b, a, y0, y1, **kw)

    def cap(self, poly, y, **kw):
        for t in tris_of(poly, lambda x, z: y):
            self.quad(t, [(p[0] - 3900, 1720 - p[2]) for p in t], type=FLAT, L=30., H=12., slope=0., area=poly.area, c=[poly.centroid.x, poly.centroid.y], dir=[0., -1.], **kw)

    def pack(self, b):
        return dict(v=np.concatenate(self.v), n=np.concatenate(self.n), uv=np.concatenate(self.uv), f=np.concatenate(self.f), tri=np.concatenate(self.tri), faces=self.faces, b=b)


def sphinx():
    """The observatory on its rock, 3571 m: hall with a glazed belt, open steel terrace, higher east block, silver dome."""
    M = Mesh(3562.)
    c0, d = np.array([3907.4, 1720.6]), np.array([3921.7 - 3894.1, 1712.8 - 1717.8]); d = d / np.hypot(*d); e = np.array([-d[1], d[0]])
    P = lambda a, b: c0 + d * a + e * b                     # a east along the ridge, b towards the glacier (south)
    rect = lambda a0, a1, b0, b1: np.array([P(a0, b0), P(a1, b0), P(a1, b1), P(a0, b1)])
    ccw = lambda r: r if Polygon(r).exterior.is_ccw else r[::-1]
    hall = ccw(rect(-13.6, 14.8, -4.6, 5.2)); upper = ccw(rect(-12.8, 3.6, -3.9, 4.6)); east = ccw(rect(2.6, 14., -4.2, 4.6))
    M.ring(hall, 3548., 3572.2, sp="stone"); M.cap(Polygon(hall), 3572.2, sp="deck")
    M.ring(upper, 3572.2, 3577.8, sp="glass"); M.cap(Polygon(upper), 3577.8, sp="deck")
    M.ring(east, 3572.2, 3581.8, sp="metal"); M.cap(Polygon(east), 3581.8, sp="deck")
    small = ccw(rect(-13.2, -8.6, -2.4, 2.8)); M.ring(small, 3577.8, 3580.8, sp="metal"); M.cap(Polygon(small), 3580.8, sp="deck")
    # cantilevered grating terrace around the hall
    ter_o = ccw(rect(-17., 20.5, -7.6, 8.4)); y1 = 3572.5
    M.ring(ter_o, y1 - .35, y1, sp="steel"); M.cap(Polygon(ter_o), y1, sp="grating")
    q = np.array(ter_o); M.quad([(p[0], y1 - .35, p[1]) for p in q], [(p[0] - 3900, p[1] - 1720) for p in q], type=SOFFIT, L=30., H=12., slope=0., area=300., sp="grating")
    # drum and dome
    o = P(6.2, -.2); R = 3.1; seg = 24
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False); circ = np.column_stack([o[0] + R * np.cos(ang), o[1] + R * np.sin(ang)])
    M.ring(circ, 3581.8, 3584.6, sp="dome")
    for k in range(6):
        a0, a1 = np.pi / 2 * k / 6, np.pi / 2 * (k + 1) / 6
        for i in range(seg):
            t0, t1 = ang[i], ang[(i + 1) % seg] + (2 * np.pi if i == seg - 1 else 0)
            S = lambda a, t: (o[0] + R * np.cos(a) * np.cos(t), 3584.6 + R * np.sin(a), o[1] + R * np.cos(a) * np.sin(t))
            Q = [S(a0, t1), S(a0, t0), S(a1, t0), S(a1, t1)] if k < 5 else [S(a0, t1), S(a0, t0), S(a1, t0)]
            j = len(M.v)
            M.quad(Q, [(t1 * R, a0 * R), (t0 * R, a0 * R), (t0 * R, a1 * R), (t1 * R, a1 * R)][:len(Q)], type=ROOF, L=2 * np.pi * R, H=R * 1.57, slope=45., area=1., c=[float(o[0]), float(o[1])], dir=[0., -1.], sp="dome")
            c = np.array([o[0], 3584.6, o[1]]); n = M.v[j] - c; M.n[j] = n / np.linalg.norm(n, axis=1)[:, None]
    foot = Polygon(hall)
    import json
    b = dict(id="ID_5F1A9B2C000000000000000000000001", key="custom", art="Sphinx", cat=8, seed=0x5f1a9b2c, ground=3562., tmax=3570., top=3587.7, eave=3577.8, area=foot.area,
             cx=float(foot.centroid.x), cz=float(foot.centroid.y), half=[14.2, 4.9], ax=[float(d[0]), float(d[1])], flat=True, ext=0, open=False, name="Sphinx", osm="yes", levels=None,
             foot=shapely.to_wkb(foot), roof=shapely.to_wkb(Polygon(ter_o)))
    rails = [np.array(ter_o), y1], [np.array(ccw(rect(-13.6, 3.4, -4.4, 5.))), 3577.8], [np.array(east), 3581.8]
    b["rails"] = [(r.tolist(), y) for r, y in rails]
    return M.pack(b)
