"""Stage 2 of the building pipeline: styles, facade layout, detail boxes, bridges, pylons, LOD, cells, binary file.

The window grid is stored per wall face; geometry here and the WGSL facade shader evaluate the same rule (see window()).
Format: docs/assets/vectors.md
usage: python -I pack_buildings.py <work_dir> <shared_dir> <public_world_dir>
"""
import gzip, json, math, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, shapely
from common import Terrain, gzip_blocks
from buildings import (ROOF, WALL, GABLE, FASCIA, SOFFIT, FLAT, FLOOR, POST, CHALET, BARN, HOTEL, STATION, INFRA, CHURCH, HUT, TANK, SPECIAL,
                       BRIDGE, RETAIN, GARAGE, CAT_NAMES, SLAB)

CELL = 256.0
# finishes (wall style)
F_CHALET, F_BOARDS, F_TIMBER, F_BARN, F_PLASTER, F_PLASTER_WOOD, F_STONE, F_SHINGLE, F_SHEET, F_GARAGE, F_MODERN, F_GLASS, F_DOME, F_DECK, F_STEEL, F_CHURCH, F_CONCRETE, F_ROAD, F_RAIL, F_PARKING = range(20)
FINISH = ["chalet", "boards", "timber", "barn", "plaster", "plaster_wood", "stone", "shingle", "sheet", "garage", "modern", "glass", "dome", "deck", "steel", "church", "concrete", "road", "rail", "parking"]
SP = {"stone": F_STONE, "glass": F_GLASS, "metal": F_SHEET, "deck": F_DECK, "steel": F_STEEL, "grating": F_STEEL, "dome": F_DOME}
# roof coverings
R_TILE, R_SLATE, R_METAL, R_SHINGLE, R_GRAVEL, R_DOME, R_DECK = range(7)
# box materials
(M_BEAM, M_TRIM, M_RAIL, M_SLAB, M_GERANIUM, M_PLANTER, M_CHIMNEY, M_CAP, M_GUTTER, M_GUARD, M_FIREWOOD, M_STEEL, M_CONCRETE, M_BARS, M_GLASS,
 M_PAINT, M_POLE, M_INSULATOR, M_RIDGE, M_MOUTH) = range(20)
BOXMAT = ["beam", "trim", "railing", "slab", "geranium", "planter", "chimney", "chimney_cap", "gutter", "snow_guard", "firewood", "steel", "concrete", "bars", "glass", "painted_steel", "pole", "insulator", "ridge", "station_mouth"]
G = {}

lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
srgb = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.clip(c, 1e-9, None) ** (1 / 2.4) - .055)


def hash01(seed, a, b):
    """Same integer hash as hash3() in facade.wgsl."""
    M = 0xFFFFFFFF
    h = ((seed * 0x9E3779B1) ^ (a * 0x85EBCA6B) ^ (b * 0xC2B2AE35)) & M
    h ^= h >> 15; h = (h * 0x2C1B3C6D) & M; h ^= h >> 12; h = (h * 0x297A2D39) & M; h ^= h >> 15
    return (h & 0xFFFF) / 65535.


def roofline(f, u):
    if f["type"] == GABLE:
        ua = min(max(f["ua"], .01), f["L"] - .01)
        return f["hl"] + (f["H"] - f["hl"]) * u / ua if u < ua else f["H"] + (f["hr"] - f["H"]) * (u - ua) / (f["L"] - ua)
    return f["hl"] + (f["hr"] - f["hl"]) * u / f["L"]


def window(f, i, k):
    """Does the window in column i, floor k exist? Mirrors windowExists() in facade.wgsl."""
    uc = (i + .5) * f["L"] / f["cols"]
    sill = k * f["fh"] + f["sill"]; top = sill + f["wh"]
    if min(roofline(f, max(uc - f["ww"] / 2 - .1, 0)), roofline(f, min(uc + f["ww"] / 2 + .1, f["L"]))) < top + .45:
        return False
    if sill < f["g0"] + (f["g1"] - f["g0"]) * uc / f["L"] + .25 or sill < f["b0"] + .2:
        return False
    return hash01(f["seed"], i, k) >= f["miss"] / 255


def door_at(f, b, i, k):
    """True when the entrance door of the wall covers the window in column i, floor k. Mirrors findOpening() in facade.wgsl."""
    if f["cols"] == 0 or b["cat"] in (BARN, BRIDGE) or f.get("fin", b["st"]["finish"]) == F_GARAGE or i != (f["seed"] * 7 + 3) % f["cols"]:
        return False
    cw = f["L"] / f["cols"]; uc = (i + .5) * cw; gr = f["g0"] + (f["g1"] - f["g0"]) * uc / f["L"]
    if abs(f["g0"] - f["g1"]) * cw / f["L"] >= .7 or f["L"] <= 3 or f["b0"] >= gr or roofline(f, uc) <= gr + 2.7:
        return False
    return (f.get("front", False) or hash01(f["seed"], 5, 77) < .55) and k * f["fh"] + f["sill"] < gr + 2.3


def hexc(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255


WOOD = [hexc(c) for c in ("3f2c20", "35261c", "483325", "2b2019", "553f2e", "3b2e25", "624c39", "31261e", "4b382b", "271f19")]
GREYWOOD = [hexc(c) for c in ("4d443c", "3f3731", "594e44", "352e29", "62564a")]
PLASTER = [hexc(c) for c in ("eae7e0", "e6e2d8", "f0ede7", "ded9ce", "eae3d3", "dbd8d1", "e9dcc3", "ece9e4")]
SHUTTER = [hexc(c) for c in ("2f4a33", "2b4a3a", "6e2420", "7a2a22", "4d3322", "3f5a44", "274058", "e4ded2")]
SHUTTER_P = [.27, .13, .2, .1, .13, .08, .03, .06]


def quat(R):
    """Rotation matrix (columns = local axes) to quaternion xyzw."""
    m = R; t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2; q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, .25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2; q = [.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2; q = [(m[0, 1] + m[1, 0]) / s, .25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2; q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, .25 * s, (m[1, 0] - m[0, 1]) / s]
    return q


def basis(x, y):
    x = np.asarray(x, float); x = x / np.linalg.norm(x)
    y = np.asarray(y, float); y = y - x * (x @ y); y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


class Boxes:
    """Oriented boxes and cylinders (axis = local y). tier 0: large structure, 1: balconies, 2: fine detail."""

    def __init__(self):
        self.r = []

    def add(self, c, half, R, mat, tier, cyl=False):
        self.r.append((*c, *half, *quat(R), mat, tier, int(cyl)))

    def beam(self, a, b, w, h, mat, tier, up=(0, 1, 0), cyl=False):
        """Member from a to b, w wide, h high."""
        a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = np.linalg.norm(d)
        if L < .02:
            return
        if cyl:
            y = d / L; x = np.cross(y, [1, 0, 0] if abs(y[0]) < .8 else [0, 0, 1]); x /= np.linalg.norm(x)
            self.add((a + b) / 2, (w / 2, L / 2, h / 2), np.column_stack([x, y, np.cross(x, y)]), mat, tier, True)
            return
        u = np.asarray(up, float)
        if abs(d @ u) / L > .98:
            u = np.array([1., 0, 0])
        self.add((a + b) / 2, (L / 2, h / 2, w / 2), basis(d, u), mat, tier)


class RoofH:
    """Height of the finished roof above a point (top surface)."""

    def __init__(self, r):
        ty = np.array([f["type"] for f in r["faces"]])[r["f"][r["tri"][:, 0]]]
        self.t = r["v"][r["tri"][(ty == ROOF) | (ty == FLAT)]]

    def __call__(self, x, z, low=False):
        if len(self.t) == 0:
            return None
        a, b, c = self.t[:, 0], self.t[:, 1], self.t[:, 2]
        d = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        u = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / d
        v = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / d
        m = (u > -.002) & (v > -.002) & (u + v < 1.002)
        if not m.any():
            return None
        y = (u * a[:, 1] + v * b[:, 1] + (1 - u - v) * c[:, 1])[m]
        return float(y.min() if low else y.max())


def photo_color(poly, slope, dirv):
    """Median roof colour in the photo with the survey sun roughly divided out. Linear RGB or None."""
    p = poly.buffer(-.7)
    if p.is_empty or p.area < 2:
        p = poly
    x0, z0, x1, z1 = p.bounds
    c = p.centroid
    if -4600 < x0 and x1 < 3576 and -4088 < z0 and z1 < 4088:
        im, ox, oz, s = G["o0"], -4608, -4096, .5
    else:
        im, ox, oz, s = G["o1"], -8192, -8192, 2.
    i0, i1 = int((z0 - oz) / s), int(math.ceil((z1 - oz) / s)); j0, j1 = int((x0 - ox) / s), int(math.ceil((x1 - ox) / s))
    i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(max(i1, i0 + 1), im.shape[0]), min(max(j1, j0 + 1), im.shape[1])
    if i1 <= i0 or j1 <= j0:
        return None
    q = np.asarray(im[i0:i1, j0:j1], np.float64)
    X, Z = np.meshgrid(ox + (np.arange(j0, j1) + .5) * s, oz + (np.arange(i0, i1) + .5) * s)
    m = shapely.contains_xy(p, X.ravel(), Z.ravel())
    px = q.reshape(-1, 3)[m] if m.any() else q.reshape(-1, 3)
    med = lin(np.median(px, 0) / 255)
    # sun of the survey flights: south-east, 45 degrees up
    sl = math.radians(slope); sd = (math.sin(math.radians(115)) * .707, .707, -math.cos(math.radians(115)) * .707)
    n = (-dirv[0] * math.sin(sl), math.cos(sl), -dirv[1] * math.sin(sl))
    e = max(sum(a * b for a, b in zip(n, sd)), 0) / .707
    return med * G["grey"] * np.clip(1 / (.18 + .82 * e), .6, 2.2)


def style(b, faces, rng):
    """Finish, colours and storey height of a building."""
    cat = b["cat"]; h = b["eave"] - b["ground"]
    wood = WOOD[rng.integers(len(WOOD))] * rng.uniform(.85, 1.12); plaster = PLASTER[rng.integers(len(PLASTER))]
    shut = SHUTTER[rng.choice(len(SHUTTER), p=SHUTTER_P)]; trim = np.array([.93, .92, .88]) if rng.random() < .82 else wood * 1.5
    fh, pt, fin, has = float(rng.uniform(2.5, 2.75)), 0., F_CHALET, 1
    if cat == CHALET:
        r = rng.random()
        fin = F_CHALET if r < .62 else F_BOARDS if r < .8 else F_TIMBER if r < .93 else F_PLASTER_WOOD
        pt = fh + .1 if fin != F_TIMBER else rng.uniform(.6, 1.1)
        if h > 8.5 and rng.random() < .4:
            pt += fh
        if h > 11 and b["area"] < 170:  # towers and slim blocks are rendered, not timbered
            fin, pt = F_PLASTER, 99.
    elif cat == BARN:
        fin = F_BARN; pt = rng.uniform(.5, 1.5); has = 0
        wood = GREYWOOD[rng.integers(len(GREYWOOD))] * rng.uniform(.85, 1.15) if rng.random() < .7 else wood * .85
    elif cat == GARAGE:
        r = rng.random(); has = 0
        fin = F_BARN if r < .5 else F_GARAGE; pt = .25 if fin == F_BARN else 9.
        wood = GREYWOOD[rng.integers(len(GREYWOOD))] if r < .3 else wood
    elif cat == HOTEL:
        fin = F_PLASTER if rng.random() < .6 or b["area"] > 480 and b["top"] - b["ground"] > 13 else F_PLASTER_WOOD; fh = float(rng.uniform(2.85, 3.15))
        eaves = [min(f["hl"], f["hr"]) for f in faces if f["type"] in (WALL, GABLE) and f["L"] > 4]
        pt = 99. if fin == F_PLASTER else max((np.percentile(eaves, 80) if eaves else h) - fh * 1.1, fh)  # timber on the top storey only
    elif cat == STATION:
        fin = F_MODERN if (b.get("modern") or b["flat"]) else F_CHALET; fh = 3.3; pt = 3.2; has = 0 if fin == F_MODERN else 1
        wood = hexc("6f665b") if b.get("modern") else wood
    elif cat == INFRA:
        fin = F_SHEET if rng.random() < .45 else F_GARAGE if rng.random() < .5 else F_BOARDS; fh = 3.4; pt = 1. if fin != F_GARAGE else 99.; has = 0
    elif cat == CHURCH:
        fin = F_CHURCH; fh = 6.; pt = 99.; has = 0; plaster = PLASTER[2]
    elif cat == HUT:
        fin = F_STONE if rng.random() < .6 else F_SHINGLE; pt = 1.; shut = hexc("8c1f1a"); fh = 2.6
        if b["name"] and "nchsjoch" in b["name"]:
            fin = F_SHINGLE
    elif cat == TANK:
        fin = F_SHEET; has = 0; plaster = hexc(("8a9a8c", "7a5a42", "b9bdb9")[rng.integers(3)])
    elif cat == SPECIAL:
        fin = F_GLASS if b.get("glass") else F_STONE; fh = 3.8; pt = 0.; has = 0; plaster = hexc("b8b4aa")
    elif cat in (BRIDGE,):
        fin = F_TIMBER; has = 0
    elif cat == RETAIN:
        fin = F_CONCRETE; has = 0
    return dict(finish=fin, fh=fh, pt=float(min(pt, 99.)), wood=np.clip(wood, 0, 1), plaster=plaster, shutter=shut, trim=np.clip(trim, 0, 1), shutters=has if rng.random() < .85 or cat == HUT else 0)


def layout(f, b, st, rng):
    """Window grid of a wall face."""
    fin = f.get("fin", st["finish"]); L, H = f["L"], f["H"]
    f["seed"] = int(rng.integers(256)); f["fh"] = st["fh"]
    f["cols"] = f["floors"] = 0; f["ww"], f["wh"], f["sill"] = 1., 1.25, .9; f["miss"] = 20; f["balc"] = 0; f["door"] = 0; f["blockedf"] = f["blocked"] > .34
    if b.get("modern") or fin == F_PARKING:
        return  # closed timber halls: glass on the ground floor and the portals of the ropes only
    if f["blockedf"] or L < 1.7 or H - max(f["b0"], 0) < 1.9:
        return
    cat = b["cat"]
    pitch = 2.5
    if cat in (CHALET, HUT):
        pitch = 2.15 + (b["seed"] % 7) * .11; f["ww"] = .95 + (b["seed"] % 5) * .06; f["wh"] = 1.18; f["sill"] = .88; f["miss"] = 28 if f["type"] == GABLE else 70
    elif cat == HOTEL:
        pitch = 2.7 + (b["seed"] % 5) * .12; f["ww"], f["wh"], f["sill"] = 1.12, 1.5, .8; f["miss"] = 8
    elif cat == BARN:
        pitch = 3.4; f["ww"], f["wh"], f["sill"] = .6, .55, 1.35; f["miss"] = 175
    elif cat == GARAGE:
        pitch = 3.1; f["ww"], f["wh"], f["sill"] = .7, .6, 1.2; f["miss"] = 150
    elif cat == STATION:
        pitch = 3.0; f["ww"], f["wh"], f["sill"] = 1.5, 1.5, .85; f["miss"] = 25
    elif cat == INFRA:
        pitch = 3.6; f["ww"], f["wh"], f["sill"] = 1.6, 1.1, 1.3; f["miss"] = 60
    elif cat == CHURCH:
        pitch = 3.6 if H < 14 else 3.2; f["ww"], f["wh"], f["sill"] = 1.0, 2.9, 1.9; f["miss"] = 10
    elif cat == SPECIAL:
        pitch = 1.6; f["ww"], f["wh"], f["sill"] = 1.45, 2.3, .85; f["miss"] = 0
        if fin == F_STONE:
            pitch, f["ww"], f["wh"], f["sill"], f["miss"] = 2.8, 1.5, 1.4, 1.0, 10
    else:
        return
    f["cols"] = min(int(max(1, round((L - .5) / pitch))), 60); f["floors"] = min(int((H - .3) / f["fh"]) + 1, 24)
    f["ww"] = min(f["ww"], L / f["cols"] - .35)
    if f["ww"] < .4:
        f["cols"] = 0


def detail(r):
    """Styles, layout and boxes of one building."""
    b = r["b"]; rng = np.random.default_rng(b["seed"] ^ 0x5bd1e995)
    st = style(b, r["faces"], rng); B = Boxes()
    # large blocks without a hotel's name: schools, halls, flats. No shutters, hardly any balconies
    plain = b["cat"] == HOTEL and b["osm"] != "hotel" and not b["name"]
    if plain:
        st["shutters"] = 0
    if np.hypot(b["cx"] + 1966, b["cz"] + 3891) < 12 or b["osm"] == "parking":  # park-and-ride garage of Lauterbrunnen
        st["finish"] = F_PARKING; st["fh"] = 2.9; st["pt"] = 99.; st["shutters"] = 0
    g = b["ground"]; cat = b["cat"]
    RH = RoofH(r)
    tri_f = r["f"][r["tri"][:, 0]]
    cols, wts = [], []
    roofs = [i for i, f in enumerate(r["faces"]) if f["type"] in (ROOF, FLAT)]
    for i in roofs:
        f = r["faces"][i]
        if "sp" in f:
            f["fin"] = SP[f["sp"]]; f["rgb"] = np.array([.55, .56, .58]) if f["sp"] == "dome" else np.array([.3, .3, .3]); continue
        t = r["v"][r["tri"][tri_f == i]][:, :, [0, 2]]
        poly = shapely.union_all(shapely.polygons(t), grid_size=.01)
        if poly.geom_type != "Polygon" or poly.is_empty:
            poly = max((q for q in getattr(poly, "geoms", []) if q.geom_type == "Polygon"), key=lambda q: q.area, default=None)
            if poly is None:
                f["rgb"] = None
                continue
        f["poly"] = poly
        c = photo_color(poly, f["slope"], f["dir"])
        f["rgb"] = c
        if c is not None:
            cols.append(c); wts.append(max(f["area"], .1))
    base = np.average(cols, axis=0, weights=wts) if cols else np.array([.12, .1, .09])
    lum = base @ [.2126, .7152, .0722]
    hi, lo = base.max(), base.min(); sat = (hi - lo) / max(hi, 1e-4)
    green = base[1] > 1.12 * base[0] and base[1] > 1.05 * base[2]
    snowy = lum > .62
    planted = green and b["flat"] and b["area"] > 90
    if (green and not planted) or snowy or lum < .012:           # tree crowns, snow or deep shadow over the roof: use a plausible covering instead
        base = lin([hexc(c) for c in ("6d5145", "5b4a42", "6a6764", "57585b")][rng.integers(4)]) if cat != SPECIAL else np.array([.35, .36, .37])
        lum = base @ [.2126, .7152, .0722]; hi, lo = base.max(), base.min(); sat = (hi - lo) / hi
        for i in roofs:
            if "sp" not in r["faces"][i]:
                r["faces"][i]["rgb"] = base
    target = np.clip(lum * .74, .04, .36)
    red = base[0] > 1.22 * base[2] and sat > .2
    kind = R_TILE if red else R_METAL if lum > .27 else R_SLATE
    if cat in (BARN, GARAGE) and not red and rng.random() < .45 and lum < .2:
        kind = R_SHINGLE
    if cat == TANK or (cat == STATION and not red) or cat == HUT:
        kind = R_METAL
    if planted or (b["flat"] and b["area"] > 250 and cat != STATION):
        kind = R_GRAVEL
    for i in roofs:
        f = r["faces"][i]
        if "sp" in f:
            continue
        c = f["rgb"] if f["rgb"] is not None else base
        c = base * .7 + c / max(c @ [.2126, .7152, .0722], 1e-4) * lum * .3
        # haze in the survey photo turns clay tiles pink: give them their orange back
        f["rgb"] = np.clip(c * target / max(lum, 1e-4) * ([1.13, .97, .8] if kind == R_TILE else [1, 1, 1]), .02, .6)
    b["roofkind"] = kind; b["roofrgb"] = np.clip(srgb(np.clip(base * target / max(lum, 1e-4), .02, .6)), 0, 1)
    walls = []
    for i, f in enumerate(r["faces"]):
        if f["type"] in (WALL, GABLE):
            if "sp" in f:
                f["fin"] = SP[f["sp"]]
            layout(f, b, st, rng); walls.append(f)
    # overhang above every wall: soft shadow under the eaves, balcony depth, purlin length
    roof_u = shapely.union_all([r["faces"][i]["poly"] for i in roofs if "poly" in r["faces"][i]]) if any("poly" in r["faces"][i] for i in roofs) else None
    for f in walls:
        f["over"] = 0.
        if roof_u is not None and f["L"] > .5:
            ov = []
            for s in (.25, .5, .75):
                p = np.array(f["p0"]) + np.array(f["t"]) * f["L"] * s; n = np.array(f["n"])
                ray = shapely.LineString([p + n * .05, p + n * 3.5]).intersection(roof_u)
                ray = ray if ray.geom_type == "LineString" else min(getattr(ray, "geoms", [ray]), key=lambda q: q.distance(shapely.Point(p)), default=ray)
                ov.append(ray.length + .05 if not ray.is_empty and ray.distance(shapely.Point(p)) < .3 else 0.)
            f["over"] = float(np.median(ov))
    b["st"] = st
    if cat in (TANK, RETAIN, SPECIAL, BRIDGE) or b["open"]:
        if "rails" in b:
            for ring, y in b["rails"]:
                for p, q in zip(ring, ring[1:] + ring[:1]):
                    a_, b_ = np.array([p[0], y, p[1]]), np.array([q[0], y, q[1]])
                    B.beam(a_ + [0, .55, 0], b_ + [0, .55, 0], .05, 1.05, M_BARS, 1); B.beam(a_ + [0, 1.1, 0], b_ + [0, 1.1, 0], .06, .06, M_STEEL, 1)
        r["boxes"] = np.array(B.r, np.float64).reshape(-1, 13)
        return r
    slab = SLAB[cat] if b["area"] >= 28 else .12
    P3 = lambda f, u, v, d: np.array([f["p0"][0] + f["t"][0] * u + f["n"][0] * d, g + v, f["p0"][1] + f["t"][1] * u + f["n"][1] * d])
    T3 = lambda f: np.array([f["t"][0], 0, f["t"][1]]); N3 = lambda f: np.array([f["n"][0], 0, f["n"][1]])
    big = [f for f in walls if f["to_ground"] and f["L"] > 3.2 and not f["blockedf"]]
    # the show side: gables looking down the valley side win
    front = max(big, key=lambda f: (f["type"] == GABLE) * 3.5 + np.clip(f["down"], -3, 5) + f["L"] * .12, default=None)
    if front is not None and cat in (CHALET, HOTEL, HUT):
        front["front"] = True
    for f in big:
        R = basis(T3(f), (0, 1, 0))       # local x along the wall, y up, z outward
        isf = f.get("front", False)
        # balconies: every storey of a wall uses the same width, so the shader knows where French windows may be
        if cat in (CHALET, HOTEL):
            levels = []
            us = np.linspace(.15, f["L"] - .15, 40); span = [.15, f["L"] - .15]
            for k in range(1, min(f["floors"], 8)):
                pr = (.9 if k == 1 else .72 if k == 2 else .5) if isf else (.16 if cat == CHALET else .3) if f["type"] == WALL and f["L"] > 6 else .1
                if rng.random() > pr * (.2 if plain else 1) or st["finish"] == F_PARKING:
                    continue
                v0 = k * f["fh"]
                okk = np.array([roofline(f, u) > v0 + 2.25 + slab and v0 > f["g0"] + (f["g1"] - f["g0"]) * u / f["L"] + 1.3 and v0 > f["b0"] + .3 for u in us])
                if okk.sum() < 8 or not okk[okk.argmax():len(okk) - okk[::-1].argmax()].all():
                    continue
                n0, n1 = max(span[0], us[okk.argmax()]), min(span[1], us[len(okk) - 1 - okk[::-1].argmax()])
                if n1 - n0 < 2.4:
                    continue
                span = [n0, n1]; levels.append(k)
            u0, u1 = span
            if levels and not isf and u1 - u0 > 7:
                m = rng.uniform(.25, .75) * (u1 - u0) + u0; u0, u1 = max(u0, m - 2.6), min(u1, m + 2.6)
            f["bu"] = (u0, u1)
            D = float(np.clip(f["over"] + .1, .95, 1.45)); w = u1 - u0; mid = (u0 + u1) / 2
            for k in levels:
                v0 = k * f["fh"]
                f["balc"] |= 1 << k
                B.add(P3(f, mid, v0 - .09, D / 2), (w / 2, .07, D / 2), R, M_SLAB, 1)
                B.add(P3(f, mid, v0 - .1, D - .03), (w / 2 + .03, .13, .04), R, M_TRIM, 1)
                iron = cat == HOTEL and b["seed"] % 3 == 0
                rm = M_BARS if iron else M_RAIL
                B.add(P3(f, mid, v0 + .5, D - .05), (w / 2, .44, .022), R, rm, 1)
                Rs = basis(N3(f), (0, 1, 0))
                for u in (u0 + .02, u1 - .02):
                    B.add(P3(f, u, v0 + .5, D / 2), (D / 2 - .03, .44, .022), Rs, rm, 1)
                    B.add(P3(f, u, v0 + 1., D / 2), (D / 2, .035, .055), Rs, M_STEEL if iron else M_TRIM, 1)
                B.add(P3(f, mid, v0 + 1., D - .05), (w / 2 + .03, .035, .06), R, M_STEEL if iron else M_TRIM, 1)
                np_ = max(2, int(round(w / 3.2)) + 1)
                for j in range(np_):
                    u = u0 + .06 + (w - .12) * j / (np_ - 1)
                    p = P3(f, u, 0, D - .07); y1 = RH(p[0], p[2], True)
                    roof_v = y1 - g - slab - .05 if y1 is not None else 1e9
                    # a post ends at the balcony above, at the roof if that is close, else at the hand rail
                    ytop = v0 + f["fh"] - .15 if k + 1 in levels else roof_v if v0 + 1.2 < roof_v < v0 + 3.6 else v0 + 1.
                    B.add(P3(f, u, (v0 - .1 + ytop) / 2, D - .07), (.055, (ytop - v0 + .1) / 2, .055), R, M_BEAM, 1)
                nb = max(2, int(w / 1.6) + 1)
                for j in range(nb):
                    u = u0 + .15 + (w - .3) * j / (nb - 1)
                    B.add(P3(f, u, v0 - .25, D * .46), (.06, .1, D * .46), R, M_BEAM, 2)
                if not iron and rng.random() < (.85 if isf else .5):
                    nf = max(1, int(w / 1.5)); fw = w / nf
                    for j in range(nf):
                        if rng.random() < .12:
                            continue
                        u = u0 + fw * (j + .5)
                        B.add(P3(f, u, v0 + .84, D + .09), (fw * .46, .09, .09), R, M_PLANTER, 2)
                        B.add(P3(f, u, v0 + .98, D + .13), (fw * .49, .2, .19), R, M_GERANIUM, 2)
        # purlins and struts under the verge
        if f["type"] == GABLE and f["over"] > .3 and cat not in (GARAGE,) and f["H"] - f["b0"] > 2.5:
            half = max(f["ua"], f["L"] - f["ua"])
            fr = [0.] + [s * q for q in ((.5, .97) if half > 3. else (.95,)) if True for s in (-1, 1)]
            if half > 6.5:
                fr = [0., -.33, .33, -.66, .66, -.97, .97]
            for q in fr:
                u = f["ua"] + (q * f["ua"] if q < 0 else q * (f["L"] - f["ua"]))
                u = min(max(u, .12), f["L"] - .12)
                p = P3(f, u, 0, .25); y1 = RH(p[0], p[2], True)
                if y1 is None or abs(y1 - g - roofline(f, u)) > .9:
                    continue
                sl = .35; tv = slab * 1.08; hh, hw = (.13, .1) if cat != BARN else (.1, .085)
                y = y1 - g - tv - hh - .01
                Lp = f["over"] - .1
                B.add(P3(f, u, y, Lp / 2 - .05), (hw, hh, Lp / 2 + .05), R, M_BEAM, 1)
                if f["over"] > .75 and cat in (CHALET, HOTEL) and abs(q) < .9 or q == 0 and f["over"] > .75:
                    a_, b_ = P3(f, u, y - .8, .04), P3(f, u, y - hh, Lp * .72)
                    B.beam(a_, b_, .11, .11, M_BEAM, 2)
        # rafters under the eaves, gutter side
        if f["type"] == WALL and f["over"] > .35 and cat in (CHALET, HOTEL, BARN, HUT, STATION) and abs(f["hl"] - f["hr"]) < .35 and not b["flat"]:
            p, q = P3(f, f["L"] / 2, 0, .1), P3(f, f["L"] / 2, 0, max(f["over"] - .12, .2))
            ya, yb = RH(p[0], p[2], True), RH(q[0], q[2], True)
            if ya is not None and yb is not None and .02 < ya - yb < 1.6:
                sl = (ya - yb) / max(f["over"] - .22, .1); cs = 1 / math.sqrt(1 + sl * sl); tv = min(slab / cs, .45)
                nr = max(2, int(f["L"] / .92)); hh, hw = (.075, .05)
                ax = N3(f) * cs + np.array([0, -sl * cs, 0]); Rr = basis(ax, (0, 1, 0))
                Lr = (f["over"] - .1) / cs
                for j in range(nr):
                    u = (j + .5) * f["L"] / nr; c0 = P3(f, u, 0, (f["over"] - .1) / 2); y = RH(c0[0], c0[2], True)
                    if y is None:
                        continue
                    c0[1] = y - tv - hh / cs - .005
                    B.add(c0, (Lr / 2, hh, hw), Rr, M_BEAM, 2)
        # planters on the front windows
        if isf and cat in (CHALET, HOTEL) and f["cols"] and not plain:
            for k in range(f["floors"]):
                if f["balc"] >> k & 1:
                    continue
                for i in range(f["cols"]):
                    if window(f, i, k) and not door_at(f, b, i, k) and hash01(f["seed"] + 77, i, k) < .62:
                        u = (i + .5) * f["L"] / f["cols"]; v = k * f["fh"] + f["sill"]
                        B.add(P3(f, u, v - .02, .15), (f["ww"] * .5, .08, .09), R, M_PLANTER, 2); B.add(P3(f, u, v + .13, .18), (f["ww"] * .54, .17, .16), R, M_GERANIUM, 2)
        # firewood under dry eaves
        if cat in (CHALET, BARN) and f["over"] > .5 and abs(f["g0"] - f["g1"]) < .35 and f["L"] > 4 and not isf and rng.random() < .3:
            w = float(rng.uniform(1.2, min(3., f["L"] * .4))); u = float(rng.uniform(w / 2 + .4, f["L"] - w / 2 - .4)); hgt = float(rng.uniform(1., 1.7)); gg = min(f["g0"], f["g1"])
            B.add(P3(f, u, gg + hgt / 2 - .1, .26), (w / 2, hgt / 2 + .1, .24), R, M_FIREWOOD, 2)
    # ridge and hip caps along convex edges between two roof planes
    seen = {}
    for i in roofs:
        f = r["faces"][i]
        if f["type"] != ROOF or "poly" not in f or f["slope"] < 7 or cat == TANK:
            continue
        T = r["v"][r["tri"][tri_f == i]]; c = T.reshape(-1, 3).mean(0); n = r["n"][r["f"] == i][0]
        cnt = {}
        for t in T:
            for p, q in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                e = tuple(sorted((tuple(np.round(p * 40).astype(int)), tuple(np.round(q * 40).astype(int))))); cnt[e] = None if e in cnt else (p, q)
        for e, pq in cnt.items():
            if pq is None:
                continue
            if e in seen:
                c2, n2 = seen[e]; m = (pq[0] + pq[1]) / 2
                if n2 @ (c - m) < -.15 and n @ (c2 - m) < -.15 and np.linalg.norm(pq[0] - pq[1]) > .8:
                    up_ = n + n2; up_ /= np.linalg.norm(up_)
                    B.beam(pq[0] + up_ * .025, pq[1] + up_ * .025, .27, .085, M_RIDGE, 2, up=up_)
            else:
                seen[e] = (c, n)
    # gutters and snow guards
    if cat in (CHALET, HOTEL, STATION, INFRA, HUT):
        for i, f in enumerate(r["faces"]):
            if f["type"] == FASCIA and f.get("eave") and f["L"] > 2:
                q = r["v"][r["f"] == i]; a_, b_ = q[3], q[2]; n = r["n"][r["f"] == i][0]
                B.beam(a_ + n * .07 - [0, .07, 0], b_ + n * .07 - [0, .07, 0], .13, .1, M_GUTTER, 2)
    for i in roofs:
        f = r["faces"][i]
        if f["type"] != ROOF or f["area"] < 22 or not 9 < f["slope"] < 48 or "poly" not in f or cat in (BARN, GARAGE) and rng.random() < .7:
            continue
        vh = np.array(f["dir"]); uh = np.array([-vh[1], vh[0]]); cs = math.cos(math.radians(f["slope"])); c = np.array(f["poly"].centroid.coords[0])
        cc = np.asarray(f["poly"].exterior.coords); vs = (cc @ vh).min(); vt = (cc @ vh).max()
        for k, up in enumerate((.75, .75 + (vt - vs) * .5)):
            if k and (vt - vs) < 5.5:
                continue
            m = vs + up * cs; o_ = uh * (c @ uh) + vh * m
            ln = shapely.LineString([o_ - uh * 90, o_ + uh * 90]).intersection(f["poly"].buffer(-.25))
            for s in ([ln] if ln.geom_type == "LineString" else getattr(ln, "geoms", [])):
                if s.is_empty or s.length < 2:
                    continue
                e = np.asarray(s.coords); ya, yb = RH(*e[0]), RH(*e[-1])
                if ya is None or yb is None or abs(ya - yb) > .3:
                    continue
                B.beam([e[0][0], ya + .08, e[0][1]], [e[-1][0], yb + .08, e[-1][1]], .045, .13, M_GUARD, 2)
    # chimneys
    nch = {CHALET: 1 + (b["area"] > 130 and rng.random() < .5), HOTEL: 2 + b["area"] // 350, HUT: 1, STATION: int(rng.random() < .3)}.get(cat, 0)
    if cat == CHALET and rng.random() < .12:
        nch = 0
    main = sorted((r["faces"][i] for i in roofs if r["faces"][i]["type"] == ROOF and "poly" in r["faces"][i] and 6 < r["faces"][i]["slope"] < 50), key=lambda f: -f["area"])[:2]
    for j in range(int(min(nch, 4)) if main else 0):
        f = main[j % len(main)]; vh = np.array(f["dir"]); uh = np.array([-vh[1], vh[0]]); cc = np.asarray(f["poly"].exterior.coords)
        v0, v1 = (cc @ vh).min(), (cc @ vh).max(); u0, u1 = (cc @ uh).min(), (cc @ uh).max()
        for _ in range(6):
            p = vh * (v0 + (v1 - v0) * rng.uniform(.66, .86)) + uh * (u0 + (u1 - u0) * rng.uniform(.22, .78))
            if f["poly"].buffer(-.8).contains(shapely.Point(p)):
                break
        else:
            continue
        y = RH(*p); w = float(rng.uniform(.28, .42)); d = float(rng.uniform(.26, .36)); ridge = y + (v1 - p @ vh) * math.tan(math.radians(f["slope"]))
        ytop = max(ridge + rng.uniform(.35, .8), y + 1.); R = basis([uh[0], 0, uh[1]], (0, 1, 0))
        B.add([p[0], (y - .5 + ytop) / 2, p[1]], (w, (ytop - y + .5) / 2, d), R, M_CHIMNEY, 1)
        B.add([p[0], ytop + .2, p[1]], (w * .8, .2, d * .8), R, M_PLANTER, 2)
        B.add([p[0], ytop + .42, p[1]], (w + .1, .045, d + .1), R, M_CAP, 1)
    r["boxes"] = np.array(B.r, np.float64).reshape(-1, 13)
    return r


def init(shared, grey=(1., 1., 1.)):
    G["grey"] = np.array(grey)
    G["o0"] = np.load(Path(shared) / "ortho_L0_rgb.npy", mmap_mode="r"); G["o1"] = np.load(Path(shared) / "ortho_L1_rgb.npy", mmap_mode="r")


def bridges(work, ter, others):
    """Decks for road, path and rail bridges as finished buildings (category bridge)."""
    from extras import Mesh
    d = pickle.load(open(work / "roads.pkl", "rb")); out = []
    for r, rail in [(r, 0) for r in d["roads"]] + [(r, 1) for r in d["rails"]]:
        p = r["p"]
        if not r["b"] or r["t"] or r.get("cov") or len(p) < 2 or (np.abs(p[:, [0, 2]]) > 8180).any():
            continue
        L = float(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1).sum())
        if L < 2.5 or L > 700:
            continue
        w = max(r["w"], 1.5) / 2 + (.5 if r["w"] > 3 else .1); th = .45 if r["w"] > 2.4 else .22
        c = p[:, [0, 2]]; t = np.gradient(c, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]; n = np.stack([-t[:, 1], t[:, 0]], 1)
        keep = [0]
        for i in range(1, len(p) - 1):
            if t[i] @ t[keep[-1]] < .9994 or np.hypot(*(c[i] - c[keep[-1]])) > 24:
                keep.append(i)
        keep.append(len(p) - 1); p, c, n = p[keep], c[keep], n[keep]
        y = p[:, 1] + .05; gnd = float(ter.h(c[:, 0], c[:, 1]).min())
        M = Mesh(gnd); B = Boxes(); s = 0.
        fin = "rail" if rail else "road"
        for i in range(len(p) - 1):
            a0, a1 = c[i] - n[i] * w, c[i] + n[i] * w; b0, b1 = c[i + 1] - n[i + 1] * w, c[i + 1] + n[i + 1] * w; l = float(np.hypot(*(c[i + 1] - c[i])))
            Q = lambda q, yy: (q[0], yy, q[1])
            kw = dict(L=2 * w, H=L, slope=0., area=l * 2 * w, c=c[i].tolist(), dir=[0., -1.], soft=r.get("s", 6) == 6)
            M.quad([Q(a0, y[i]), Q(a1, y[i]), Q(b1, y[i + 1]), Q(b0, y[i + 1])], [(0, s), (2 * w, s), (2 * w, s + l), (0, s + l)], type=FLAT, dk=fin, **kw)
            if M.n[-1][0][1] < 0:
                M.v[-1] = M.v[-1][::-1]; M.uv[-1] = M.uv[-1][::-1]; M.n[-1] = -M.n[-1]
            M.quad([Q(a0, y[i] - th), Q(b0, y[i + 1] - th), Q(b1, y[i + 1] - th), Q(a1, y[i] - th)], [(0, s), (0, s + l), (2 * w, s + l), (2 * w, s)], type=SOFFIT, dk="under", **kw)
            if M.n[-1][0][1] > 0:
                M.v[-1] = M.v[-1][::-1]; M.uv[-1] = M.uv[-1][::-1]; M.n[-1] = -M.n[-1]
            for q0, q1, sg in ((a0, b0, -1), (a1, b1, 1)):
                M.quad([Q(q0, y[i] - th), Q(q1, y[i + 1] - th), Q(q1, y[i + 1]), Q(q0, y[i])], [(s, 0), (s + l, 0), (s + l, th), (s, th)], type=FASCIA, dk="under", L=L, H=th)
                if M.n[-1][0] @ [n[i][0] * sg, 0, n[i][1] * sg] < 0:
                    M.v[-1] = M.v[-1][::-1]; M.uv[-1] = M.uv[-1][::-1]; M.n[-1] = -M.n[-1]
                m0, m1 = np.array(Q(q0, y[i])), np.array(Q(q1, y[i + 1]))
                if not rail or r["w"] > 2:
                    wood = not rail and r["w"] < 2.4
                    B.beam(m0 + [0, .52, 0], m1 + [0, .52, 0], .05, .96, M_RAIL if wood else M_BARS, 1); B.beam(m0 + [0, 1.03, 0], m1 + [0, 1.03, 0], .08, .07, M_TRIM if wood else M_STEEL, 1)
            s += l
        if r["w"] > 2.4:
            for q in np.arange(9, L - 6, 11.):
                k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; x, z, yy = np.interp(q, k, c[:, 0]), np.interp(q, k, c[:, 1]), np.interp(q, k, y); g = float(ter.h(x, z))
                if yy - th - g > 4.5:
                    j = min(np.searchsorted(k, q), len(n) - 1)
                    B.add([x, (yy - th + g - 1) / 2, z], (w * .72, (yy - th - g + 1) / 2, .55), basis([n[j][0], 0, n[j][1]], (0, 1, 0)), M_CONCRETE, 0)
        foot = shapely.LineString(c).buffer(w, cap_style="flat")
        q = M.pack(dict(id="bridge", key="bridge", art="bridge", cat=BRIDGE, seed=int(abs(c[0, 0] * 31 + c[0, 1] * 17)) & 0xFFFFFFFF, ground=gnd, tmax=float(y.max()), top=float(y.max()), eave=float(y.min()), area=foot.area, cx=float(c[:, 0].mean()), cz=float(c[:, 1].mean()),
                        half=[L / 2, w], ax=[float(t[0, 0]), float(t[0, 1])], flat=True, ext=0, open=True, name=r.get("n"), osm="bridge", levels=None, roofkind=R_DECK,
                        st=dict(finish=F_CONCRETE, fh=3., pt=0., wood=WOOD[2], plaster=hexc("a9a59c"), shutter=SHUTTER[0], trim=np.array([.8, .8, .8]), shutters=0)))
        for f in q["faces"]:
            f["fin"] = F_CONCRETE if f["dk"] == "under" else F_RAIL if rail else F_ROAD
            f["rgb"] = np.array([.16, .15, .14]) if rail else (np.array([.12, .12, .125]) if not f.get("soft") else np.array([.2, .17, .13]))
        q["boxes"] = np.array(B.r, np.float64).reshape(-1, 13); out.append(q)
    return out


def pylons(pub, B):
    """Steel for every support in lines.json, tier 0 so it stays visible far away."""
    js = json.loads((pub / "lines.json").read_text())
    for l in js["lines"]:
        k = l["kind"]; gz = l["gauge"] / 2
        for s in l["supports"]:
            if s["type"] == "station" and k not in ("chair", "tbar", "gondola"):
                continue
            h, x, y, z = s["h"], s["x"], s["y"], s["z"]; d = np.array([math.sin(s["yaw"]), 0, -math.cos(s["yaw"])]); n = np.array([-d[2], 0, d[0]]); up = np.array([0, 1., 0]); o = np.array([x, y, z])
            if k in ("tram", "3s") and gz > 2:
                # four-legged lattice tower: legs, rings, diagonals, saddle beam
                wb, wt = 2.2 + h * .055, 1.25; nb = max(4, int(h / 5.5)); cor = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
                pt = lambda i, q: o + up * (-.8 + (h + .8 - .9) * i / nb) + (n * q[0] + d * q[1]) * (wb + (wt - wb) * i / nb)
                for q in cor:
                    B.beam(pt(0, q), pt(nb, q), .34, .34, M_STEEL, 0, up=d)
                    B.add(o + (n * q[0] + d * q[1]) * wb - up * .2, (.7, .9, .7), basis(n, up), M_CONCRETE, 0)
                for i in range(nb):
                    for a, b in zip(cor, cor[1:] + cor[:1]):
                        B.beam(pt(i + 1, a), pt(i + 1, b), .13, .13, M_STEEL, 0); f = (a, b) if i % 2 else (b, a); B.beam(pt(i, f[0]), pt(i + 1, f[1]), .12, .12, M_STEEL, 0)
                w = gz + 1.1
                B.beam(o + up * (h - .75) - n * w, o + up * (h - .75) + n * w, 1.1, .8, M_STEEL, 0)
                for a in ([-gz, gz] if len(l["lanes"]) > 1 else [0.]):
                    B.add(o + up * (h - .2) + n * a, (.75, .16, 2.4), basis(n, up), M_STEEL, 0); B.add(o + up * (h + .9) + n * a, (.06, .9, 1.6), basis(n, up), M_STEEL, 0)
            elif k in ("gondola", "chair", "tbar", "goods") or k == "tram":
                rad = {"gondola": .46, "chair": .34, "tbar": .2, "goods": .22, "tram": .5}[k]; w = gz + (.35 if k != "goods" else .5)
                B.beam(o - up * .7, o + up * (h + .1), rad * 2, rad * 2, M_STEEL, 0, cyl=True)
                B.add(o + up * .05, (rad + .35, .45, rad + .35), basis(n, up), M_CONCRETE, 0)
                B.beam(o + up * (h + .35) - n * w, o + up * (h + .35) + n * w, rad * .8, rad * .9, M_STEEL, 0)
                if k in ("gondola", "chair", "tram"):
                    for a in ([-gz, gz] if len(l["lanes"]) > 1 else [0.]):
                        B.add(o + up * (h + .22) + n * a, (.07, .16, 1.5 if k == "gondola" else 1.05), basis(n, up), M_PAINT, 0)      # sheave train
                        for q in np.linspace(-1.2, 1.2, 6 if k == "gondola" else 4) * (1. if k == "gondola" else .75):
                            c = o + up * (h + .02) + n * a + d * q; B.beam(c - n * .05, c + n * .05, .36, .36, M_POLE, 2, cyl=True)
                        B.add(o + up * (h + 1.05) + n * a * .92, (.32, .03, 1.2), basis(n, up), M_STEEL, 2)
                        for q in (-1.1, 1.1):
                            B.add(o + up * (h + 1.55) + n * a * .92 + d * q, (.32, .5, .02), basis(n, up), M_BARS, 2)
            elif k == "power":
                wb, wt = 1.5 + h * .035, .45; nb = max(4, int(h / 4)); cor = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; H = h + 5.2
                pt = lambda i, q: o + up * (-.5 + (H + .5) * i / nb) + (n * q[0] + d * q[1]) * (wb + (wt - wb) * min(i / nb * 1.25, 1))
                for q in cor:
                    for i in range(nb):
                        B.beam(pt(i, q), pt(i + 1, q), .16, .16, M_STEEL, 0, up=d)
                for i in range(nb):
                    for a, b in zip(cor, cor[1:] + cor[:1]):
                        f = (a, b) if i % 2 else (b, a); B.beam(pt(i, f[0]), pt(i + 1, f[1]), .08, .08, M_STEEL, 0)
                for v, w in ((h + 1.4, gz + .3), (h + 3., .9)):
                    for sg in (-1, 1):
                        B.beam(o + up * v, o + up * (v - .1) + n * sg * w, .22, .22, M_STEEL, 0); B.beam(o + up * (v + .8), o + up * v + n * sg * w, .1, .1, M_STEEL, 0)
                for a, v in ((-gz, h), (0, h + 1.6), (gz, h)):
                    B.beam(o + up * v + n * a, o + up * (v + 1.35) + n * a, .22, .22, M_INSULATOR, 0, cyl=True)
            else:
                B.beam(o - up * .8, o + up * (h + .9), .27, .27, M_POLE, 0, cyl=True)
                B.beam(o + up * (h - .12) - n * (gz / 2 + .12), o + up * (h - .12) + n * (gz / 2 + .12), .1, .12, M_POLE, 0)
                for a, v in ((-gz / 2, 0), (0, .55), (gz / 2, 0)):
                    B.beam(o + up * (h + v - .1) + n * a, o + up * (h + v + .06) + n * a, .12, .12, M_INSULATOR, 2, cyl=True)


def s_exit(c0, d, best, res):
    """True when the rope is already above the roof line where it crosses the wall."""
    s, u, f, i = best
    return c0[1] + d[1] * s > res[i]["b"]["ground"] + roofline(f, u) + 1.


def mouths(pub, res):
    """A dark portal on the station wall wherever a cabin runs through it."""
    js = json.loads((pub / "lines.json").read_text())
    C = np.array([[r["b"]["cx"], r["b"]["cz"]] for r in res]); n = 0
    for l in js["lines"]:
        if l["kind"] not in ("tram", "3s", "gondola"):
            continue
        for e in (0, -1):
            P = [np.array(q["p"]).reshape(-1, 3)[::1 if e == 0 else -1] for q in l["lanes"]]
            c0 = np.mean([p[0] for p in P], 0); d = np.mean([p[1] for p in P], 0) - c0; ln = np.hypot(d[0], d[2]); d /= ln
            best = None
            for i in np.nonzero(np.hypot(*(C - c0[[0, 2]]).T) < 60)[0]:
                for f in res[i]["faces"]:
                    if f["type"] not in (WALL, GABLE) or f["L"] < 4 or f["n"][0] * d[0] + f["n"][1] * d[2] < .45:
                        continue
                    a = np.array(f["p0"]) - c0[[0, 2]]; t = np.array(f["t"]); den = d[0] * t[1] - d[2] * t[0]
                    if abs(den) < 1e-6:
                        continue
                    s = (a[0] * t[1] - a[1] * t[0]) / den; u = (a[0] * d[2] - a[1] * d[0]) / den
                    if -3 < s < 45 and 0 < u < f["L"] and (best is None or s > best[0]):
                        best = (s, u, f, i)
            if best is None or s_exit(c0, d, best, res):
                continue
            s, u, f, i = best; b = res[i]["b"]; y = c0[1] + d[1] * s; big = l["kind"] != "gondola"
            w = min((l["gauge"] if len(P) > 1 else 0) / 2 + (2.6 if big else 1.8), f["L"] / 2 - .25); top = min(y + 1.4, b["ground"] + min(roofline(f, max(u - w, 0)), roofline(f, min(u + w, f["L"]))) - .7); bot = max(y - (8.2 if big else 5.2), b["ground"] + .3)
            if top - bot < 2:
                continue
            u = min(max(u, w + .2), f["L"] - w - .2); B = Boxes()
            B.add([f["p0"][0] + f["t"][0] * u + f["n"][0] * .05, (top + bot) / 2, f["p0"][1] + f["t"][1] * u + f["n"][1] * .05], (w, (top - bot) / 2, .06), basis([f["t"][0], 0, f["t"][1]], (0, 1, 0)), M_MOUTH, 0)
            res[i]["boxes"] = np.concatenate([res[i]["boxes"], np.array(B.r, np.float64)]); n += 1
    return n


def u8(c, a=255):
    c = np.clip(np.round(np.asarray(c) * 255), 0, 255).astype(np.uint32)
    return int(c[0] | c[1] << 8 | c[2] << 16 | (int(a) & 255) << 24)


def cm(v, lo=0, hi=65535):
    return int(np.clip(round(v * 100), lo, hi))


def main():
    t0 = time.time()
    work, shared, pub = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    res = pickle.load(open(work / "buildings.pkl", "rb"))
    ter = Terrain(shared)
    rects = pickle.load(open(work / "roof_rects.pkl", "rb")) if (work / "roof_rects.pkl").exists() else {}
    at = {r["b"]["id"]: r for r in res}
    for (bid, fi), q in rects.items():
        if bid in at and fi < len(at[bid]["faces"]):
            at[bid]["faces"][fi]["photo"] = q
    # grey roofs are violet in the survey photo: find their mean tint and take it out of every roof
    init(shared); tint = []
    for r in res[::9]:
        for f in r["faces"]:
            if f["type"] == ROOF and f["area"] > 40 and "sp" not in f:
                x, z = f["c"]; d_ = f["dir"]; c_ = photo_color(shapely.Point(x, z).buffer(1.6), f["slope"], d_)
                if c_ is not None and .03 < c_[1] < .5 and (c_.max() - c_.min()) / c_.max() < .3:
                    tint.append(c_ / c_[1])
    tint = np.median(tint, 0); grey = (np.array([1.03, 1., .96]) / tint).tolist()
    print("tint of grey roofs", tint.round(3).tolist(), "correction", np.round(grey, 3).tolist())
    with Pool(3, init, (shared, grey)) as p:
        res = p.map(detail, res, chunksize=40)
    print("detailed", len(res), round(time.time() - t0, 1), "s", flush=True)
    print("station mouths", mouths(pub, res))
    br = bridges(work, ter, res); res += br
    PB = Boxes(); pylons(pub, PB)
    pb = np.array(PB.r)
    print("bridges", len(br), "pylon parts", len(pb), round(time.time() - t0, 1), "s", flush=True)
    cell_of = lambda x, z: (int((z + 8192) // CELL)) * 64 + int((x + 8192) // CELL)
    order = sorted(range(len(res)), key=lambda i: (cell_of(res[i]["b"]["cx"], res[i]["b"]["cz"]), i))
    cells = {}
    for i in order:
        cells.setdefault(cell_of(res[i]["b"]["cx"], res[i]["b"]["cz"]), []).append(i)
    pcell = {}
    for j in range(len(pb)):
        pcell.setdefault(cell_of(np.clip(pb[j, 0], -8191, 8191), np.clip(pb[j, 2], -8191, 8191)), []).append(j)
    ids = sorted(set(cells) | set(pcell))
    # row-major cells in a snake keep neighbours close in the buffers, so visible runs merge into few draws
    key = lambda c: (c // 64 // 4, (c % 64) // 4 if (c // 256) % 2 == 0 else 15 - (c % 64) // 4, c // 64 % 4, c % 4)
    ids.sort(key=key)
    VT, VN, VU, VF = [], [], [], []; I0, I1 = [], []; FR, BR, CR = [], [], []
    BG = [[] for _ in range(6)]           # boxes grouped by tier and shape, in cell order inside each group
    nv = n0 = n1 = nb = 0; ncol = []; stats = np.zeros(8, int)
    for ci, c in enumerate(ids):
        ox, oz = (c % 64) * CELL - 8192, (c // 64) * CELL - 8192
        mem = cells.get(c, []); oy = math.floor(min([res[i]["b"]["ground"] for i in mem] + [pb[j, 1] for j in pcell.get(c, [])]) - 5)
        lo, hi = np.full(3, 1e9), np.full(3, -1e9); s0, s1 = n0, n1; tiers = []
        for i in mem:
            r = res[i]; b = r["b"]; st = b["st"]; bi = len(BR)
            ex = r["b"]["ax"]; rr = b.get("roofrgb", (.3, .3, .3))  # roof colour travels in the alpha bytes of wood, plaster and trim
            BR.append(np.array([*np.array([b["cx"], b["ground"], b["cz"], b["top"] - b["ground"], ex[0], ex[1], b["half"][0], b["half"][1], max(b["eave"] - b["ground"], .5)], "<f4").view("<u4").tolist(),
                                b["cat"] | st["finish"] << 8 | b.get("roofkind", 0) << 16 | (int(bool(b["flat"])) | int(bool(b["open"])) << 1) << 24, b["seed"], cm(st["pt"]) | cm(st["fh"]) << 16,
                                u8(st["wood"], 255 * rr[0]), u8(st["plaster"], 255 * rr[1]), u8(st["shutter"], 255 * st["shutters"]), u8(st["trim"], 255 * rr[2])], np.uint32))
            fbase = len(FR)
            for f in r["faces"]:
                ty = f["type"]; stats[ty] += 1; fin = f.get("fin", st["finish"])
                w = [bi | ty << 16 | fin << 20, cm(f["L"]) | cm(f["H"]) << 16, 0, 0, 0, 0, 0, 0]
                if ty in (WALL, GABLE):
                    fl = int(f.get("front", False)) | int(f["blockedf"]) << 1
                    w[0] |= fl << 28
                    s16 = lambda v: cm(v, -32768, 32767) & 0xFFFF
                    w[2] = cm(f["hl"]) | cm(f["hr"]) << 16; w[3] = cm(f["ua"]) | s16(f["b0"]) << 16; w[4] = s16(f["g0"]) | s16(f["g1"]) << 16
                    w[5] = f["cols"] | f["floors"] << 8 | int(f["ww"] * 50) << 16 | int(f["wh"] * 50) << 24
                    w[6] = f["balc"] | int(f["sill"] * 50) << 8 | f["miss"] << 16 | f["seed"] << 24
                    bu = f.get("bu", (0, 0)); w[7] = min(int(f["over"] * 50), 255) | int(np.clip(bu[0] / f["L"], 0, 1) * 255) << 8 | int(np.clip(bu[1] / f["L"], 0, 1) * 255) << 16
                else:
                    if "photo" in f:  # rectangle in buildings_roofs.webp, 5 texels per metre
                        w[2] = f["photo"][0] | f["photo"][1] << 16; w[3] = f["photo"][2] | f["photo"][3] << 16
                    w[7] = u8(srgb(f["rgb"]) if "rgb" in f and f["rgb"] is not None else (.3, .3, .3)) if ty in (ROOF, FLAT) else 0
                FR.append(w)
            v = r["v"] - [ox, oy, oz]
            lo = np.minimum(lo, r["v"].min(0)); hi = np.maximum(hi, r["v"].max(0))
            VT.append(v.astype("<f4")); VN.append(r["n"]); VU.append(np.clip(np.round(r["uv"] * 100), -32767, 32767).astype("<i2")); VF.append((r["f"] + fbase).astype(np.uint32) | ci << 20)
            tq = r["v"][r["tri"]]; flip = (np.cross(tq[:, 1] - tq[:, 0], tq[:, 2] - tq[:, 0]) * r["n"][r["tri"][:, 0]]).sum(1) < 0
            r["tri"][flip] = r["tri"][flip][:, ::-1]
            tr = (r["tri"] + nv).astype("<u4"); I0.append(tr); n0 += tr.size
            fy = np.array([f["type"] for f in r["faces"]]); fL = np.array([f["L"] for f in r["faces"]]); tf = r["f"][r["tri"][:, 0]]
            keep = (fy[tf] == ROOF) | (fy[tf] == FLAT) | (((fy[tf] == WALL) | (fy[tf] == GABLE)) & (fL[tf] > .9))
            tr = tr[keep]; I1.append(tr); n1 += tr.size; nv += len(v)
            if len(r["boxes"]):
                tiers.append((r["boxes"], bi))
        if c in pcell:
            tiers.append((pb[pcell[c]], 0xFFFF))
        rng_ = []
        M = np.concatenate([m for m, _ in tiers]) if tiers else np.zeros((0, 13))
        own = np.concatenate([np.full(len(m), k) for m, k in tiers]) if tiers else np.zeros(0, int)
        if len(M):
            rad = np.linalg.norm(M[:, 3:6], axis=1)[:, None]
            lo = np.minimum(lo, (M[:, :3] - rad).min(0)); hi = np.maximum(hi, (M[:, :3] + rad).max(0))
        for g_ in range(6):
            sel = (M[:, 11] == g_ // 2) & (M[:, 12] == g_ % 2)
            rng_ += [sum(len(x) for x in BG[g_]), int(sel.sum())]
            if sel.any():
                q = M[sel]; o_ = np.zeros((len(q), 8), "<u4")
                o_[:, :3] = (q[:, :3] - [ox, oy, oz]).astype("<f4").view("<u4")
                h = np.clip(np.round(q[:, 3:6] * 500), 1, 65535).astype(np.uint32); t_ = (np.clip(np.round(q[:, 6:10] * 32767), -32767, 32767).astype(np.int32) & 0xFFFF).astype(np.uint32)
                o_[:, 3] = h[:, 0] | h[:, 1] << 16; o_[:, 4] = h[:, 2] | q[:, 10].astype(np.uint32) << 16 | q[:, 12].astype(np.uint32) << 24
                o_[:, 5] = t_[:, 0] | t_[:, 1] << 16; o_[:, 6] = t_[:, 2] | t_[:, 3] << 16; o_[:, 7] = own[sel].astype(np.uint32) | ci << 16
                BG[g_].append(o_)
        CR.append(np.concatenate([np.array([ox, oy, oz, 0, *lo, 0, *hi, 0], "<f4").view("<u4"), np.array([s0, n0 - s0, s1, n1 - s1, *rng_], np.uint32)]))
    first = np.r_[0, np.cumsum([sum(len(x) for x in g_) for g_ in BG])]
    for c_ in CR:
        c_[16:28:2] += first[:6].astype(np.uint32)
    BX = np.concatenate([x for g_ in BG for x in g_]); nb = len(BX)
    n = np.concatenate(VN); p = n[:, :2] / np.abs(n).sum(1)[:, None]; s = np.where(p >= 0, 1., -1.)
    o = np.where(n[:, 2:3] >= 0, p, (1 - np.abs(p[:, ::-1])) * s); o16 = np.clip(np.round(o * 32767), -32767, 32767).astype("<i2")
    vert = np.zeros(nv, dtype=[("p", "<f4", 3), ("n", "<i2", 2), ("uv", "<i2", 2), ("f", "<u4")])
    vert["p"] = np.concatenate(VT); vert["n"] = o16; vert["uv"] = np.concatenate(VU); vert["f"] = np.concatenate(VF)
    # triangle order inside a face does not matter to us, vertex order does to gzip: store columns
    secs = dict(positions=vert["p"].tobytes(), normals=vert["n"].tobytes(), uvs=vert["uv"].tobytes(), faceIds=vert["f"].tobytes(), indices=np.concatenate(I0).ravel().astype("<u4").tobytes(), indicesFar=np.concatenate(I1).ravel().astype("<u4").tobytes(),
                faces=np.array(FR, "<u4").tobytes(), buildings=np.array(BR, "<u4").tobytes(), boxes=BX.astype("<u4").tobytes(), cells=np.array(CR, "<u4").tobytes())
    assert len(FR) < 1 << 20 and len(ids) < 1 << 12 and len(BR) < 65535
    man, off, blob = {}, 0, []
    stride = dict(positions=12, normals=4, uvs=4, faceIds=4, indices=4, indicesFar=4, faces=32, buildings=64, boxes=32, cells=4 * len(CR[0]))
    for k, v in secs.items():
        man[k] = dict(offset=off, bytes=len(v), stride=stride[k], count=len(v) // stride[k]); blob.append(v); off += len(v)
    raw = b"".join(blob)
    tmp = pub / ".buildings.bin.gz.part"
    tmp.write_bytes(gzip_blocks(raw))
    tmp.rename(pub / "buildings.bin.gz")
    js = dict(version=1, source="swissBUILDINGS3D 3.0 and SWISSIMAGE (swisstopo), OpenStreetMap contributors (ODbL)", bin="buildings.bin.gz", rawBytes=len(raw), cellSize=CELL, sections=man,
              categories=CAT_NAMES, finishes=FINISH, boxMaterials=BOXMAT, surfaceTypes=["roof", "wall", "gable", "fascia", "soffit", "flat", "floor", "post"],
              roofKinds=["tile", "slate", "metal", "shingle", "gravel", "dome", "deck"], places=[dict(name=r["b"]["name"], x=round(r["b"]["cx"], 1), y=round(r["b"]["ground"], 1), z=round(r["b"]["cz"], 1), h=round(r["b"]["top"] - r["b"]["ground"], 1), cat=CAT_NAMES[r["b"]["cat"]]) for r in res if r["b"]["name"] and r["b"]["cat"] != BRIDGE])
    (pub / "buildings.json").write_text(json.dumps(js, ensure_ascii=False, separators=(",", ":")))
    print("cells", len(ids), "buildings", len(BR), "verts", nv, "tris", n0 // 3, "far tris", n1 // 3, "faces", len(FR), "boxes", nb, "MB raw", round(len(raw) / 1e6, 1), "gz", round((pub / "buildings.bin.gz").stat().st_size / 1e6, 2), round(time.time() - t0, 1), "s")
    print("faces by type", dict(zip(js["surfaceTypes"], stats.tolist())), "roof kinds", np.bincount([r["b"].get("roofkind", 0) for r in res]).tolist(), "finishes", np.bincount([r["b"]["st"]["finish"] for r in res]).tolist())
    bm = BX[:, 4] >> 16 & 255; print("boxes by material", {BOXMAT[i]: int(c) for i, c in enumerate(np.bincount(bm)) if c})


if __name__ == "__main__":
    main()
