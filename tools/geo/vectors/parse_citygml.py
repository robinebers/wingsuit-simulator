"""Parse the swissBUILDINGS3D CityGML sheets into flat triangle arrays in the world frame.

One npz per sheet: tri (n,3,3) float64 world metres (x, y, z), kind (n) u8 0 roof 1 wall 2 ground 3 other,
bidx (n) i32, plus meta.json with one record per building.
usage: python -I parse_citygml.py <citygml_dir> <out_dir>
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

E0, N0 = 2638000.0, 1157000.0
GML = "{http://www.opengis.net/gml}"
BLDG = "{http://www.opengis.net/citygml/building/2.0}"
GEN = "{http://www.opengis.net/citygml/generics/2.0}"
CORE = "{http://www.opengis.net/citygml/2.0}"
KIND = {"RoofSurface": 0, "WallSurface": 1, "GroundSurface": 2}


def rings_of(poly):
    out = []
    for ring in poly.iter(GML + "LinearRing"):
        pl = ring.find(GML + "posList")
        a = np.array(pl.text.split(), np.float64).reshape(-1, 3)
        out.append(np.stack([a[:, 0] - E0, a[:, 2], N0 - a[:, 1]], 1)[:-1])
    return out


def triangulate(rings):
    if len(rings) == 1 and len(rings[0]) == 3:
        return [rings[0]]
    import shapely
    from shapely.geometry import Polygon
    r = rings[0]
    n = np.zeros(3)
    for a, b in zip(r, np.roll(r, -1, 0)):
        n += np.cross(a, b)
    ax = int(np.argmax(np.abs(n)))
    k = [i for i in range(3) if i != ax]
    if abs(n[ax]) < 1e-9:
        return []
    pts = np.concatenate(rings)
    p = Polygon(rings[0][:, k], [q[:, k] for q in rings[1:]])
    look = {tuple(np.round(q[k], 6)): q for q in pts}
    out = []
    try:
        cdt = shapely.constrained_delaunay_triangles(p)
    except Exception:
        return []
    for t in cdt.geoms:
        c = [look.get(tuple(np.round(v, 6))) for v in list(t.exterior.coords)[:3]]
        if any(v is None for v in c):
            continue
        c = np.array(c)
        if np.dot(np.cross(c[1] - c[0], c[2] - c[0]), n) < 0:
            c = c[::-1]
        out.append(c)
    return out


def run(path):
    t0 = time.time()
    tris, kinds, bidx, meta = [], [], [], []
    npoly = 0
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag != CORE + "cityObjectMember":
            continue
        for b in el.iter(BLDG + "Building"):
            attrs, parts = {}, {}
            for s in b.iter():
                if s.tag.startswith(GEN) and "name" in s.attrib:
                    v = s.find(GEN + "value")
                    if v is not None and v.text:
                        attrs.setdefault(s.attrib["name"], v.text)
            i = len(meta)
            found = False
            for bb in b.iter(BLDG + "boundedBy"):
                for surf in bb:
                    kn = surf.tag[len(BLDG):]
                    parts[kn] = parts.get(kn, 0) + 1
                    for poly in surf.iter(GML + "Polygon"):
                        npoly += 1
                        for t in triangulate(rings_of(poly)):
                            tris.append(t); kinds.append(KIND.get(kn, 3)); bidx.append(i)
                            found = True
            solids = [c.tag.split("}")[1] for c in b if c.tag != BLDG + "boundedBy"]
            if not found:
                for poly in b.iter(GML + "Polygon"):
                    npoly += 1
                    for t in triangulate(rings_of(poly)):
                        tris.append(t); kinds.append(3); bidx.append(i)
            meta.append({"id": b.attrib.get(GML + "id", ""), "parts": parts, "other": sorted(set(solids)), **attrs})
        el.clear()
    out = Path(sys.argv[2]); key = Path(path).parent.name
    np.savez(out / f"{key}.npz", tri=np.array(tris, np.float64).reshape(-1, 3, 3), kind=np.array(kinds, np.uint8), bidx=np.array(bidx, np.int32))
    (out / f"{key}.json").write_text(json.dumps(meta))
    return key, len(meta), npoly, len(tris), round(time.time() - t0, 1)


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    fs = sorted(Path(sys.argv[1]).glob("*/*.gml"), key=lambda p: -p.stat().st_size)
    with Pool(3) as p:
        for r in p.imap_unordered(run, [str(f) for f in fs]):
            print(*r, flush=True)
