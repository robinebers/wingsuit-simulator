"""Mapped glacier outlines (OpenStreetMap extract of the vectors area) as a mask on the 2 m L1 grid."""
import json

import numpy as np
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union


def mask(water_json):
    """Returns (u8 array 8192x8192, number of outlines)."""
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    shapes = []
    for el in json.loads(water_json.read_text())["elements"]:
        if el.get("tags", {}).get("natural") != "glacier":
            continue
        rings = {"outer": [], "inner": []}
        if el["type"] == "way" and "geometry" in el:
            rings["outer"].append(el["geometry"])
        for m in el.get("members", []):
            if "geometry" in m:
                rings["inner" if m.get("role") == "inner" else "outer"].append(m["geometry"])
        poly = {}
        for role, parts in rings.items():
            parts = [[q for q in g if q] for g in parts]
            ls = [LineString(np.c_[tr.transform([q["lon"] for q in g], [q["lat"] for q in g])]) for g in parts if len(g) > 1]
            poly[role] = unary_union(list(polygonize(unary_union(ls)))) if ls else Polygon()
        a = poly["outer"].difference(poly["inner"])
        if not a.is_empty:
            shapes.append(a)
    t = from_origin(2638000 - 8192, 1157000 + 8192, 2, 2)
    return rasterize([(a, 1) for a in shapes], out_shape=(8192, 8192), transform=t, dtype="uint8"), len(shapes)
