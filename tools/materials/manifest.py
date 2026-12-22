"""Write materials.json from the pack_<key>.json records.   usage: python -I manifest.py <raw_dir> <public/materials dir>

Lists every layer whose two files are in the output directory. Layer ids never change, so a consumer can rely on them
while files are still being improved in place.
"""
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack import IDS, names  # noqa: E402
from matlib import read_json  # noqa: E402
import json  # noqa: E402

ABOUT = {
    "limestone_a": "Blocky, bedded grey limestone: beds, joints, small ledges",
    "limestone_b": "Smooth, massive limestone with black and ochre water streaks",
    "gneiss": "High alpine gneiss and schist, fractured and frost shattered",
    "scree": "Angular scree, 3 to 60 cm",
    "snow": "Wind-packed snow with ripples, sastrugi and drift. Wind blows towards +V, steep faces look towards +V",
    "ice": "Bare, dusty glacier ice. Foliation bands run along V (the direction of flow)",
    "meadow": "Alpine meadow with clover, buttercup, daisy, hawkbit, yarrow",
    "forest": "Spruce forest floor: needles, moss, wood sorrel, twigs, cones",
    "gravel": "Compacted gravel road and trail",
    "riverbed": "Rounded grey cobbles in grit",
    "asphalt": "Worn mountain road asphalt",
    "ledges": "Stepped limestone with moss and grass on every ledge",
}
# rotate: any rotation is fine. mirrorU: may be mirrored left-right (flip normal x). Walls must keep their up direction.
FREE = {"scree", "meadow", "forest", "gravel", "riverbed", "asphalt"}
WALL = {"limestone_a", "limestone_b", "gneiss", "ledges"}

# Suggested use per surface class of the world rasters. slope in degrees, [start, full] or [full, end]; elevation in metres.
# albedo, normal: strength 0..1.5 of the detail colour and of the normal. displace: factor on the layer's own height range.
CLASSES = {
    "0 rock": [
        dict(layer="limestone_a", slopeIn=[38, 48], elevationOut=[2350, 2950], when="blocky zones: large-scale noise (40 to 90 m) below 0.5, or class 0 on slopes under 68 degrees", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1]),
        dict(layer="limestone_b", slopeIn=[62, 72], elevationOut=[2350, 2950], when="smooth plates: the same noise above 0.5 on steep walls", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1]),
        dict(layer="gneiss", slopeIn=[0, 0], elevationIn=[2350, 2950], when="everything high", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1]),
        dict(layer="ledges", slopeIn=[30, 42], slopeOut=[66, 80], elevationOut=[2100, 2400], when="photo is green: g > 1.04 * max(r, b), weight smoothstep(1.02, 1.12, g / max(r, b))", albedo=0.7, normal=1.0, displace=1.0, tint=[1, 1, 1]),
        dict(layer="scree", slopeOut=[34, 42], when="flat parts of class 0 (ledges, cliff foot)", albedo=0.9, normal=1.0, displace=0.8, tint=[1, 1, 1]),
    ],
    "1 scree": [dict(layer="scree", slopeOut=[42, 52], when="above 52 degrees use the rock rule", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1])],
    "2 snow": [dict(layer="snow", slopeOut=[55, 65], when="above 65 degrees show rock", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1])],
    "3 glacier ice": [
        dict(layer="ice", when="V along the fall line of the smoothed terrain", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1]),
        dict(layer="snow", when="where the photo is bright: weight smoothstep(0.5, 0.7, luminance)", albedo=1.0, normal=0.8, displace=0.8, tint=[1, 1, 1]),
    ],
    "4 grass": [
        dict(layer="meadow", slopeOut=[40, 52], when="full strength under and beyond the grass blades", albedo=0.85, normal=0.7, displace=0.6, tint=[1, 1, 1]),
        dict(layer="ledges", slopeIn=[40, 52], when="steep grass is a mix of turf and rock steps", albedo=0.7, normal=1.0, displace=1.0, tint=[1, 1, 1]),
    ],
    "5 forest floor": [dict(layer="forest", slopeOut=[45, 58], when="above 58 degrees use ledges", albedo=0.9, normal=0.8, displace=0.8, tint=[1, 1, 1])],
    "6 dirt or gravel road": [dict(layer="gravel", when="always", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1])],
    "7 asphalt": [dict(layer="asphalt", when="always", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1])],
    "8 water": [dict(layer="riverbed", when="only seen through shallow water", albedo=1.0, normal=1.0, displace=0.5, tint=[1, 1, 1])],
    "9 building": [dict(layer="gravel", when="strip around walls that no building mesh covers", albedo=0.8, normal=0.8, displace=0.0, tint=[1, 1, 1])],
    "10 riverbed": [dict(layer="riverbed", when="always", albedo=1.0, normal=1.0, displace=1.0, tint=[1, 1, 1])],
}


PIXEL_ANGLE = 0.00108  # radians per pixel at 69 degrees vertical and 1117 lines, the resolution of the GPU budget


def class_table(layers):
    """Add the numbers that follow from the layers: tile scale, close-up repetition and roughness range."""
    by = {l["name"]: l for l in layers}
    out = {}
    for c, rules in CLASSES.items():
        out[c] = []
        for e in rules:
            l = by.get(e["layer"])
            if not l:
                continue
            d = l["sharpBeyond_m"]
            # nearer than `sharpBeyond` a texel is wider than a pixel: multiply the same layer once more, smaller and weaker
            out[c].append(dict(e, scale=1.0, closeUp=dict(scale=0.23, strength=0.5, fade_m=[round(d * 0.5, 1), d]),
                               roughness=[l["roughness"]["p1"], l["roughness"]["p99"]]))
    return out


def main(raw, pub):
    layers, total = [], 0
    for i, k in enumerate(IDS):
        rec = os.path.join(raw, "work", f"pack_{k}.json")
        f = names(k)
        if not os.path.exists(rec) or not all(os.path.exists(os.path.join(pub, x)) for x in f):
            continue
        r = read_json(rec)
        b = [os.path.getsize(os.path.join(pub, x)) for x in f]
        total += sum(b)
        L = dict(id=i, name=k, about=ABOUT[k], detailHeight=f[0], normalRoughAo=f[1], bytes=b, size_m=r["size_m"],
                 meanAlbedo=r["mean"], heightRange_m=round(r["height"]["range_m"], 5), heightMid=round(r["height"]["mid"], 5),
                 detailNeutralAbove_m=r["hp_m"], sharpBeyond_m=round(r["size_m"] / 2048 / PIXEL_ANGLE, 1), roughness=dict(p1=r["roughness"][0], median=r["roughness"][1], p99=r["roughness"][2]),
                 rotate=k in FREE, mirrorU=True, wall=k in WALL, sources=r["sources"])
        layers.append(L)
    out = dict(version=1, generated=datetime.date.today().isoformat(), pixels=2048, conventions=dict(
        tiling="Every image repeats in both directions. Row 0 is the top of the image; on a wall the top is up. uv = (right, down) / size_m",
        detail="rgb * 2 is a factor on linear albedo, 0.5 means unchanged. Linear data, never decode as sRGB. Average 1 over any area wider than detailNeutralAbove_m",
        height="metres outwards from the mean surface = (alpha - heightMid) * heightRange_m",
        normal="x = r * 2 - 1 (right), y = g * 2 - 1 (UP in the image, OpenGL), z = sqrt(1 - x*x - y*y). Derived from the height, same amplitude",
        roughness="b, perceptual (alpha = roughness squared), absolute values, no remapping needed", occlusion="a, 1 = open, up to about 1 m, for sky light only"),
        layers=layers)
    rec = os.path.join(raw, "work", "pack_macro_cliff.json")
    f = names("macro_cliff")
    if os.path.exists(rec) and all(os.path.exists(os.path.join(pub, x)) for x in f):
        r = read_json(rec)
        b = [os.path.getsize(os.path.join(pub, x)) for x in f]
        total += sum(b)
        out["macro"] = dict(name="macro_cliff", height=f[0], normalAo=f[1], bytes=b, size_m=r["size_m"], heightRange_m=round(r["height"]["range_m"], 5),
                            heightMid=round(r["height"]["mid"], 5), mirrorU=True, wall=True, sources=r["sources"],
                            decode="height image: value = (r * 256 + g) * 255 / 65535, metres = (value - heightMid) * heightRange_m, outwards positive. "
                                   "normal image: r, g normal as above, b occlusion up to 9 m. Both opaque. The height is lossless, never blend r and g of different texels before combining them unless with equal weights")
    out["totalBytes"] = total
    out["classes"] = class_table(layers)
    p = os.path.join(pub, "materials.json")
    with open(p + ".tmp", "w") as g:
        json.dump(out, g, indent=1)
    os.replace(p + ".tmp", p)
    print(f"{len(layers)} layers, macro {'yes' if 'macro' in out else 'no'}, {total/1e6:.1f} MB")


main(sys.argv[1], sys.argv[2])
