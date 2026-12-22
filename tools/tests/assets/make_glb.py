"""Two .glb files for the parser test, each with a .json of what a parser has to find in it.

usage: python -I make_glb.py synthetic <out_dir>          awkward but legal encodings, written by hand
       python -I make_glb.py reference <file.glb>         reads any .glb with numpy and writes <file>.json next to it
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
W = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def summary(a):
    """Numbers that do not survive a wrong offset, stride, type or scale."""
    a = np.asarray(a, np.float64).ravel()
    k = np.arange(a.size) % 251 + 1
    return {"n": int(a.size), "sum": float(a.sum()), "wsum": float((a * k).sum()), "min": float(a.min()), "max": float(a.max())}


def synthetic(out):
    rng = np.random.default_rng(3)
    n = 1000
    b = bytearray()
    views, acc = [], []

    def view(data, stride=None):
        while len(b) % 4:
            b.append(0)
        v = {"buffer": 0, "byteOffset": len(b), "byteLength": len(data)}
        if stride:
            v["byteStride"] = stride
        b.extend(data)
        views.append(v)
        return len(views) - 1

    def accessor(view, ct, count, typ, offset=0, norm=False, **more):
        a = {"componentType": ct, "count": count, "type": typ, **more}
        if view is not None:
            a |= {"bufferView": view, "byteOffset": offset}
        if norm:
            a["normalized"] = True
        acc.append(a)
        return len(acc) - 1

    pos = rng.normal(0, 5, (n, 3)).astype(np.float32)
    nor = rng.integers(-127, 128, (n, 3)).astype(np.int8)
    uv = rng.integers(0, 65536, (n, 2)).astype(np.uint16)
    col = rng.integers(0, 256, (n, 3)).astype(np.uint8)
    joints = rng.integers(0, 3, (n, 4)).astype(np.uint8)
    weights = rng.integers(0, 256, (n, 4)).astype(np.uint8)
    # One interleaved view with 32 bytes per vertex.
    rec = np.zeros(n, np.dtype([("p", "<f4", 3), ("n", "i1", 3), ("x", "u1"), ("u", "<u2", 2), ("c", "u1", 3), ("y", "u1"), ("j", "u1", 4), ("w", "u1", 4)]))
    for k, v in zip("pnucjw", (pos, nor, uv, col, joints, weights)):
        rec[k] = v
    iv = view(rec.tobytes(), 32)
    idx = rng.integers(0, 256, 3 * 500).astype(np.uint8)
    # Morph target that is all zero except for 40 vertices.
    where = np.sort(rng.choice(n, 40, replace=False)).astype(np.uint16)
    what = rng.normal(0, 1, (40, 3)).astype(np.float32)
    morph = np.zeros((n, 3), np.float32)
    morph[where] = what
    ibm = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    ibm[:, 3, :3] = rng.normal(0, 1, (3, 3))
    times = np.array([0, 0.5, 1.25], np.float32)
    spline = rng.normal(0, 1, (9, 4)).astype(np.float32)
    steps = rng.integers(-32767, 32768, (3, 4)).astype(np.int16)
    png = bytes(rng.integers(0, 256, 777).astype(np.uint8))
    A = {
        "POSITION": accessor(iv, 5126, n, "VEC3", 0, min=pos.min(0).tolist(), max=pos.max(0).tolist()),
        "NORMAL": accessor(iv, 5120, n, "VEC3", 12, True),
        "TEXCOORD_0": accessor(iv, 5123, n, "VEC2", 16, True),
        "COLOR_0": accessor(iv, 5121, n, "VEC3", 20, True),
        "JOINTS_0": accessor(iv, 5121, n, "VEC4", 24),
        "WEIGHTS_0": accessor(iv, 5121, n, "VEC4", 28, True),
    }
    ix = accessor(view(idx.tobytes()), 5121, idx.size, "SCALAR")
    mt = accessor(None, 5126, n, "VEC3", sparse={"count": 40, "indices": {"bufferView": view(where.tobytes()), "componentType": 5123}, "values": {"bufferView": view(what.tobytes())}})
    ib = accessor(view(ibm.tobytes()), 5126, 3, "MAT4")
    tv = accessor(view(times.tobytes()), 5126, 3, "SCALAR")
    sv = accessor(view(spline.tobytes()), 5126, 9, "VEC4")
    qv = accessor(view(steps.tobytes()), 5122, 3, "VEC4", 0, True)
    js = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
        "nodes": [{"name": "root", "children": [1, 2], "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 4, 5, 6, 1]}, {"name": "body", "mesh": 0, "skin": 0}, {"name": "hip", "children": [3], "translation": [0, 1, 0]}, {"name": "knee", "children": [4]}, {"name": "foot"}],
        "meshes": [{"name": "body", "weights": [0.25], "extras": {"targetNames": ["puff"]}, "primitives": [{"attributes": A, "indices": ix, "material": 0, "targets": [{"POSITION": mt}]}]}],
        "skins": [{"joints": [2, 3, 4], "inverseBindMatrices": ib}],
        "materials": [{"name": "cloth", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.6}, "alphaMode": "MASK"}],
        "textures": [{"source": 0}], "images": [{"name": "cloth", "mimeType": "image/png", "bufferView": view(png)}],
        "animations": [{"name": "wave", "samplers": [{"input": tv, "output": sv, "interpolation": "CUBICSPLINE"}, {"input": tv, "output": qv, "interpolation": "STEP"}],
                        "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}, {"sampler": 1, "target": {"node": 4, "path": "rotation"}}]}],
        "accessors": acc, "bufferViews": views,
    }
    while len(b) % 4:
        b.append(0)
    js["buffers"] = [{"byteLength": len(b)}]
    t = json.dumps(js).encode()
    t += b" " * (-len(t) % 4)
    f = out / "synthetic.glb"
    f.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(b)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(b), 0x004E4942) + b)
    # The truth comes from the arrays above, not from reading the file.
    rgba = np.ones((n, 4))
    rgba[:, :3] = col / 255
    truth = {"meshes.0.0.positions": pos, "meshes.0.0.normals": np.maximum(nor / 127, -1), "meshes.0.0.uv0": uv / 65535, "meshes.0.0.colors": rgba, "meshes.0.0.joints": joints,
             "meshes.0.0.weights": weights / 255, "meshes.0.0.indices": idx, "meshes.0.0.morph0.positions": morph, "skins.0": ibm, "animations.0.0.times": times,
             "animations.0.0.values": spline, "animations.0.1.times": times, "animations.0.1.values": np.maximum(steps / 32767, -1), "images.0": np.frombuffer(png, np.uint8)}
    (out / "synthetic.json").write_text(json.dumps({k: summary(v) for k, v in truth.items()}, indent=1))


def reference(path):
    d = path.read_bytes()
    n = struct.unpack_from("<I", d, 12)[0]
    js, bin = json.loads(d[20:20 + n]), d[28 + n:]

    def get(i):
        a = js["accessors"][i]
        t, w = CT[a["componentType"]], W[a["type"]]

        def raw(bv, off, t, count, w):
            v = js["bufferViews"][bv]
            s = v.get("byteStride") or np.dtype(t).itemsize * w
            return np.ndarray((count, w), t, bin, v.get("byteOffset", 0) + off, (s, np.dtype(t).itemsize)).copy()
        x = raw(a["bufferView"], a.get("byteOffset", 0), t, a["count"], w) if "bufferView" in a else np.zeros((a["count"], w), t)
        if "sparse" in a:
            s = a["sparse"]
            x[raw(s["indices"]["bufferView"], s["indices"].get("byteOffset", 0), CT[s["indices"]["componentType"]], s["count"], 1)[:, 0]] = raw(s["values"]["bufferView"], s["values"].get("byteOffset", 0), t, s["count"], w)
        return np.maximum(x / np.iinfo(t).max, -1) if a.get("normalized") else x
    names = {"POSITION": "positions", "NORMAL": "normals", "TANGENT": "tangents", "TEXCOORD_0": "uv0", "TEXCOORD_1": "uv1", "COLOR_0": "colors", "JOINTS_0": "joints", "WEIGHTS_0": "weights"}
    out = {}
    for m, mesh in enumerate(js.get("meshes", [])):
        for p, prim in enumerate(mesh["primitives"]):
            for k, i in prim["attributes"].items():
                if k in names:
                    x = get(i)
                    if k == "COLOR_0" and x.shape[1] == 3:
                        x = np.hstack([x, np.ones((len(x), 1))])
                    out[f"meshes.{m}.{p}.{names[k]}"] = summary(x)
            if "indices" in prim:
                out[f"meshes.{m}.{p}.indices"] = summary(get(prim["indices"]))
            for t, tgt in enumerate(prim.get("targets", [])):
                for k, i in tgt.items():
                    out[f"meshes.{m}.{p}.morph{t}.{names[k]}"] = summary(get(i))
    for i, s in enumerate(js.get("skins", [])):
        out[f"skins.{i}"] = summary(get(s["inverseBindMatrices"]))
    for i, a in enumerate(js.get("animations", [])):
        for c, ch in enumerate(a["channels"]):
            s = a["samplers"][ch["sampler"]]
            out[f"animations.{i}.{c}.times"], out[f"animations.{i}.{c}.values"] = summary(get(s["input"])), summary(get(s["output"]))
    for i, im in enumerate(js.get("images", [])):
        v = js["bufferViews"][im["bufferView"]]
        out[f"images.{i}"] = summary(np.frombuffer(bin, np.uint8, v["byteLength"], v.get("byteOffset", 0)))
    path.with_suffix(".json").write_text(json.dumps(out, indent=1))
    print(path.name, len(out), "arrays,", sum(1 for a in js["accessors"] if "sparse" in a), "sparse accessors,", len(js.get("nodes", [])), "nodes")


if sys.argv[1] == "synthetic":
    synthetic(Path(sys.argv[2]))
else:
    reference(Path(sys.argv[2]))
