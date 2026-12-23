"""Packs the images of the materials, the rocks, the pilot and the roofs for streaming (docs/assets/assets.md).

usage: python pack.py <folder with the lossless originals> <public folder> [name filter]

The originals are what public/ held before this script, for example from `git archive 217ddc4 public | tar x -C /tmp/originals`.
Every image becomes two AVIF files: <name>.avif, and small/<name>.avif, which is one of its mips. The game loads the small ones first and keeps
them for that mip and all coarser ones, so they are filtered here the way mips.wgsl and normals.wgsl do it. Those in HALF also get
half/<name>.avif, their mip 1, which phones load instead of <name>.avif. With HALF_ONLY=1 in the environment nothing else is written.
Needs avifenc and avifdec 1.4 (libaom 3.15) in PATH, numpy, numba and pillow.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../geo/world"))
import codec

SPEED = 3
# Pattern, mip that the small version is, quality of the image (colour, alpha) and of the small version, what it holds. A later line wins. The images
# repeat only among the materials.
IMAGES = [
    ("materials/macro_cliff_n.webp", 1, (68, 68), (55, 55), "data"),  # the mesh reads its mip 1
    ("materials/*_dh.webp", 3, (76, 64), (82, 76), "detail"),
    ("materials/*_nra.webp", 3, (66, 66), (74, 74), "normals"),
    # Seldom seen up close.
    *((f"materials/*_{n}_dh.webp", 3, (66, 56), (82, 76), "detail") for n in ("forest", "gravel", "riverbed", "asphalt")),
    *((f"materials/*_{n}_nra.webp", 3, (62, 62), (74, 74), "normals") for n in ("forest", "gravel", "riverbed", "asphalt")),
    # Smooth, so that errors show, and cheap.
    ("materials/*_snow_dh.webp", 3, (90, 70), (82, 76), "detail"),
    ("materials/*_snow_nra.webp", 3, (85, 85), (74, 74), "normals"),
    ("ground/rock_?_*.webp", 3, (62, 62), (74, 74), "data"),
    ("pilot/*_color.png", 2, (72, 72), (65, 65), "srgb"),
    ("pilot/*_nra.png", 2, (70, 70), (60, 60), "normals"),
    ("world/buildings_roofs.webp", 3, (60, 60), (65, 65), "detail"),
]
HALF = ("materials/", "pilot/", "world/")
HALF_ONLY = os.environ.get("HALF_ONLY") == "1"


def lanczos(x):
    return np.sinc(x) * np.sinc(x / 2) * (np.abs(x) < 2)


def sharp(a, wrap):
    """Half the size with the filter of mips.wgsl."""
    k = lanczos((np.arange(-4, 4) + 0.5) / 2)
    k /= k.sum()
    for ax in (0, 1):
        a = np.moveaxis(a, ax, 0)
        n = a.shape[0]
        a = sum(w * np.take(a, np.arange(0, n, 2) + i - 3, axis=0, mode="wrap" if wrap else "clip") for i, w in enumerate(k))
        a = np.moveaxis(a, 0, ax)
    return np.clip(a, 0, 1)


def box(a):
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def encoded(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def small(a, mip, kind, wrap):
    a = a.astype(np.float32) / 255
    if kind == "normals":  # normals.wgsl: means of the normal, of roughness to the fourth and of occlusion
        xy = a[..., :2] * 2 - 1
        m = np.concatenate([xy, np.sqrt(np.maximum(0, 1 - (xy**2).sum(-1, keepdims=True))), a[..., 3:], a[..., 2:3] ** 4], -1)
        for _ in range(mip):
            m = box(m)
        r = np.clip(np.linalg.norm(m[..., :3], axis=-1, keepdims=True), 1e-3, 1)
        rough = np.clip(m[..., 4:] + 2 * (1 - r) / r, 0, 1) ** 0.25
        a = np.concatenate([m[..., :2] / r * 0.5 + 0.5, rough, m[..., 3:4]], -1)
    else:
        if kind == "srgb":
            a[..., :3] = linear(a[..., :3])
        for _ in range(mip):
            a = sharp(a, wrap)
        if kind == "srgb":
            a[..., :3] = encoded(a[..., :3])
    return np.floor(a * 255 + 0.5).astype(np.uint8)


def encode(a, path, quality, kind):
    """Writes the file and returns its size and the PSNR per channel."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        png, back = os.path.join(t, "a.png"), os.path.join(t, "b.png")
        opaque = (a[..., 3] == 255).all()
        Image.fromarray(a[..., :3] if opaque else a).save(png, compress_level=1)
        # Colours become YCbCr, data channels are kept apart (identity matrix). Always 4:4:4.
        matrix = "1/13/6" if kind in ("srgb", "detail") else "1/13/0"
        subprocess.run(["avifenc", "-j", "1", "-s", str(SPEED), "-d", "8", "-y", "444", "-r", "full", "--cicp", matrix, "-a", "tune=psnr",
                        "-q", str(quality[0]), "--qalpha", str(quality[1]), png, path], check=True, capture_output=True)
        subprocess.run(["avifdec", "-j", "1", "-d", "8", "--png-compress", "0", path, back], check=True, capture_output=True)
        b = np.asarray(Image.open(back).convert("RGBA"))
    mse = ((a.astype(np.float32) - b) ** 2).mean((0, 1))
    return os.path.getsize(path), 10 * np.log10(65025 / np.maximum(mse, 1e-6))


def pack(job):
    source, target, name, mip, quality, quality_small, kind = job
    a = np.asarray(Image.open(os.path.join(source, name)).convert("RGBA"))
    folder, file = os.path.split(os.path.splitext(name)[0] + ".avif")
    wrap = name.startswith("materials/")
    if name.startswith(HALF) and "macro_cliff" not in name:
        h = encode(small(a, 1, kind, wrap), os.path.join(target, folder, "half", file), quality, kind)
        if HALF_ONLY:
            return name, h, h
    elif HALF_ONLY:
        return name, (0, []), (0, [])
    s = encode(small(a, mip, kind, wrap), os.path.join(target, folder, "small", file), quality_small, kind)
    return name, s, encode(a, os.path.join(target, folder, file), quality, kind)


def pack_height(source, target):
    """The relief of the walls in 2048 steps of 1.6 mm, in the format of the height tiles: decodeHeights() in src/engine/assets/decode.ts."""
    a = np.asarray(Image.open(os.path.join(source, "materials/macro_cliff_h.webp")).convert("RGB")).astype(np.int32)
    v = (a[..., 0] * 256 + a[..., 1] + 16) * 2047 // 65535
    data, back = codec.encode_heights(v, np.zeros([n // codec.BLOCK for n in v.shape], np.int64))
    assert (back == v).all()
    with open(os.path.join(target, "materials/macro_cliff_h.bin"), "wb") as f:
        f.write(data)
    return len(data)


def manifest(source, target, sizes):
    with open(os.path.join(source, "materials/materials.json")) as f:
        man = json.load(f)
    for e in [*man["layers"], man["macro"]]:
        keys = ("detailHeight", "normalRoughAo") if "detailHeight" in e else ("height", "normalAo")
        e["bytes"] = [sizes["materials/" + e[k]] for k in keys]
        for k in keys:
            e[k] = e[k].replace("cliff_h.webp", "cliff_h.bin").replace(".webp", ".avif")
    man["macro"]["decode"] = ("height: whole numbers from 0 to 2047 in the format of the height tiles, metres = (number / 2047 - heightMid) * heightRange_m, "
                              "outwards positive. normal image: r, g normal as above, b occlusion up to 9 m, opaque.")
    with open(os.path.join(target, "materials/materials.json"), "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    source, target = sys.argv[1:3]
    only = sys.argv[3] if len(sys.argv) > 3 else ""
    jobs = {}
    for pattern, *how in IMAGES:
        for f in glob.glob(os.path.join(source, pattern)):
            name = os.path.relpath(f, source)
            if only in name and "macro_cliff_h" not in name:
                jobs[name] = (source, target, name, *how)
    total = [0, 0]
    sizes = {}
    with ProcessPoolExecutor() as ex:
        for name, s, f in ex.map(pack, sorted(jobs.values(), key=lambda j: j[2])):
            total = [total[0] + s[0], total[1] + f[0]]
            sizes[name] = f[0]
            print(f"{name:34s}", " | ".join(f"{n / 1e6:6.3f} MB " + " ".join(f"{x:5.1f}" for x in db) for n, db in (s, f)), flush=True)
    if not only and not HALF_ONLY:
        sizes["materials/macro_cliff_h.webp"] = pack_height(source, target)
        manifest(source, target, sizes)
        print("macro_cliff_h", sizes["materials/macro_cliff_h.webp"])
    print(f"small {total[0] / 1e6:.2f} MB, full {total[1] / 1e6:.2f} MB")
