"""Turns the blocks that tools/blender/trees/pack.py writes into pictures (docs/assets/trees.md).

usage: python trees.py <trees folder with impostor.bin.gz, detail.bin.gz and trees.json> <public/trees>

A picture holds one mip of several layers, one below the other. The mips cannot be made in the game: they keep the coverage of the crowns.
Needs imagecodecs besides what pack.py needs.
"""
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import imagecodecs
import numpy as np

from pack import encode

# Texture, file name, quality of mip 0, what it holds.
TEXTURES = [("impostor", "color", 62, "srgb"), ("impostor", "light", 54, "data"), ("detail", "detail", 58, "data")]
TALLEST = 8192


def stacks(blob, offset, width, height, layers, mips):
    """Every mip with all its layers one below the other, as rgba."""
    out = []
    for m in range(mips):
        w, h = max(1, width >> m), max(1, height >> m)
        bw, bh = (w + 3) // 4, (h + 3) // 4
        size = bw * bh * 16 * layers
        a = imagecodecs.bcn_decode(blob[offset:offset + size], 7, shape=(bh * 4 * layers, bw * 4, 4))
        out.append(np.ascontiguousarray(a))
        offset += size
    return out, offset


if __name__ == "__main__":
    source, target = sys.argv[1:3]
    with open(os.path.join(source, "trees.json")) as f:
        man = json.load(f)
    raw = {k: gzip.open(os.path.join(source, f"{k}.bin.gz")).read() for k in ("impostor", "detail")}
    offset = 0
    jobs, entries = [], []
    for key, name, quality, kind in TEXTURES:
        t = man[key]
        w, h = (t["width"], t["height"]) if key == "impostor" else (t["size"], t["size"])
        mips, offset = stacks(raw[key], offset if name == "light" else 0, w, h, t["layers"], t["mips"])
        for m, a in enumerate(mips):
            if name == "light":
                a[..., 3] = 255  # depth, which no shader reads
            tall = a.shape[0] // t["layers"]
            most = TALLEST // tall
            for layer in range(0, t["layers"], most):
                n = min(most, t["layers"] - layer)
                file = f"{name}_{m}_{layer}.avif"
                entries.append((key, name, dict(file=file, mip=m, layer=layer, layers=n)))
                # The coarse mips are tiny and seen everywhere.
                jobs.append((a[layer * tall:(layer + n) * tall], os.path.join(target, file), (min(90, quality + 2 * m),) * 2, kind))
    for t in ("impostor", "detail"):
        for k in ("file", "bytes", "format", "formats"):
            man[t].pop(k, None)
    with ProcessPoolExecutor() as ex:
        for (key, name, e), (size, db) in zip(entries, ex.map(encode, *zip(*jobs))):
            print(e["file"], e["mip"], size, " ".join(f"{x:.1f}" for x in db), flush=True)
            man[key].setdefault("pictures" if key == "detail" else name, []).append(dict(e, bytes=size))
    with open(os.path.join(target, "trees.json"), "w") as f:
        json.dump(man, f, indent=1)
