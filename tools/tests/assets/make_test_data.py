"""Write BRIEF-format test tiles (heights, colours, surface classes, material images) for the asset pipeline tests.

usage: python -I make_test_data.py <out_dir> <shared_raster_dir> [what ...]
       what is any of: heights surf color materials seams (default: all)

Real rasters from <shared_raster_dir> are used when they exist (dtm_L0_1m.npy, ortho_L0_rgb.npy). Otherwise the
script synthesises terrain and imagery with a similar spectrum, so the tests never depend on another area's downloads.
Everything goes to <out_dir>; the shared rasters are only read. At most 6 processes.
"""
import gzip
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 2048
WORKERS = 6


def fractal(n, seed, beta=2.0):
    """Tileable noise with a power-law spectrum, 0..1."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfft2(rng.standard_normal((n, n)).astype(np.float32))
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :]
    k = np.hypot(fx, fy)
    k[0, 0] = 1
    a = np.fft.irfft2(f * (k ** (-beta / 2 - 0.5)), s=(n, n))
    a -= a.min()
    return (a / a.max()).astype(np.float32)


def encode_hz(v):
    """BRIEF height encoding: gradient predictor inside the tile, zigzag, low bytes then high bytes, one gzip stream."""
    v = v.astype(np.int64)
    p = np.zeros((v.shape[0] + 1, v.shape[1] + 1), np.int64)
    p[1:, 1:] = v
    r = (v - (p[1:, :-1] + p[:-1, 1:] - p[:-1, :-1])) & 0xFFFF
    s = r.astype(np.uint16).view(np.int16).astype(np.int32)
    z = ((s << 1) ^ (s >> 15)).astype(np.uint32) & 0xFFFF
    raw = (z & 0xFF).astype(np.uint8).tobytes() + (z >> 8).astype(np.uint8).tobytes()
    return gzip.compress(raw, 6, mtime=0)


def height_job(a):
    src, out, tx, ty, lo, hi = a
    h = np.load(src, mmap_mode="r")[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE]
    v = np.clip(np.round((h.astype(np.float64) - lo) / (hi - lo) * 65535), 0, 65535).astype(np.uint16)
    b = encode_hz(v)
    name = f"height_L0_{tx}_{ty}.hz"
    (out / name).write_bytes(b)
    # A checksum the browser can recompute: sum and xor-rotate free position-weighted sum, both modulo 2^32.
    w = (np.arange(v.size, dtype=np.uint64) % 65521) + 1
    return {"tx": tx, "ty": ty, "file": name, "bytes": len(b), "sum": int(v.sum(dtype=np.uint64) & 0xFFFFFFFF),
            "wsum": int((v.ravel().astype(np.uint64) * w).sum() & 0xFFFFFFFF)}


def color_job(a):
    src, out, tx, ty = a
    c = np.load(src, mmap_mode="r")[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE]
    name = f"color_L0_{tx}_{ty}.webp"
    f = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(c)).save(f, "WEBP", quality=90, method=2)
    (out / name).write_bytes(f.getvalue())
    return {"tx": tx, "ty": ty, "file": name, "bytes": len(f.getvalue())}


def surf_job(a):
    src, out, tx, ty = a
    h = np.load(src, mmap_mode="r")[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE]
    k = np.digitize(h, [800, 1000, 1500, 1900, 2300, 2700, 3100]).astype(np.uint8)
    b = gzip.compress(k.tobytes(), 6, mtime=0)
    name = f"surf_L0_{tx}_{ty}.gz"
    (out / name).write_bytes(b)
    return {"tx": tx, "ty": ty, "file": name, "bytes": len(b), "sum": int(k.sum(dtype=np.uint64))}


def seam_job(a):
    src, out, t, x, y = a
    c = np.load(src, mmap_mode="r")[6000:10096, 6000:10096]
    Image.fromarray(np.ascontiguousarray(c[y * t:(y + 1) * t, x * t:(x + 1) * t])).save(out / f"seam_{t}_{x}_{y}.png", compress_level=1)


def materials(out):
    """Four 2048² layers of each kind with independent channels, the hard case for a block encoder."""
    files = []
    for i in range(4):
        h = fractal(TILE, 100 + i, 1.6)
        gy, gx = np.gradient(h * 120)
        n = np.dstack([-gx, -gy, np.ones_like(h)])
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        rough = 0.35 + 0.6 * fractal(TILE, 200 + i, 1.2)
        ao = np.clip(1 - 1.5 * (fractal(TILE, 300 + i, 1.8) - 0.4).clip(0), 0, 1)
        nra = np.dstack([n[..., 0] * .5 + .5, n[..., 1] * .5 + .5, rough, ao])
        tint = fractal(TILE, 400 + i, 1.4)[..., None] * np.array([.5, .42, .33]) + h[..., None] * np.array([.3, .32, .36])
        dh = np.dstack([tint, h])
        for kind, a in (("nra", nra), ("dh", dh)):
            name = f"mat_{kind}_{i}.png"
            Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(out / name, compress_level=1)
            files.append(name)
    # Random bytes in every channel, alpha 0 included. Proves that decoding never touches the data.
    rng = np.random.default_rng(7)
    r = rng.integers(0, 256, (256, 256, 4), np.uint8)
    r[:64, :64, 3] = 0
    Image.fromarray(r, "RGBA").save(out / "exact_rgba.png")
    Image.fromarray(r, "RGBA").save(out / "exact_rgba.webp", lossless=True, exact=True)
    Image.fromarray(r[..., :3], "RGB").save(out / "exact_rgb.webp", lossless=True, exact=True)
    (out / "exact_rgba.bin").write_bytes(r.tobytes())
    return files


def main():
    out, shared = Path(sys.argv[1]), Path(sys.argv[2])
    what = set(sys.argv[3:]) or {"heights", "surf", "color", "materials", "seams"}
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "test.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    dtm, ortho = shared / "dtm_L0_1m.npy", shared / "ortho_L0_rgb.npy"
    if what & {"heights", "surf"} and not dtm.exists():
        dtm = out / "synthetic_dtm.npy"
        np.save(dtm, fractal(8192, 1, 2.4) * 3400 + 750)
    if what & {"color", "seams"} and not ortho.exists():
        ortho = out / "synthetic_ortho.npy"
        n = 16384
        a, b = np.tile(fractal(8192, 2, 1.3), (2, 2)), np.tile(fractal(8192, 3, 1.0), (2, 2))
        c = np.empty((n, n, 3), np.uint8)
        for k, (p, q) in enumerate(((150, 70), (140, 85), (120, 80))):
            c[..., k] = (a * p + b * q).astype(np.uint8)
        np.save(ortho, c)
    with ProcessPoolExecutor(WORKERS) as ex:
        if "heights" in what:
            h = np.load(dtm, mmap_mode="r")
            lo, hi = float(np.floor(h.min())), float(np.ceil(h.max()))
            t = list(ex.map(height_job, [(dtm, out, x, y, lo, hi) for y in range(4) for x in range(4)]))
            man["height"] = {"L0": {"size": 8192, "tile": TILE, "cell": 1, "min": lo, "max": hi, "tiles": t}}
        if "surf" in what:
            t = list(ex.map(surf_job, [(dtm, out, x, y) for y in range(4) for x in range(4)]))
            man["surf"] = {"L0": {"size": 8192, "tile": TILE, "tiles": t}}
        if "color" in what:
            t = list(ex.map(color_job, [(ortho, out, x, y) for y in range(8) for x in range(8)]))
            man["color"] = {"L0": {"size": 16384, "tile": TILE, "tiles": t, "source": ortho.name}}
        if "seams" in what:  # one picture without loss, cut into 1, 4 and 16 tiles
            list(ex.map(seam_job, [(ortho, out, t, x, y) for t in (4096, 2048, 1024) for y in range(4096 // t) for x in range(4096 // t)]))
        if "materials" in what:
            man["materials"] = materials(out)
    man_path.write_text(json.dumps(man, indent=1))
    for k in ("height", "surf", "color"):
        if k in man:
            print(k, len(man[k]["L0"]["tiles"]), "tiles", round(sum(t["bytes"] for t in man[k]["L0"]["tiles"]) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
