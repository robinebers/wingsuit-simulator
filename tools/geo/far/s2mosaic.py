"""Seamless Sentinel-2 surface reflectance mosaic on a level grid: scenes harmonised, blended, clouds filled.
usage: python -I s2mosaic.py <raw/far dir> <L2|L3>   (L3 first; delete work/s2_curves.json to refit the harmonisation)
L3 also writes work/cloud_L3.npy and work/open_L3.npy, which tell fetch_s2.py what "fill" and "patch" have to bring.
  -> work/refl_<L>.npy (8192, 8192, 3) float32 reflectance R G B, NaN where no clear view exists, work/sun_<L>.npy (sun vector on a 256 grid)
"""
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from scipy import ndimage as nd
from fetch_cog import load

warnings.filterwarnings("ignore", message="Dataset has no geotransform")
BANDS = ("B04", "B03", "B02")
#: brightness knots of the per-scene correction (reflectance)
KNOTS = np.array([0.012, 0.028, 0.043, 0.06, 0.085, 0.125, 0.2, 0.36, 0.65, 0.95])
CLOUD = (0, 3, 8, 9, 10)


def scenes(raw, prefix):
    return sorted({p.name[len(prefix) + 1:-len("_B04.json")] for p in Path(raw, "s2").glob(f"{prefix}_*_B04.json")})


def dest_window(stem, level, n):
    """Rows and columns of the level grid touched by a cached window."""
    m = json.loads(Path(str(stem) + ".json").read_text())
    a, _, c, _, e, f = m["transform"]
    H, W = m["shape"]
    u = np.concatenate([np.linspace(c, c + W * a, 30)] * 2 + [np.full(30, c), np.full(30, c + W * a)])
    v = np.concatenate([np.full(30, f), np.full(30, f + H * e)] + [np.linspace(f, f + H * e, 30)] * 2)
    x, y = Transformer.from_crs(int(m["crs"]), 2056, always_xy=True).transform(u, v)
    cell, h = 2 * C.HALF[level] / n, C.HALF[level]
    c0, c1 = int((x.min() - C.E0 + h) // cell), int((x.max() - C.E0 + h) // cell) + 1
    r0, r1 = int((C.N0 + h - y.max()) // cell), int((C.N0 + h - y.min()) // cell) + 1
    return max(r0, 0), min(r1, n), max(c0, 0), min(c1, n)


def warp(stem, level, n, win, how, a=None):
    b, T, m = load(stem, mmap=False)
    a = b if a is None else a
    r0, r1, c0, c1 = win
    G = C.transform_lv95(level, n)
    out = np.zeros((r1 - r0, c1 - c0), np.uint8 if how == Resampling.nearest else np.float32)
    reproject(a, out, src_transform=T, src_crs=CRS.from_epsg(int(m["crs"])), src_nodata=0,
              dst_transform=G * Affine.translation(c0, r0), dst_crs=CRS.from_epsg(2056), dst_nodata=0,
              resampling=how, num_threads=1, warp_mem_limit=512)
    return out


def read(raw, prefix, s, level, n, how=Resampling.cubic):
    stem = f"{raw}/s2/{prefix}_{s}_"
    win = dest_window(stem + "B04", level, n)
    # Dark clear lakes have a red reflectance of exactly 0, which is also the "no data" value: tell them apart.
    raw_b = [load(stem + k, mmap=False)[0] for k in BANDS]
    some = np.maximum(np.maximum(raw_b[0], raw_b[1]), raw_b[2]) > 0
    raw_b = [np.where(some & (q == 0), 1, q).astype(q.dtype) for q in raw_b]
    with ThreadPoolExecutor(3) as ex:
        b = list(ex.map(lambda q: warp(stem + q[0], level, n, win, how, q[1]), zip(BANDS, raw_b)))
    rgb = np.stack(b, -1) / 1e4
    scl = warp(stem + "SCL", level, n, win, Resampling.nearest) if Path(stem + "SCL.npy").exists() else None
    return win, rgb, scl


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def clear_mask(scl, cell):
    """1 on clear ground, 0 on cloud and cloud shadow, soft in between."""
    if scl is None:
        return None
    # A cloud throws a shadow: small bright spots without one are roofs, quarries and snow. Shadow needs a cloud too.
    white, dark = np.isin(scl, CLOUD[2:]), scl == 3
    q = max(1, int(120 // cell))
    reach = int(np.ceil(2200 / (q * cell)))
    near_dark = np.kron(nd.maximum_filter(dark[::q, ::q], 2 * reach + 1), np.ones((q, q), bool))[:scl.shape[0], :scl.shape[1]]
    lab, k = nd.label(white, np.ones((3, 3), bool))
    if k:
        area = np.bincount(lab.ravel(), minlength=k + 1) * cell * cell
        hit = np.zeros(k + 1, bool)
        hit[np.unique(lab[:near_dark.shape[0], :near_dark.shape[1]][near_dark])] = True
        ok = (area > 1.0e6) | (hit & (area > 4e3))
        ok[0] = False
        white = ok[lab]
    near_white = np.kron(nd.maximum_filter(white[::q, ::q], 2 * reach + 1), np.ones((q, q), bool))[:scl.shape[0], :scl.shape[1]]
    cl = white
    cl[:near_white.shape[0], :near_white.shape[1]] |= dark[:near_white.shape[0], :near_white.shape[1]] & near_white
    d = nd.distance_transform_edt(~cl) * cell if cl.any() else np.full(cl.shape, 1e9)
    return smooth((d - 160) / 240)


def edge_weight(valid, cell, width):
    """Rises from 0 at the edge of the data to 1 after width metres. Works on a coarse copy, the result is smooth."""
    q = max(1, int(200 // cell))
    v = np.pad(valid[::q, ::q], 1)
    w = smooth(nd.distance_transform_edt(v)[1:-1, 1:-1] * q * cell / width)
    if q == 1:
        return w.astype(np.float32)
    z = nd.zoom(w.astype(np.float32), q, order=1)[:valid.shape[0], :valid.shape[1]]
    z = np.pad(z, ((0, valid.shape[0] - z.shape[0]), (0, valid.shape[1] - z.shape[1])), mode="edge")
    return np.maximum(z, 1e-3) * valid


def harmonise(raw, main, fill):
    """Correction curve per scene and band so that all overlaps agree: delta(reflectance) at KNOTS, least squares."""
    n = 2048
    names = [("L3", s) for s in main] + [("fill", s) for s in fill]
    with ThreadPoolExecutor(3) as ex:
        D = list(ex.map(lambda q: read(raw, q[0], q[1], "L3", n, Resampling.average), names))
    full = []
    for win, rgb, scl in D:
        a = np.zeros((n, n, 3), np.float32)
        r0, r1, c0, c1 = win
        ok = (rgb.max(-1) > 0) & (clear_mask(scl, 128.0) > 0.95)
        a[r0:r1, c0:c1] = np.where(ok[..., None], rgb, 0)
        full.append(a)
    S, K = len(names), len(KNOTS)
    water = np.load(raw / "work/water_L3.npy")[::2, ::2] > 0
    mid = np.sqrt(KNOTS[1:] * KNOTS[:-1])
    lo, hi = np.concatenate([[0.004], mid]), np.concatenate([mid, [1.6]])
    out = np.zeros((S, 3, K))
    res0, res1 = [], []
    for b in range(3):
        A, y, w, tag = [], [], [], []
        for i in range(S):
            for j in range(i + 1, S):
                m = (full[i][..., 0] > 0) & (full[j][..., 0] > 0) & ~water
                if m.sum() < 1500:
                    continue
                p, q = full[i][..., b][m], full[j][..., b][m]
                ref = 0.5 * (p + q)
                for k in range(K):
                    t = (ref >= lo[k]) & (ref < hi[k])
                    if t.sum() < 120:
                        continue
                    row = np.zeros(S * K)
                    row[i * K + k], row[j * K + k] = 1, -1
                    d = float(np.median((q - p)[t]))
                    scale = 1 / (0.01 + KNOTS[k])
                    A.append(row * scale), y.append(d * scale), w.append(min(1.0, t.sum() / 3000) ** 0.5), tag.append(abs(d) * scale)
        for i in range(S):  # weak pull to zero, second differences small
            for k in range(K):
                row = np.zeros(S * K)
                row[i * K + k] = 1 / (0.01 + KNOTS[k])
                A.append(row), y.append(0), w.append(0.04 if i < len(main) else 0.01)
                if 0 < k < K - 1:
                    row = np.zeros(S * K)
                    row[i * K + k - 1:i * K + k + 2] = np.array([1, -2, 1]) / (0.01 + KNOTS[k])
                    A.append(row), y.append(0), w.append(0.15)
        A, y, w = np.array(A), np.array(y), np.array(w)
        sol = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        out[:, b] = sol.reshape(S, K)
        k = len(tag)
        res0.append(np.average(np.abs(y[:k]), weights=w[:k]))
        res1.append(np.average(np.abs(y[:k] - A[:k] @ sol), weights=w[:k]))
    print("overlap mismatch, relative: before", np.round(res0, 4), "after", np.round(res1, 4), flush=True)
    return {s: out[i] for i, (_, s) in enumerate(names)}


def correct(rgb, curve):
    x = np.sqrt(np.maximum(rgb, 0))
    kx = np.sqrt(KNOTS)
    out = np.empty_like(rgb)
    for b in range(3):
        out[..., b] = rgb[..., b] + np.interp(x[..., b], kx, curve[b]).astype(np.float32)
    return np.maximum(out, 0.0015)


def mosaic(raw, level):
    n = 8192
    cell = 2 * C.HALF[level] / n
    main = scenes(raw, "L3")
    fill = scenes(raw, "fill")
    cf = raw / "work/s2_curves.json"
    if not cf.exists() or set(main + fill) - set(json.loads(cf.read_text())):
        cur = harmonise(raw, main, fill)
        cf.write_text(json.dumps({k: v.tolist() for k, v in cur.items()}))
    cur = {k: np.array(v) for k, v in json.loads(cf.read_text()).items()}
    sun = json.loads((raw / "s2/sun.json").read_text())
    acc, wsum, clear = np.zeros((n, n, 3), np.float32), np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    sacc = np.zeros((256, 256, 3))
    prefix = level

    def vec(s):
        az, el = np.radians(sun[s][0] - 0.41), np.radians(sun[s][1])  # true north to grid north
        return np.array([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)])

    for s in scenes(raw, prefix):
        (r0, r1, c0, c1), rgb, scl = read(raw, prefix, s, level, n)
        ok = rgb.max(-1) > 0
        w = edge_weight(ok, cell, 12000.0 if level == "L3" else 5000.0)
        cm = clear_mask(scl, cell)
        rgb = correct(rgb, cur[s])
        if cm is not None:
            clear[r0:r1, c0:c1] = np.maximum(clear[r0:r1, c0:c1], np.where(ok, cm, 0))
            w = w * np.maximum(cm, 1e-4)
        else:
            clear[r0:r1, c0:c1][ok] = 1
        acc[r0:r1, c0:c1] += rgb * w[..., None]
        wsum[r0:r1, c0:c1] += w
        full = np.zeros((n, n), np.float32)
        full[r0:r1, c0:c1] = w
        sacc += full.reshape(256, n // 256, 256, n // 256).mean((1, 3))[..., None] * vec(s)
        print("  ", level, s, "done", flush=True)
    img = acc / np.maximum(wsum, 1e-9)[..., None]
    if level == "L3":
        np.save(raw / "work/cloud_L3.npy", (clear.reshape(2048, 4, 2048, 4).min((1, 3)) < 0.5).astype(np.uint8))
        acc[:], wsum[:] = 0, 0
        for s in fill:
            (r0, r1, c0, c1), rgb, scl = read(raw, "fill", s, level, n)
            ok = rgb.max(-1) > 0
            w = edge_weight(ok, cell, 4000.0) * np.maximum(clear_mask(scl, cell), 1e-4)
            acc[r0:r1, c0:c1] += correct(rgb, cur[s]) * w[..., None]
            wsum[r0:r1, c0:c1] += w
        have = wsum > 2e-3
        t = np.where(have, 1 - clear, 0)[..., None]
        img = img * (1 - t) + acc / np.maximum(wsum, 1e-9)[..., None] * t
        left = (clear < 0.98) & ~have
        for f in sorted(Path(raw, "s2").glob("patch_*_B04.json")):
            s = f.name[6:-9]
            (r0, r1, c0, c1), rgb, scl = read(raw, "patch", s, level, n)
            good = (rgb.max(-1) > 0) & (clear_mask(scl, cell) > 0.9)
            here, cur_img = left[r0:r1, c0:c1], img[r0:r1, c0:c1]
            ring = good & ~here & (clear[r0:r1, c0:c1] > 0.98)
            if ring.sum() < 200 or not (here & good).any():
                continue
            t = nd.gaussian_filter((here & good).astype(np.float32), 3)[..., None]
            t = np.where((here & good)[..., None], np.maximum(t, 1), t * good[..., None])
            for b in range(3):  # match the surroundings by quantiles
                q = np.linspace(0.02, 0.98, 9)
                x, y = np.quantile(rgb[..., b][ring], q), np.quantile(cur_img[..., b][ring], q)
                x = np.maximum.accumulate(x + np.arange(9) * 1e-7)
                v = rgb[..., b] + np.interp(rgb[..., b], x, y - x)
                cur_img[..., b] = cur_img[..., b] * (1 - t[..., 0]) + v * t[..., 0]
            left[r0:r1, c0:c1] &= ~good
        print("clouded on the main date", round(float((clear < 0.5).mean()) * 100, 2), "%, still open after filling", round(float(left.mean()) * 100, 3), "%")
        np.save(raw / "work/open_L3.npy", left)
        img[left] = np.nan
    else:
        # native 10 m band data where it was fetched
        fine = np.zeros((n, n), np.float32)
        for prefix in ("corner", "alpine"):
            for s in scenes(raw, prefix):
                (r0, r1, c0, c1), rgb, _ = read(raw, prefix, s, level, n)
                w = edge_weight(rgb.max(-1) > 0, cell, 400.0)[..., None]
                img[r0:r1, c0:c1] = img[r0:r1, c0:c1] * (1 - w) + correct(rgb, cur[s]) * w
                fine[r0:r1, c0:c1] = np.maximum(fine[r0:r1, c0:c1], w[..., 0])
                print("  ", level, prefix, s, "done", flush=True)
        np.save(raw / "work/fine_L2.npy", (fine * 255).astype(np.uint8))
    np.save(raw / f"work/refl_{level}.npy", img.astype(np.float32))
    sv = sacc / np.maximum(np.linalg.norm(sacc, axis=-1, keepdims=True), 1e-9)
    np.save(raw / f"work/sun_{level}.npy", sv)
    print(level, "reflectance", img.shape, "min", np.nanmin(img), "p99", np.nanpercentile(img[::16, ::16], 99))


if __name__ == "__main__":
    mosaic(Path(sys.argv[1]), sys.argv[2])
