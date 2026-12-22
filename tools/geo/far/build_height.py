"""Build height_L2 (16 m) and height_L3 (64 m) before lake flattening, as float32 .npy in <raw/far>/work.
Sources: swissALTIRegio 10 m (L2) and its 40 m overview (L3), swissALTI3D 2 m inside L1, official summit heights.

Each level is first composed on a grid four times finer, then reduced with a least-squares fit of the bilinear surface
the renderer draws, plus a third of the measured crest lift, never leaving the range of the source inside the cell.
Scored against the 2 m survey inside L1 this gives a silhouette bias of 0.0 m and 2.3 m rms, where a plain average gives
-1.7 m and 4.1 m. The outer rim of L2 eases onto the L3 surface, so there is no step where the levels meet.
usage: python -I build_height.py <raw/far dir> <dtm_L1_2m.npy>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, spline_filter1d
from fetch_cog import load
from kernels import block_mean, block_range, crest_lift, hat_mean, upsample

CREST = 0.33
RIM = 768.0
#: well-known summits outside Switzerland: name, longitude, latitude, published height
ABROAD = [("Mont Blanc", 6.8652, 45.8326, 4806), ("Mont Blanc du Tacul", 6.8875, 45.8567, 4248), ("Aiguille Verte", 6.9701, 45.9346, 4122),
          ("Grandes Jorasses", 6.9884, 45.8687, 4208), ("Aiguille du Midi", 6.8873, 45.8786, 3842), ("Aiguille de Bionnassay", 6.8180, 45.8359, 4052),
          ("Gran Paradiso", 7.2661, 45.5176, 4061), ("Grivola", 7.2575, 45.5956, 3969), ("Mont Dolent", 7.0459, 45.9226, 3820),
          ("Grigna", 9.3873, 45.9533, 2410), ("Le Buet", 6.8529, 46.0246, 3096), ("Pointe Percée", 6.5560, 45.9557, 2750),
          ("La Tournette", 6.2862, 45.8278, 2351)]
FEATHER = 2000.0


def source(stem, level, fine):
    a, T, _ = load(stem, mmap=False)
    h = C.HALF[level]
    # The overviews of swissALTIRegio keep the north-west 10 m pixel of every block (checked: 100 % exact matches), so a
    # sample sits 5 m from the block corner instead of in its middle.
    s = 5.0 - T.a / 2
    # "south positive" coordinates: y = -northing
    return upsample(a, T.c + s, -T.f + s, T.a, C.E0 - h, -(C.N0 + h), fine, int(2 * h / fine))


def inset(outer, inner, cell, name):
    """Replace a centred square of outer by inner and carry the mismatch outwards, fading over FEATHER metres."""
    n, m = outer.shape[0], inner.shape[0]
    i0 = (n - m) // 2
    d = inner - outer[i0:i0 + m, i0:i0 + m]
    p5, p25, med, p75, p95 = np.percentile(d[::3, ::3], [5, 25, 50, 75, 95])
    edge = np.concatenate([d[0], d[-1], d[:, 0], d[:, -1]])
    print(f"{name}: inner - outer  p5 {p5:.2f}  p25 {p25:.2f}  median {med:.3f}  p75 {p75:.2f}  p95 {p95:.2f}  "
          f"rms {d.std():.2f} m; along the border median {np.median(edge):.3f} rms {edge.std():.2f} m", flush=True)
    outer += np.float32(med)  # datum difference, removed everywhere
    r = int(np.ceil(FEATHER / cell))
    # smooth the mismatch a little so that single cells do not smear outwards as streaks
    ds = gaussian_filter(np.pad(d - med, r, mode="edge").astype(np.float32), 48.0 / cell, mode="nearest", truncate=3)
    q = np.maximum(np.maximum(-np.arange(-r, m + r), np.arange(-r, m + r) - (m - 1)), 0).astype(np.float32)
    w = np.clip(1 - np.hypot(q[:, None], q[None, :]) * cell / FEATHER, 0, 1)
    a, b = i0 - r, i0 + m + r
    outer[a:b, a:b] += w * w * (3 - 2 * w) * ds
    outer[i0:i0 + m, i0:i0 + m] = inner
    return outer, dict(median=float(med), p5=float(p5), p95=float(p95), rms=float(d.std()), border_rms=float(edge.std()))


def reduce(f, k=4):
    # least-squares fit: the normal matrix of bilinear hats is [1 4 1] / 6 per axis, which is the cubic spline prefilter
    h = hat_mean(f, k).astype(np.float64)
    h = spline_filter1d(spline_filter1d(h, 3, 0, mode="nearest"), 3, 1, mode="nearest").astype(np.float32)
    lo, hi = block_range(f, k)
    return np.clip(h + CREST * crest_lift(f, h, k), lo, hi)


def ease_rim(h2, h3):
    """Let L2 end exactly on the bilinear L3 surface."""
    n = h2.shape[0]
    u = (np.arange(n) + 0.5) / 4 - 0.5 + (h3.shape[0] - n // 4) // 2
    i = np.floor(u).astype(int)
    t = (u - i).astype(np.float32)
    a = h3[i] * (1 - t[:, None]) + h3[i + 1] * t[:, None]
    a = a[:, i] * (1 - t) + a[:, i + 1] * t
    d = np.minimum(np.arange(n), np.arange(n)[::-1]) * C.cell("L2") / RIM
    w = np.clip(np.minimum(d[:, None], d[None, :]), 0, 1).astype(np.float32)
    w = w * w * (3 - 2 * w)
    return a + w * (h2 - a)


def pin_summits(h, level, peaks, limit):
    """Lift the highest cell at each official summit to its surveyed height where resampling lost a little of it."""
    n, c, half = h.shape[0], C.cell(level), C.HALF[level]
    lifts = []
    for name, kind, E, N, Z, *_ in peaks:
        i, j = int((C.N0 - N + half) // c), int((E - C.E0 + half) // c)
        if not (2 <= i < n - 2 and 2 <= j < n - 2) or Z < 300:
            continue
        w = h[i - 1:i + 2, j - 1:j + 2]
        d = Z - w.max()
        if 0 < d < limit:
            p, q = np.unravel_index(np.argmax(w), w.shape)
            h[i - 1 + p, j - 1 + q] = Z
            lifts.append(d)
    print(f"{level}: lifted {len(lifts)} summits, median {np.median(lifts):.1f} m, max {max(lifts):.1f} m")
    return h


def main():
    raw, l1 = Path(sys.argv[1]), sys.argv[2]
    peaks = [p for p in json.loads((raw / "vec/peaks.json").read_text()) if "ipfel" in p[1]]
    to_e_n = Transformer.from_crs(4326, 2056, always_xy=True)
    peaks += [(n, "abroad", *to_e_n.transform(lo, la), z) for n, lo, la, z in ABROAD]
    stats = {}
    # one kernel at a time: numba's thread pool must not be entered from two Python threads
    f2 = source(raw / "dem/alti_L2_10m", "L2", 4.0)
    l1m = block_mean(np.asarray(np.load(l1, mmap_mode="r")), 2)
    f2, stats["L1_in_L2"] = inset(f2, l1m, 4.0, "swissALTI3D 2 m in L2")
    h2 = pin_summits(reduce(f2), "L2", peaks, 12.0)
    np.save(raw / "work/dem_L2_8m.npy", block_mean(f2, 2))  # for shading at colour resolution
    f3 = source(raw / "dem/alti_L3_40m", "L3", 16.0)
    f3, stats["L2_in_L3"] = inset(f3, block_mean(f2, 4), 16.0, "L2 in L3")
    del f2
    h3 = pin_summits(reduce(f3), "L3", peaks, 50.0)
    np.save(raw / "work/h3_noflat.npy", h3)
    np.save(raw / "work/h2_noflat.npy", ease_rim(h2, h3))
    np.save(raw / "work/dem_L3_32m.npy", block_mean(f3, 2))
    (raw / "work/height_stats.json").write_text(json.dumps(stats, indent=1))
    print("L2", h2.min(), h2.max(), "L3", h3.min(), h3.max())


if __name__ == "__main__":
    main()
