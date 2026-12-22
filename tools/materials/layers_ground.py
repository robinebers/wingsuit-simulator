"""Scan-based ground layers: 3 scree, 8 gravel, 9 riverbed, 10 asphalt.
usage: python -I layers_ground.py <raw_dir> key [key ...]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quilt import *  # noqa: E402,F403
from finish import finish, save_layer, stats  # noqa: E402
from stones import scatter_stones  # noqa: E402


def relum(l, k):
    """Scale the luminance part of a log ratio."""
    y = l @ LUM
    return l + ((k - 1) * y)[..., None]


def scree(raw):
    """Angular alpine scree, mostly 3 to 40 cm, a few blocks to 80 cm. 8 m."""
    size, n = 8.0, N
    t = size / n
    log = []
    src = [
        Source(raw, "rocks_ground_01", t, 1.0, 2.0, slope=1.15, contrast=0.24, chroma=0.5, hp_m=1.4),
        Source(raw, "gray_rocks", t, 0.9, 1.7, contrast=0.20, chroma=0.3, hp_m=1.4),
        Source(raw, "rocky_trail", t, 0.5, 2.0, slope=1.15, contrast=0.22, chroma=0.4, hp_m=1.4),
    ]
    log += [f"{s.name} delight {s.info}" for s in src]
    c = quilt(src, n, (1.9 / t, 1.9 / t), seed=41, refine=60, rot=True, log=log, reuse=0.6)
    c = equalise(c, t, 0.7, 0.5)
    h, l, r = finish_canvas(c, t, 4.0, limit=3.2)
    skins = [Source(raw, k, t, 1, 1.0, contrast=0.13, chroma=0.5, hp_m=0.6) for k in ("rock_08", "rock_face_03")]
    h, l, r, info = scatter_stones(h, l, r, t, skins, count=420, dia=(0.13, 0.62), power=2.3, flat=(0.45, 0.8), facets=(9, 15),
                                   round_=0.02, bury=(0.25, 0.55), tone=0.20, seed=7)
    log.append(info)
    mean = np.array([0.275, 0.265, 0.245])
    return finish("scree", l, h, -0.4 * (l @ LUM) + r, size, 1.6, mean, 0.7, (0.76, 0.96),
                  meta=dict(sources=[s.name for s in src] + ["rock_08", "rock_face_03"])), log


def gravel(raw):
    """Alpine gravel road and trail: compacted grit with loose limestone chips. 5 m."""
    size, n = 5.0, N
    t = size / n
    log = []
    src = [
        Source(raw, "Ground069", t, 1.0, 1.0, slope=2.0, contrast=0.21, chroma=0.7, hp_m=1.0),
        Source(raw, "rocky_trail", t, 1.0, 0.85, slope=0.85, contrast=0.24, chroma=0.35, hp_m=1.0),
    ]
    log += [f"{s.name} delight {s.info}" for s in src]
    c = quilt(src, n, (1.25 / t, 1.25 / t), seed=47, refine=60, rot=True, log=log, reuse=0.6)
    c = equalise(c, t, 0.6, 0.55)
    h, l, r = finish_canvas(c, t, 2.5, limit=3.2)
    h = h + 0.005 * noise(n, 0.5 / t, 2.0 / t, 1.2, 9)
    skins = [Source(raw, "rock_08", t, 1, 0.8, contrast=0.12, chroma=0.5, hp_m=0.4)]
    h, l, r, info = scatter_stones(h, l, r, t, skins, count=900, dia=(0.022, 0.095), power=2.4, flat=(0.45, 0.8), facets=(8, 13),
                                   round_=0.10, bury=(0.35, 0.7), tone=0.26, seed=17)
    log.append(info)
    mean = np.array([0.255, 0.235, 0.200])
    return finish("gravel", l, h, -0.4 * (l @ LUM) + r, size, 1.1, mean, 0.35, (0.78, 0.97),
                  meta=dict(sources=[s.name for s in src] + ["rock_08"])), log


def riverbed(raw):
    """Glacial river bed: rounded grey cobbles, 3 to 45 cm, in grit. 7 m."""
    size, n = 7.0, N
    t = size / n
    log = []
    src = [
        Source(raw, "Rocks024L", t, 1.2, 1.25, slope=2.0, contrast=0.24, chroma=0.9, hp_m=1.4),
        Source(raw, "ganges_river_pebbles", t, 1.0, 1.7, contrast=0.26, chroma=0.45, hp_m=1.4),
        Source(raw, "river_small_rocks", t, 0.4, 1.2, slope=1.0, contrast=0.22, chroma=0.5, hp_m=1.4),
    ]
    log += [f"{s.name} delight {s.info}" for s in src]
    c = quilt(src, n, (1.8 / t, 1.8 / t), seed=53, refine=60, rot=True, log=log, reuse=0.6)
    c = equalise(c, t, 0.7, 0.5)
    h, l, r = finish_canvas(c, t, 3.5, limit=3.2)
    skins = [Source(raw, k, t, 1, 0.9, contrast=0.10, chroma=0.4, hp_m=0.5) for k in ("rock_08", "rock_face_03")]
    h, l, r, info = scatter_stones(h, l, r, t, skins, count=560, dia=(0.08, 0.46), power=2.3, flat=(0.42, 0.72), facets=(18, 30),
                                   round_=1.15, bury=(0.25, 0.5), tone=0.30, seed=27, skin_slope=0.35)
    log.append(info)
    mean = np.array([0.245, 0.245, 0.235])
    return finish("riverbed", l, h, -0.3 * (l @ LUM) + r, size, 1.4, mean, 0.6, (0.42, 0.86),
                  meta=dict(sources=[s.name for s in src] + ["rock_08", "rock_face_03"])), log


def asphalt(raw):
    """Worn mountain road asphalt. No cracks or patches: at 5 m every one of them would become a landmark."""
    size, n = 5.0, N
    t = size / n
    log = []
    src = [
        Source(raw, "Asphalt031", t, 1.0, 1.0, slope=1.4, contrast=0.17, chroma=1.0, hp_m=0.8),
        Source(raw, "asphalt_pit_lane", t, 1.0, 1.0, slope=1.6, contrast=0.19, chroma=0.6, hp_m=0.8),
    ]
    log += [f"{s.name} delight {s.info}" for s in src]
    c = quilt(src, n, (1.5 / t, 1.5 / t), seed=59, refine=36, rot=True, log=log, reuse=0.6)
    c = equalise(c, t, 0.9, 0.5)
    h, l, r = finish_canvas(c, t, 2.0, limit=3.5)
    h = h + 0.0007 * noise(n, 0.4 / t, 1.8 / t, 1.2, 9)
    mean = np.array([0.098, 0.097, 0.094])
    return finish("asphalt", l, h, -0.5 * (l @ LUM) + r, size, 1.1, mean, 0.2, (0.74, 0.95),
                  meta=dict(sources=[s.name for s in src])), log


if __name__ == "__main__":
    for k in sys.argv[2:]:
        t0 = time.time()
        L, log = globals()[k](sys.argv[1])
        save_layer(sys.argv[1], L)
        print("\n".join(log))
        print(stats(L), f"[{time.time()-t0:.0f} s]", flush=True)
