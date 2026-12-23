"""Compares the packed world with the reference and prints what was lost.

    $PY tools/geo/world/verify.py $S/raw/public/world $S/world public/world [picture.png]

Heights: error in metres and of the slope as the renderer takes it, by class and by the distance from which the ground can be seen.
`slope` is the rms error, `share` the same as part of the roughness that the slope has there anyway. `ridge` is the mean error of local tops.
With a picture: relief under a low sun, reference left, packed right.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

import rasters
from pack import slopes
from reference import LEVELS, Reference

NAMES = ['rock', 'scree', 'snow', 'ice', 'grass', 'forest', 'dirt', 'asphalt', 'water', 'building', 'riverbed']
DISTANCES = [500, 5000, 20000, np.inf]


def row(label, m, e, s, rough, extra=''):
    if m.any():
        print(f'  {label:22} {m.mean() * 100:5.1f} %   largest {np.abs(e[m]).max():6.2f} m   rms {np.sqrt((e[m] ** 2).mean()):6.3f} m   slope {np.sqrt((s[m]).mean()):.4f}   share {np.sqrt(s[m].mean() / rough[m].mean()):.2f}{extra}', flush=True)


def heights(ref, world, name):
    lv = LEVELS[name]
    old, new = ref.height(name), rasters.height(world, name)
    c = ref.classes(name)
    e = (new.astype(np.float32) - old) * lv.unit
    s = sum(g ** 2 for g in slopes(e)) / 2 / lv.cell ** 2
    h = old.astype(np.float32) * lv.unit
    rough = gaussian_filter(sum((g - gaussian_filter(g, 2.0)) ** 2 for g in slopes(h)) / 2 / lv.cell ** 2, 2.5)
    level = rasters.manifest(world, name, 'height')
    print(f'{name} heights: {level["bytes"] / 1e6:.2f} MB, was {ref._entry(name, "height")["bytes"] / 1e6:.2f} MB')
    if name == 'L0':
        near = np.zeros(e.shape, np.float32)
    else:
        near = np.minimum(ref.seen(name, 'suit'), ref.seen(name, 'canopy')).repeat(16, 0).repeat(16, 1)
    seen = np.isfinite(near)
    top = h >= maximum_filter(h, 9)
    low = 0
    for d in DISTANCES:
        m = seen & (near >= low) & (near < d)
        t = m & top
        row(f'seen from {low} m' if d == np.inf else f'seen from {low}..{d} m', m, e, s, rough, f'   ridge {e[t].mean():+.2f} m' if t.any() else '')
        low = d
    row('never seen', ~seen, e, s, rough, f'   ridge {e[~seen & top].mean():+.2f} m' if (~seen).any() else '')
    for i, n in enumerate(NAMES):
        row(n, seen & (c == i), e, s, rough)
    return old, new


def relief(h, lv, x, y, size=300, sun=(128, 12)):
    gx, gy = (g / lv.cell * lv.unit for g in slopes(h[y - 4:y + size + 4, x - 4:x + size + 4].astype(np.float32)))
    a, e = np.radians(sun)
    light = (-gx * np.sin(a) * np.cos(e) + np.sin(e) + gy * np.cos(a) * np.cos(e)) / np.sqrt(gx ** 2 + gy ** 2 + 1)
    return (255 * np.clip(0.1 + np.clip(light, 0, 1), 0, 1) ** (1 / 2.2)).astype(np.uint8)[4:-4, 4:-4]


PLACES = [('L0', 7000, 6700), ('L0', 2460, 1500), ('L0', 1500, 900), ('L1', 6500, 7000), ('L1', 1000, 1000), ('L2', 1000, 600)]

if __name__ == '__main__':
    ref, world = Reference(Path(sys.argv[1]), Path(sys.argv[2])), Path(sys.argv[3])
    pictures = []
    for name in LEVELS:
        old, new = heights(ref, world, name)
        pictures += [np.hstack([relief(v, LEVELS[name], x, y) for v in (old, new)]) for n, x, y in PLACES if n == name]
        a, b = ref.classes(name), rasters.classes(world, name)
        seen = np.ones(a.shape, bool) if name == 'L0' else np.isfinite(np.minimum(ref.seen(name, 'suit'), ref.seen(name, 'canopy'))).repeat(16, 0).repeat(16, 1)
        print(f'{name} classes: {rasters.manifest(world, name, "surf")["bytes"] / 1e6:.2f} MB, {(a != b)[seen].mean() * 100:.3f} % of what can be seen differ')
        a, b = (rasters.colour(w, name) if w is world else ref.colour(name) for w in (ref, world))
        k = a.shape[0] // seen.shape[0]
        seen = seen.repeat(k, 0).repeat(k, 1)
        e = np.concatenate([((a[i:i + 1024].astype(np.float32) - b[i:i + 1024]) ** 2).mean(axis=2)[seen[i:i + 1024]] for i in range(0, a.shape[0], 1024)])
        print(f'{name} photo: {rasters.manifest(world, name, "color")["bytes"] / 1e6:.2f} MB, was {ref._entry(name, "color")["bytes"] / 1e6:.2f} MB, {10 * np.log10(65025 / e.mean()):.1f} dB where it can be seen\n', flush=True)
    if len(sys.argv) > 4:
        Image.fromarray(np.vstack(pictures)).save(sys.argv[4])
