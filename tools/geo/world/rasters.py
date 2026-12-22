"""The world rasters as they are shipped in public/world, for tools that need them as arrays."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import codec


def manifest(world, name, kind):
    """The entry of a raster: kind is height, surf or color."""
    for f in ('heights.json', 'imagery.json', 'far.json'):
        e = json.loads((Path(world) / f).read_text())['levels'].get(name, {})
        if kind in e:
            return e[kind]
        if kind == 'height' and 'tiles' in e:
            return e
    raise KeyError(f'{kind} {name}')


def _join(world, e, read, dtype, extra=()):
    a = np.zeros((e['size'], e['size'], *extra), dtype)
    n = e['tile']
    for t in e['tiles']:
        a[t['ty'] * n:][:n, t['tx'] * n:][:, :n] = read(Path(world) / t['file'])
    return a


def _fill(a, e, finer):
    """The square that comes from the finer level."""
    i = e['inner']
    m = i['margin']
    a[i['y']:i['y'] + i['size'], i['x']:i['x'] + i['size']] = finer[m:m + i['size'], m:m + i['size']]


def height(world, name):
    """u16, metres = min + v * (max - min) / 65535 with min and max of the manifest."""
    e = manifest(world, name, 'height')
    a = _join(world, e, lambda p: codec.decode_heights(p.read_bytes(), e['tile']), np.uint16)
    if 'inner' in e:
        f = manifest(world, 'L0', 'height')
        v = height(world, 'L0').astype(np.int64)
        v = v[::2, ::2] + v[::2, 1::2] + v[1::2, ::2] + v[1::2, 1::2]
        d = 4 * (e['max'] - e['min'])
        _fill(a, e, np.floor(((f['min'] - e['min']) * 65535 * 4 + d / 2 + v * (f['max'] - f['min'])) / d))
    return a


def metres(world, name):
    e = manifest(world, name, 'height')
    return e['min'] + height(world, name).astype(np.float32) * np.float32((e['max'] - e['min']) / 65535)


def classes(world, name):
    """u8, with roads, water and houses."""
    e = manifest(world, name, 'surf')
    a = _join(world, e, lambda p: codec.decode_classes(p.read_bytes(), e['tile']), np.uint8)
    if 'inner' in e:
        _fill(a, e, classes(world, 'L0')[1::2, 1::2])
    return a


def colour(world, name):
    """u8 rgb, sRGB encoded albedo."""
    e = manifest(world, name, 'color')
    b = e.get('border', 0)

    def read(p):
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(['avifdec', '--png-compress', '1', p, f'{t}/a.png'], check=True, stdout=subprocess.DEVNULL)
            return np.asarray(Image.open(f'{t}/a.png').convert('RGB'))[b:b + e['tile'], b:b + e['tile']]
    return _join(world, e, read, np.uint8, (3,))
