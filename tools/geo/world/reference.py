"""The rasters as the survey tools wrote them (.hz, .gz and .webp of commit 6fd4114): the reference for packing."""
import gzip
import json
from collections import namedtuple
from functools import cache

import numpy as np
from PIL import Image

Level = namedtuple('Level', 'x0 z0 cell samples min max unit')
_level = lambda x0, z0, cell, n, lo, hi: Level(x0, z0, cell, n, lo, hi, (hi - lo) / 65535)
LEVELS = {
    'L0': _level(-4608, -4096, 1, 8192, 756.0, 4159.0),
    'L1': _level(-8192, -8192, 2, 8192, 640.0, 4159.0),
    'L2': _level(-32768, -32768, 16, 4096, 460.0, 4280.0),
    'L3': _level(-131072, -131072, 64, 4096, 60.0, 4812.0),
}
SOURCE = 2048


def _hz(path):
    raw = np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8)
    n = SOURCE * SOURCE
    z = raw[:n].astype(np.uint16) | raw[n:].astype(np.uint16) << 8
    r = (z >> 1) ^ (0 - (z & 1)).astype(np.uint16)
    return np.cumsum(np.cumsum(r.reshape(SOURCE, SOURCE), axis=1, dtype=np.uint16), axis=0, dtype=np.uint16)


def _gz(path):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8).reshape(SOURCE, SOURCE)


class Reference:
    def __init__(self, world, scratch):
        self.world, self.scratch = world, scratch

    @cache
    def json(self, name):
        return json.loads((self.world / name).read_text())

    def _raster(self, tiles, size, read, extra=()):
        a = np.empty((size, size, *extra), np.uint16 if read is _hz else np.uint8)
        for t in tiles:
            a[t['ty'] * SOURCE:][:SOURCE, t['tx'] * SOURCE:][:, :SOURCE] = read(self.world / t['file'])
        return a

    def _entry(self, name, kind):
        for f in ('heights.json', 'imagery.json', 'far.json'):
            e = self.json(f)['levels'].get(name, {})
            if kind in e:
                return e[kind]
            if kind == 'height' and 'tiles' in e:
                return e

    @cache
    def height(self, name):
        e = self._entry(name, 'height')
        return self._raster(e['tiles'], e['size'], _hz)

    @cache
    def classes(self, name):
        """Surface classes with roads, water and houses drawn over them."""
        e = self._entry(name, 'surf')
        a = self._raster(e['tiles'], e['size'], _gz)
        over = self.json('vectors.json')['overlay']['levels'].get(name)
        if over:
            o = self._raster(over['tiles'], over['size'], _gz)
            a[o != 255] = o[o != 255]
        return a

    @cache
    def colour(self, name):
        e = self._entry(name, 'color')
        return self._raster(e['tiles'], e['size'], lambda p: np.asarray(Image.open(p).convert('RGB')), (3,))

    @cache
    def seen(self, name, who):
        """Smallest distance in metres from which each block of 16 samples can be seen (reach.py), infinite when from nowhere."""
        return np.load(self.scratch / f'{who}_{name}.npy')
