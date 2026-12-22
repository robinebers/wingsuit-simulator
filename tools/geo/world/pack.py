"""Packs the world rasters for the game: heights and classes with codec.py, the photo as AVIF.

    git archive 6fd4114 public/world | tar x -C $S/raw          # the reference: the rasters as the survey tools wrote them
    $PY tools/geo/world/reach.py $S/raw/public/world $S/world   # from where every cell can be seen, about 5 minutes
    $PY tools/geo/world/pack.py $S/raw/public/world $S/world public/world heights classes colour

`small` instead of `colour` makes only the small photos again. They depend on the exit that the title screen starts with.
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import correlate1d, distance_transform_edt, gaussian_filter, maximum_filter, minimum_filter

import codec
from reach import EARTH
from reference import LEVELS, Reference

HEIGHT_TILE = 1024
CLASS_TILE = 2048
# The part of L1 that is made from L0 when the game loads. Closer to its rim L0 fades into L1.
INNER = dict(x=1816, y=2072, size=4048, margin=24)
# The 0.5 m photo is loaded tile by tile, so every tile brings a rim of its neighbours.
PHOTO_TILE = 2048
PHOTO_BORDER = 8
QUALITY = {'L0': 70, 'L1': 65, 'L2': 65, 'L3': 65}
# Tiles that the first picture does not show start with half the resolution. All coarser mips are made from these.
SMALL_QUALITY = 80
# How much of the local roughness of the slope an error may add. Forest floor lies under trees.
SHARE = 0.5
FOREST = 0.65
# Far ground that nobody can see is smoothed over this many cells and stored in steps of this many units. It still casts shadows.
UNSEEN = {'L2': (2, 64), 'L3': (2, 96)}
# Metres on the ground that a pixel shows at a distance of one metre.
PIXEL = 0.0004


def slopes(h):
    """Slope at every sample as the renderer takes it (cubic B-spline), height units per cell."""
    a, b = [-0.5, 0, 0.5], [1 / 6, 4 / 6, 1 / 6]
    return correlate1d(correlate1d(h, a, axis=1), b, axis=0), correlate1d(correlate1d(h, a, axis=0), b, axis=1)


def blocks(a, f, size=codec.BLOCK):
    n = a.shape[0] // size
    return f(a.reshape(n, size, n, size).transpose(0, 2, 1, 3).reshape(n, n, -1), axis=2)


def roughness(h):
    """Slope that is left without its mean over a few cells: what an error has to hide in. The smoother part of a block counts."""
    e = np.zeros(h.shape, np.float32)
    for g in slopes(h):
        e += (g - gaussian_filter(g, 2.0)) ** 2
    e = np.sqrt(np.maximum(gaussian_filter(e / 2, 1.2) - 0.02, 0))   # 0.02: the rounding of the reference itself
    return blocks(e, lambda x, axis: np.percentile(x, 25, axis=axis))


def height_steps(ref, name):
    """Index into codec.STEPS for every block of a level."""
    lv = LEVELS[name]
    h = ref.height(name).astype(np.float32)
    c = ref.classes(name)
    unit, cell = lv.unit, lv.cell
    share = np.where(blocks(c == 5, np.mean) > 0.8, FOREST, SHARE)
    q = share * roughness(h) / 0.1445   # an error of up to half a step q has a slope of 0.1445 q (rms)
    if name == 'L0':
        near = np.zeros(q.shape)
    else:
        near, far = ref.seen(name, 'suit'), ref.seen(name, 'canopy')
        q *= np.where(np.isfinite(near), np.maximum(1, near * PIXEL / cell) ** 1.7, np.where(np.isfinite(far), 1.5, 4))
        near = np.minimum(near, far)
    # Ridges against the sky, and the feet of what stands on the ground.
    q = np.minimum(q, np.maximum({'L0': 1.0, 'L1': 1.5}.get(name, 2.0), np.where(np.isfinite(near), near * PIXEL, 0)) / unit)
    made = np.isin(c, (6, 7, 8, 9, 10)) if cell < 10 else c == 8
    q = np.where(blocks(maximum_filter(made, 5) if cell < 10 else made, np.max), np.minimum(q, 2.7 if cell < 10 else 1), q)
    if name in UNSEEN:
        q = np.where(np.isfinite(near), q, UNSEEN[name][1])
    if name == 'L0':
        n = q.shape[0]
        z, x = [(np.arange(n) + 0.5) * codec.BLOCK * cell + o for o in (lv.z0, lv.x0)]
        for e in ref.json('exits.json')['exits']:
            q[np.hypot(x[None] - e['x'], z[:, None] - e['z']) < 60] = 1
    if name == 'L2':   # under L1 the wind reads it
        q[96:160, 96:160] = np.minimum(q[96:160, 96:160], 16)
    return np.searchsorted(codec.STEPS, np.maximum(q * 1.12, 1) + 1e-6, side='right') - 1


def simplify(ref, name, v):
    """Smooths what cannot be seen, more and more over the first cells away from what can."""
    if name not in UNSEEN:
        return v
    hidden = ~np.isfinite(np.minimum(ref.seen(name, 'suit'), ref.seen(name, 'canopy')))
    if name == 'L2':
        hidden[96:160, 96:160] = False
    away = distance_transform_edt(hidden.repeat(codec.BLOCK, 0).repeat(codec.BLOCK, 1)).astype(np.float32)
    h = v.astype(np.float32)
    s = gaussian_filter(h, UNSEEN[name][0])
    s += s - gaussian_filter(s, UNSEEN[name][0])   # gives the crests back most of what the filter takes
    return np.clip(np.round(h + (s - h) * np.minimum(away / 12, 1)), 0, 65535).astype(np.uint16)


def grid(name, size, tile):
    """Tiles of a level, without those that lie wholly in the part made from the finer level."""
    n = size // tile
    inside = lambda t, a: name == 'L1' and INNER[a] <= t * tile and (t + 1) * tile <= INNER[a] + INNER['size']
    return [(tx, ty) for ty in range(n) for tx in range(n) if not (inside(tx, 'x') and inside(ty, 'y'))]


def cut(a, tx, ty, tile):
    return a[ty * tile:][:tile, tx * tile:][:, :tile]


def checksum(v):
    """Two sums the browser can recompute: plain, and weighted by (index mod 65521) + 1, both modulo 2^32."""
    v = v.ravel().astype(np.uint64)
    return int(v.sum() & 0xFFFFFFFF), int((v * (np.arange(v.size, dtype=np.uint64) % 65521 + 1)).sum() & 0xFFFFFFFF)


def write(out, kind, name, tile, keys, results):
    """Writes the files of a level and lists them for the manifest."""
    tiles = []
    for (tx, ty), (data, back) in zip(keys, results):
        file = f'{kind}_{name}_{tx}_{ty}.bin'
        (out / file).write_bytes(data)
        a, b = checksum(back)
        tiles.append(dict(tx=tx, ty=ty, file=file, bytes=len(data), sum=a, wsum=b))
    entry = dict(size=0, tile=tile, bytes=sum(t['bytes'] for t in tiles))
    if name == 'L1':
        entry['inner'] = INNER
    entry['tiles'] = tiles
    print(f'{name} {kind}: {len(tiles)} files, {entry["bytes"]} bytes', flush=True)
    return entry


def pack_heights(ref, out, pool):
    m = HEIGHT_TILE // codec.BLOCK
    for name, lv in LEVELS.items():
        v = simplify(ref, name, ref.height(name))
        step = height_steps(ref, name)
        if name == 'L1':   # one value for all that comes from L0
            y, x, size = INNER['y'], INNER['x'], INNER['size']
            v = v.copy()
            v[y:y + size, x:x + size] = v[y, x]
            y, x, size = -(-y // codec.BLOCK), -(-x // codec.BLOCK), size // codec.BLOCK - 1
            step[y:y + size, x:x + size] = len(codec.STEPS) - 1
        keys = grid(name, lv.samples, HEIGHT_TILE)
        tiles = pool.map(codec.encode_heights, [cut(v, *k, HEIGHT_TILE) for k in keys], [cut(step, *k, m) for k in keys])
        yield name, write(out, 'height', name, HEIGHT_TILE, keys, tiles)


def pack_classes(ref, out, pool):
    for name, lv in LEVELS.items():
        a = ref.classes(name)
        care = np.ones(a.shape, bool)
        if name != 'L0':
            seen = np.isfinite(np.minimum(ref.seen(name, 'suit'), ref.seen(name, 'canopy')))
            care = maximum_filter(seen, 3).repeat(codec.BLOCK, 0).repeat(codec.BLOCK, 1)
        if name == 'L1':
            y, x, size = INNER['y'], INNER['x'], INNER['size']
            care[y:y + size, x:x + size] = False
        keys = grid(name, lv.samples, CLASS_TILE)
        yield name, write(out, 'classes', name, CLASS_TILE, keys, pool.map(codec.encode_classes, [cut(a, *k, CLASS_TILE) for k in keys], [cut(care, *k, CLASS_TILE) for k in keys]))


def to_linear(c):
    c = c.astype(np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.round(np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255).astype(np.uint8)


def halve(c):
    """The filter of the game's own mips (mips.wgsl, sharp): Lanczos over 8 x 8 texels."""
    x = np.abs(np.arange(8) - 3.5) / 2
    k = np.sinc(x) * np.sinc(x / 2)
    k = (k / k.sum()).astype(np.float32)
    n = c.shape[0] // 2
    p = np.pad(c, ((3, 3), (3, 3), (0, 0)), mode='edge')
    p = sum(k[i] * p[i:i + 2 * n:2] for i in range(8))
    return np.clip(sum(k[i] * p[:, i:i + 2 * n:2] for i in range(8)), 0, 1)


def photo_of_L1(ref, pool):
    """Level 1 with the reduced photo of level 0 where that lies, so that one can take over from the other."""
    a = ref.colour('L1').copy()
    full = ref.colour('L0')
    side, rim = 2048, 32
    wide = np.pad(full, ((rim, rim), (rim, rim), (0, 0)), mode='edge')
    keys = [(x, y) for y in range(0, full.shape[0], side) for x in range(0, full.shape[0], side)]
    x0 = int((LEVELS['L0'].x0 - LEVELS['L1'].x0) / 2)
    y0 = int((LEVELS['L0'].z0 - LEVELS['L1'].z0) / 2)
    for (x, y), part in zip(keys, pool.map(_quarter, [wide[y:y + side + 2 * rim, x:x + side + 2 * rim] for x, y in keys])):
        a[y0 + y // 4:][:side // 4, x0 + x // 4:][:, :side // 4] = part[rim // 4:-rim // 4, rim // 4:-rim // 4]
    return a


def _quarter(c):
    return to_srgb(halve(halve(to_linear(c))))


# Blur in texels for ground whose nearest view shows 1, 2, 4 ... texels per pixel. The last one is for what nobody can see.
BLUR = [0.4 * np.sqrt(4.0 ** k - 1) for k in range(5)] + [16.0]
BLUR_RIM = 64


def _photo_tile(job):
    """Softens a tile (with BLUR_RIM around it) to what can be seen and encodes the middle of it, and of its half when it needs one."""
    c, level, border, quality, small = job
    if level.max() > 0:
        low = to_linear(c)
        out = low.copy()
        for k in range(1, len(BLUR)):
            if level.max() > k - 1:
                soft = cv2.GaussianBlur(low, (0, 0), BLUR[k], borderType=cv2.BORDER_REPLICATE)
                w = np.clip(level - (k - 1), 0, 1)[..., None]
                out = out * (1 - w) + soft * w
        c = np.where(level[..., None] > 0, to_srgb(out), c)
    r = BLUR_RIM - border
    fine = encode_photo(c[r:-r, r:-r], quality) if quality else (None, 0)
    r = BLUR_RIM // 2
    return *fine, encode_photo(to_srgb(halve(to_linear(c)))[r:-r, r:-r], SMALL_QUALITY)[0] if small else None


def encode_photo(c, quality):
    """AVIF with full colour resolution -> bytes, mean squared error. avifenc's own conversion to YUV truncates, which tints everything green."""
    f = c.astype(np.float32)
    y = f @ np.array([0.299, 0.587, 0.114], np.float32)
    yuv = np.stack([y, (f[..., 2] - y) / 1.772 + 128, (f[..., 0] - y) / 1.402 + 128])
    n = c.shape[0]
    with tempfile.TemporaryDirectory() as t:
        head = f'YUV4MPEG2 W{n} H{n} F25:1 Ip A0:0 C444 XYSCSS=444 XCOLORRANGE=FULL\nFRAME\n'
        Path(f'{t}/a.y4m').write_bytes(head.encode() + np.clip(np.round(yuv), 0, 255).astype(np.uint8).tobytes())
        subprocess.run(['avifenc', '-s', '3', '-j', '1', '-q', str(quality), '-r', 'full', '--cicp', '1/13/6', f'{t}/a.y4m', f'{t}/a.avif'], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(['avifdec', '--png-compress', '1', f'{t}/a.avif', f'{t}/b.png'], check=True, stdout=subprocess.DEVNULL)
        back = np.asarray(Image.open(f'{t}/b.png').convert('RGB'))
        return Path(f'{t}/a.avif').read_bytes(), float(((back.astype(np.float32) - c) ** 2).mean())


def first_picture(ref):
    """The photo tiles (level, tx, ty) whose finest mip shows in the first view of the title screen, also on wide and dense displays."""
    f = ref.json('exits.json')
    e = next(e for e in f['exits'] if e['id'] == f['start'])
    v = e['views'][0]
    found = set()
    for t in np.linspace(0, 1, 5):
        azimuth, radius, height = (a + (b - a) * t for a, b in (v['azimuth'], v['radius'], v['height']))
        side = np.deg2rad(e['heading'] + azimuth)
        x0, y0, z0 = e['x'] + np.sin(side) * radius, e['y'] + 1 + height, e['z'] - np.cos(side) * radius
        a = side + np.pi + np.deg2rad(np.arange(-58, 58, 0.04))
        top = np.full(a.shape, -np.inf)
        d = 4.0
        while d < 180000:
            x, z = x0 + np.sin(a) * d, z0 - np.cos(a) * d
            left = np.ones(a.shape, bool)
            for name, lv in LEVELS.items():
                i, j = (x - lv.x0) / lv.cell, (z - lv.z0) / lv.cell
                here = left & (np.minimum(i, j) >= 2) & (np.maximum(i, j) < lv.samples - 2)
                left &= ~here
                rise = (lv.min + ref.height(name)[j[here].astype(int), i[here].astype(int)] * lv.unit - d * d / 2 / EARTH - y0) / d
                seen = rise > top[here] - 0.002
                top[here] = np.maximum(top[here], rise)
                # Under level 0 lies the photo of level 1.
                name, lv = ('L1', LEVELS['L1']) if name == 'L0' else (name, lv)
                n = ref._entry(name, 'color')['size']
                if d * PIXEL * 0.75 < 2 * lv.cell * lv.samples / n:
                    size = lv.cell * lv.samples / n * PHOTO_TILE
                    found |= {(name, int(p), int(q)) for p, q in np.unique(np.stack([(x[here][seen] - lv.x0) // size, (z[here][seen] - lv.z0) // size]), axis=1).T}
            d += max(2, d * 0.0015)
    return found


def pack_colour(ref, out, pool, fine=True):
    first = first_picture(ref)
    for name, lv in LEVELS.items():
        if name == 'L0' and not fine:
            continue
        a = photo_of_L1(ref, pool) if name == 'L1' else ref.colour(name)
        n = a.shape[0]
        cell = lv.cell * lv.samples / n
        # Texels per pixel at the nearest view, as a power of two.
        seen = ref.seen('L1' if name == 'L0' else name, 'suit')
        seen = np.minimum(seen, ref.seen('L1' if name == 'L0' else name, 'canopy'))
        if name == 'L0':
            seen = seen[128:384, 112:368]
        far = np.clip(np.log2(np.maximum(seen * PIXEL / cell, 1)), 0, len(BLUR) - 2)
        far = np.where(np.isfinite(seen), far, len(BLUR) - 1)
        if name in ('L2', 'L3'):   # the finer level lies here
            far[98:158, 98:158] = len(BLUR) - 1
        far = np.minimum(gaussian_filter(far, 0.7), minimum_filter(far, 3)).astype(np.float32)
        border = PHOTO_BORDER if name == 'L0' else 0
        r = BLUR_RIM
        wide = np.pad(a, ((r, r), (r, r), (0, 0)), mode='edge')
        level = np.pad(cv2.resize(far, (n, n), interpolation=cv2.INTER_LINEAR), r, mode='edge')
        keys = [(tx, ty) for ty in range(n // PHOTO_TILE) for tx in range(n // PHOTO_TILE)]
        size = PHOTO_TILE + 2 * r
        later = [name != 'L0' and (name, *k) not in first for k in keys]
        jobs = ((*(q[ty * PHOTO_TILE:][:size, tx * PHOTO_TILE:][:, :size] for q in (wide, level)), border, fine and QUALITY[name], s) for (tx, ty), s in zip(keys, later) if fine or s)
        done = pool.map(_photo_tile, jobs)
        tiles, error = [], 0
        for (tx, ty), s in zip(keys, later):
            file = f'photo_{name}_{tx}_{ty}.avif'
            data, mse, small = next(done) if fine or s else (None, 0, None)
            if data:
                (out / file).write_bytes(data)
            tiles.append(dict(tx=tx, ty=ty, file=file, bytes=(out / file).stat().st_size))
            if small:
                file = f'photo_{name}s_{tx}_{ty}.avif'
                (out / file).write_bytes(small)
                tiles[-1]['small'] = dict(file=file, bytes=len(small))
            error += mse / len(keys)
        entry = dict(size=0, tile=PHOTO_TILE, bytes=sum(t['bytes'] for t in tiles))
        if border:
            entry['border'] = border
        entry['tiles'] = tiles
        start = sum(t.get('small', t)['bytes'] for t in tiles)
        print(f'{name} photo: {len(tiles)} files, {entry["bytes"]} bytes, {start} at the start, {10 * np.log10(65025 / max(error, 1e-9)):.1f} dB, softened {(far > 0).mean():.2f}, unseen {(far >= len(BLUR) - 1).mean():.2f}', flush=True)
        yield name, entry


def update(out, name, kind, entry, ref):
    """Puts a raster into the manifest that describes its level."""
    file = 'far.json' if name in ('L2', 'L3') else 'heights.json' if kind == 'height' else 'imagery.json'
    path = out / file
    m = json.loads((path if path.exists() else ref.world / file).read_text())
    level = m['levels'][name]
    old = level if file == 'heights.json' else level[kind]
    entry['size'] = old['size']
    for k in ('inner', 'border'):
        old.pop(k, None)
    old.update(entry)
    path.write_text(json.dumps(m, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    ref = Reference(Path(sys.argv[1]), Path(sys.argv[2]))
    out = Path(sys.argv[3])
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor() as pool:
        for what, kind, pack in (('heights', 'height', pack_heights), ('classes', 'surf', pack_classes), ('colour', 'color', pack_colour), ('small', 'color', partial(pack_colour, fine=False))):
            if what in sys.argv[4:]:
                for name, entry in pack(ref, out, pool):
                    update(out, name, kind, entry, ref)
