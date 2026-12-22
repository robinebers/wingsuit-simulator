"""Tiling detail textures at true scale. They give the opaque foliage triangles the look of needles and leaves, and the
trunks their bark.

usage: detail.py <polyhaven_texture_dir> <out_dir>
Layers (512 x 512 rgba8, linear):
  foliage: r = light on the needle or leaf (0.5 is the mean), g = colour ramp shift (0.5 none), b = height (0 deep gap), a = 0.5
  sprig:   four twigs side by side for the closest level, each fills one triangle (needles) or kite (leaves). b = coverage
  bark:    r = brightness (0.5 mean), g = warmth (0.5 none), b, a = normal x, y (0.5 flat)
"""
import math
import os
import sys
sys.dont_write_bytecode = True
os.nice(10)  # many people share this machine
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np
from PIL import Image
from scipy import ndimage
from core import raster_views
from mesh import unit

N = 512
SS = 4
LAYERS = ['spruce', 'larch', 'maple', 'beech', 'pine', 'bark_spruce', 'bark_larch', 'bark_maple', 'bark_beech', 'bark_pine', 'sprig_spruce', 'sprig_larch', 'sprig_maple', 'sprig_beech', 'sprig_pine', 'sprig_fine']
# metres covered by one tile
TILE = {'spruce': 1.0, 'larch': 1.0, 'maple': 1.1, 'beech': .75, 'pine': .9, 'bark_spruce': 1.1, 'bark_larch': 1.3, 'bark_maple': 1.4, 'bark_beech': 1.6, 'bark_pine': 1.1}


def needles(rng, o, d, up, length, needle, width, count, flat, forward):
    """Needles around twigs. o, d, up: (n, 3). Returns triangles (m, 3, 3) and a tip value per corner."""
    n = len(o)
    u = rng.random((n, count))
    side = np.cross(d, up)
    a = rng.random((n, count)) * 2 * math.pi
    r = side[:, None] * np.cos(a)[..., None] + up[:, None] * (np.sin(a) * flat)[..., None]
    r = unit(r)
    dr = unit(d[:, None] * forward + r)
    ln = needle * (1 - .45 * np.maximum(0, u - .75) / .25)[..., None] * (.8 + .4 * rng.random((n, count, 1)))
    p = o[:, None] + d[:, None] * (u * length[:, None])[..., None]
    q = p + dr * ln
    w = unit(np.cross(dr, np.array([0, 0, 1.0]) + rng.normal(size=dr.shape) * .3)) * width * .5
    t = np.stack([p - w, p + w, q], 2).reshape(-1, 3, 3)
    tip = np.stack([u * .6, u * .6, u * .6 + .4], 2).reshape(-1, 3)
    return t, tip


def twig_field(kind, rng, S):
    """Layers of twigs, tips along +y (texture v), depth z up to 0."""
    tr, tp = [], []
    cfg = {
        # layers, fronds per layer, frond length, shoots per frond, shoot length, needle, width, needles per shoot
        'spruce': (6, 46, .30, 13, .095, .0165, .0021, 120, .75, .9),
        'larch': (5, 40, .34, 11, .035, .026, .0016, 46, 1.0, .55),
        'pine': (5, 44, .12, 4, .11, .046, .0020, 130, 1.0, 1.35),
    }[kind]
    layers, nf, fl, ns, sl, nl, nw, nc, flat, fwd = cfg
    for L in range(layers):
        z = -.055 * L - .02
        c = np.stack([rng.random(nf) * S, rng.random(nf) * S, np.full(nf, z)], 1)
        ang = rng.normal(size=nf) * (.42 if kind != 'pine' else .9)
        d = np.stack([np.sin(ang), np.cos(ang), rng.normal(size=nf) * .22], 1)
        d = unit(d)
        ln = fl * (.65 + .6 * rng.random(nf))
        up = unit(np.array([0, 0, 1.0]) + rng.normal(size=(nf, 3)) * .25)
        side = unit(np.cross(d, up))
        up = np.cross(side, d)
        # shoots left and right of the axis, and the axis itself
        k = np.arange(ns) / ns
        sg = np.where(np.arange(ns) % 2, 1.0, -1.0)
        o = (c[:, None] + d[:, None] * (k[None, :, None] - .5) * ln[:, None, None]).reshape(-1, 3)
        an = .80 if kind != 'larch' else 1.15
        sd = unit(d[:, None] * math.cos(an) + side[:, None] * sg[None, :, None] * math.sin(an) + rng.normal(size=(nf, ns, 3)) * .14).reshape(-1, 3)
        sll = (sl * (1.15 - .75 * k)[None] * (.7 + .6 * rng.random((nf, ns)))).reshape(-1)
        t, p = needles(rng, o, sd, np.repeat(up, ns, 0), sll, nl, nw, nc, flat, fwd)
        tr.append(t)
        tp.append(p * .75 + np.repeat(np.repeat(np.tile(k, nf), nc)[:, None], 3, 1) * .25)
        if kind != 'pine':
            t, p = needles(rng, c - d * (ln * .5)[:, None], d, up, ln * 1.08, nl, nw, nc * (3 if kind == 'spruce' else 5), flat, fwd)
            tr.append(t)
            tp.append(p)
    return np.concatenate(tr), np.concatenate(tp), nl


MAPLE = [(0, 0), (.20, .10), (.46, .16), (.34, .30), (.50, .52), (.28, .54), (.20, .66), (0, 1.0)]
BEECH = [(0, 0), (.17, .14), (.29, .36), (.30, .56), (.19, .80), (0, 1.0)]


def leaf_field(kind, rng, S):
    out, l0, layers, per = (MAPLE, .14, 6, 74) if kind == 'maple' else (BEECH, .082, 7, 120)
    out = np.array(out)
    tr, tp = [], []
    for L in range(layers):
        n = per
        c = np.stack([rng.random(n) * S, rng.random(n) * S, -.035 * L - rng.random(n) * .03], 1)
        nrm = unit(np.array([0, 0, 1.0]) + rng.normal(size=(n, 3)) * .42)
        a = rng.normal(size=n) * 1.0
        d = np.stack([np.sin(a), np.cos(a), -.2 + 0 * a], 1)
        d = unit(d - nrm * (d * nrm).sum(1, keepdims=True))
        s = np.cross(d, nrm)
        l = l0 * (.7 + .5 * rng.random(n))
        for sg in (-1, 1):
            P = c[:, None] + d[:, None] * ((out[:, 1] - .5)[None, :, None] * l[:, None, None]) + s[:, None] * (sg * out[:, 0][None, :, None] * l[:, None, None]) + nrm[:, None] * (out[:, 0][None, :, None] * l[:, None, None] * .22)
            mid = c + d * ((.42 - .5) * l)[:, None]
            for i in range(len(out) - 1):
                tr.append(np.stack([mid, P[:, i], P[:, i + 1]], 1))
                tp.append(np.tile([.25, .6, .6], (n, 1)) + rng.normal(size=(n, 1)) * .16)
    return np.concatenate(tr), np.concatenate(tp), l0


def foliage(kind, seed=3):
    rng = np.random.default_rng(seed)
    S = TILE[kind]
    t, tip, unit_len = (leaf_field if kind in ('maple', 'beech') else twig_field)(kind, rng, S)
    # wrap around the borders
    lo, hi = t.min(1), t.max(1)
    P, Q = [t], [tip]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                m = (lo[:, 0] + dx * S < S) & (hi[:, 0] + dx * S > 0) & (lo[:, 1] + dy * S < S) & (hi[:, 1] + dy * S > 0)
                P.append(t[m] + np.array([dx * S, dy * S, 0]))
                Q.append(tip[m])
    t = np.concatenate(P).astype(np.float32)
    tip = np.concatenate(Q).astype(np.float32)
    T = np.arange(len(t) * 3).reshape(-1, 3).astype(np.int32)
    n = N * SS
    # rows of the texture grow with +y, so look with y pointing down
    R = np.array([[[1, 0, 0], [0, -1, 0], [0, 0, 1]]], np.float32)
    ids, b1, b2, z = raster_views(t.reshape(-1, 3), T, R, np.array([S / 2, S / 2, 0], np.float32), np.array([[S / 2, S / 2]], np.float32), n, n)
    ids, z = ids[0], z[0]
    hit = ids >= 0
    depth = np.where(hit, -z, .45)
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    fn = unit(np.cross(e1, e2))
    fn *= np.sign(fn[:, 2:3] + 1e-9)
    nz = np.where(hit, fn[np.maximum(ids, 0), 2], .3)
    nx = np.where(hit, fn[np.maximum(ids, 0), 0], 0)
    ny = np.where(hit, fn[np.maximum(ids, 0), 1], 0)
    # occlusion: how much lies above the point nearby, at two scales
    occ = 0
    for r, k in ((unit_len * .6, 9.0), (unit_len * 2.2, 6.0)):
        g = ndimage.gaussian_filter(depth, r / S * n, mode='wrap')
        occ = occ + np.clip((depth - g) * k / unit_len * .16, -.35, 2.0)
    shade = np.exp(-1.15 * np.maximum(occ, -.3)) * np.exp(-depth * 5.0) * (.55 + .45 * np.clip(nz * .75 + ny * -.25 + nx * .2, 0, 1))
    shade = np.where(hit, shade, .02)
    tv = np.where(hit, tip.reshape(-1, 3)[np.maximum(ids, 0), 0] * (1 - b1[0] - b2[0]) + tip.reshape(-1, 3)[np.maximum(ids, 0), 1] * b1[0] + tip.reshape(-1, 3)[np.maximum(ids, 0), 2] * b2[0], .3)

    def down(x):
        return x.reshape(N, SS, N, SS).mean((1, 3))
    s, g, h = down(shade), down(tv), down(np.clip(1 - depth / .40, 0, 1))
    s = s / s.mean() * .5
    # keep highlights inside the range without moving the mean
    s = np.where(s > .8, .8 + (s - .8) * .35, s)
    s = s / s.mean() * .5
    g = .5 + (g - g.mean()) * .8
    print(f'{kind}: {len(t)} tris, shade 5..95 % {np.round(np.percentile(s, [5, 50, 95]), 2)}, cover of the top layers {(h > .8).mean():.2f}')
    return np.stack([s, g, h, np.full_like(s, .5)], -1)


def sprig(kind, seed=8):
    """Four different twigs. Needles: base at v = 0, as wide as the triangle there, pointed at v = 1. Leaves: fill a kite."""
    rng = np.random.default_rng(seed)
    base = kind[6:]
    needle = base in ('spruce', 'larch', 'pine', 'fine')
    # triangles get four tall cards side by side, kites get two by two
    kite = base not in ('spruce', 'larch', 'fine')
    # real size of the card in metres
    cw, ch = {'fine': (.135, .30), 'spruce': (.17, .38), 'larch': (.15, .38), 'maple': (.34, .36), 'beech': (.26, .27), 'pine': (.12, .19)}[base]
    out = np.zeros((N, N, 4))
    for q in range(4):
        if needle:
            nl, nw, nc, ns, an, sl = {'fine': (.0135, .0018, 190, 17, .82, .95), 'spruce': (.0105, .0019, 110, 21, .86, 1.12), 'larch': (.020, .0017, 40, 17, 1.05, 1.0), 'pine': (.046, .0021, 150, 2, .75, .5)}[base]
            up = np.array([[0, 0, 1.0]])
            bend = rng.normal() * .015
            axis = lambda u: np.stack([np.zeros_like(u) + bend * np.sin(u * 3), u * ch * .93, np.zeros_like(u)], 1)
            k = (np.arange(ns) + .4) / ns
            sg = np.where(np.arange(ns) % 2, 1.0, -1.0)
            o = axis(k)
            # side twigs reach to the slanted edge of the triangle
            reach = (cw * .5) * (1 - k) / math.sin(an) * sl * (.72 + .30 * rng.random(ns))
            d = np.stack([sg * math.sin(an), np.full(ns, math.cos(an)), rng.normal(size=ns) * .20], 1)
            d = unit(d + rng.normal(size=(ns, 3)) * .10)
            ln = np.maximum(reach - nl * .5, .008)
            groups = [(o, d, ln, nc, k)]
            if not kite and base != 'fine':
                # and carry smaller twigs themselves, which is what makes a spray look fine
                sub = 7
                j = (np.arange(sub) + .7) / (sub + .3)
                s2 = np.where(np.arange(sub) % 2, 1.0, -1.0)
                side = unit(np.cross(d, up))
                o2 = (o[:, None] + d[:, None] * (j[None] * ln[:, None])[..., None]).reshape(-1, 3)
                d2 = unit(d[:, None] * .72 + side[:, None] * (s2 * .69)[None, :, None] + rng.normal(size=(ns, sub, 3)) * .12).reshape(-1, 3)
                l2 = (ln[:, None] * .42 * (1.05 - j)[None] * (.7 + .5 * rng.random((ns, sub)))).reshape(-1)
                big = l2 > .004
                groups.append((o2[big], d2[big], l2[big], max(12, nc // 4), np.repeat(k, sub)[big]))
            t, tip = [], []
            for oo, dd, ll, cnt, kk in groups:
                t1, p1 = needles(rng, oo, dd, np.repeat(up, len(oo), 0), ll, nl, nw, cnt, .8, .95)
                t.append(t1)
                tip.append(p1 * .6 + np.repeat(np.repeat(kk, cnt)[:, None], 3, 1) * .4)
            m = 26
            u = np.arange(m) / m
            t2, p2 = needles(rng, axis(u * (.72 if kite else 1)), np.tile([[0, 1.0, 0]], (m, 1)), np.repeat(up, m, 0), np.full(m, ch / m * 1.2), nl, nw, 60, .8, 1.25 if kite else .95)
            # the woody axis
            z = .0025
            a, b = axis(u), axis(np.minimum(u + 1 / m, 1))
            w = np.stack([np.linspace(.0030, .0010, m), np.zeros(m), np.zeros(m)], 1)
            t3 = np.stack([a - w, a + w, b], 1) - [0, 0, z]
            t = np.concatenate(t + [t2, t3])
            tip = np.concatenate(tip + [p2 * .5 + .3, np.full((m, 3), -1.0)])
        else:
            shape, l0, n = (MAPLE, .125, 12) if base == 'maple' else (BEECH, .078, 17)
            shape = np.array(shape)
            tr, tp = [], []
            for i in range(n):
                # leaves sit around a twig, inside the kite
                v = (i + .5) / n
                wide = min(v, 1 - v) * 2
                x = (rng.random() - .5) * cw * wide * .72
                l = l0 * (.75 + .45 * rng.random())
                c = np.array([x, .5 * l + v * (ch - l), -.02 * rng.random() * n * .15])
                nrm = unit(np.array([0, 0, 1.0]) + rng.normal(size=3) * .30)
                a = np.arctan2(x, ch * .35) + rng.normal() * .5
                d = np.array([math.sin(a), math.cos(a), -.15])
                d = unit(d - nrm * (d @ nrm))
                sd = np.cross(d, nrm)
                tone = rng.normal() * .16
                for sgn in (-1, 1):
                    P = c + d * ((shape[:, 1:] - .5) * l) + sd * (sgn * shape[:, :1] * l) + nrm * (shape[:, :1] * l * .22)
                    mid = c + d * ((.42 - .5) * l)
                    for j in range(len(shape) - 1):
                        tr.append([mid, P[j], P[j + 1]])
                        tp.append([.25 + tone, .6 + tone, .6 + tone])
            t, tip = np.array(tr), np.array(tp)
        t = t.astype(np.float32)
        T = np.arange(len(t) * 3).reshape(-1, 3).astype(np.int32)
        W, H = (N // 2, N // 2) if kite else (N // 4, N)
        k4 = 6
        R = np.array([[[1, 0, 0], [0, -1, 0], [0, 0, 1]]], np.float32)
        ids, b1, b2, z = raster_views(t.reshape(-1, 3), T, R, np.array([0, ch / 2, 0], np.float32), np.array([[cw / 2, ch / 2]], np.float32), W * k4, H * k4)
        ids, z, b1, b2 = ids[0], z[0], b1[0], b2[0]
        hit = ids >= 0
        fn = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
        fn *= np.sign(fn[:, 2:3] + 1e-9)
        i0 = np.maximum(ids, 0)
        depth = np.where(hit, -z, .03)
        g = ndimage.gaussian_filter(depth, 5 * k4 / 2)
        occ = np.clip((depth - g) / (.012 if needle else .03), -.6, 1.6)
        lit = (.55 + .45 * np.clip(fn[i0, 2] * .8 + fn[i0, 1] * -.2, 0, 1)) * np.exp(-.55 * np.maximum(occ, -.4))
        tv = tip[i0, 0] * (1 - b1 - b2) + tip[i0, 1] * b1 + tip[i0, 2] * b2
        wood = tv < -.5

        def down(x):
            return x.reshape(H, k4, W, k4).mean((1, 3))
        cov = down(hit.astype(float))
        s = down(np.where(hit, np.where(wood, .45, lit), 0)) / np.maximum(cov, 1e-3)
        g = down(np.where(hit, np.where(wood, 0, tv), 0)) / np.maximum(cov, 1e-3)
        # spread colour into the holes
        for x in (s, g):
            f = ndimage.gaussian_filter(x * cov, 3) / (ndimage.gaussian_filter(cov, 3) + 1e-3)
            x[:] = np.where(cov > .15, x, f)
        if needle:
            s *= .45 + .75 * ((np.arange(H) + .5) / H)[:, None] ** .8
        s = s / (s * cov).sum() * cov.sum() * .5
        g = np.clip(.5 + (g - .45) * .8, 0, 1)
        oy, ox = ((q // 2) * H, (q % 2) * W) if kite else (0, q * W)
        out[oy:oy + H, ox:ox + W] = np.stack([np.clip(s, 0, 1), g, cov, np.full_like(s, .5)], -1)
        # coverage inside the triangle or kite
        yy, xx = (np.mgrid[0:H, 0:W] + .5) / np.array([H, W])[:, None, None]
        inside = np.abs(xx - .5) < (np.minimum(yy, 1 - yy) if kite else (1 - yy) * .5)
        if q == 0:
            print(f'{kind}: {len(t)} tris, coverage inside the shape {cov[inside].mean():.3f}, lost outside {cov[~inside].sum() / cov.sum():.2f}')
    return out


BARK = {'bark_spruce': ('fir_tree_01_bark_diff_2k.jpg', .5, 1.15), 'bark_larch': ('pine_bark_diff_1k.jpg', 1.0, 1.0), 'bark_maple': ('bark_willow_02_diff_1k.jpg', 1.0, .8),
        'bark_beech': ('chinese_hackberry_bark_diff_1k.jpg', 1.0, .55), 'bark_pine': ('pine_bark_diff_1k.jpg', 1.0, .9)}


def bark(kind, src):
    f, crop, amp = BARK[kind]
    im = Image.open(os.path.join(src, f)).convert('RGB')
    if crop < 1:
        im = im.crop((0, 0, int(im.width * crop), int(im.height * crop)))
    a = np.asarray(im.resize((N, N), Image.LANCZOS), np.float32) / 255
    a = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
    if crop < 1:
        # a cropped piece does not tile, so cross-fade it with a shifted copy
        w = np.clip(1 - np.abs(np.linspace(-1, 1, N)), 0, .25) / .25
        w = (w[:, None] * w[None])[..., None]
        a = a * w + np.roll(a, (N // 2, N // 2), (0, 1)) * (1 - w)
    l = a @ np.array([.2126, .7152, .0722])
    l = l / ndimage.gaussian_filter(l, 90, mode='wrap')      # no large patches
    s = np.clip(.5 * (1 + (l / l.mean() - 1) * amp), .03, .97)
    warm = a[..., 0] / (a[..., 2] + .02)
    warm = np.clip(.5 + (warm / warm.mean() - 1) * .35, 0, 1)
    h = ndimage.gaussian_filter(l, 1.2, mode='wrap')
    nx = (np.roll(h, 1, 1) - np.roll(h, -1, 1)) * 1.1 * amp
    ny = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * 1.1 * amp
    return np.stack([s / s.mean() * .5, warm, np.clip(.5 + nx * .5, 0, 1), np.clip(.5 + ny * .5, 0, 1)], -1)


if __name__ == '__main__':
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex:
        jobs = [ex.submit(bark, k, src) if k.startswith('bark') else ex.submit(sprig if k.startswith('sprig') else foliage, k) for k in LAYERS]
        arr = np.stack([j.result() for j in jobs])
    u8 = (np.clip(arr, 0, 1) * 255 + .5).astype(np.uint8)
    np.save(os.path.join(out, 'detail.npy'), u8)
    sheet = np.concatenate([np.concatenate([x[..., :3] if not k.startswith('bark') else np.repeat(x[..., :1], 3, -1) for k, x in zip(LAYERS[i:i + 5], u8[i:i + 5])], 1) for i in (0, 5, 10)], 0)
    Image.fromarray(sheet).save(os.path.join(out, 'detail_sheet.png'))
    r = np.concatenate([np.repeat((x[..., :1].astype(int) * (x[..., 2:3] > 90) + 60 * (x[..., 2:3] <= 90)).astype(np.uint8), 3, -1) for x in u8[10:]], 1)
    Image.fromarray(r).save(os.path.join(out, 'detail_sprigs.png'))
