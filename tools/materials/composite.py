"""Lay the shipped layers over real aerial photo crops and measure whether the colour stays put.

usage: python -I composite.py <public/materials> <raw_dir> <shared dir with ortho_L0_rgb.npy> <out_dir> name:layer:x:z [...]

For every crop (16 m square, 0.5 m photo pixels): the photo is enlarged to 1 cm, multiplied by the detail and compared
  * colour: composite averaged back to 0.5 m against the photo, in linear light
  * picture: photo as it is, composite unlit, composite lit from the photo's own sun direction, native 10 cm photo when
    raw/materials/ref/ortho/<name>.npy exists
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preview import *  # noqa: E402,F403
from pack import load_packed  # noqa: E402

SIDE, OUT = 16.0, 1600


def crop(shared, x, z):
    a = np.load(os.path.join(shared, "ortho_L0_rgb.npy"), mmap_mode="r")
    c, r = (x + 4608) * 2, (z + 4096) * 2
    k = int(SIDE)                                                  # half width in photo pixels
    m = 4                                                          # margin for the cubic enlargement
    t = np.asarray(a[int(r) - k - m:int(r) + k + m, int(c) - k - m:int(c) + k + m, :3])
    return to_linear(t / 255.0), m


def enlarge(lin, m):
    f = OUT // (2 * int(SIDE))
    im = [np.asarray(Image.fromarray(lin[..., c]).resize((lin.shape[1] * f, lin.shape[0] * f), Image.BICUBIC)) for c in range(3)]
    a = np.stack(im, -1)[m * f:-m * f, m * f:-m * f]
    return np.maximum(a, 0.0015).astype(F)


def tile_to(L, field):
    """Sample a layer channel over the crop at 1 cm, aligned like the renderer does: u = x / size, v = z / size."""
    s = L["size"]
    n = field.shape[0]
    g = (np.arange(OUT) + 0.5) * SIDE / OUT / s * n - 0.5
    lod = max(0, int(np.floor(np.log2(max(SIDE / OUT / (s / n), 1)))))
    f = field if lod == 0 else block_mean(field, 2 ** lod)
    g = (g + 0.5) / 2 ** lod - 0.5
    dx = (g[None] - np.arange(OUT)[None]).repeat(OUT, 0).astype(F)
    dy = (g[:, None] - np.arange(OUT)[:, None]).repeat(OUT, 1).astype(F)
    return warp(f.astype(F), dx, dy)


def main():
    pub, raw, shared, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    rows = []
    for spec in sys.argv[5:]:
        name, key, x, z = spec.split(":")
        L = load_packed(pub, key)
        lin, m = crop(shared, float(x), float(z))
        photo = enlarge(lin, m)
        det = tile_to(L, L["detail"])
        comp = photo * det
        f = OUT // (2 * int(SIDE))
        a, b = block_mean(photo, f), block_mean(comp, f)
        mean_shift = (b.mean((0, 1)) / a.mean((0, 1)) - 1) * 100
        px_err = np.sqrt((((b - a) / a.mean((0, 1))) ** 2).mean()) * 100
        big = block_mean(b, 4) / block_mean(a, 4) - 1                              # 2 m cells: what the eye calls "the colour"
        da = np.abs(to_srgb(b) - to_srgb(a)).mean() * 255
        print(f"{name:8s} {key:12s} mean shift % {mean_shift.round(2)}  rms at 0.5 m {px_err:4.1f} %  rms at 2 m {100*big.std():4.1f} %  "
              f"mean |dsRGB| at 0.5 m {da:.1f}/255", flush=True)
        # lit version: photo multiplied by relative shading, so only the change of light by relief shows
        nx, ny = tile_to(L, L["nx"]), tile_to(L, L["ny"])
        nz = np.sqrt(np.maximum(1 - nx * nx - ny * ny, 0.02))
        e, az = np.radians(48), np.radians(60)                                     # sun of the survey flights: south-east, about 48 degrees
        s = (np.cos(e) * np.cos(-az), np.cos(e) * np.sin(-az), np.sin(e))
        rel = np.maximum(nx * s[0] + ny * s[1] + nz * s[2], 0) / s[2]
        lit = comp * (0.8 * rel + 0.2 * tile_to(L, L["ao"]))[..., None]
        ex = 0.32 / max(np.median(lum(photo)), 0.02)
        view = lambda t: Image.fromarray((np.clip(to_srgb(np.clip(t * min(ex, 2.4), 0, 1)), 0, 1) * 255).astype(np.uint8)).resize((480, 480), Image.LANCZOS)
        near = lambda t: view(t[OUT // 2 - 200:OUT // 2 + 200, OUT // 2 - 200:OUT // 2 + 200])
        band = lambda t, px: (lambda y: gauss(y, 0.2 / px / 5.3) - gauss(y, 0.8 / px / 5.3))(np.log(np.maximum(lum(t), 0.003)))[8:-8, 8:-8].std()
        rp = os.path.join(raw, "ref", "ortho", name + ".npy")
        if os.path.exists(rp):
            rr = to_linear(np.load(rp) / 255.0)
            cc, hh = rr.shape[0] // 2, int(SIDE / 0.1 / 2)
            print(f"         contrast between 0.2 and 0.8 m: real photo {band(rr[cc - hh:cc + hh, cc - hh:cc + hh], 0.1):.3f}, ours lit {band(block_mean(lit, 10), 0.1):.3f}, "
                  f"ours unlit {band(block_mean(comp, 10), 0.1):.3f}, plain photo {band(block_mean(photo, 10), 0.1):.3f}", flush=True)
        cells = [("photo 0.5 m", view(photo)), ("photo x detail", view(comp)), ("lit", view(lit)), ("lit, centre 4 m", near(lit)), ("photo, centre 4 m", near(photo))]
        ref = os.path.join(raw, "ref", "ortho", name + ".npy")
        if os.path.exists(ref):
            r = to_linear(np.load(ref) / 255.0)
            c = r.shape[0] // 2
            h = int(SIDE / 0.1 / 2)
            cells.append(("real 10 cm photo", view(r[c - h:c + h, c - h:c + h])))
        im = Image.new("RGB", (480 * 6, 480))
        dr = ImageDraw.Draw(im)
        for i, (t, c) in enumerate(cells):
            im.paste(c, (i * 480, 0))
            dr.text((i * 480 + 6, 5), f"{name}: {t}", fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        rows.append(im)
    sh = Image.new("RGB", (480 * 6, 484 * len(rows)))
    for i, r in enumerate(rows):
        sh.paste(r, (0, i * 484))
    p = os.path.join(out, "composite_" + sys.argv[5].split(":")[0] + ".jpg")
    sh.save(p, quality=90)
    print(p)


main()
