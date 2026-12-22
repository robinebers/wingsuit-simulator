"""Standard lit previews of a layer: 3 x 3 tiles, grazing sun, height-based shadows, two distances, plus a flat overview.

usage: python -I preview.py <raw_dir> <out_dir> key [key ...]        from the float work files
       python -I preview.py --packed <public/materials> <out_dir> key [key ...]   from the shipped, decoded images
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import *  # noqa: E402,F403
from finish import load_layer, stats  # noqa: E402
from PIL import ImageDraw, ImageFont  # noqa: E402

WALL = {"limestone_a", "limestone_b", "gneiss", "ledges", "macro_cliff"}
SNOWY = {"snow": 0.10, "ice": 0.06}
EXPOSURE = {"snow": 0.62, "ice": 0.75, "meadow": 1.7, "forest": 1.5, "asphalt": 1.6, "ledges": 1.4}


def material(L):
    return Material(L["detail"] / 2, L["h"], L["nx"], L["ny"], L["rough"], L["ao"], L["size"], L["mean"])


def views(L, scale=1.0):
    m = material(L)
    s = L["size"]
    k = L["key"]
    wrap = SNOWY.get(k, 0.0)
    ex = EXPOSURE.get(k, 1.25)
    W_, H_ = int(1200 * scale), int(675 * scale)
    out = []
    lim = 1.5 * s
    if k in WALL:
        near, far = s * 0.30, s * 1.9
        # standing off a wall, looking along it; up is up. Sun from the upper left, raking.
        out.append(("near, raking sun", look(m, (0.25 * s, -0.15 * s, near), (0.02 * s, 0.05 * s, 0), up=(0, 1, 0), fov=72, sun_az=140, sun_el=24, width=W_, height=H_, spp=4, wrap=wrap, exposure=ex)))
        out.append(("3x3 tiles", look(m, (0.55 * s, -0.5 * s, far), (0, 0, 0), up=(0, 1, 0), fov=62, sun_az=140, sun_el=24, width=W_, height=H_, spp=4, wrap=wrap, exposure=ex, limit=lim)))
    else:
        near, far = max(s * 0.22, 0.6), s * 1.25
        az = {"snow": 215, "ice": 200}.get(k, 150)
        out.append(("near, grazing sun", look(m, (0, -0.55 * s, near), (0, 0.1 * s, 0), up=(0, 0, 1), fov=70, sun_az=az, sun_el=16, width=W_, height=H_, spp=4, wrap=wrap, exposure=ex)))
        out.append(("3x3 tiles", look(m, (0, -1.75 * s, far), (0, -0.1 * s, 0), up=(0, 0, 1), fov=58, sun_az=az, sun_el=16, width=W_, height=H_, spp=4, wrap=wrap, exposure=ex, limit=lim)))
    return out


def flat(L, cell=506):
    """Mean albedo times detail, plus the height field, both 2 x 2 tiled and shifted so that the wrap is in the middle."""
    a = to_srgb(np.clip(L["detail"] * L["mean"], 0, 1))
    n = a.shape[0]
    a = np.roll(a, (n // 2, n // 2), (0, 1))
    im1 = Image.fromarray((a * 255).astype(np.uint8)).resize((cell, cell), Image.LANCZOS)
    im2 = Image.fromarray((norm01(np.roll(L["h"], (n // 2, n // 2), (0, 1)), 0.3, 99.7) * 255).astype(np.uint8)).convert("RGB").resize((cell, cell), Image.LANCZOS)
    im = Image.new("RGB", (cell, cell * 2))
    im.paste(im1, (0, 0))
    im.paste(im2, (0, cell))
    return im


def sheet(L, out, scale=0.8):
    v = views(L, scale)
    h_, w_ = v[0][1].shape[:2]
    cell = h_ * len(v) // 2
    im = Image.new("RGB", (w_ + cell, h_ * len(v)))
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    dr = ImageDraw.Draw(im)
    for i, (t, a) in enumerate(v):
        im.paste(Image.fromarray((a * 255).astype(np.uint8)), (0, i * h_))
        dr.text((8, i * h_ + 6), f"{L['key']}  {L['size']:g} m  {t}", fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    im.paste(flat(L, cell), (w_, 0))
    im.save(out, quality=92)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    packed = a[0] == "--packed"
    a = a[1:] if packed else a
    os.makedirs(a[1], exist_ok=True)
    for key in a[2:]:
        if packed:
            from pack import load_packed
            L = load_packed(a[0], key)
        else:
            L = load_layer(a[0], key)
        print(stats(L))
        print(sheet(L, os.path.join(a[1], f"{key}{'_packed' if packed else ''}.jpg")), flush=True)
