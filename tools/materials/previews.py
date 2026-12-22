"""Download Poly Haven preview thumbnails for candidate textures and build labelled contact sheets.

usage: python -I previews.py <textures.json> <out_dir> <sheet_prefix> id [id ...]
"""
import json, sys, os, concurrent.futures as cf, urllib.request, io
from PIL import Image, ImageDraw, ImageFont

UA = {"User-Agent": "Mozilla/5.0 (texture-fetch)"}


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)
    return path


def sheet(items, out, cols=5, cell=400):
    rows = (len(items) + cols - 1) // cols
    im = Image.new("RGB", (cols * cell, rows * (cell + 22)), (20, 20, 20))
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except OSError:
        font = None
    for i, (label, path) in enumerate(items):
        t = Image.open(path).convert("RGB").resize((cell, cell), Image.LANCZOS)
        x, y = (i % cols) * cell, (i // cols) * (cell + 22)
        im.paste(t, (x, y + 22))
        dr.text((x + 4, y + 3), label, fill=(255, 255, 255), font=font)
    im.save(out, quality=88)


def main():
    idx = json.load(open(sys.argv[1]))
    out, prefix, ids = sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    ids = [i for i in ids if i in idx or print("missing", i)]
    with cf.ThreadPoolExecutor(10) as ex:
        paths = list(ex.map(lambda i: get(
            f"https://cdn.polyhaven.com/asset_img/thumbs/{i}.png?width=512&height=512&format=webp",
            os.path.join(out, i + ".webp")), ids))
    items = [(f"{i} {idx[i]['dimensions'][0]/1000:.1f} m", p) for i, p in zip(ids, paths)]
    per = 20
    for s in range(0, len(items), per):
        o = os.path.join(out, f"{prefix}_{s//per}.jpg")
        sheet(items[s:s + per], o)
        print(o)


main()
