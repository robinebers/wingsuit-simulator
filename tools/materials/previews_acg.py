"""Contact sheets of ambientCG flat colour previews. usage: python -I previews_acg.py <out_dir> <sheet_prefix> id [id ...]"""
import sys, os, concurrent.futures as cf, urllib.request
from PIL import Image, ImageDraw, ImageFont

UA = {"User-Agent": "Mozilla/5.0 (texture-fetch)"}


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        data = r.read()
    open(path, "wb").write(data)
    return path


def one(i, out):
    p = os.path.join(out, i + ".jpg")
    for u in (f"https://f003.backblazeb2.com/file/ambientCG-Web/media/surface-preview/{i}/{i}_SQ_Color.jpg",
              f"https://acg-media.struffelproductions.com/file/ambientCG-Web/media/surface-preview/{i}/{i}_SQ_Color.jpg"):
        try:
            return get(u, p)
        except Exception as e:
            err = e
    print("fail", i, err)
    return None


out, prefix, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
with cf.ThreadPoolExecutor(10) as ex:
    paths = list(ex.map(lambda i: one(i, out), ids))
items = [(i, p) for i, p in zip(ids, paths) if p]
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
cell, cols, per = 400, 5, 20
for s in range(0, len(items), per):
    sub = items[s:s + per]
    rows = (len(sub) + cols - 1) // cols
    im = Image.new("RGB", (cols * cell, rows * (cell + 22)), (20, 20, 20))
    dr = ImageDraw.Draw(im)
    for k, (i, p) in enumerate(sub):
        t = Image.open(p).convert("RGB")
        sz = t.size
        t = t.resize((cell, cell), Image.LANCZOS)
        x, y = (k % cols) * cell, (k // cols) * (cell + 22)
        im.paste(t, (x, y + 22))
        dr.text((x + 4, y + 3), f"{i} {sz[0]}x{sz[1]}", fill=(255, 255, 255), font=font)
    o = os.path.join(out, f"{prefix}_{s//per}.jpg")
    im.save(o, quality=88)
    print(o)
