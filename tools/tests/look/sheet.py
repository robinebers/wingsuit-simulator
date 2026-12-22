"""Contact sheets.  python -I sheet.py out.jpg columns cell_width image[=label] ...      (- as image leaves a gap)"""
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

Image.MAX_IMAGE_PIXELS = None


def font(n):
    for f in ('/System/Library/Fonts/Helvetica.ttc', '/System/Library/Fonts/Menlo.ttc'):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def sheet(out, cols, cw, items, aspect=2 / 3, fill=False, quality=86):
    ch = int(cw * aspect)
    bar = max(16, cw // 22)
    fo = font(int(bar * 0.8))
    rows = (len(items) + cols - 1) // cols
    im = Image.new('RGB', (cols * (cw + 6) + 6, rows * (ch + bar + 6) + 6), (18, 18, 20))
    dr = ImageDraw.Draw(im)
    for k, it in enumerate(items):
        path, _, label = it.partition('=')
        x = 6 + (k % cols) * (cw + 6)
        y = 6 + (k // cols) * (ch + bar + 6)
        dr.text((x, y), label or path.rsplit('/', 1)[-1], fill=(235, 235, 235), font=fo)
        if path == '-':
            continue
        try:
            a = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
        except Exception as e:
            dr.text((x, y + bar), f'{type(e).__name__}', fill=(255, 80, 80), font=fo)
            continue
        a = ImageOps.fit(a, (cw, ch), Image.LANCZOS) if fill else ImageOps.contain(a, (cw, ch), Image.LANCZOS)
        im.paste(a, (x, y + bar))
    im.save(out, quality=quality)
    print(out, im.size)


if __name__ == '__main__':
    # "--ids <dir> <id> <id> ..." shows <dir>/<id>.jpg for every id that exists, labelled with the id
    items = sys.argv[4:]
    if items and items[0] == '--ids':
        import os
        items = [f'{items[1]}/{i}.jpg={i}' for i in items[2:] if os.path.exists(f'{items[1]}/{i}.jpg')]
    sheet(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), items)
