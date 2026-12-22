"""Patch measurements in photographs.

Display values are what the file contains (sRGB 0..255). Scene values undo the picture: first the sRGB curve, then a
generic camera tone curve (cameras expose about one stop under and lift the middle, see CURVE), so that ratios between
patches are ratios of light. With exposure data in the file the result is absolute, in kcd/m2:
    L = 15.4 * N^2 / (S * t) * v / 0.18        (ISO 12232 standard output sensitivity, lens transmission 0.65 * 4/pi)
where v is the display-linear value. Expect +-0.4 stops from camera to camera.

  python -I measure.py <photo> name=x0,y0,x1,y1 ...        boxes in fractions of width and height
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
LUM = np.array([0.2126, 0.7152, 0.0722])

# display-linear -> scene-linear (1 = sensor clipping). Mean of the "Canon-like" and "Nikon-like" base curves used by
# raw converters: a slope of about 2 in the middle, a slow shoulder, a short toe.
_scene = np.array([0.0, 0.0030, 0.0081, 0.0190, 0.0323, 0.0605, 0.1210, 0.2600, 0.4597, 0.6500, 0.8589, 1.0])
_disp = np.array([0.0, 0.0022, 0.0066, 0.0180, 0.0331, 0.0900, 0.2302, 0.5150, 0.7536, 0.8860, 0.9755, 1.0])


def lin(v):
    v = np.asarray(v, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb(v):
    v = np.clip(np.asarray(v, dtype=np.float64), 0, None)
    return 255 * np.clip(np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055), 0, 1)


def scene(v):
    """display-linear -> scene-linear, scaled so that mid grey (0.18) stays 0.18."""
    return np.interp(v, _disp, _scene) * 0.18 / np.interp(0.18, _disp, _scene)


def num(s):
    try:
        if s is None:
            return None
        if '/' in str(s):
            a, b = str(s).split('/')
            return float(a) / float(b)
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def exposure(exif):
    """factor from display-linear or scene-linear value to kcd/m2, or None."""
    t, n, iso = num(exif.get('ExposureTime')), num(exif.get('FNumber')), num(str(exif.get('ISOSpeedRatings', '')).split(';')[0] or None)
    if n is None and num(exif.get('ApertureValue')) is not None:
        n = 2 ** (num(exif['ApertureValue']) / 2)
    if not (t and n and iso):
        return None
    return 15.4 * n * n / (iso * t) / 0.18 / 1000


def load(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))


def hsv(rgb):
    r, g, b = [float(x) / 255 for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    h = 0 if d == 0 else (60 * (((g - b) / d) % 6) if mx == r else 60 * ((b - r) / d + 2) if mx == g else 60 * ((r - g) / d + 4))
    return h, 0 if mx == 0 else d / mx, mx


def patch(a, box):
    h, w = a.shape[:2]
    x0, y0, x1, y1 = box
    p = a[int(y0 * h):max(int(y1 * h), int(y0 * h) + 1), int(x0 * w):max(int(x1 * w), int(x0 * w) + 1)].reshape(-1, 3)
    med = np.median(p, 0)
    ml = lin(p).mean(0)
    sl = scene(lin(p)).mean(0)
    y = lin(p) @ LUM
    return {'rgb': med, 'lin': ml, 'scene': sl, 'Yd': float(ml @ LUM), 'Ys': float(sl @ LUM), 'p10': float(np.percentile(y, 10)), 'p90': float(np.percentile(y, 90)),
            'clip': float((p.max(1) >= 253).mean())}


def report(path, boxes, exif=None, quiet=False):
    a = load(path)
    k = exposure(exif or {})
    out = {}
    for name, box in boxes.items():
        m = patch(a, box)
        m['kcd'] = m['Ys'] * k if k else None
        out[name] = m
        if not quiet:
            h, s, v = hsv(m['rgb'])
            r = m['scene'] / m['scene'][1]
            print(f"{name:16s} sRGB {m['rgb'][0]:3.0f} {m['rgb'][1]:3.0f} {m['rgb'][2]:3.0f}  hsv {h:3.0f} {s:.2f} {v:.2f}  scene Y {m['Ys']:.4f}  r/g {r[0]:.2f} b/g {r[2]:.2f}"
                  + (f"  {m['kcd']:.2f} kcd/m2" if k else '') + (f"  clip {m['clip']:.0%}" if m['clip'] > 0.01 else ''))
    return out


if __name__ == '__main__':
    p = sys.argv[1]
    ex = {}
    try:
        pid = int(p.rsplit('/', 1)[-1].split('.')[0])
        for f in (os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(p))), 'cand1.json'),):
            ex = next((r['exif'] for r in json.load(open(f)) if r['id'] == pid), {})
    except (ValueError, OSError):
        pass
    print({k: ex.get(k) for k in ('ExposureTime', 'FNumber', 'ISOSpeedRatings', 'FocalLength', 'DateTimeOriginal', 'Model')})
    report(p, {a.split('=')[0]: [float(v) for v in a.split('=')[1].split(',')] for a in sys.argv[2:]}, ex)
