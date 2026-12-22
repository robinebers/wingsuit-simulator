"""Where does the rainbow stand? Measures it in a picture of the test page (no lens distortion) against the true sun.

For every pixel: angle to the point opposite the sun. Over the spray, the colour of the light is compared ring by ring.
usage: python -I bow_angle.py <png> <yaw> <pitch> <fov> [sun azimuth, elevation] [x0 x1 y0 y1]   angles in degrees
"""
import sys
import numpy as np
from PIL import Image
a = sys.argv
im = np.asarray(Image.open(a[1]).convert("RGB"), float) / 255
yaw, pitch, fov = (np.radians(float(v)) for v in a[2:5])
az, el = (np.radians(float(v)) for v in a[5:7]) if len(a) > 6 else np.radians([128., 36.])
H, W = im.shape[:2]
lin = np.where(im <= .04045, im / 12.92, ((im + .055) / 1.055) ** 2.4)
f = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
r = np.array([np.cos(yaw), 0, np.sin(yaw)]); u = np.cross(r, f)
ty = np.tan(fov / 2)
X = ((np.arange(W) + .5) / W * 2 - 1) * ty * W / H; Y = (1 - (np.arange(H) + .5) / H * 2) * ty
d = f[None, None] + r[None, None] * X[None, :, None] + u[None, None] * Y[:, None, None]
d /= np.linalg.norm(d, axis=2, keepdims=True)
sun = np.array([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)])
ang = np.degrees(np.arccos(np.clip(-(d @ sun), -1, 1)))
x0, x1, y0, y1 = (int(v) for v in a[7:11]) if len(a) > 10 else (0, W, 0, H)
m = np.zeros((H, W), bool); m[y0:y1, x0:x1] = True
red, blue = [], []
bins = np.arange(36, 58, .25)
for b in bins:
    s = m & (ang >= b) & (ang < b + .25)
    c = lin[s].mean(0) if s.sum() > 30 else np.full(3, np.nan)
    red.append(c[0] / c.sum()); blue.append(c[2] / c.sum())
red, blue = np.array(red), np.array(blue)
def peak(v, lo, hi):
    k = (bins >= lo) & (bins < hi) & np.isfinite(v)
    base = np.nanmedian(v[(bins > lo - 4) & (bins < hi + 4)])
    i = np.nonzero(k)[0][np.argmax(v[k])]
    return bins[i] + .125, v[i] - base
r1, b1 = peak(red, 40, 45), peak(blue, 38, 43)
print(f"primary bow:   red at {r1[0]:.1f} deg (+{r1[1]:.3f}), blue at {b1[0]:.1f} deg (+{b1[1]:.3f})   true: 42.4 and 40.5")
r2, b2 = peak(red, 48.5, 52.5), peak(blue, 51, 56)
print(f"secondary bow: red at {r2[0]:.1f} deg (+{r2[1]:.3f}), blue at {b2[0]:.1f} deg (+{b2[1]:.3f})   true: 50.4 and 53.6, colours reversed")
ok = abs(r1[0] - 42.2) < 1 and abs(b1[0] - 40.6) < 1.2 and r1[0] > b1[0]
print("ok" if ok else "WRONG PLACE"); sys.exit(0 if ok else 1)
