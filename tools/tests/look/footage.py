"""What an action camera does to a picture, measured in real footage.

  python -I footage.py stats <image> ...                         tone statistics of frames: black level, clipping, percentiles, saturation
  python -I footage.py blur  <video> <t seconds> [<t> ...]       image speed and blur length near the ground -> shutter time

Blur: texture that streams past is smeared along its direction of motion. Its spectrum along the motion falls faster than across it by
sinc(f L)^2, which gives the blur length L in pixels; optical flow to the next frame gives the speed v in pixels per frame. L / v is the
part of the frame time the shutter was open.
"""
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

LUM = np.array([0.2126, 0.7152, 0.0722])


def lin(a):
    a = a / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def stats(paths):
    print(f"{'frame':34s} {'p1':>4s} {'p5':>4s} {'p25':>4s} {'p50':>4s} {'p75':>4s} {'p95':>4s} {'p99':>4s}  clip%  black%  mean-lin  sat50  sat90")
    al = []
    for p in paths:
        im = np.asarray(Image.open(p).convert('RGB')).astype(np.float32)
        y = im @ np.array([0.299, 0.587, 0.114])
        q = np.percentile(y, [1, 5, 25, 50, 75, 95, 99])
        mx, mn = im.max(-1), im.min(-1)
        s = np.where(mx > 20, (mx - mn) / np.maximum(mx, 1), np.nan)
        r = [*q, 100 * float((mx >= 252).mean()), 100 * float((y <= 10).mean()), float((lin(im) @ LUM).mean()), float(np.nanmedian(s)), float(np.nanpercentile(s, 90))]
        al.append(r)
        print(f"{p.rsplit('/', 1)[-1][:34]:34s} " + ' '.join(f'{v:4.0f}' for v in r[:7]) + f"  {r[7]:5.1f}  {r[8]:5.1f}   {r[9]:.3f}    {r[10]:.2f}   {r[11]:.2f}")
    m = np.median(al, 0)
    print(f"{'MEDIAN':34s} " + ' '.join(f'{v:4.0f}' for v in m[:7]) + f"  {m[7]:5.1f}  {m[8]:5.1f}   {m[9]:.3f}    {m[10]:.2f}   {m[11]:.2f}")


def frames(video, t, n=2):
    w, h = 1920, 1080
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '4', '-ss', str(t), '-i', video, '-frames:v', str(n), '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def blur(video, times, fps):
    P = 160
    win = np.outer(np.hanning(P), np.hanning(P))
    fy, fx = np.meshgrid(np.fft.fftfreq(P), np.fft.fftfreq(P), indexing='ij')
    for t in times:
        F = frames(video, t, 2)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        fl = dis.calc(F[0], F[1], None)
        out = []
        for y in range(0, 1080 - P, P // 2):
            for x in range(0, 1920 - P, P // 2):
                v = fl[y:y + P, x:x + P].reshape(-1, 2)
                mv = np.median(v, 0)
                sp = np.hypot(*mv)
                if sp < 14 or np.median(np.hypot(*(v - mv).T)) > 0.22 * sp:
                    continue
                g = F[0][y:y + P, x:x + P].astype(np.float32)
                if g.std() < 14 or (g > 250).mean() > 0.1:
                    continue
                S = np.abs(np.fft.fft2((g - g.mean()) * win)) ** 2
                u = mv / sp
                a = fx * u[0] + fy * u[1]
                b = -fx * u[1] + fy * u[0]
                bins = np.arange(0.02, 0.24, 0.02)
                al = np.array([S[(np.abs(np.abs(a) - f) < 0.01) & (np.abs(b) < 0.03)].mean() for f in bins])
                ac = np.array([S[(np.abs(np.abs(b) - f) < 0.01) & (np.abs(a) < 0.03)].mean() for f in bins])
                r = np.log(al / ac)
                best = None
                for L in np.arange(0.5, 40, 0.5):
                    m = np.log(np.maximum(np.sinc(bins * L) ** 2, 0.02))
                    k = bins * L < 1.2
                    if k.sum() < 3:
                        continue
                    e = np.mean(np.abs(r[k] - m[k] - np.median(r[k] - m[k]) * 0.3))
                    if best is None or e < best[0]:
                        best = (e, L)
                out.append((sp, best[1], y))
        if not out:
            print(f't {t}: no fast texture')
            continue
        o = np.array(out)
        fr = o[:, 1] / o[:, 0]
        i = np.argsort(-o[:, 0])[:max(5, len(o) // 4)]
        print(f't {t:7.2f}: {len(o):3d} patches, speed {np.median(o[:, 0]):5.1f} px/frame (fastest quarter {np.median(o[i, 0]):5.1f}), blur {np.median(o[:, 1]):4.1f} px (fastest {np.median(o[i, 1]):4.1f}), shutter open {np.median(fr):.2f} of the frame = 1/{fps / max(np.median(fr), 1e-3):.0f} s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'stats':
        stats(sys.argv[2:])
    else:
        blur(sys.argv[2], [float(t) for t in sys.argv[3:]], 47.95)
