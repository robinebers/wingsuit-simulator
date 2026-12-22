"""Backdrops for judging the interface: perspective views and aerial crops made from the real survey data.

usage: python -I backdrops.py <raw/shared dir> <out_dir> [name ...]

Ray-casts the 1 m surface model draped with the 0.5 m aerial image from flight positions, adds sky, haze and the
motion blur of a 1/60 s shutter, and writes 2560x1440 JPEGs. Only used by the UI test page, never shipped.
"""
import sys, time
from pathlib import Path
import numpy as np
from numba import njit, prange, set_num_threads
from PIL import Image, ImageDraw, ImageFilter

set_num_threads(6)
W, H = 2560, 1440


@njit(fastmath=True, inline="always")
def bil(a, fx, fy):
    n = a.shape[0]
    fx = min(max(fx, 0.0), n - 1.001); fy = min(max(fy, 0.0), n - 1.001)
    ix = int(fx); iy = int(fy); u = fx - ix; v = fy - iy
    return (a[iy, ix] * (1 - u) + a[iy, ix + 1] * u) * (1 - v) + (a[iy + 1, ix] * (1 - u) + a[iy + 1, ix + 1] * u) * v


@njit(fastmath=True, inline="always")
def height(d0, d1, x, z):
    if -4600 < x < 3576 and -4088 < z < 4088:
        return bil(d0, x + 4608 - 0.5, z + 4096 - 0.5)
    return bil(d1, (x + 8192) * 0.5 - 0.5, (z + 8192) * 0.5 - 0.5)


@njit(fastmath=True, inline="always")
def colour(o0, o1, x, z, k):
    if -4600 < x < 3576 and -4088 < z < 4088:
        return bil(o0[:, :, k], (x + 4608) * 2 - 0.5, (z + 4096) * 2 - 0.5)
    return bil(o1[:, :, k], (x + 8192) * 0.5 - 0.5, (z + 8192) * 0.5 - 0.5)


@njit(parallel=True, fastmath=True)
def cast(d0, d1, o0, o1, cam, fwd, right, up, tan, w, h):
    img = np.zeros((h, w, 3), np.float32); dep = np.zeros((h, w), np.float32)
    sun = np.array([-0.82, 0.53, 0.22])
    for j in prange(h):
        sy = (1 - 2 * (j + 0.5) / h) * tan
        for i in range(w):
            sx = (2 * (i + 0.5) / w - 1) * tan * w / h
            dx = fwd[0] + right[0] * sx + up[0] * sy
            dy = fwd[1] + right[1] * sx + up[1] * sy
            dz = fwd[2] + right[2] * sx + up[2] * sy
            n = 1 / np.sqrt(dx * dx + dy * dy + dz * dz); dx *= n; dy *= n; dz *= n
            t = 1.0; pt = 0.0; hit = False
            while t < 14000:
                x = cam[0] + dx * t; y = cam[1] + dy * t; z = cam[2] + dz * t
                if abs(x) > 8180 or abs(z) > 8180 or (y > 4200 and dy > 0):
                    break
                g = y - height(d0, d1, x, z)
                if g < 0:
                    a = pt; b = t
                    for _ in range(12):
                        m = 0.5 * (a + b)
                        if cam[1] + dy * m < height(d0, d1, cam[0] + dx * m, cam[2] + dz * m): b = m
                        else: a = m
                    t = b; hit = True
                    break
                pt = t
                t += min(max(0.32 * g, 0.25 + t * 0.0009), 90.0)
            # sky: deep blue overhead, pale towards the horizon, warm near the sun
            s = max(dx * sun[0] + dy * sun[1] + dz * sun[2], 0.0)
            e = max(dy, 0.0) ** 0.55
            q = min(max((cam[1] - 800) / 3300, 0.0), 1.0)
            lo = 0.62 - 0.20 * q
            sky0 = lo * (1 - e) ** 2.1 + 0.028 + 0.5 * s ** 60 + 0.13 * s ** 5
            sky1 = (lo + 0.09) * (1 - e) ** 1.55 + 0.055 + 0.45 * s ** 60 + 0.11 * s ** 5
            sky2 = (lo + 0.22) * (1 - e) ** 0.95 + 0.115 + 0.4 * s ** 60 + 0.07 * s ** 5
            if hit:
                x = cam[0] + dx * t; z = cam[2] + dz * t; y = cam[1] + dy * t
                f = np.exp(-t / 24000 * (1.4 - min(y, 4000) / 5000))
                for k in range(3):
                    c = (colour(o0, o1, x, z, k) / 255) ** 2.2 * 1.18
                    hz = (sky0 * 0.8, sky1 * 0.86, sky2 * 0.95)[k]
                    img[j, i, k] = c * f + hz * (1 - f)
                dep[j, i] = t
            else:
                img[j, i, 0] = sky0; img[j, i, 1] = sky1; img[j, i, 2] = sky2; dep[j, i] = 1e6
    return img, dep


@njit(parallel=True, fastmath=True)
def blur(img, dep, fwd, right, up, tan, vel, shutter, taps):
    """Gather blur along the true screen path of every pixel for a camera moving at `vel`."""
    h, w = dep.shape; out = np.empty_like(img); asp = w / h
    vf = vel[0] * fwd[0] + vel[1] * fwd[1] + vel[2] * fwd[2]
    vr = vel[0] * right[0] + vel[1] * right[1] + vel[2] * right[2]
    vu = vel[0] * up[0] + vel[1] * up[1] + vel[2] * up[2]
    for j in prange(h):
        sy = (1 - 2 * (j + 0.5) / h) * tan
        for i in range(w):
            sx = (2 * (i + 0.5) / w - 1) * tan * asp
            d = dep[j, i] / np.sqrt(1 + sx * sx + sy * sy)
            r = g = b = 0.0; ws = 0.0
            for k in range(taps):
                s = ((k + 0.5) / taps - 0.5) * shutter
                zc = max(d - vf * s, 0.3 * d)
                px = (sx * d - vr * s) / zc; py = (sy * d - vu * s) / zc
                u = (px / (tan * asp) + 1) * 0.5 * w - 0.5; v = (1 - py / tan) * 0.5 * h - 0.5
                iu = int(min(max(u, 0), w - 1)); iv = int(min(max(v, 0), h - 1))
                r += img[iv, iu, 0]; g += img[iv, iu, 1]; b += img[iv, iu, 2]; ws += 1
            out[j, i, 0] = r / ws; out[j, i, 1] = g / ws; out[j, i, 2] = b / ws
    return out


def basis(yaw, pitch, roll=0.0):
    """yaw: compass heading in degrees, pitch: degrees above the horizon, roll: degrees, right side down."""
    y, p, r = np.radians([yaw, pitch, roll])
    f = np.array([np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)])
    r0 = np.array([np.cos(y), 0.0, np.sin(y)]); u0 = np.cross(r0, f)
    return f, r0 * np.cos(r) - u0 * np.sin(r), u0 * np.cos(r) + r0 * np.sin(r)


def tone(img):
    """A camera-like curve: gentle toe, long shoulder, so sunlit snow lands near 0.9 and never clips."""
    x = np.clip(img, 0, None) * 1.12
    y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return np.clip(y, 0, 1) ** (1 / 2.2)


def pilot(im, standing=False, bank=0.0, at=(0.5, 0.56), size=0.34):
    """A dark stand-in figure so that the composition is judged with something in the middle of the frame."""
    ss = 3; w, h = im.size; s = int(h * size) * ss
    lay = Image.new("RGBA", (s * 2, s * 2)); d = ImageDraw.Draw(lay); c = s
    def poly(pts, col): d.polygon([(c + x * s / 100, c + y * s / 100) for x, y in pts], fill=col)
    if standing:
        dark, mid, red = (26, 27, 31, 255), (44, 46, 52, 255), (158, 38, 26, 255)
        poly([(-9, -28), (9, -28), (8, 6), (-8, 6)], mid); poly([(-7, -27), (7, -27), (6, -2), (-6, -2)], red)
        poly([(-9, -27), (-21, 6), (-17, 8), (-8, -4)], dark); poly([(9, -27), (21, 6), (17, 8), (8, -4)], dark)
        poly([(-8, 5), (8, 5), (7, 44), (-7, 44)], dark); d.ellipse([c - 6 * s / 100, c - 42 * s / 100, c + 6 * s / 100, c - 28 * s / 100], fill=(210, 212, 216, 255))
    else:
        dark, mid, red = (24, 25, 29, 255), (43, 45, 52, 255), (164, 40, 27, 255)
        poly([(-5, -17), (-47, -5), (-49, 0), (-14, 14), (-5, 12)], dark); poly([(5, -17), (47, -5), (49, 0), (14, 14), (5, 12)], dark)
        poly([(-8, -14), (-40, -4), (-13, 5)], red); poly([(8, -14), (40, -4), (13, 5)], red)
        poly([(-7, 8), (7, 8), (17, 36), (-17, 36)], dark); poly([(-7, -19), (7, -19), (6, 14), (-6, 14)], mid)
        d.ellipse([c - 5 * s / 100, c - 28 * s / 100, c + 5 * s / 100, c - 17 * s / 100], fill=(205, 208, 212, 255))
    lay = lay.rotate(-bank, Image.BICUBIC).resize((s * 2 // ss, s * 2 // ss), Image.LANCZOS).filter(ImageFilter.GaussianBlur(1.1))
    im.paste(lay, (int(w * at[0]) - lay.width // 2, int(h * at[1]) - lay.height // 2), lay)
    return im


# name: position (x, z), height above ground, heading, pitch, roll, vertical fov, speed m/s, pilot (None | stand | fly)
VIEWS = {
    "ledge": dict(p=(1990, 2960), a=9, yaw=318, pitch=-9, fov=52, v=0, who="stand", at=(0.5, 0.60), size=0.36),
    "glacier": dict(p=(1560, 2560), a=95, yaw=306, pitch=-26, roll=6, fov=72, v=58, who="fly", bank=8),
    "rim": dict(p=(-900, 1500), a=120, yaw=292, pitch=-20, fov=74, v=62, who="fly"),
    "wall": dict(p=(-2050, 900), a=230, yaw=350, pitch=-9, roll=-14, fov=76, v=55, who="fly", bank=-18),
    "forest": dict(p=(-2150, 1700), a=60, yaw=338, pitch=-14, fov=76, v=60, who="fly", bank=4),
    "village": dict(p=(-2150, -2250), a=130, yaw=2, pitch=-22, fov=72, v=48, who="fly"),
    "meadow": dict(p=(-2350, 600), a=75, yaw=352, pitch=-12, fov=66, v=11, who=None),
    "landed": dict(p=(-1934, -1106), a=3, yaw=196, pitch=4, fov=60, v=0, who="stand", at=(0.5, 0.60), size=0.30),
}


def snow(im, streak, seed=7):
    """Falling snow lit by the sun: fine far flakes, soft near ones, and radial streaks when the camera moves."""
    rng = np.random.default_rng(seed); w, h = im.size; base = np.asarray(im, np.float32) / 255
    lay = np.zeros((h, w), np.float32)
    for count, r0, r1, a, soft in ((5200, 0.7, 1.5, 0.75, 0.5), (1100, 1.6, 3.4, 0.85, 1.0), (170, 5, 12, 0.42, 3.0), (26, 18, 42, 0.16, 7.0)):
        im2 = Image.new("L", (w, h)); d = ImageDraw.Draw(im2)
        for x, y, r in zip(rng.random(count) * w, rng.random(count) * h, r0 + rng.random(count) * (r1 - r0)):
            v = int(255 * (0.55 + 0.45 * rng.random()))
            if streak:
                k = streak * (0.5 + r / 6); dx, dy = (x - w / 2) * k, (y - h * 0.42) * k
                d.line([x - dx, y - dy, x + dx, y + dy], fill=v, width=max(1, int(r * 1.6)))
            else:
                d.ellipse([x - r, y - r * 1.25, x + r, y + r * 1.25], fill=v)
        lay = np.maximum(lay, np.asarray(im2.filter(ImageFilter.GaussianBlur(soft)), np.float32) / 255 * a)
    return Image.fromarray((np.clip(base + (1 - base) * lay[:, :, None], 0, 1) * 255).astype(np.uint8))


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    want = set(sys.argv[3:])
    load = lambda n: np.load(src / n, mmap_mode="r")
    d0, d1, o0, o1 = (np.ascontiguousarray(load(n)) for n in ("dsm_L0_1m.npy", "dsm_L1_2m.npy", "ortho_L0_rgb.npy", "ortho_L1_rgb.npy"))
    print("loaded", d0.shape, o0.shape, float(d0.min()), float(d0.max()))
    for name, v in VIEWS.items():
        if want and name not in want: continue
        t = time.time(); x, z = v["p"]
        y = float(height(d0, d1, float(x), float(z))) + v["a"]
        f, r, u = basis(v["yaw"], v["pitch"], v.get("roll", 0)); tan = np.tan(np.radians(v["fov"]) / 2)
        img, dep = cast(d0, d1, o0, o1, np.array([x, y, z], float), f, r, u, tan, W, H)
        if v["v"]:
            g = basis(v["yaw"], v["pitch"] - 6)[0]
            img = blur(img, dep, f, r, u, tan, g * v["v"], 1 / 48, 32)
        im = Image.fromarray((tone(img) * 255).astype(np.uint8))
        if v["who"]: pilot(im, v["who"] == "stand", v.get("bank", 0), v.get("at", (0.5, 0.56)), v.get("size", 0.34))
        im.save(out / f"{name}.jpg", quality=88, optimize=True)
        print(f"{name}: camera at {y:.0f} m, {time.time() - t:.1f} s")
    # Straight-down crops of the aerial image: brightest snow, darkest forest, busiest village.
    crops = {"air-snow": (1400, 2300), "air-forest": (-3000, 1500), "air-village": (-2000, -3100)}
    for name, (x, z) in crops.items():
        if want and name not in want: continue
        cx = int(np.clip((x + 4608) * 2, W // 2, 16384 - W // 2)); cy = int(np.clip((z + 4096) * 2, H // 2, 16384 - H // 2))
        Image.fromarray(o0[cy - H // 2:cy + H // 2, cx - W // 2:cx + W // 2]).save(out / f"{name}.jpg", quality=88, optimize=True)
        print(name)
    if not want or "cloud" in want:
        # Inside a cloud: nearly featureless and nearly white, the hardest case for white type.
        rng = np.random.default_rng(4); a = np.zeros((H, W), np.float32)
        for k, amp in ((3, 1.0), (6, 0.55), (12, 0.28)):
            n = Image.fromarray(rng.random((k, k * 2)).astype(np.float32)).resize((W, H), Image.BICUBIC); a += (np.asarray(n) - 0.5) * amp
        g = 0.885 + 0.055 * a + np.linspace(0.03, -0.045, H, dtype=np.float32)[:, None]
        Image.fromarray((np.clip(np.stack([g * 0.985, g * 0.995, g * 1.01], -1), 0, 1) * 255).astype(np.uint8)).save(out / "cloud.jpg", quality=88)
        print("cloud")
    # The client asked for weather: the same places in sunlit flurries, and flakes inside a white cloud.
    for name, streak in (("ledge", 0.0), ("glacier", 0.02), ("cloud", 0.02), ("wall", 0.02)):
        if want and f"{name}-snow" not in want: continue
        snow(Image.open(out / f"{name}.jpg").convert("RGB"), streak).save(out / f"{name}-snow.jpg", quality=90)
        print(f"{name}-snow")


main()
