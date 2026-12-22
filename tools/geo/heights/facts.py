"""Terrain facts for the flight designer: summit, exits, valley floor, landing meadows.

usage: python -I facts.py <raw_heights_dir> <shared_dir> <vectors_dir> <out.json>
Prints Markdown tables and writes the same numbers as JSON.
Headings are compass degrees, clockwise from north (north is -z).
"""
import json
import sys
from pathlib import Path

import numba as nb
import numpy as np
import tifffile
from scipy import ndimage

nb.set_num_threads(3)
raw, shared, vec, outp = (Path(v) for v in sys.argv[1:5])
H = np.load(shared / "dtm_L0_1m.npy")
X0, Z0 = -4608.0, -4096.0
E0, N0 = 2638000, 1157000


@nb.njit
def ground(h, x, z):
    u, v = x + 4608.0 - 0.5, z + 4096.0 - 0.5
    u, v = min(max(u, 0.0), 8190.0), min(max(v, 0.0), 8190.0)
    i, j = int(u), int(v)
    a, b = u - i, v - j
    return (h[j, i] * (1 - a) + h[j, i + 1] * a) * (1 - b) + (h[j + 1, i] * (1 - a) + h[j + 1, i + 1] * a) * b


@nb.njit
def fall(d):
    """Height lost by a wingsuit d metres in front of the exit: free fall first, then the suit starts to fly."""
    pts_d = np.array([0.0, 3.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0])
    pts_y = np.array([0.0, 4.0, 18.0, 48.0, 88.0, 142.0, 212.0, 312.0])
    return np.interp(d, pts_d, pts_y) if d <= 400 else 312.0 + (d - 400) / 2.0


@nb.njit(parallel=True)
def scan(h, xs, zs, headings):
    """Per point: best heading, smallest gap under the launch curve (3..400 m), drop after 10 m and 50 m."""
    n = xs.size
    out = np.full((n, 5), -1e9)
    for k in nb.prange(n):
        y = ground(h, xs[k], zs[k])
        for a in headings:
            s, c = np.sin(np.radians(a)), -np.cos(np.radians(a))
            if y - ground(h, xs[k] + s * 10, zs[k] + c * 10) < 14:
                continue
            # a place to stand: gentle ground within 2.5 m behind the edge
            if abs(ground(h, xs[k] - s * 2.5, zs[k] - c * 2.5) - y) > 2.2:
                continue
            gap = 1e9
            d = 3.0
            while d <= 400:
                gap = min(gap, y - fall(d) - ground(h, xs[k] + s * d, zs[k] + c * d))
                if gap < out[k, 1]:
                    break
                d += 2.0 if d < 60 else 6.0
            if gap > out[k, 1]:
                out[k, 0], out[k, 1] = a, gap
                out[k, 2] = y - ground(h, xs[k] + s * 10, zs[k] + c * 10)
                out[k, 3] = y - ground(h, xs[k] + s * 50, zs[k] + c * 50)
                out[k, 4] = y
    return out


def clears(x, z, heading, glide, limit=9000.0):
    """Distance until a straight glide from the edge meets the ground. The first 5 m are ignored."""
    s, c = np.sin(np.radians(heading)), -np.cos(np.radians(heading))
    y = ground(H, x, z)
    d = np.arange(5.0, limit, 2.0)
    px, pz = x + s * d, z + c * d
    ok = (px > X0) & (px < 3584) & (pz > Z0) & (pz < 4096)
    g = np.array([ground(H, a, b) for a, b in zip(px[ok], pz[ok])])
    hit = np.flatnonzero(g >= y - d[ok] / glide)
    return (float(d[hit[0]]), False) if hit.size else (float(d[ok][-1]), True)


facts = {}
# --- summit: found in the 1 m raster, then read from the untouched 0.5 m squares around it
r, c = np.unravel_index(H.argmax(), H.shape)
best = (-1.0, 0.0, 0.0)
for e in {(E0 + X0 + c + d) // 1000 for d in (-30, 30)}:
    for n in {(N0 - Z0 - r + d) // 1000 for d in (-30, 30)}:
        with tifffile.TiffFile(raw / "dtm05" / f"{int(e)}-{int(n)}.tif") as t:
            a = t.pages[0].asarray()
        i, j = np.unravel_index(a.argmax(), a.shape)
        best = max(best, (float(a[i, j]), e * 1000 + (j + .5) * .5 - E0, N0 - ((n + 1) * 1000 - (i + .5) * .5)))
sy, sx, sz = best
facts["summit"] = {"x": sx, "z": sz, "y": round(sy, 2), "E": sx + E0, "N": N0 - sz}
print(f"summit x {sx:.2f} z {sz:.2f} y {sy:.2f} (E {sx + E0:.2f} N {N0 - sz:.2f}); 1 m raster gives {ground(H, sx, sz):.2f}")

# --- exits
zz, xx = np.mgrid[1500:4080, 200:3000]
e = H[(zz + 4096), (xx + 4608)]
g = ndimage.minimum_filter(e, 21)
band = (e >= 3700) & (e <= 4152) & (e - g > 14)
xs, zs = xx[band] + 0.5, zz[band] + 0.5
sc = scan(H, xs.astype(float), zs.astype(float), np.arange(225.0, 366.0, 5.0))
order = np.argsort(-sc[:, 1])
picked = []
for k in order:
    if sc[k, 1] < 0 or len(picked) >= 60:
        break
    if all(np.hypot(xs[k] - p["x"], zs[k] - p["z"]) > 140 for p in picked):
        x, z, h = float(xs[k]), float(zs[k]), float(sc[k, 0]) % 360
        p = {"x": x, "z": z, "y": round(float(sc[k, 4]), 1), "heading": h, "gap": round(float(sc[k, 1]), 1), "drop10": round(float(sc[k, 2]), 1), "drop50": round(float(sc[k, 3]), 1)}
        for name, gl in (("glide1", 1.0), ("glide2", 2.0), ("glide25", 2.5)):
            p[name], p[name + "_open"] = clears(x, z, h, gl)
        s, co = np.sin(np.radians(h)), -np.cos(np.radians(h))
        # heading that carries a straight 2:1 glide furthest while ending over the Lauterbrunnen valley
        ways = []
        for v in range(265, 351, 5):
            dist, _ = clears(x, z, v, 2.0)
            ex, ez = x + np.sin(np.radians(v)) * dist, z - np.cos(np.radians(v)) * dist
            ways.append((dist * (1.0 if ex < -900 else 0.6), dist, v, ex, ez))
        w = max(ways)
        p["valley_heading"], p["valley_reach"], p["valley_end"] = w[2], round(w[1]), [round(float(w[3])), round(float(w[4]))]
        p["profile"] = {int(d): round(float(p["y"] - ground(H, x + s * d, z + co * d)), 0) for d in (5, 10, 25, 50, 100, 200, 300, 400, 500, 750, 1000, 1250, 1500)}
        picked.append(p)
print("exit candidates with a clear launch:", int((sc[:, 1] > 0).sum()), "edges in", len(picked), "groups")
picked.sort(key=lambda p: -(min(p["gap"], 40) / 40 + min(p["glide2"], 5000) / 5000 + (p["y"] - 3700) / 450))
facts["exits"] = picked[:12]
print("| # | x | z | y | heading | launch gap | drop at 10 / 50 m | 1:1 clears | 2:1 clears | 2.5:1 clears | best valley heading | 2:1 on it | ends at x, z |")
f = lambda p, n: f"{p[n]:.0f} m" + (" (edge of L0)" if p[n + "_open"] else "")
for i, p in enumerate(facts["exits"]):
    print(f"| {i + 1} | {p['x']:.1f} | {p['z']:.1f} | {p['y']} | {p['heading']:.0f} | {p['gap']} | {p['drop10']} / {p['drop50']} | {f(p, 'glide1')} | {f(p, 'glide2')} | {f(p, 'glide25')} | {p['valley_heading']} | {p['valley_reach']} m | {p['valley_end'][0]}, {p['valley_end'][1]} |")
print("| # | " + " | ".join(f"{d} m" for d in facts["exits"][0]["profile"]) + " |")
for i, p in enumerate(facts["exits"]):
    print(f"| {i + 1} | " + " | ".join(f"{v:.0f}" for v in p["profile"].values()) + " |")

# --- valley floor: the lowest point of each west-east line between Stechelberg and the north edge
floor = []
gz, gx = np.gradient(ndimage.uniform_filter(H, 9))
slope = np.degrees(np.arctan(np.hypot(gx, gz)))
for z in range(-4000, 3001, 250):
    r = int(z + 4096)
    seg = slice(int(-3300 + 4608), int(-1200 + 4608))
    line = np.median(H[r - 3:r + 4, seg], 0)
    i = int(line.argmin())
    low = float(line[i])
    flat = (line < low + 25) & (np.median(slope[r - 3:r + 4, seg], 0) < 12)
    lab, _ = ndimage.label(ndimage.binary_closing(flat, iterations=12))
    w = np.flatnonzero(lab == lab[i]) if lab[i] else np.flatnonzero(flat)
    floor.append({"z": z, "x": -3300 + i + 0.5, "y": round(low, 1), "west": int(-3300 + w.min()) if w.size else None, "east": int(-3300 + w.max()) if w.size else None})
facts["valley"] = floor
print("| z | river x | floor y | flat from x | to x | width |")
for p in floor:
    print(f"| {p['z']} | {p['x']:.0f} | {p['y']} | {p['west']} | {p['east']} | {(p['east'] or 0) - (p['west'] or 0)} |")

# --- meadows: gentle, bare of anything taller than 0.4 m, no road, water or building, green in the photo
dsm = np.load(shared / "dsm_L0_1m.npy", mmap_mode="r")
over = np.load(vec / "overlay_L0.npy", mmap_mode="r")
rgb = np.load(shared / "ortho_L0_rgb.npy", mmap_mode="r")


def meadow(name, x, z, half):
    r0, c0 = int(z - half + 4096), int(x - half + 4608)
    n = 2 * half
    h = H[r0:r0 + n, c0:c0 + n]
    o = np.asarray(rgb[r0 * 2:(r0 + n) * 2:2, c0 * 2:(c0 + n) * 2:2]).astype(np.float32)
    tall = np.abs(np.asarray(dsm[r0:r0 + n, c0:c0 + n]) - np.load(raw / "orig" / "dtm_L0_1m.npy", mmap_mode="r")[r0:r0 + n, c0:c0 + n])
    free = (slope[r0:r0 + n, c0:c0 + n] < 9) & (np.asarray(over[r0:r0 + n, c0:c0 + n]) == 255)
    free &= ~ndimage.binary_dilation(ndimage.binary_opening(tall > 0.45, iterations=1), iterations=2)
    free &= ndimage.uniform_filter(((o[..., 1] > o[..., 0] * 0.93) & (o[..., 1] > o[..., 2] * 1.05)).astype(np.float32), 9) > 0.5
    free = ndimage.binary_opening(ndimage.binary_closing(free, iterations=2), iterations=2)
    # and 4 m clear of every tree and bush in the shipped tree list
    trees = np.load(raw / "trees_final.npz")
    k = (np.abs(trees["x"] - x) < half) & (np.abs(trees["z"] - z) < half)
    plants = np.zeros((n, n), bool)
    plants[(trees["z"][k] - (z - half)).astype(int), (trees["x"][k] - (x - half)).astype(int)] = True
    free &= ndimage.distance_transform_edt(~plants) > 4
    best = None
    grid = np.arange(-half, half) + 0.5
    for head in range(0, 180, 5):
        t = np.radians(head)
        al, ac = (np.sin(t), -np.cos(t)), (np.cos(t), np.sin(t))
        u, v = np.meshgrid(grid, grid)  # u along the heading, v to its right
        i = np.floor(al[1] * u + ac[1] * v + half).astype(int)
        j = np.floor(al[0] * u + ac[0] * v + half).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < n) & (j < n)
        rot = np.where(ok, free[np.clip(i, 0, n - 1), np.clip(j, 0, n - 1)], False)
        s = np.pad(rot.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        for L, W in ((150, 80), (180, 90), (200, 100), (230, 110), (260, 120), (300, 140), (340, 160), (400, 180)):
            if best and L * W <= best[0] * best[1]:
                continue
            q = s[W:, L:] - s[:-W, L:] - s[W:, :-L] + s[:-W, :-L]
            fits = q >= 0.998 * L * W
            if fits.any():
                # the position with the most room to every side
                rr, cc = np.unravel_index(int(ndimage.distance_transform_edt(np.pad(fits, 1))[1:-1, 1:-1].argmax()), fits.shape)
                uu, vv = cc + L / 2 - half, rr + W / 2 - half
                best = (L, W, float(x + al[0] * uu + ac[0] * vv), float(z + al[1] * uu + ac[1] * vv), head)
    if not best:
        print(name, "no fit")
        return None
    L, W, cx, cz, head = best
    t = np.radians(head)
    al, ac = np.array([np.sin(t), -np.cos(t)]), np.array([np.cos(t), np.sin(t)])
    corners = [(float(cx + al[0] * a * L / 2 + ac[0] * b * W / 2), float(cz + al[1] * a * L / 2 + ac[1] * b * W / 2)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ends = [float(ground(H, cx + al[0] * a * L / 2, cz + al[1] * a * L / 2)) for a in (-1, 1)]
    u, v = np.meshgrid(np.linspace(-L / 2, L / 2, 41), np.linspace(-W / 2, W / 2, 21))
    y = np.array([ground(H, cx + al[0] * a + ac[0] * b, cz + al[1] * a + ac[1] * b) for a, b in zip(u.ravel(), v.ravel())])
    A = np.c_[u.ravel(), v.ravel(), np.ones(u.size)]
    k, *_ = np.linalg.lstsq(A, y, rcond=None)
    p = {"name": name, "x": round(cx, 1), "z": round(cz, 1), "y": round(float(ground(H, cx, cz)), 1), "length": L, "width": W, "axis": head,
         "slope_along_deg": round(float(np.degrees(np.arctan(k[0]))), 1), "slope_across_deg": round(float(np.degrees(np.arctan(k[1]))), 1),
         "bumps_rms_m": round(float((y - A @ k).std()), 2), "ends_y": [round(v, 1) for v in ends], "corners": [[round(a, 1), round(b, 1)] for a, b in corners]}
    d = np.c_[trees["x"] - cx, trees["z"] - cz]
    p["plants_inside"] = int(((np.abs(d @ al) < L / 2) & (np.abs(d @ ac) < W / 2)).sum())
    print(p)
    return p


facts["meadows"] = [m for m in (meadow("Stechelberg", -2450, 1900, 700), meadow("Lauterbrunnen", -2050, -2700, 700)) if m]
outp.write_text(json.dumps(facts, indent=1))
