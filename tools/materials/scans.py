"""Load a CC0 scan as physically scaled arrays, with an on-disk cache.

scan(raw, id, n) -> dict(alb (n,n,3) linear, h (n,n) metres, rough (n,n), px metres per texel, size metres)
usage as a tool: python -I scans.py <raw_dir> <polyhaven textures.json> <out_sheet.jpg> id [id ...]   (contact sheet + QA)
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matlib import *  # noqa: E402,F403
import matlib as M  # noqa: E402

# Real tile size in metres for scans whose catalogue entry has none (ambientCG lists 0 when unmeasured).
# Set from what is in the picture: bed thickness, grain and stone size, needles, moss cushions.
SIZE = {
    "Rock023": 9.0, "Rock022": 7.0, "Rock024": 3.5, "Rock025": 7.0, "Rock026": 5.0, "Rock019": 4.0, "Rock051": 3.0,
    "Rocks024L": 3.6, "Ground068": 2.4, "Ground077": 1.6, "Ground069": 2.2, "Ground063": 2.0, "Ground037": 2.1,
    "Rock063": 3.0, "Moss001": 0.45, "Asphalt031": 1.6, "Ground081": 2.6, "Grass004": 1.4,
}


def paths(raw, i):
    d = os.path.join(raw, "src", i)
    f = {os.path.basename(p): p for p in glob.glob(d + "/*")}
    if "Diffuse.jpg" in f:
        return dict(alb=f["Diffuse.jpg"], disp=f.get("Displacement.png"), nor=f.get("nor_gl.exr"), rough=f.get("Rough.jpg"), ao=f.get("AO.jpg"))
    g = lambda s: next((p for k, p in f.items() if s in k), None)
    return dict(alb=g("_Color"), disp=g("_Displacement"), nor=g("_NormalGL"), rough=g("_Roughness"), ao=g("_AmbientOcclusion"))


def real_size(raw, i):
    if i in SIZE:
        return SIZE[i]
    idx = read_json(os.path.join(raw, "..", "polyhaven_index", "textures.json"))
    return idx[i]["dimensions"][0] / 1000.0


def scan(raw, i, n=2048, qa=False):
    c = os.path.join(raw, "cache")
    os.makedirs(c, exist_ok=True)
    f = os.path.join(c, f"{i}_{n}.npz")
    if not os.path.exists(f):
        p = paths(raw, i)
        size = real_size(raw, i)
        px = size / n
        alb = load_rgb(p["alb"], n)
        if alb.shape[0] * 2 == alb.shape[1]:  # 2:1 scans: stack two copies so that everything stays square
            stack = lambda a: np.concatenate([a, a], 0)
        else:
            stack = lambda a: a
        alb = stack(alb)
        sp, sq = [stack(a) for a in load_normal(p["nor"], n)]
        disp = stack(load_gray(p["disp"], n)) if p["disp"] else None
        h, k, r = fuse_height(sp, sq, disp, px, n / 8)
        rough = stack(load_gray(p["rough"], n)) if p["rough"] else np.full(h.shape, 0.8, F)
        tmp = f + ".tmp.npz"
        np.savez(tmp, alb=alb.astype(np.float16), h=h.astype(F), rough=rough.astype(np.float16),
                 meta=np.array([size, k or 0, r or 0]))
        os.replace(tmp, f)
    z = np.load(f)
    size, k, r = z["meta"]
    return dict(alb=z["alb"].astype(F), h=z["h"], rough=z["rough"].astype(F), size=float(size), px=float(size) / n, k=float(k), r=float(r))


def shade(h, px, az=135, el=35):
    p, q = slopes(h, px)
    nx, ny, nz = normal_from_slopes(p, q)
    a, e = np.radians(az), np.radians(el)
    return np.clip(nx * np.cos(a) * np.cos(e) + ny * np.sin(a) * np.cos(e) + nz * np.sin(e), 0, 1)


if __name__ == "__main__":
    from PIL import ImageDraw, ImageFont
    raw, _, out, ids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    cell = 480
    cols = 4
    rows = (len(ids) * 2 + cols - 1) // cols
    im = Image.new("RGB", (cols * cell, rows * (cell + 22)))
    dr = ImageDraw.Draw(im)
    for n_, i in enumerate(ids):
        s = scan(raw, i)
        std = s["h"].std()
        rng = np.percentile(s["h"], 99.8) - np.percentile(s["h"], 0.2)
        a = Image.fromarray((to_srgb(s["alb"]) * 255).astype(np.uint8)).resize((cell, cell), Image.LANCZOS)
        b = Image.fromarray((shade(s["h"], s["px"]) * 255).astype(np.uint8)).convert("RGB").resize((cell, cell), Image.LANCZOS)
        for j, t in enumerate((a, b)):
            kk = n_ * 2 + j
            x, y = (kk % cols) * cell, (kk // cols) * (cell + 22)
            im.paste(t, (x, y + 22))
            dr.text((x + 4, y + 3), f"{i} {s['size']:.1f} m" if j == 0 else f"relief {rng:.2f} m  disp scale {s['k']:.2f} m  r {s['r']:.2f}", fill=(255, 255, 255), font=font)
        print(f"{i:24s} size {s['size']:5.1f} relief {rng:.3f} std {std:.3f} k {s['k']:.3f} r {s['r']:.3f} alb {s['alb'].mean((0, 1)).round(3)}", flush=True)
    im.save(out, quality=88)
