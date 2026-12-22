"""Quantise and encode the float layers for the GPU.

usage: python -I pack.py <raw_dir> <public/materials dir> <near_lossless 0..100> key [key ...]
       python -I pack.py --sizes <raw_dir> key [key ...]            size and error of several settings, writes nothing

<id>_<key>_dh.webp   rgb = detail / 2 (0.5 = unchanged), a = height 0..1
<id>_<key>_nra.webp  r, g = normal x, y * 0.5 + 0.5 (+Y up), b = roughness, a = ambient occlusion
macro_cliff_h.webp   height as 12 bit in 16: value = r * 256 + g. Lossless.
macro_cliff_n.webp   r, g = normal, b = ambient occlusion, opaque
"""
import concurrent.futures as cf
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finish import *  # noqa: E402,F403

IDS = ["limestone_a", "limestone_b", "gneiss", "scree", "snow", "ice", "meadow", "forest", "gravel", "riverbed", "asphalt", "ledges"]
CWEBP = shutil.which("cwebp") or "cwebp"
COARSE = {"asphalt", "forest", "gravel", "riverbed"}  # seldom seen up close: near-lossless 20 (at most 8/255 off) instead of 40 (4/255)


def u8(x):
    return np.clip(np.floor(x * 255 + 0.5), 0, 255).astype(np.uint8)


def planes(L):
    """(dh, nra) as uint8 RGBA plus the height decode constants."""
    h = L["h"]
    lo, hi = float(h.min()), float(h.max())
    # Alpha never gets near 0: the encoder may clear the colour of fully transparent texels, and near-lossless coding is off
    # whenever cwebp is told to be -exact. Height 0 is stored as 8/255, height 1 as 1; the manifest range accounts for it.
    rng = (hi - lo) * 255 / 247
    lo = hi - rng
    # Texel-sized noise in chroma, roughness and occlusion costs a third of the file and cannot be seen: soften those a little.
    d, r = L["detail"], gauss(L["rough"], 1.1)
    y = (d @ LUM)[..., None]
    d = np.clip(y + gauss(d - y, 1.0), 0, 2)
    dh = np.concatenate([u8(d / 2), u8((h - lo) / rng)[..., None]], -1)
    nra = np.stack([u8(L["nx"] * 0.5 + 0.5), u8(L["ny"] * 0.5 + 0.5), u8(r), np.maximum(u8(gauss(L["ao"], 0.8)), 8)], -1)
    return dh, nra, dict(range_m=hi - lo, mid=(float(h.mean()) - lo) / (hi - lo))


def encode(img, path, near):
    """Lossless WebP container. near < 100 lets the encoder move values by a few steps in busy areas only."""
    fd, tmp = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    Image.fromarray(img).save(tmp, compress_level=1)
    try:
        how = ["-lossless", "-exact"] if near >= 100 else ["-near_lossless", str(near)]
        subprocess.run([CWEBP, "-quiet", *how, "-m", "4", "-q", "80", tmp, "-o", path], check=True)
    finally:
        os.remove(tmp)
    return os.path.getsize(path)


def publish(img, path, near):
    """Encode next to the target and rename, so that nobody ever loads half a file."""
    n = encode(img, path + ".tmp", near)
    os.replace(path + ".tmp", path)
    return n


def decode(path):
    return np.asarray(Image.open(path))


def names(key):
    if key == "macro_cliff":
        return "macro_cliff_h.webp", "macro_cliff_n.webp"
    i = IDS.index(key)
    return f"{i:02d}_{key}_dh.webp", f"{i:02d}_{key}_nra.webp"


def pack_one(raw, out, near, key):
    L = load_layer(raw, key)
    near = min(near, 20) if key in COARSE else near
    fa, fb = [os.path.join(out, f) for f in names(key)]
    if key == "macro_cliff":
        h = L["h"]
        lo, hi = float(h.min()), float(h.max())
        v = np.round((h - lo) / (hi - lo) * 4095).astype(np.uint32) * 16
        a = np.stack([(v >> 8).astype(np.uint8), (v & 255).astype(np.uint8), np.zeros(h.shape, np.uint8)], -1)
        b = np.stack([u8(L["nx"] * 0.5 + 0.5), u8(L["ny"] * 0.5 + 0.5), u8(L["ao"])], -1)
        hd = dict(range_m=(hi - lo) * 65535 / 65520, mid=(float(h.mean()) - lo) / (hi - lo) * 65520 / 65535)
        nb = near
    else:
        a, b, hd = planes(L)
        nb = near
    na = 100 if key == "macro_cliff" else near
    sizes = [publish(a, fa, na), publish(b, fb, nb)]
    ea, eb = [np.abs(decode(f).astype(np.int16) - x.astype(np.int16)) for f, x in ((fa, a), (fb, b))]
    info = dict(key=key, bytes=sizes, height=hd, size_m=L["size"], hp_m=L["hp_m"], mean=[round(float(v), 4) for v in L["mean"]],
                maxErr=[int(ea.max()), int(eb.max())], rmsErr=[round(float(np.sqrt((e.astype(float) ** 2).mean())), 3) for e in (ea, eb)],
                roughness=[round(float(v), 3) for v in np.percentile(L["rough"][::4, ::4], [1, 50, 99])], sources=L["meta"].get("sources", []))
    with open(os.path.join(raw, "work", f"pack_{key}.json"), "w") as f:
        json.dump(info, f)
    return f"{key:12s} {sizes[0]/1e6:5.2f} + {sizes[1]/1e6:5.2f} MB  max err {info['maxErr']} rms {info['rmsErr']}"


def load_packed(pub, key):
    """Decode shipped files back to the float layer the previews use, exactly as the shader does."""
    M_ = read_json(os.path.join(pub, "materials.json"))
    e = M_["macro"] if key == "macro_cliff" else next(l for l in M_["layers"] if l["name"] == key)
    a, b = [decode(os.path.join(pub, f)).astype(F) / 255 for f in names(key)]
    n = a.shape[0]
    if key == "macro_cliff":
        h = (a[..., 0] * 256 + a[..., 1]) * 255 / 65535
        det, rough, ao = np.ones((n, n, 3), F), np.full((n, n), 0.88, F), b[..., 2]
    else:
        h, det, rough, ao = a[..., 3], a[..., :3] * 2, b[..., 2], b[..., 3]
    return dict(key=key, detail=det, h=(h - e["heightMid"]) * e["heightRange_m"], nx=b[..., 0] * 2 - 1, ny=b[..., 1] * 2 - 1, rough=rough, ao=ao,
                size=e["size_m"], hp_m=0.0, mean=np.array(e.get("meanAlbedo", [0.33, 0.315, 0.285]), F), meta={})


def sizes(raw, keys):
    def job(a):
        key, which, near = a
        L = load_layer(raw, key)
        img = planes(L)[which]
        p = os.path.join(raw, "work", f"sz_{key}_{which}_{near}.webp")
        s = encode(img, p, near)
        e = decode(p).astype(np.int16) - img
        os.remove(p)
        return f"{key:12s} {('dh', 'nra')[which]:4s} near {near:3d}: {s/1e6:5.2f} MB, rms per channel {np.sqrt((e.astype(float)**2).mean((0,1))).round(2)}"
    with cf.ThreadPoolExecutor(3) as ex:
        for r in ex.map(job, [(k, w, q) for k in keys for w in (0, 1) for q in (60, 40)]):
            print(r, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--sizes":
        sizes(sys.argv[2], sys.argv[3:])
    else:
        raw, out, near = sys.argv[1], sys.argv[2], int(sys.argv[3])
        os.makedirs(out, exist_ok=True)
        with cf.ThreadPoolExecutor(3) as ex:
            for r in ex.map(lambda k: pack_one(raw, out, near, k), sys.argv[4:]):
                print(r, flush=True)
