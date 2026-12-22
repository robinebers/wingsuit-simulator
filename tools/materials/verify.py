"""Numeric checks of the shipped files.

usage: python -I verify.py hashes <public/materials> <work dir>       writes <work dir>/hashes.json for verify_gpu.mjs,
                                                                     including a worst case with random alpha down to 0
       python -I verify.py layers <public/materials> <raw_dir> [key ...]   tiling, neutrality, height against normals
"""
import hashlib
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack import *  # noqa: E402,F403


def hashes(pub, work):
    r = np.random.default_rng(1)
    a = r.integers(0, 256, (256, 256, 4), dtype=np.uint8)
    a[:64, :, 3] = 0
    a[64:128, :, 3] = r.integers(1, 9, (64, 256))
    wp = os.path.join(work, "alpha_worst_case.webp")
    pn = os.path.join(work, "alpha_worst_case.png")
    Image.fromarray(a).save(pn)
    subprocess.run([CWEBP, "-quiet", "-lossless", "-exact", pn, "-o", wp], check=True)
    out = {}
    for f in [wp, pn] + sorted(os.path.join(pub, x) for x in os.listdir(pub) if x.endswith(".webp")):
        b = np.asarray(Image.open(f).convert("RGBA"))
        out[f] = hashlib.sha256(b.tobytes()).hexdigest()
    with open(os.path.join(work, "hashes.json"), "w") as g:
        json.dump(out, g)
    print(len(out), "hashes")


def seam(a):
    """Is the step across the wrap edge unusual? Returns its rank among the steps between all neighbouring lines inside
    (0..1, worst of both directions and all channels) and its ratio to the largest step inside. A seam has ratio > 1."""
    a = a.astype(F)
    if a.ndim == 2:
        a = a[..., None]
    rank, ratio = 0.0, 0.0
    for ax in (0, 1):
        inside = np.abs(np.diff(a, axis=ax)).mean(1 - ax)                     # one number per line and channel
        wrap = np.abs(np.take(a, 0, ax) - np.take(a, -1, ax)).mean(0)
        rank = max(rank, float((inside < wrap).mean(0).max()))
        ratio = max(ratio, float((wrap / np.maximum(inside.max(0), 1e-6)).max()))
    return rank, ratio


def agreement(h, nx, ny, px, q):
    """Correlation of the slopes from height and from normals after averaging over q texels, and the gain between them."""
    zz = np.sqrt(np.maximum(1 - nx ** 2 - ny ** 2, 0.01))
    p1, q1 = block_mean(-nx / zz, q), block_mean(-ny / zz, q)
    p2, q2 = [block_mean(s, q) for s in slopes(h, px)]  # differentiate first, then average: both sides get the same filter
    ok = block_mean(((nx ** 2 + ny ** 2) < 0.985).astype(F), q) > 0.999         # near-vertical stone sides have no usable z in 8 bit
    A, B = np.concatenate([p1[ok], q1[ok]]), np.concatenate([p2[ok], q2[ok]])
    return float((A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum())), float((A * B).sum() / (B * B).sum())


def layers(pub, raw, keys):
    man = read_json(os.path.join(pub, "materials.json"))
    keys = keys or [l["name"] for l in man["layers"]] + (["macro_cliff"] if "macro" in man else [])
    bad = 0
    for k in keys:
        L = load_packed(pub, k)
        px = L["size"] / L["h"].shape[0]
        # The float originals must agree at texel scale. The shipped 8 bit height is judged at the size of a displaced
        # triangle (at least 8 texels, 2 to 8 cm): finer shape is the job of the normal map.
        f0 = load_layer(raw, k)
        src = agreement(f0["h"], f0["nx"], f0["ny"], px, 1)
        shp = agreement(L["h"], L["nx"], L["ny"], px, 8)
        err = (L["h"] - L["h"].mean()) - (f0["h"] - f0["h"].mean())
        rank, ratio = max((seam(L[x]) for x in ("detail", "h", "nx", "ny", "rough", "ao") if L[x].std() > 0), key=lambda t: t[1])
        d = L["detail"]
        msg = (f"{k:12s} wrap step / largest inside {ratio:4.2f} (rank {rank:.2f})  slopes agree: source {src[0]:.4f}, shipped {shp[0]:.3f} gain {shp[1]:.2f}, "
               f"height error {1000*err.std():.1f} mm rms")
        ok = ratio <= 1.0 and src[0] > 0.99 and shp[0] > 0.93 and 0.9 < shp[1] < 1.1
        if k != "macro_cliff":
            hp = next(l for l in man["layers"] if l["name"] == k)["detailNeutralAbove_m"]
            loc = gauss(d @ LUM, hp / px / 5.3 * 2)
            m = d.mean((0, 1))
            msg += f"  detail mean {m.round(3)} local std {loc.std():.3f}"
            ok &= bool(np.abs(m - 1).max() < 0.012 and loc.std() < 0.03)
        bad += not ok
        print(("ok    " if ok else "CHECK ") + msg, flush=True)
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "hashes":
        hashes(sys.argv[2], sys.argv[3])
    else:
        sys.exit(1 if layers(sys.argv[2], sys.argv[3], sys.argv[4:]) else 0)
