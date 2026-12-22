"""Turn a composed layer (log albedo ratio, height in metres, roughness) into the exact values the GPU samples.

save_layer() writes $RAW/work/<key>.npz with everything still in float. pack.py quantises and encodes it.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matlib import *  # noqa: E402,F403


def detail_from_log(l, px, hp_m, iters=3):
    """Log albedo ratio -> multiplier with local mean 1 (Gaussian of the given high-pass length) and range 0..2."""
    d = np.exp(l - l.mean((0, 1)))
    s = hp_m / px / 5.3 * 2
    for _ in range(iters):
        d = d / np.maximum(gauss(d, s), 1e-3)
        # smooth shoulder: identity to 1.55, saturates at 1.98
        d = np.where(d > 1.55, 1.55 + 0.43 * np.tanh((d - 1.55) / 0.43), d)
        d = np.maximum(d, 0.06)
    return (d / d.mean((0, 1))).astype(F)


def finish(key, l, h, rough, size, hp_m, mean_albedo, ao_radius_m, rough_range, meta=None, ao_gain=1.0, detail=None):
    """Derive normals and AO from the height and put everything in final units. rough is any field, it is mapped onto
    rough_range by its 2nd and 98th percentile."""
    px = size / h.shape[0]
    h = (h - np.median(h)).astype(F)
    d = detail_from_log(l, px, hp_m) if detail is None else detail
    p, q = slopes(h, px)
    nx, ny, _ = normal_from_slopes(p, q)
    ao = ao_from_height(h, px, ao_radius_m, 20, 13)
    ao = np.clip(1 - (1 - ao) * ao_gain, 0.03, 1)
    r = rough_range[0] + (rough_range[1] - rough_range[0]) * norm01(rough, 2, 98)
    lo, hi = np.percentile(h[::2, ::2], [0.02, 99.98])
    pad = (hi - lo) * 0.01
    h = np.clip(h, lo - pad, hi + pad)
    return dict(key=key, detail=d, h=h, nx=nx, ny=ny, rough=r.astype(F), ao=ao, size=float(size), hp_m=float(hp_m),
                mean=np.asarray(mean_albedo, F), meta=json.dumps(meta or {}))


def save_layer(raw, L):
    f = os.path.join(raw, "work", L["key"] + ".npz")
    np.savez(f + ".tmp.npz", **{k: v for k, v in L.items()})
    os.replace(f + ".tmp.npz", f)


def load_layer(raw, key):
    z = np.load(os.path.join(raw, "work", key + ".npz"), allow_pickle=False)
    L = {k: z[k] for k in z.files}
    for k in ("size", "hp_m"):
        L[k] = float(L[k])
    L["key"] = str(L["key"])
    L["meta"] = json.loads(str(L["meta"]))
    return L


def stats(L):
    d, h = L["detail"], L["h"]
    y = d @ LUM
    px = L["size"] / h.shape[0]
    p, q = slopes(h, px)
    return (f"{L['key']}: size {L['size']} m, px {px*1000:.1f} mm, relief {h.max()-h.min():.3f} m, detail std {y.std():.3f} "
            f"range {d.min():.2f}..{d.max():.2f} mean {d.mean((0,1)).round(4)}, slope rms {np.sqrt((p*p+q*q).mean()):.2f}, "
            f"ao mean {L['ao'].mean():.2f}, rough {L['rough'].min():.2f}..{L['rough'].max():.2f}")
