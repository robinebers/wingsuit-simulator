"""Real roof surfaces from the 0.2 m aerial photo, unrolled into roof coordinates and packed into one texture.

Each texel holds the photo relative to the mean of its roof face, sqrt(ratio / 4), so 0.5 means "as the face colour". Survey
shading and broad shadows are flattened; stains, skylights, snow guards and solar panels stay.
usage: python -I roof_atlas.py <buildings.pkl> <photo_dir> <atlas.webp> <rects.pkl>
"""
import pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, shapely
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

RES, SIZE, ROWS, PAD = .2, 4096, 8192, 2
G = {}
lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def tile(e, n):
    k = f"{e}-{n}"
    if k not in G["t"]:
        f = G["dir"] / f"{k}.npy"
        G["t"][k] = np.load(f, mmap_mode="r") if f.exists() else None
        if len(G["t"]) > 24:
            G["t"].pop(next(iter(G["t"])))
    return G["t"].get(k)


def window(x0, z0, x1, z1):
    """Photo crop as float sRGB 0..1 with its origin, or None when a tile is missing."""
    i0, i1 = int(np.floor(z0 / RES)), int(np.ceil(z1 / RES)) + 1; j0, j1 = int(np.floor(x0 / RES)), int(np.ceil(x1 / RES)) + 1
    out = np.zeros((i1 - i0, j1 - j0, 3), np.float32)
    for tj in range(j0 // 5000, (j1 - 1) // 5000 + 1):
        for ti in range(i0 // 5000, (i1 - 1) // 5000 + 1):
            t = tile(2638 + tj, 1156 - ti)
            if t is None:
                return None
            a0, a1, b0, b1 = max(i0, ti * 5000), min(i1, (ti + 1) * 5000), max(j0, tj * 5000), min(j1, (tj + 1) * 5000)
            out[a0 - i0:a1 - i0, b0 - j0:b1 - j0] = np.asarray(t[a0 - ti * 5000:a1 - ti * 5000, b0 - tj * 5000:b1 - tj * 5000], np.float32) / 255
    return out, j0 * RES, i0 * RES


def bilinear(im, x, z, ox, oz):
    c = [(z - oz) / RES - .5, (x - ox) / RES - .5]
    return np.stack([map_coordinates(im[..., k], c, order=1, mode="nearest") for k in range(im.shape[2])], -1)


def one(job):
    bi, v, uv, fid, tri, faces, roof = job
    roof = shapely.from_wkb(roof)
    x0, z0, x1, z1 = roof.bounds
    w = window(x0 - 3, z0 - 3, x1 + 3, z1 + 3)
    if w is None:
        return []
    im, ox, oz = w
    # where does this roof really sit in the photo? Slide its outline to the strongest edges
    g = gaussian_filter(im.mean(2), 1.); gz, gx = np.gradient(g); mag = np.hypot(gx, gz); mag = np.minimum(mag, np.percentile(mag, 97))
    pts = np.concatenate([np.asarray(q.exterior.segmentize(.4).coords) for q in (roof.geoms if hasattr(roof, "geoms") else [roof])])
    d = np.arange(-1.6, 1.61, .2); best = (0, 0.); DX, DZ = np.meshgrid(d, d)
    s = map_coordinates(mag, [(pts[:, None, 1] + DZ.ravel() - oz) / RES - .5, (pts[:, None, 0] + DX.ravel() - ox) / RES - .5], order=1).mean(0)
    s = s / max(s.max(), 1e-6) - .05 * (DX.ravel() ** 2 + DZ.ravel() ** 2)
    k = int(s.argmax()); zero = len(s) // 2
    sx, sz = (DX.ravel()[k], DZ.ravel()[k]) if s[k] > s[zero] + .06 else (0., 0.)
    out = []
    for fi, L, H in faces:
        m = fid == fi
        A = np.column_stack([uv[m], np.ones(m.sum())])
        if len(A) < 3:
            continue
        M, *_ = np.linalg.lstsq(A, v[m][:, [0, 2]], rcond=None)
        nw, nh = int(np.ceil(L / RES)) + 1, int(np.ceil(H / RES)) + 1
        if nw < 6 or nh < 6 or nw > 1000 or nh > 1000:
            continue
        U, V = np.meshgrid((np.arange(nw) + .5) * RES, (np.arange(nh) + .5) * RES)
        P = np.stack([U, V, np.ones_like(U)], -1) @ M
        c = lin(bilinear(im, P[..., 0] + sx, P[..., 1] + sz, ox, oz))
        T = shapely.union_all(shapely.polygons(uv[tri[fid[tri[:, 0]] == fi]]), grid_size=.01)
        inside = shapely.contains_xy(T.buffer(-.25), U, V)
        if inside.sum() < 30:
            continue
        mean = np.median(c[inside], 0)
        r = np.clip(c / np.maximum(mean, .004), .05, 4)
        # spread the inside over the border so that mips never pick up the meadow
        ij = distance_transform_edt(~inside, return_distances=False, return_indices=True)
        r = r[ij[0], ij[1]]
        lum = r @ np.array([.2126, .7152, .0722])
        wgt = inside.astype(float)
        # cast shadows and foliage: soft masks, each region is levelled with its own local mean so no halo appears
        soft = gaussian_filter(lum, 1.5)
        shade = np.clip((.74 - soft) / .26, 0, 1)
        c2 = c[ij[0], ij[1]]
        leaf = gaussian_filter(((c2[..., 1] > 1.13 * c2[..., 0]) & (c2[..., 1] > 1.18 * c2[..., 2])).astype(float), 1.5)
        if (leaf * wgt).sum() > .5 * wgt.sum():
            leaf[:] = 0  # a planted roof, not a tree
        bad = np.maximum(shade, np.clip(leaf * 2, 0, 1))
        def level(q, w, sig):
            return gaussian_filter(q * w, sig) / np.maximum(gaussian_filter(w, sig), 1e-3)
        low = level(lum, wgt * (1 - bad) + 1e-3, 11)[ij[0], ij[1]]
        good = r / np.maximum(low, .08)[..., None] ** .6
        own = np.stack([level(r[..., k], wgt * bad + 1e-3, 4) for k in range(3)], -1)[ij[0], ij[1]]
        flat = 1 + (r / np.maximum(own, .03) - 1) * (.75 - .5 * np.clip(leaf * 2, 0, 1))[..., None]
        r = good + (np.clip(flat, .3, 2) - good) * bad[..., None]
        if (bad * wgt).sum() > .035 * wgt.sum():
            # shadow or leaves on this face: keep only what is smaller than about a metre
            loc = np.stack([level(r[..., k], wgt, 2.6) for k in range(3)], -1)[ij[0], ij[1]]
            r = np.clip(1 + (r / np.maximum(loc, .05) - 1) * .8, .45, 1.7)
        # what is left of broad light and dark patches would read as clouds on the roof: keep a third of it
        broad = level(r @ np.array([.2126, .7152, .0722]), wgt, 5)[ij[0], ij[1]]
        r = r / np.maximum(broad, .1)[..., None] ** .65
        r /= max(float(np.median((r @ np.array([.2126, .7152, .0722]))[inside])), 1e-3)
        out.append((bi, fi, np.clip(np.sqrt(np.clip(r, 0, 4) / 4) * 255 + .5, 0, 255).astype(np.uint8), float(np.hypot(sx, sz))))
    return out


def init(d):
    G["dir"] = Path(d); G["t"] = {}


def main():
    t0 = time.time()
    res = pickle.load(open(sys.argv[1], "rb"))
    jobs = []
    for bi, r in enumerate(res):
        fs = [(i, f["L"], f["H"]) for i, f in enumerate(r["faces"]) if f["type"] in (0, 5) and f["area"] > 9 and "sp" not in f]
        if fs and r["b"]["cat"] != 9:
            jobs.append((bi, r["v"], r["uv"], r["f"], r["tri"], fs, r["b"]["roof"]))
    jobs.sort(key=lambda j: (int(j[1][0, 0] // 1000), int(j[1][0, 2] // 1000)))
    with Pool(3, init, (sys.argv[2],)) as p:
        patches = [q for o in p.imap_unordered(one, jobs, chunksize=30) for q in o]
    print("faces", len(patches), "mean photo shift", round(float(np.mean([q[3] for q in patches])), 2), "m", round(time.time() - t0, 1), "s", flush=True)
    print("texels M", round(sum((q[2].shape[0] + 4) * (q[2].shape[1] + 4) for q in patches) / 1e6, 1))
    patches.sort(key=lambda q: (-q[2].shape[0], -q[2].shape[1], q[0], q[1]))
    A = np.full((ROWS, SIZE, 3), 128, np.uint8); rects = {}; x = y = h = 0; lost = 0
    for bi, fi, im, _ in patches:
        a, b = im.shape[0] + 2 * PAD, im.shape[1] + 2 * PAD
        if x + b > SIZE:
            x = 0; y += h; h = 0
        if y + a > ROWS:
            lost += 1; continue
        A[y:y + a, x:x + b] = np.pad(im, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="edge")
        rects[(res[bi]["b"]["id"], fi)] = (x + PAD, y + PAD, im.shape[1], im.shape[0]); x += b; h = max(h, a)
    dst = Path(sys.argv[3]); tmp = dst.with_name("." + dst.name)
    Image.fromarray(A).save(tmp, "WEBP", quality=86, method=4); tmp.rename(dst)
    pickle.dump(rects, open(sys.argv[4], "wb"))
    print("packed", len(rects), "did not fit", lost, "used rows", y + h, "bytes", dst.stat().st_size, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
