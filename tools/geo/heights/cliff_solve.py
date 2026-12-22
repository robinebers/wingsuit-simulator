"""Laser points -> closed rock surface, block by block (screened Poisson reconstruction).

Every block of 192 m takes the points of its surroundings too, so neighbouring blocks see the same rock and can be mixed
later. Normals come from local planes and face the aircraft that measured the point, which is right under overhangs as
well. Gentle ground and everything around the zone comes from the raster and ties the surface to the terrain.

usage: python -I cliff_solve.py <raw_heights_dir> <zone name> [workers]
writes <raw>/cliffs/mesh/<i>_<k>.npz per block (i, k = block numbers, corner = i * 192, k * 192 metres)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_common as C  # noqa: E402
from cliff_common import nb  # noqa: E402

THIN = 0.4       # one point per 40 cm voxel
FINEST = 0.55    # octree cell


@nb.njit(cache=True)
def thin(key, P, D):
    """Mean point and direction per voxel. key must be sorted, P and D in the same order."""
    n = 1 + np.sum(key[1:] != key[:-1])
    Q, S = np.zeros((n, 3)), np.zeros((n, 3))
    m, c = 0, 0
    for i in range(key.size):
        if i and key[i] != key[i - 1]:
            Q[m] /= c
            m += 1
            c = 0
        for a in range(3):
            Q[m, a] += P[i, a]
            S[m, a] += D[i, a]
        c += 1
    Q[m] /= c
    return Q, S


def solve(raw, zone, i, k):
    import open3d as o3d
    from scipy import ndimage
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    t = time.time()
    x0, z0 = i * C.BLOCK, k * C.BLOCK
    a, b, c, d = x0 - C.MARGIN, x0 + C.BLOCK + C.MARGIN, z0 - C.MARGIN, z0 + C.BLOCK + C.MARGIN
    with np.load(raw / "cliffs" / f"zone_{zone}.npz") as f:
        full, w = f["mask"], f["window"]
    # mask around the block, zero outside the region
    mask = np.zeros((d - c, b - a), np.uint8)
    ex0, ex1, ez0, ez1 = max(a, w[0]), min(b, w[1]), max(c, w[2]), min(d, w[3])
    mask[ez0 - c:ez1 - c, ex0 - a:ex1 - a] = full[ez0 - w[2]:ez1 - w[2], ex0 - w[0]:ex1 - w[0]]
    near = ndimage.distance_transform_edt(mask == 0)
    P, D, missing = C.points(raw, a, b, c, d)
    r, q = np.floor(P[:, 2] - c).astype(int), np.floor(P[:, 0] - a).astype(int)
    # Laser points where the raster fails: on steep ground and wherever they lie off the raster. Gentle ground comes from the raster,
    # one point per metre, so both surfaces are the same there.
    h = C.window(C.raster(raw), a, b, c, d).astype(np.float64)
    lo, hi = ndimage.minimum_filter(h, 5), ndimage.maximum_filter(h, 5)
    steep = ndimage.maximum_filter(h, 3) - ndimage.minimum_filter(h, 3) > 3.0
    off = (P[:, 1] < lo[r, q] - 0.6) | (P[:, 1] > hi[r, q] + 0.6)
    fine = ndimage.binary_dilation(steep, iterations=2)
    m = (near[r, q] < 14) & (fine[r, q] | off)
    P, D = P[m], D[m]
    if len(P) < 200:
        print(f"block {i}_{k}: no laser points", flush=True)
        return
    v = np.floor(P / THIN).astype(np.int64)
    key = (v[:, 2] - v[:, 2].min()) * (1 << 40) + (v[:, 1] - v[:, 1].min()) * (1 << 20) + (v[:, 0] - v[:, 0].min())
    o = np.argsort(key)
    P, D = thin(key[o], P[o].astype(np.float64), D[o].astype(np.float64))
    org = np.array([x0, 0.0, z0])
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P - org))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3.2, max_nn=28))
    n = np.asarray(pc.normals).copy()
    n[(n * D).sum(1) < 0] *= -1
    # raster points on gentle ground, in the overlap band and beyond it
    gz, gx = np.gradient(h)
    rr, qq = np.nonzero((~fine | (mask < 200)) & (near < 22))
    R = np.c_[a + qq + 0.5, h[rr, qq], c + rr + 0.5]
    rn = np.c_[-gx[rr, qq], np.ones(rr.size), -gz[rr, qq]]
    rn /= np.linalg.norm(rn, axis=1, keepdims=True)
    A, B = np.r_[P, R] - org, np.r_[n, rn]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(A))
    pc.normals = o3d.utility.Vector3dVector(B)
    size = float(np.ptp(A, axis=0).max())
    # the solver halves a cube: choose its size so that the finest cell is FINEST and not up to twice as fine
    depth = int(np.ceil(np.log2(size * 1.06 / FINEST)))
    scale = FINEST * 2 ** depth / size
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, scale=scale, linear_fit=True, n_threads=1)
    # scraps that float in unmeasured space
    lab, count, _ = mesh.cluster_connected_triangles()
    lab, count = np.asarray(lab), np.asarray(count)
    mesh.remove_triangles_by_mask(count[lab] < 0.02 * count.max())
    V = np.asarray(mesh.vertices)
    use = C.BLEND + C.CARE
    out = (V[:, 0] < -use) | (V[:, 0] > C.BLOCK + use) | (V[:, 2] < -use) | (V[:, 2] > C.BLOCK + use)
    mesh.remove_vertices_by_mask(out)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    dst = raw / "cliffs" / "mesh"
    dst.mkdir(exist_ok=True)
    tmp = dst / f".{i}_{k}.npz"
    inside = (P[:, 0] > x0 - use) & (P[:, 0] < x0 + C.BLOCK + use) & (P[:, 2] > z0 - use) & (P[:, 2] < z0 + C.BLOCK + use)
    with open(tmp, "wb") as f:
        np.savez(f, v=(np.asarray(mesh.vertices) + org).astype(np.float32), t=np.asarray(mesh.triangles).astype(np.int32),
                 n=np.asarray(mesh.vertex_normals).astype(np.float32), p=P[inside].astype(np.float32))
    os.replace(tmp, dst / f"{i}_{k}.npz")
    print(f"block {i}_{k}: {len(P)} points, depth {depth}, {len(mesh.triangles)} triangles, {time.time() - t:.0f} s", flush=True)


def blocks(raw, zone):
    with np.load(raw / "cliffs" / f"zone_{zone}.npz") as f:
        mask, w = f["mask"], f["window"]
    z, x = np.nonzero(mask)
    b = np.unique(np.c_[(x + w[0]) // C.BLOCK, (z + w[2]) // C.BLOCK], axis=0)
    return [(int(i), int(k)) for i, k in b]


def main():
    raw, zone = Path(sys.argv[1]).resolve(), sys.argv[2]
    if len(sys.argv) > 4:
        solve(raw, zone, int(sys.argv[3]), int(sys.argv[4]))
        return
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    todo = blocks(raw, zone)
    have = raw / "cliffs" / "mesh"
    todo = [q for q in todo if not (have / f"{q[0]}_{q[1]}.npz").exists()]
    print(len(todo), "blocks to solve", flush=True)
    # one process per block: a crash of the native solver costs one block, not the run
    run = {}
    failed = []
    while todo or run:
        while todo and len(run) < workers:
            q = todo.pop(0)
            env = {**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
            run[q] = subprocess.Popen([sys.executable, "-I", __file__, str(raw), zone, str(q[0]), str(q[1])], env=env)
        for q, p in list(run.items()):
            if p.poll() is not None:
                del run[q]
                if p.returncode:
                    failed.append(q)
        time.sleep(0.2)
    print("failed blocks:", failed, flush=True)


if __name__ == "__main__":
    main()
