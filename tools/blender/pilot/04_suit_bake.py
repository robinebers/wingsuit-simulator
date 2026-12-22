"""Bake the suit textures and the suit game mesh. python -I 04_suit_bake.py <work_dir> [size]
Writes suit_mesh.npz (low mesh, UVs, morph offsets) and suit_{col,nra}.npy float layers."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numba import njit, prange
from scipy.ndimage import map_coordinates, gaussian_filter
import rig, suit, uvs, cloth, links
import patch as pt
from patch import nrm, sstep, BLACK, ORANGE, WHITE, GREY
from suit import NZ, NK, NX, NU, CX, CU, RING, NOSE

w = sys.argv[1]; SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
t0 = time.time(); N = np.load(w + '/neutral.npz'); k = int(N['k'])
pat = {q[2:]: N[q] for q in N.files if q.startswith('g_')}


@njit(cache=True)
def raster(uv, f, H, W, tri, bar, grow):
    """Triangle id and barycentrics per texel, slightly grown so seams get filled."""
    for t in range(len(f)):
        a, b, c = uv[f[t, 0]], uv[f[t, 1]], uv[f[t, 2]]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-9: continue
        x0 = max(0, int(min(a[0], b[0], c[0]) - grow)); x1 = min(W - 1, int(max(a[0], b[0], c[0]) + grow) + 1)
        y0 = max(0, int(min(a[1], b[1], c[1]) - grow)); y1 = min(H - 1, int(max(a[1], b[1], c[1]) + grow) + 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + .5, y + .5
                v = ((px - a[0]) * (c[1] - a[1]) - (py - a[1]) * (c[0] - a[0])) / d
                q = ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / d
                u = 1 - v - q; m = min(u, v, q)
                if m >= -1e-6: tri[y, x] = t; bar[y, x, 0] = u; bar[y, x, 1] = v; bar[y, x, 2] = q
                elif tri[y, x] < 0 and grow > 0:
                    tri[y, x] = t; bar[y, x, 0] = u; bar[y, x, 1] = v; bar[y, x, 2] = q


# ---- low mesh: both skins, vertices shared inside a skin
U = {s: uvs.flatten(pat, s) for s in 'TB'}; UV, ppm = uvs.pack(U, SIZE)
I1, n1 = suit.index_maps(1); V = N['v1']
sheet_v, sheet_uv, gid, rc, offs, faces, fsheet = [], [], [], [], {}, [], []
o = 0
for s in 'TB':
    Is, ns = uvs.sheet_ids(s); g_ = np.zeros(ns, int); u_ = np.zeros((ns, 2)); r_ = np.zeros((ns, 3))
    for gi, g in enumerate(uvs.SHEETS[s]):
        i = Is[g]; g_[i.ravel()] = I1[g].ravel(); u_[i.ravel()] = UV[g].reshape(-1, 2)
        rr, cc = np.indices(i.shape); r_[i.ravel()] = np.stack([np.full(i.size, gi), rr.ravel(), cc.ravel()], 1)
        offs[g] = i + o
    sheet_uv.append(u_); gid.append(g_); rc.append(r_); o += ns
gid = np.concatenate(gid); uvp = np.concatenate(sheet_uv); vlow = V[gid]; ntop = uvs.sheet_ids('T')[1]
hi = {g: N['v'][i] for g, i in suit.index_maps(k)[0].items()}
fpar = []
GN = ['BT', 'RT', 'LT', 'BB', 'RB', 'LB']
for g in GN:
    i = offs[g]; P = V[I1[g]]; H_ = hi[g]
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    mid = H_[k // 2::k, k // 2::k]
    e1 = np.linalg.norm((P[:-1, :-1] + P[1:, 1:]) / 2 - mid, axis=-1); e2 = np.linalg.norm((P[:-1, 1:] + P[1:, :-1]) / 2 - mid, axis=-1)
    q1 = e1 <= e2                                                    # better diagonal
    t1 = np.where(q1[..., None], np.stack([a, b, c], -1), np.stack([a, b, d], -1)); t2 = np.where(q1[..., None], np.stack([a, c, d], -1), np.stack([b, c, d], -1))
    flip = (g[1] == 'B') ^ (g[0] == 'L')
    f = np.stack([t1, t2], 2).reshape(-1, 3); f = f if flip else f[:, ::-1]
    faces.append(f); fsheet.append(np.full(len(f), GN.index(g)))
faces = np.concatenate(faces); fsheet = np.concatenate(fsheet)
# outward check
q = vlow[faces]; fn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
print('up-facing share of top skin', (fn[fsheet < 3][:, 1] > 0).mean().round(3), 'bottom', (fn[fsheet >= 3][:, 1] < 0).mean().round(3))


nb, ab = links.build(offs, uvp, ntop); nlow, tl = links.frames(vlow, nb, ab); wsgn = -ab[:, 2]
q = vlow[faces]; fn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
print('normals agree with faces', ((fn * nlow[faces[:, 0]]).sum(1) > 0).mean().round(4))
print(f'mesh {len(vlow)} verts {len(faces)} tris, {time.time() - t0:.1f} s')

# ---- texel lookup
tri = np.full((SIZE, SIZE), -1, np.int32); bar = np.zeros((SIZE, SIZE, 3), np.float32)
raster(uvp, faces, SIZE, SIZE, tri, bar, 7.0)
m = tri >= 0; tf = faces[tri[m]]; bb = bar[m]; sheet = fsheet[tri[m]]
rcv = np.concatenate(rc)
# grid coordinates per texel: read them from the triangle's own grid (seam vertices belong to several grids)
RC = np.zeros((len(vlow), 6, 2), np.float32); RC[:] = np.nan
for gi, g in enumerate(GN):
    rr, cc = np.indices(offs[g].shape); RC[offs[g].ravel(), gi] = np.stack([rr.ravel(), cc.ravel()], 1)
par = np.einsum('nij,ni->nj', RC[tf, sheet[:, None]], bb)
print(f'raster {m.mean():.2f} of atlas used, {time.time() - t0:.1f} s')
# high surface normals at the solve resolution, cubic interpolation
sg = suit.index_maps(k)[0]; Fh, _ = suit.faces(sg); X = N['v']; q = X[Fh]; fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); vn = np.zeros_like(X)
for j in range(4): np.add.at(vn, Fh[:, j], fn)
vn = nrm(vn); Nh = np.zeros((len(tf), 3), np.float32)
for gi, g in enumerate(GN):
    s_ = sheet == gi; c = np.stack([par[s_, 0] * k, par[s_, 1] * k]); A = vn[sg[g]]
    Nh[s_] = np.stack([map_coordinates(A[..., j], c, order=3, mode='nearest') for j in range(3)], -1)
Nh = nrm(Nh); Ni = np.einsum('nij,ni->nj', nlow[tf], bb).astype(np.float32); Ti = np.einsum('nij,ni->nj', tl[tf], bb).astype(np.float32); ws = wsgn[tf[:, 0]]
np.savez(w + '/suit_lookup.npz', m=np.packbits(m), par=par.astype(np.float32), sheet=sheet.astype(np.uint8), Nh=Nh, Ni=Ni, Ti=Ti, ws=ws.astype(np.float32), size=SIZE, ppm=ppm,
         **{'uv_' + g: UV[g] for g in GN})
np.savez(w + '/suit_mesh.npz', v=vlow, n=nlow, t=np.concatenate([tl, wsgn[:, None]], 1), uv=uvp / SIZE, f=faces, sheet=fsheet, gid=gid, rc=rcv, ntop=ntop, nb=nb, ab=ab, **{'id_' + g: offs[g] for g in GN})
print(f'saved lookup, {time.time() - t0:.1f} s')
