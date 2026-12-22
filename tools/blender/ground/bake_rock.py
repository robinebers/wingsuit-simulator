"""Turns one scanned rock into an octahedral impostor-free asset: closed LOD meshes plus maps that are looked up by
direction from the rock's centre, so every LOD shares the same texture and nothing needs UVs.

    blender -b --factory-startup -P bake_rock.py -- scan.gltf object_name out.npz [size=1024] [t0,t1,t2,t3]

out.npz (engine axes: x right, y up, z towards the viewer; positions scaled so that the largest half extent is 1):
  dims           full size of the scan in metres
  v0..v3, f0..f3 LOD vertices (float) and triangles
  normal         object-space normal, float16 HxWx3
  albedo         linear albedo, float16 HxWx3
  ao, rough      float16 HxW
  star           share of directions whose surface is hit only once (1 = perfect for this mapping)
"""
import sys
import time
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

a = sys.argv[sys.argv.index('--') + 1:]
path, name, out = a[:3]
SIZE = int(a[3]) if len(a) > 3 else 1024
TRIS = [int(t) for t in a[4].split(',')] if len(a) > 4 else [1800, 280, 64, 20]
GUTTER = 8
t0 = time.time()

bpy.ops.wm.read_factory_settings(use_empty=True)
if path.endswith('.blend'):
    bpy.ops.wm.open_mainfile(filepath=path)
else:
    bpy.ops.import_scene.gltf(filepath=path)
ob = next(o for o in bpy.context.scene.objects if o.type == 'MESH' and o.name == name)


def image_of(socket):
    """Follows links back to the first image texture."""
    todo, seen = [l.from_node for l in socket.links], set()
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.type == 'TEX_IMAGE' and n.image:
            return n.image
        todo += [l.from_node for i in n.inputs for l in i.links]
    return None


def pixels(img):
    if img is None:
        return None
    w, h = img.size
    p = np.empty(w * h * 4, 'f4')
    img.pixels.foreach_get(p)
    return p.reshape(h, w, 4)


mat = ob.data.materials[0]
bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
base = pixels(image_of(bsdf.inputs['Base Color']))
nmap = pixels(image_of(bsdf.inputs['Normal']))
arm = pixels(image_of(bsdf.inputs['Roughness']))
# Blender hands out sRGB images as stored; make the albedo linear.
base = np.where(base <= 0.04045, base / 12.92, ((np.clip(base, 0, 1) + 0.055) / 1.055) ** 2.4)

me = ob.data
bm = bmesh.new()
bm.from_mesh(me)
bm.transform(ob.matrix_world)
bmesh.ops.triangulate(bm, faces=bm.faces)
bm.to_mesh(me)
bm.free()
nv, nt = len(me.vertices), len(me.polygons)
V = np.empty(nv * 3, 'f4'); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
F = np.empty(nt * 3, 'i4'); me.loops.foreach_get('vertex_index', F); F = F.reshape(-1, 3)
UV = np.empty(nt * 6, 'f4'); me.uv_layers.active.data.foreach_get('uv', UV); UV = UV.reshape(-1, 3, 2)
N = np.empty(nt * 9, 'f4'); me.corner_normals.foreach_get('vector', N); N = N.reshape(-1, 3, 3)

lo, hi = V.min(0), V.max(0)
dims = hi - lo
# Centre: between the box centre and the area-weighted surface mean, which keeps wedge shapes star-like.
tri = V[F]
area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
c = 0.5 * (lo + hi) * 0.5 + 0.5 * (tri.mean(1) * area[:, None]).sum(0) / area.sum()
R = float(np.linalg.norm(V - c, axis=1).max())
unit = float(np.abs(V - c).max())

# --- closed mesh for the LODs --------------------------------------------------------------------------------------------
closed = me.copy()
co = bpy.data.objects.new('closed', closed)
bpy.context.scene.collection.objects.link(co)
bpy.context.view_layer.objects.active = co
for o in bpy.context.scene.objects:
    o.select_set(o is co)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles(threshold=max(dims) * 1e-5)
bpy.ops.mesh.fill_holes(sides=0)
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.object.mode_set(mode='OBJECT')
m = co.modifiers.new('r', 'REMESH'); m.mode = 'VOXEL'; m.voxel_size = float(max(dims)) / 110; m.adaptivity = 0
bpy.ops.object.modifier_apply(modifier='r')
# Keep the largest piece only.
bm = bmesh.new(); bm.from_mesh(co.data)
seen, best = set(), []
for v in bm.verts:
    if v in seen:
        continue
    stack, part = [v], []
    seen.add(v)
    while stack:
        q = stack.pop(); part.append(q)
        for e in q.link_edges:
            w = e.other_vert(q)
            if w not in seen:
                seen.add(w); stack.append(w)
    if len(part) > len(best):
        best = part
keep = set(best)
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v not in keep], context='VERTS')
bm.to_mesh(co.data); bm.free()

lods = {}
for k, target in enumerate(TRIS):
    d = co.copy(); d.data = co.data.copy()
    bpy.context.scene.collection.objects.link(d)
    bpy.context.view_layer.objects.active = d
    for o in bpy.context.scene.objects:
        o.select_set(o is d)
    n0 = sum(len(p.vertices) - 2 for p in d.data.polygons)
    m = d.modifiers.new('d', 'DECIMATE'); m.ratio = target / n0; m.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier='d')
    if target <= 100:
        # Coarse hulls lose volume; push the vertices out so that the silhouette keeps its area.
        dm = d.data; p = np.array([v.co for v in dm.vertices]); p = c + (p - c) * (1.06 if target <= 30 else 1.03)
        dm.vertices.foreach_set('co', p.astype('f4').ravel())
    dm = d.data
    p = np.empty(len(dm.vertices) * 3, 'f4'); dm.vertices.foreach_get('co', p); p = (p.reshape(-1, 3) - c) / unit
    f = np.array([q.vertices[:] for q in dm.polygons if len(q.vertices) == 3], 'i4')
    lods[f'v{k}'] = p[:, [0, 2, 1]] * np.array([1, 1, -1], 'f4')
    lods[f'f{k}'] = f

# --- rays from outside towards the centre, one per octahedral texel -----------------------------------------------------------
bvh = BVHTree.FromPolygons([Vector(v) for v in V], F.tolist(), all_triangles=True)
cap = BVHTree.FromObject(co, bpy.context.evaluated_depsgraph_get())
i = (np.arange(SIZE) + 0.5 - GUTTER) / (SIZE - 2 * GUTTER) * 2 - 1
ex, ey = np.meshgrid(i, i)
# Mirror the gutter across the edges of the octahedron so that filtering never sees the outside.
fx, fy = np.abs(ex) > 1, np.abs(ey) > 1
ux, uy = np.where(fx, np.sign(ex) * 2 - ex, ex), np.where(fx, -ey, ey)
uy2 = np.where(fy, np.sign(uy) * 2 - uy, uy); ux = np.where(fy, -ux, ux); uy = uy2
z = 1 - np.abs(ux) - np.abs(uy)
t = np.maximum(-z, 0)
d = np.stack([ux - np.sign(ux) * t, uy - np.sign(uy) * t, z], -1)
d /= np.linalg.norm(d, axis=-1, keepdims=True)
# Octahedral axes are engine axes (x, y up, z); rays need Blender axes (x, -z, y).
D = np.stack([d[..., 0], -d[..., 2], d[..., 1]], -1).reshape(-1, 3)
hit = np.full(len(D), -1, 'i4')
pos = np.zeros((len(D), 3), 'f4')
O = c + D * R * 1.5
multi = 0
cv = Vector(c)
for k in range(len(D)):
    o, q = O[k], D[k]
    r = bvh.ray_cast((o[0], o[1], o[2]), (-q[0], -q[1], -q[2]), R * 1.6)
    if r[0] is None:
        continue
    hit[k] = r[2]; pos[k] = r[0]
    if k % 97 == 0:
        s = bvh.ray_cast(cv, (q[0], q[1], q[2]), R * 1.6)
        if s[0] is not None and (s[0] - r[0]).length > 0.03 * R:
            multi += 1
ok = hit >= 0
h = hit[ok]; P = pos[ok]
A, B, C = V[F[h, 0]], V[F[h, 1]], V[F[h, 2]]
e1, e2, e3 = B - A, C - A, P - A
d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
d31, d32 = (e3 * e1).sum(1), (e3 * e2).sum(1)
den = np.maximum(d11 * d22 - d12 * d12, 1e-20)
wb = np.clip((d22 * d31 - d12 * d32) / den, 0, 1)
wc = np.clip((d11 * d32 - d12 * d31) / den, 0, 1)
W = np.stack([1 - wb - wc, wb, wc], 1)
uv = (UV[h] * W[..., None]).sum(1)
nrm = (N[h] * W[..., None]).sum(1)
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
du1, du2 = UV[h, 1] - UV[h, 0], UV[h, 2] - UV[h, 0]
det = du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0]
det = np.where(np.abs(det) < 1e-14, 1e-14, det)
T = (e1 * du2[:, 1:2] - e2 * du1[:, 1:2]) / det[:, None]
T -= nrm * (T * nrm).sum(1, keepdims=True)
T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
Bt = np.cross(nrm, T) * np.sign(det)[:, None]


def sample(img, uv):
    H, Wd = img.shape[:2]
    x, y = uv[:, 0] % 1 * Wd - 0.5, uv[:, 1] % 1 * H - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    g = lambda j, i: img[j % H, i % Wd]
    return (g(y0, x0) * (1 - fx) + g(y0, x0 + 1) * fx) * (1 - fy) + (g(y0 + 1, x0) * (1 - fx) + g(y0 + 1, x0 + 1) * fx) * fy


if nmap is not None:
    tn = sample(nmap, uv)[:, :3] * 2 - 1
    nrm = T * tn[:, :1] + Bt * tn[:, 1:2] + nrm * np.maximum(tn[:, 2:3], 0.05)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
nn = np.zeros((len(D), 3), 'f4'); alb = np.zeros((len(D), 3), 'f4'); ao = np.ones(len(D), 'f4'); ro = np.full(len(D), 0.8, 'f4')
nn[ok] = nrm
alb[ok] = sample(base, uv)[:, :3]
if arm is not None:
    s = sample(arm, uv); ao[ok] = s[:, 0]; ro[ok] = s[:, 1]
# Open undersides: geometric normal of the closed mesh and the mean colour.
mean = alb[ok].mean(0)
for k in np.nonzero(~ok)[0]:
    r = cap.ray_cast(tuple(O[k]), tuple(-D[k]), R * 1.6)
    nn[k] = r[1] if r[0] is not None else D[k]
    alb[k] = mean; ao[k] = 0.6
nn = nn[:, [0, 2, 1]] * np.array([1, 1, -1], 'f4')
sh = (SIZE, SIZE)
np.savez_compressed(out, dims=dims[[0, 2, 1]], unit=unit, normal=nn.reshape(*sh, 3).astype('f2'), albedo=alb.reshape(*sh, 3).astype('f2'),
                    ao=ao.reshape(sh).astype('f2'), rough=ro.reshape(sh).astype('f2'), star=1 - multi / (len(D) / 97), **lods)
print(f'ROCK {name} dims {np.round(dims, 2)} star {1 - multi / (len(D) / 97):.3f} missing {1 - ok.mean():.3f} '
      f'tris {[len(lods[f"f{k}"]) for k in range(len(TRIS))]} albedo {np.round(mean, 3)} {time.time() - t0:.0f}s')
