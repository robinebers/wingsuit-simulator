"""Path traced ground truth in Blender Cycles for one tree mesh.

usage: blender -b -P cycles_ref.py -- mesh.npz out.npy az el sun_az sun_el ppm samples [persp_distance fov_deg]
mesh.npz holds P, T, RGB (linear albedo), K. Writes linear RGBA float32. Light: sun with irradiance pi, sky below.
"""
import math
import os
import sys
import tempfile
import bpy
import numpy as np

a = sys.argv[sys.argv.index('--') + 1:]
src, dst = a[0], a[1]
az, el, saz, sel, ppm = (float(x) for x in a[2:7])
spp = int(a[7])

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
d = np.load(src)
P, T, C, K = d['P'], d['T'], d['RGB'], d['K']
H = float(P[:, 1].max())

# tree space (x, y up, z) -> blender (x, -z, y)
Q = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1).astype(np.float32)
me = bpy.data.meshes.new('tree')
me.vertices.add(len(Q))
me.vertices.foreach_set('co', Q.ravel())
me.loops.add(len(T) * 3)
me.loops.foreach_set('vertex_index', T.ravel().astype(np.int32))
me.polygons.add(len(T))
me.polygons.foreach_set('loop_start', np.arange(0, len(T) * 3, 3, dtype=np.int32))
me.update(calc_edges=False)
col = me.attributes.new('RGB', 'FLOAT_COLOR', 'POINT')
col.data.foreach_set('color', np.concatenate([C, np.ones((len(C), 1), np.float32)], 1).ravel().astype(np.float32))
fo = me.attributes.new('FOL', 'FLOAT', 'POINT')
fo.data.foreach_set('value', ((K != 1) & (K != 3)).astype(np.float32))
ob = bpy.data.objects.new('tree', me)
sc.collection.objects.link(ob)

mat = bpy.data.materials.new('leaf')
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
at = nt.nodes.new('ShaderNodeAttribute')
at.attribute_name = 'RGB'
fa = nt.nodes.new('ShaderNodeAttribute')
fa.attribute_name = 'FOL'
df = nt.nodes.new('ShaderNodeBsdfDiffuse')
tr = nt.nodes.new('ShaderNodeBsdfTranslucent')
mx = nt.nodes.new('ShaderNodeMixShader')
ml = nt.nodes.new('ShaderNodeMath')
ml.operation = 'MULTIPLY'
ml.inputs[1].default_value = 0.30
ou = nt.nodes.new('ShaderNodeOutputMaterial')
nt.links.new(at.outputs['Color'], df.inputs['Color'])
nt.links.new(at.outputs['Color'], tr.inputs['Color'])
nt.links.new(fa.outputs['Fac'], ml.inputs[0])
nt.links.new(ml.outputs[0], mx.inputs[0])
nt.links.new(df.outputs[0], mx.inputs[1])
nt.links.new(tr.outputs[0], mx.inputs[2])
nt.links.new(mx.outputs[0], ou.inputs['Surface'])
me.materials.append(mat)

# sun: irradiance pi * (1, .93, .82) so that a white diffuse surface facing it has radiance about 1
sun = bpy.data.lights.new('sun', 'SUN')
sun.energy = math.pi
sun.color = (1.0, .93, .82)
sun.angle = math.radians(0.53)
so = bpy.data.objects.new('sun', sun)
sd = np.array([math.sin(math.radians(saz)) * math.cos(math.radians(sel)), math.sin(math.radians(sel)), math.cos(math.radians(saz)) * math.cos(math.radians(sel))])
import mathutils
sdb = mathutils.Vector((sd[0], -sd[2], sd[1]))
so.rotation_mode = 'QUATERNION'
so.rotation_quaternion = sdb.to_track_quat('Z', 'Y')
sc.collection.objects.link(so)

# sky: blue above, ground bounce below
w = bpy.data.worlds.new('w')
sc.world = w
w.use_nodes = True
wt = w.node_tree
wt.nodes.clear()
tc = wt.nodes.new('ShaderNodeTexCoord')
sx = wt.nodes.new('ShaderNodeSeparateXYZ')
mr = wt.nodes.new('ShaderNodeMapRange')
mr.inputs[1].default_value = -0.08
mr.inputs[2].default_value = 0.08
mix = wt.nodes.new('ShaderNodeMix')
mix.data_type = 'RGBA'
bgk = wt.nodes.new('ShaderNodeBackground')
wo = wt.nodes.new('ShaderNodeOutputWorld')
wt.links.new(tc.outputs['Generated'], sx.inputs[0])
wt.links.new(sx.outputs['Z'], mr.inputs[0])
wt.links.new(mr.outputs[0], mix.inputs[0])
ca = [i for i in mix.inputs if i.type == 'RGBA']
ca[0].default_value = (.16 * .20, .17 * .20, .10 * .20, 1)
ca[1].default_value = (.42 * .20, .60 * .20, .95 * .20, 1)
wt.links.new([o for o in mix.outputs if o.type == 'RGBA'][0], bgk.inputs[0])
wt.links.new(bgk.outputs[0], wo.inputs[0])

cam = bpy.data.cameras.new('c')
co = bpy.data.objects.new('c', cam)
sc.collection.objects.link(co)
sc.camera = co
A, E = math.radians(az), math.radians(el)
f = np.array([math.sin(A) * math.cos(E), math.sin(E), math.cos(A) * math.cos(E)])
r = np.array([math.cos(A), 0, -math.sin(A)])
u = np.cross(f, r)
c = np.array([0, H * 0.5, 0])
q = P - c
if len(a) > 8:
    dist, fov = float(a[8]), float(a[9])
    cam.type = 'PERSP'
    cam.angle = math.radians(fov)
    pos = c + f * dist
    sc.render.resolution_x, sc.render.resolution_y = 900, 900
else:
    hx = float(np.abs(q @ r).max()) * 1.04
    hy = float(np.abs(q @ u).max()) * 1.03
    cam.type = 'ORTHO'
    W, Hh = int(2 * hx * ppm), int(2 * hy * ppm)
    cam.ortho_scale = 2 * max(hx, hy)
    sc.render.resolution_x, sc.render.resolution_y = W, Hh
    pos = c + f * 80
cam.clip_end = 500


def b(v):
    return (v[0], -v[2], v[1])


m = mathutils.Matrix((b(r), b(u), b(f))).transposed()
co.matrix_world = mathutils.Matrix.Translation(b(pos)) @ m.to_4x4()

sc.render.engine = 'CYCLES'
cy = bpy.context.preferences.addons['cycles'].preferences
cy.compute_device_type = 'METAL'
cy.get_devices()
for dv in cy.devices:
    dv.use = dv.type == 'METAL'
sc.cycles.device = 'GPU'
sc.cycles.samples = spp
sc.cycles.use_denoising = False
sc.cycles.max_bounces = 6
sc.cycles.diffuse_bounces = 5
sc.cycles.transmission_bounces = 5
sc.render.film_transparent = True
sc.view_settings.view_transform = 'Raw' if 'Raw' in [v.name for v in type(sc.view_settings).bl_rna.properties['view_transform'].enum_items] else 'Standard'
tmp = os.path.join(tempfile.mkdtemp(), 'o.exr')
im = sc.render.image_settings
if hasattr(im, 'media_type'):
    im.media_type = 'IMAGE'
im.file_format = 'OPEN_EXR'
im.color_depth = '32'
im.color_mode = 'RGBA'
sc.render.filepath = tmp
bpy.ops.render.render(write_still=True)
img = bpy.data.images.load(tmp)
px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
img.pixels.foreach_get(px)
px = px.reshape(img.size[1], img.size[0], 4)[::-1]
np.save(dst, px)
print('REF', dst, px.shape, 'mean', px[..., :3].sum((0, 1)) / max(1e-6, px[..., 3].sum()))
