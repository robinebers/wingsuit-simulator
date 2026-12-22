"""Blender: quick pictures of a packed model, optionally in a frame of one of its clips.

blender -b --factory-startup -P view_mesh.py -- <mesh.npz> <out.png> [--lod 0] [--clip walk:0,8,16] [--views side,front,quarter,back]
        [--tint r,g,b;r,g,b;...] [--size 700x700] [--shade workbench|cycles]
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

a = sys.argv[sys.argv.index('--') + 1:]
opt = dict(lod='0', clip='', views='side,front,quarter,back', tint='', size='700x700', shade='workbench', zoom='1', at='')
for i in range(2, len(a), 2): opt[a[i][2:]] = a[i + 1]
d = np.load(a[0]); L = opt['lod']
p, n, c, m, f = (d[k + L].astype(float) for k in 'pncmf')
f = f.astype(int); coat = m[:, 1] == 8
rgb = c[:, :3].copy(); rgb[~coat] = rgb[~coat] ** 2
if coat.any():                                               # stand-in for the coat shader: white where the mask is, else red
    k = c[coat]; rgb[coat] = np.where(k[:, 1:2] > 0.5, [0.05, 0.04, 0.035], np.where(k[:, :1] > 0.5, [0.7, 0.66, 0.6], np.where(k[:, 2:3] > 0.5, [0.45, 0.2, 0.08], [0.33, 0.12, 0.05])))
tint = np.ones((5, 3))
for i, t in enumerate(x for x in opt['tint'].split(';') if x): tint[i + 1] = [float(v) for v in t.split(',')]
rgb *= tint[m[:, 0].astype(int)]
rgb *= c[:, 3:4]


def rot(q, v): return v + 2 * np.cross(q[:, :3], np.cross(q[:, :3], v) + q[:, 3:] * v)


def posed(frame):
    j, w = d['j' + L].astype(int), d['w' + L]; q, t = d['q'][frame], d['t'][frame]; out = np.zeros_like(p)
    for k in range(4): out += w[:, k:k + 1] * (rot(q[j[:, k]], p) + t[j[:, k]])
    return out


shapes = [p]
if opt['clip']:
    name, fr = opt['clip'].split(':'); info = json.loads(str(d['clips']))[name]
    shapes = [posed(info['start'] + min(int(x), info['frames'] - 1)) for x in fr.split(',')]
W, H = map(int, opt['size'].split('x')); views = opt['views'].split(','); tiles = []
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.film_transparent = False
world = bpy.data.worlds.new('w'); sc.world = world; world.color = (0.32, 0.36, 0.42)
if opt['shade'] == 'cycles':
    sc.render.engine = 'CYCLES'; sc.cycles.samples = 24; sc.cycles.use_denoising = True
    world.use_nodes = True; world.node_tree.nodes['Background'].inputs[0].default_value = (0.45, 0.6, 0.85, 1); world.node_tree.nodes['Background'].inputs[1].default_value = 0.8
    s = bpy.data.lights.new('sun', 'SUN'); s.energy = 4.0; s.angle = 0.01; so = bpy.data.objects.new('sun', s); so.rotation_euler = (math.radians(50), 0, math.radians(35)); sc.collection.objects.link(so)
else:
    sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sh.color_type = 'VERTEX'; sh.light = 'STUDIO'; sh.show_cavity = True; sh.show_specular_highlight = False
    sh.background_type = 'VIEWPORT'; sh.background_color = (0.42, 0.45, 0.48); sc.display.render_aa = '8'
sc.view_settings.view_transform = 'Standard'
cam = bpy.data.cameras.new('cam'); co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co); sc.camera = co; cam.angle = math.radians(24)
mat = bpy.data.materials.new('m'); mat.use_nodes = True
nt = mat.node_tree; at = nt.nodes.new('ShaderNodeVertexColor'); at.layer_name = 'Col'; b = nt.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = 0.75
nt.links.new(at.outputs['Color'], b.inputs['Base Color'])
g2b = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1)
all_ = np.concatenate(shapes); lo, hi = all_.min(0), all_.max(0); mid = (lo + hi) / 2; rad = np.linalg.norm(hi - lo) / 2 / float(opt['zoom'])
if opt['at']: mid = np.array([float(v) for v in opt['at'].split(',')])
DIR = dict(side=(1, 0.05, 0), left=(-1, 0.05, 0), front=(0, 0.05, -1), quarter=(0.75, 0.35, -0.75), back=(0, 0.05, 1), rear=(-0.75, 0.4, 0.75), top=(0.001, 1, 0.01), below=(0.5, -0.7, -0.5))
for si, s in enumerate(shapes):
    me = bpy.data.meshes.new('m'); me.from_pydata(g2b(s).tolist(), [], f.tolist()); me.update()
    ca = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.c_[np.clip(rgb, 0, 1), np.ones(len(p))].ravel())
    me.materials.append(mat)
    for q in me.polygons: q.use_smooth = True
    ob = bpy.data.objects.new('m', me); sc.collection.objects.link(ob)
    if opt['shade'] == 'cycles' and si == 0:
        bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, lo[1])); bpy.context.object.data.materials.append(bpy.data.materials.new('g'))
        bpy.context.object.data.materials[0].diffuse_color = (0.1, 0.16, 0.05, 1)
    for v in views:
        q = np.array(DIR[v], float); q /= np.linalg.norm(q); pos = mid + q * rad / math.sin(math.radians(12))
        A, B = Vector(g2b(pos[None])[0]), Vector(g2b(mid[None])[0]); co.location = A; co.rotation_euler = (B - A).to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = f'{a[1]}.{len(tiles)}.png'; bpy.ops.render.render(write_still=True); tiles.append(sc.render.filepath)
    bpy.data.objects.remove(ob)
# Contact sheet with Blender's own image buffers.
cols = len(views); rows = len(shapes); sheet = np.zeros((rows * H, cols * W, 4), np.float32)
import os
for i, t in enumerate(tiles):
    im = bpy.data.images.load(t); px = np.empty(W * H * 4, np.float32); im.pixels.foreach_get(px); r, k = divmod(i, cols)
    sheet[(rows - 1 - r) * H:(rows - r) * H, k * W:(k + 1) * W] = px.reshape(H, W, 4); os.remove(t)
im = bpy.data.images.new('s', cols * W, rows * H); im.pixels.foreach_set(sheet.ravel()); im.filepath_raw = a[1]; im.file_format = 'PNG'; im.save()
print('VIEW', a[1], cols * W, rows * H)
