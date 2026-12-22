"""Blender: fast clay previews of numpy meshes given in the game frame.

blender -b -P view.py -- job.json
job = {"out": "x.png", "engine": "wb"|"eevee", "cell": [w,h], "cols": n,
       "meshes": [{"npz": path, "v": "v", "f": "f", "color": [r,g,b], "smooth": true}],
       "views": [{"pos":[..], "look":[..], "scale": ortho_scale | "fov": deg}]}
"""
import bpy, sys, json, os
import numpy as np
from mathutils import Vector
job = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
G = lambda p: (p[0], -p[2], p[1])


def mesh(name, v, f, color, smooth=True):
    me = bpy.data.meshes.new(name)
    v = np.asarray(v, np.float32); f = np.asarray(f, np.int32)
    me.vertices.add(len(v)); me.vertices.foreach_set('co', np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).ravel())
    k = f.shape[1]
    me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, k))
    me.update(calc_edges=True); me.validate()
    me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), smooth))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); ob.color = (*color, 1)
    return ob


for i, m in enumerate(job['meshes']):
    d = np.load(m['npz']); v = d[m.get('v', 'v')]; f = d[m.get('f', 'f')]
    if 'sel' in m: f = f[d[m['sel']]]
    mesh(f'm{i}', v, f, m.get('color', [.7, .7, .7]), m.get('smooth', True))
sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading
sh.light = job.get('light', 'STUDIO'); sh.color_type = 'OBJECT'; sh.show_cavity = job.get('cavity', True)
sh.cavity_type = 'BOTH'; sh.show_shadows = job.get('shadow', False)
if 'matcap' in job:
    sh.light = 'MATCAP'; sh.studio_light = job['matcap']
sc.display.render_aa = '8'
sc.view_settings.view_transform = 'Standard'
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam
w, h = job.get('cell', [640, 640]); sc.render.resolution_x, sc.render.resolution_y = w, h
sc.world = bpy.data.worlds.new('w'); sc.world.color = (.18, .2, .23)
base = os.path.splitext(job['out'])[0]; tiles = []
for i, vw in enumerate(job['views']):
    p, l = Vector(G(vw['pos'])), Vector(G(vw['look']))
    cam.location = p
    d = (l - p).normalized()
    up = 'Y'
    q = d.to_track_quat('-Z', 'Y')
    if 'up' in vw:
        u = Vector(G(vw['up'])); z = -d; x = u.cross(z).normalized(); y = z.cross(x)
        from mathutils import Matrix
        q = Matrix((x, y, z)).transposed().to_quaternion()
    cam.rotation_euler = q.to_euler()
    if 'fov' in vw:
        cam.data.type = 'PERSP'; cam.data.angle = np.radians(vw['fov'])
    else:
        cam.data.type = 'ORTHO'; cam.data.ortho_scale = vw['scale']
    cam.data.clip_start = 0.01
    sc.render.filepath = f'{base}__{i}.png'; bpy.ops.render.render(write_still=True); tiles.append(sc.render.filepath)
cols = job.get('cols', 3); rows = (len(tiles) + cols - 1) // cols
W = np.zeros((rows * h, cols * w, 4), np.float32); W[..., 3] = 1
for i, t in enumerate(tiles):
    im = bpy.data.images.load(t); im.colorspace_settings.name = 'Non-Color'
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)
    r, c = i // cols, i % cols
    y0 = (rows - 1 - r) * h; W[y0:y0 + h, c * w:(c + 1) * w] = a; os.remove(t)
im = bpy.data.images.new('s', cols * w, rows * h); im.colorspace_settings.name = 'Non-Color'
im.pixels.foreach_set(W.ravel()); im.filepath_raw = job['out']; im.file_format = 'PNG'; im.save()
print('saved', job['out'])
