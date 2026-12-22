"""Blender/Cycles look development: renders numpy meshes (game frame) with real materials under sun, sky and snow bounce.

blender -b -P look.py -- job.json
job = {"out", "cell":[w,h], "cols", "spp", "sun":[azimuth_deg, elevation_deg] (root frame: 0 = -Z, 90 = +X),
       "meshes":[{"npz","v","f","uv"?,"mat":{...}}], "views":[{"pos","look","fov","up"?}]}
mat: {"color":[r,g,b] linear, "rough", "metal", "sheen", "coat", "map":{"color","normal","orm"}, "nscale", "weave":bool}
"""
import bpy, sys, json, os
import numpy as np
from mathutils import Vector, Matrix
job = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
G = lambda p: Vector((p[0], -p[2], p[1]))
pr = bpy.context.preferences.addons['cycles'].preferences
pr.compute_device_type = 'METAL'; pr.get_devices()
for d in pr.devices: d.use = d.type == 'METAL'
sc.render.engine = 'CYCLES'; sc.cycles.device = 'GPU'; sc.cycles.samples = job.get('spp', 64)
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception: pass
sc.cycles.max_bounces = 6; sc.cycles.use_adaptive_sampling = True
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = job.get('look', 'AgX - Medium High Contrast')
sc.view_settings.exposure = job.get('exposure', 0.0)
_img = {}


def image(path, color):
    if path not in _img:
        im = bpy.data.images.load(path); im.colorspace_settings.name = 'sRGB' if color else 'Non-Color'; _img[path] = im
    return _img[path]


def material(name, m):
    mt = bpy.data.materials.new(name); mt.use_nodes = True
    nt = mt.node_tree; N, L = nt.nodes, nt.links
    b = next(n for n in N if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*m.get('color', [.5, .5, .5]), 1)
    b.inputs['Roughness'].default_value = m.get('rough', .5); b.inputs['Metallic'].default_value = m.get('metal', 0)
    b.inputs['Sheen Weight'].default_value = m.get('sheen', 0); b.inputs['Sheen Roughness'].default_value = .35
    b.inputs['Coat Weight'].default_value = m.get('coat', 0); b.inputs['Coat Roughness'].default_value = m.get('coat_rough', .03)
    b.inputs['Transmission Weight'].default_value = m.get('trans', 0)
    b.inputs['IOR'].default_value = m.get('ior', 1.5)
    if m.get('thin'):   # cloth lets some light through
        tr = N.new('ShaderNodeBsdfTranslucent'); mx = N.new('ShaderNodeMixShader'); mx.inputs[0].default_value = m['thin']
        out = next(n for n in N if n.type == 'OUTPUT_MATERIAL')
        L.new(b.outputs[0], mx.inputs[1]); L.new(tr.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs['Surface'])
        tr.inputs[0].default_value = (*m.get('color', [.5, .5, .5]), 1)
    nrm = None
    mp = m.get('map', {})
    if mp:
        def tex(p, c):
            t = N.new('ShaderNodeTexImage'); t.image = image(p, c); t.interpolation = 'Cubic'; return t
        if 'color' in mp:
            t = tex(mp['color'], True); L.new(t.outputs[0], b.inputs['Base Color'])
            if m.get('thin'): L.new(t.outputs[0], tr.inputs[0])
        if 'orm' in mp:
            t = tex(mp['orm'], False); s = N.new('ShaderNodeSeparateColor'); L.new(t.outputs[0], s.inputs[0])
            L.new(s.outputs[1], b.inputs['Roughness']); L.new(s.outputs[2], b.inputs['Metallic'])
        if 'normal' in mp:
            t = tex(mp['normal'], False); nn = N.new('ShaderNodeNormalMap'); nn.inputs[0].default_value = m.get('nscale', 1.0)
            L.new(t.outputs[0], nn.inputs['Color']); nrm = nn
    if m.get('weave'):   # procedural ripstop as bump
        tc = N.new('ShaderNodeUVMap'); mpn = N.new('ShaderNodeMapping'); s = m['weave']
        mpn.inputs['Scale'].default_value = (s, s, s); L.new(tc.outputs[0], mpn.inputs[0])
        br = N.new('ShaderNodeTexBrick'); L.new(mpn.outputs[0], br.inputs[0])
        br.offset = 0; br.inputs['Scale'].default_value = 1; br.inputs['Mortar Size'].default_value = .06
        br.inputs['Brick Width'].default_value = 1; br.inputs['Row Height'].default_value = 1
        bp = N.new('ShaderNodeBump'); bp.inputs['Distance'].default_value = .00012; bp.inputs['Strength'].default_value = .5
        L.new(br.outputs['Fac'], bp.inputs['Height'])
        if nrm: L.new(nrm.outputs[0], bp.inputs['Normal'])
        nrm = bp
    if nrm: L.new(nrm.outputs[0], b.inputs['Normal'])
    return mt


def mesh(name, d, m):
    v = np.asarray(d[m.get('v', 'v')], np.float32); f = np.asarray(d[m.get('f', 'f')], np.int32)
    if 'sel' in m: f = f[d[m['sel']].astype(bool)]
    me = bpy.data.meshes.new(name); k = f.shape[1]
    me.vertices.add(len(v)); me.vertices.foreach_set('co', np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).ravel())
    me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, k))
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), m.get('smooth', True)))
    if 'uv' in m:
        uv = np.asarray(d[m['uv']], np.float32)
        uv = uv[f.ravel()] if len(uv) == len(v) else uv.reshape(-1, 2)
        l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', uv.ravel())
    if 'n' in m:
        n = np.asarray(d[m['n']], np.float32); n = np.stack([n[:, 0], -n[:, 2], n[:, 1]], 1)
        me.normals_split_custom_set_from_vertices(n.tolist())
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    ob.data.materials.append(material(name, m['mat'])); return ob


_np = {}
for i, m in enumerate(job['meshes']):
    if m['npz'] not in _np: _np[m['npz']] = np.load(m['npz'])
    mesh(f'm{i}', _np[m['npz']], m)
# ---- light: sky + sun + bright ground far below (snow bounce)
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
nt = w.node_tree; N, L = nt.nodes, nt.links; N.clear()
out = N.new('ShaderNodeOutputWorld'); bg = N.new('ShaderNodeBackground'); L.new(bg.outputs[0], out.inputs[0])
g = N.new('ShaderNodeNewGeometry'); sx = N.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Incoming'], sx.inputs[0])
ramp = N.new('ShaderNodeValToRGB'); mp = N.new('ShaderNodeMapRange')
mp.inputs['From Min'].default_value = 1; mp.inputs['From Max'].default_value = -1
L.new(sx.outputs[2], mp.inputs['Value']); L.new(mp.outputs[0], ramp.inputs[0])   # 0 = straight down, 1 = straight up
e = ramp.color_ramp.elements
gb = job.get('ground', [.30, .33, .36])
stops = [(0.0, [c * .9 for c in gb]), (0.40, gb), (0.488, [.45, .52, .60]), (0.51, [.55, .68, .85]), (0.60, [.26, .43, .74]), (1.0, [.075, .17, .42])]
e[0].position, e[0].color = stops[0][0], (*stops[0][1], 1); e[1].position, e[1].color = stops[-1][0], (*stops[-1][1], 1)
for p, c in stops[1:-1]:
    x = e.new(p); x.color = (*c, 1)
L.new(ramp.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = job.get('sky', 0.9)
az, el = np.radians(job.get('sun', [130, 38]))
sd = Vector((np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)))
sl = bpy.data.lights.new('sun', 'SUN'); sl.energy = job.get('sunpower', 4.2); sl.angle = np.radians(.53); sl.color = (1, .95, .88)
so = bpy.data.objects.new('sun', sl); so.rotation_euler = G(sd).to_track_quat('Z', 'Y').to_euler(); sc.collection.objects.link(so)
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.clip_start = .005
wd, h = job.get('cell', [960, 640]); sc.render.resolution_x, sc.render.resolution_y = wd, h
base = os.path.splitext(job['out'])[0]; tiles = []
sc.render.use_persistent_data = True
for i, vw in enumerate(job['views']):
    p, l = G(vw['pos']), G(vw['look']); z = (p - l).normalized(); u = G(vw.get('up', [0, 1, 0]))
    x = u.cross(z).normalized(); y = z.cross(x); cam.location = p
    cam.rotation_euler = Matrix((x, y, z)).transposed().to_euler()
    if 'scale' in vw: cam.data.type = 'ORTHO'; cam.data.ortho_scale = vw['scale']
    else: cam.data.type = 'PERSP'; cam.data.angle = np.radians(vw.get('fov', 40))
    sc.render.filepath = f'{base}__{i}.png'; bpy.ops.render.render(write_still=True); tiles.append(sc.render.filepath)
cols = job.get('cols', 2); rows = (len(tiles) + cols - 1) // cols
W = np.zeros((rows * h, cols * wd, 4), np.float32); W[..., 3] = 1
for i, t in enumerate(tiles):
    im = bpy.data.images.load(t); im.colorspace_settings.name = 'Non-Color'
    a = np.empty(wd * h * 4, np.float32); im.pixels.foreach_get(a); r, c = i // cols, i % cols
    y0 = (rows - 1 - r) * h; W[y0:y0 + h, c * wd:(c + 1) * wd] = a.reshape(h, wd, 4)
    if not job.get('keep'): os.remove(t)
im = bpy.data.images.new('s', cols * wd, rows * h); im.colorspace_settings.name = 'Non-Color'
im.pixels.foreach_set(W.ravel()); im.filepath_raw = job['out']; im.file_format = 'PNG'; im.save()
print('saved', job['out'])
