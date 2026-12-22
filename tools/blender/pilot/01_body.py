"""Blender: read the CC0 base body, build the skeleton, compute automatic (heat) weights, export numpy arrays.

blender -b --disable-autoexec -P 01_body.py -- <human_base_meshes_bundle.blend> <out_dir>
"""
import bpy, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig

src, out = sys.argv[sys.argv.index('--') + 1:][:2]
bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
o = bpy.data.objects['GEO-body_male_realistic']
levels = {}
if o.name not in bpy.context.view_layer.objects:
    bpy.context.scene.collection.objects.link(o)
for lv in (1, 2):
    m = o.modifiers[0]; m.levels = lv; m.show_viewport = True
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    e = o.evaluated_get(dg); me = e.to_mesh()
    v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v)
    n = len(me.loops); lv_ = np.empty(n, np.int32); me.loops.foreach_get('vertex_index', lv_)
    uv = np.empty(n * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv)
    levels[lv] = (v.reshape(-1, 3).astype(float) * rig.SCALE, lv_.reshape(-1, 4), uv.reshape(-1, 4, 2))
    e.to_mesh_clear()

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
v, f, uv = levels[1]
me = bpy.data.meshes.new('body'); me.from_pydata(v.tolist(), [], f.tolist()); me.update()
ob = bpy.data.objects.new('body', me); sc.collection.objects.link(ob)
ad = bpy.data.armatures.new('rig'); ao = bpy.data.objects.new('rig', ad); sc.collection.objects.link(ao)
bpy.context.view_layer.objects.active = ao; ao.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
eb = {}
for b in rig.BONES:
    x = ad.edit_bones.new(b); x.head = rig.g2b(rig.HEAD[b]); x.tail = rig.g2b(rig.TAIL[b]); eb[b] = x
    if rig.PARENT[b]: x.parent = eb[rig.PARENT[b]]
bpy.ops.object.mode_set(mode='OBJECT')
ob.select_set(True); ao.select_set(True); bpy.context.view_layer.objects.active = ao
bpy.ops.object.parent_set(type='ARMATURE_AUTO')
W = np.zeros((len(v), len(rig.BONES)), np.float32)
gi = {g.index: rig.BINDEX[g.name] for g in ob.vertex_groups if g.name in rig.BINDEX}
for i, vt in enumerate(me.vertices):
    for g in vt.groups:
        W[i, gi[g.group]] = g.weight
s = W.sum(1); print('unweighted', (s < 1e-4).sum(), 'of', len(v))
W /= np.maximum(s, 1e-6)[:, None]
# level 2 weights by nearest-vertex blend are done outside (scipy); store both levels in the game frame
np.savez_compressed(os.path.join(out, 'body.npz'), v1=rig.b2g(v), f1=f, uv1=uv, W1=W,
                    v2=rig.b2g(levels[2][0]), f2=levels[2][1], uv2=levels[2][2])
print('saved', out)
