"""Blender: smooth automatic skin weights of both CC0 bodies for the skeleton in human.py.

blender -b --factory-startup -P rig_weights.py -- <bodies.npz> <out.npz>
bodies.npz comes from extract_bodies.py. Coordinates are Blender's: z up, facing -y, +x = the character's left.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human

src, dst = sys.argv[sys.argv.index('--') + 1:][:2]
d = np.load(src)
out = {}
for sex in ('male', 'female'):
    v, f = d[f'{sex}_v0'].astype(float), d[f'{sex}_f0']
    joints = human.joints(d['male_v0'].astype(float), v)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    me = bpy.data.meshes.new('body')
    me.from_pydata(v.tolist(), [], [[i for i in q if i >= 0] for q in f.tolist()])
    me.update()
    ob = bpy.data.objects.new('body', me); sc.collection.objects.link(ob)
    ad = bpy.data.armatures.new('rig'); ao = bpy.data.objects.new('rig', ad); sc.collection.objects.link(ao)
    bpy.context.view_layer.objects.active = ao; ao.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = {}
    for b in human.BONES:
        x = ad.edit_bones.new(b); x.head = joints[b][0]; x.tail = joints[b][1]; eb[b] = x
        if human.PARENT[b]: x.parent = eb[human.PARENT[b]]
    bpy.ops.object.mode_set(mode='OBJECT')
    ob.select_set(True); ao.select_set(True); bpy.context.view_layer.objects.active = ao
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    W = np.zeros((len(v), len(human.BONES)), np.float32)
    gi = {g.index: human.INDEX[g.name] for g in ob.vertex_groups if g.name in human.INDEX}
    for i, vt in enumerate(me.vertices):
        for g in vt.groups:
            if g.group in gi: W[i, gi[g.group]] = g.weight
    s = W.sum(1); print(sex, 'unweighted', int((s < 1e-4).sum()), 'of', len(v))
    out[f'{sex}_w'] = W / np.maximum(s, 1e-6)[:, None]
np.savez_compressed(dst, **out)
