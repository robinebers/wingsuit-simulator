"""A skinned, animated mesh with shape keys, two uv sets, vertex colours, tangents and an image, exported by Blender.
usage: blender -b --factory-startup -P make_glb_blender.py -- <out.glb>"""
import math
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64)
o = bpy.context.object
m = o.data
m.uv_layers.new(name="second")
for l in m.uv_layers["second"].data:
    l.uv = (l.uv[0] * 0.5, 0.25)
c = m.color_attributes.new("Color", "BYTE_COLOR", "CORNER")
for i, d in enumerate(c.data):
    d.color = ((i % 7) / 7, (i % 5) / 5, 0.5, 1)
img = bpy.data.images.new("checker", 64, 64)
img.pixels = [v for y in range(64) for x in range(64) for v in ((x ^ y) / 64, x / 64, y / 64, 1)]
img.pack()
mat = bpy.data.materials.new("suit")
mat.use_nodes = True
tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
tex.image = img
mat.node_tree.links.new(tex.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
m.materials.append(mat)
o.shape_key_add(name="Basis")
for k, axis in (("wide", 0), ("dent", 2)):
    s = o.shape_key_add(name=k)
    for i, v in enumerate(m.vertices):
        if v.co[axis] > 0.6:
            s.data[i].co[axis] = v.co[axis] * 1.5
bpy.ops.object.armature_add()
arm = bpy.context.object
bpy.ops.object.mode_set(mode="EDIT")
b = arm.data.edit_bones
b[0].head, b[0].tail, b[0].name = (0, 0, -1), (0, 0, 0), "lower"
t = b.new("upper")
t.head, t.tail, t.parent = (0, 0, 0), (0, 0, 1), b[0]
bpy.ops.object.mode_set(mode="OBJECT")
o.parent = arm
o.modifiers.new("arm", "ARMATURE").object = arm
lo, up = o.vertex_groups.new(name="lower"), o.vertex_groups.new(name="upper")
for v in m.vertices:
    w = min(1, max(0, v.co.z * 0.5 + 0.5))
    lo.add([v.index], 1 - w, "REPLACE")
    up.add([v.index], w, "REPLACE")
p = arm.pose.bones["upper"]
p.rotation_mode = "QUATERNION"
for f in range(0, 31, 10):
    p.rotation_quaternion = (math.cos(f / 60), math.sin(f / 60), 0, 0)
    p.keyframe_insert("rotation_quaternion", frame=f)
    o.data.shape_keys.key_blocks["wide"].value = f / 30
    o.data.shape_keys.key_blocks["wide"].keyframe_insert("value", frame=f)
o["note"] = "custom property"
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_tangents=True, export_extras=True, export_yup=True)
