"""Blender: coarse glove triangles that reuse the full mesh's vertices. blender -b -P glove_lod.py -- <work_dir>"""
import bpy, sys, numpy as np
from mathutils.kdtree import KDTree
w = sys.argv[sys.argv.index('--') + 1]; G = np.load(w + '/gear_mesh.npz'); out = {}
for nm, (o, nv, nt, *_) in zip(G['names'], G['ranges']):
    if not str(nm).startswith('glove'): continue
    f = G['f'][(G['f'][:, 0] >= o) & (G['f'][:, 0] < o + nv)] - o; v = G['v'][o:o + nv]
    # weld the texture seams so the decimation keeps the surface closed
    u, first, inv = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    kd = KDTree(nv); [kd.insert(p, i) for i, p in enumerate(v)]; kd.balance()
    for lod, target in ((1, 760), (2, 180)):
        me = bpy.data.meshes.new('g'); fw = inv[f]; fw = fw[(fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 0] != fw[:, 2])]; me.from_pydata(v[first].tolist(), [], fw.tolist()); me.validate()
        ob = bpy.data.objects.new('g', me); bpy.context.scene.collection.objects.link(ob); m = ob.modifiers.new('d', 'DECIMATE'); m.ratio = target / len(fw)
        e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); near = np.array([kd.find(q.co)[1] for q in e.vertices]); t = near[np.array([q.vertices[:] for q in e.loop_triangles])]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]; out[f'{nm}_{lod}'] = t + o; print(nm, lod, len(f), '->', len(t))
np.savez(w + '/glove_lod.npz', **out)
