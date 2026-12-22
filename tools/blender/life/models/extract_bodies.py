"""Blender: reads the realistic male and female body of the CC0 "Human Base Meshes" bundle (Blender Studio) into numpy arrays.

blender -b --factory-startup --disable-autoexec -P extract_bodies.py -- <human_base_meshes_bundle.blend> <bodies.npz>
"""
import bpy, sys, numpy as np
src,out=sys.argv[sys.argv.index('--')+1:][:2]
bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
res={}
for sex in('male','female'):
    o=bpy.data.objects[f'GEO-body_{sex}_realistic']
    if o.name not in bpy.context.view_layer.objects: bpy.context.scene.collection.objects.link(o)
    for lv in (0,1):
        m=o.modifiers[0]; m.levels=lv; m.show_viewport=True
        dg=bpy.context.evaluated_depsgraph_get(); dg.update(); e=o.evaluated_get(dg); me=e.to_mesh()
        v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)
        ls=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('loop_start',ls); lt=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('loop_total',lt)
        lv_=np.empty(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',lv_)
        assert (lt==4).all() or lv==0, np.unique(lt)
        f=np.full((len(ls),4),-1,np.int32)
        for k in range(4): ok=lt>k; f[ok,k]=lv_[ls[ok]+k]
        res[f'{sex}_v{lv}']=v; res[f'{sex}_f{lv}']=f
        print(sex,lv,v.shape,f.shape,v.min(0),v.max(0),'loc',tuple(o.location),'tri',(lt==3).sum())
        e.to_mesh_clear()
np.savez_compressed(out,**res)
