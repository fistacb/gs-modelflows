"""Run from Blender Text Editor with the extracted files together."""
import bpy,runpy
from pathlib import Path
from mathutils import Vector
import numpy as np
def build():
    data=runpy.run_path(str(Path(__file__).with_name('runtime.py')))
    rig,base=data['rig'],data['base']
    if bpy.context.mode!='OBJECT': raise RuntimeError('Switch to Object Mode')
    if bpy.data.objects.get('Mascot.Splats') or bpy.data.objects.get('Mascot.Rig'):
        raise RuntimeError('Mascot already exists')
    arm=bpy.data.armatures.new('Mascot.Rig')
    obj=bpy.data.objects.new('Mascot.Rig',arm)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active=obj
    obj.select_set(True)
    obj.show_in_front=True
    bpy.ops.object.mode_set(mode='EDIT')
    for b in rig['bones']:
        eb=arm.edit_bones.new(b['name'])
        eb.head=b['pivot']
        eb.tail=b['end']
        if b['parent']: eb.parent=arm.edit_bones[b['parent']]
    bpy.ops.object.mode_set(mode='OBJECT')
    arm.display_type='STICK'
    mesh=bpy.data.meshes.new('Mascot.Splats')
    splats=bpy.data.objects.new('Mascot.Splats',mesh)
    bpy.context.collection.objects.link(splats)
    mesh.vertices.add(len(base))
    mesh.vertices.foreach_set('co',base[:,:3].copy().ravel())
    mesh.update()
    splats.parent=obj
    for i,b in enumerate(rig['bones']):
        g=splats.vertex_groups.new(name=b['name'])
        g.add(np.flatnonzero(data['bone']==i).tolist(),1.0,'REPLACE')
    splats.shape_key_add(name='Basis')
    for name,key in data['keys'].items():
        sk=splats.shape_key_add(name=name,from_mix=False)
        sk.slider_min=rig['controls'][name][0]
        pos=base[:,:3].copy()
        pos[key['id']]+=key['delta']
        sk.data.foreach_set('co',pos.ravel())
    mod=splats.modifiers.new('Mascot','ARMATURE')
    mod.object=obj
    print('Mascot imported',len(mesh.vertices))
build()
