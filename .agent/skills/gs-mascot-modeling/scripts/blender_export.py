"""Bake the active pose of the imported Mascot to a new 3DGS PLY."""
import bpy,runpy
import numpy as np
from pathlib import Path
def bake():
    folder=Path(__file__).resolve().parent
    data=runpy.run_path(str(folder/'runtime.py'))
    obj=bpy.data.objects['Mascot.Splats']
    rig=bpy.data.objects['Mascot.Rig']
    if bpy.context.mode!='OBJECT': raise RuntimeError('Switch to Object Mode')
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    ev=obj.evaluated_get(deps)
    values={k:ev.data.shape_keys.key_blocks[k].value for k in data['keys']}
    p=data['pose'](**values)
    pos=np.empty((len(p),3),np.float32)
    ev.data.vertices.foreach_get('co',pos.ravel())
    for entry in data['rig']['surfaces']:
        sl=slice(*entry['range'])
        delta=p[sl,1]-data['base'][sl,1]
        name=data['rig']['bones'][data['bone'][sl.start]]['name']
        pb=rig.evaluated_get(deps).pose.bones[name]
        mat=np.array(pb.matrix @ pb.bone.matrix_local.inverted())
        pos[sl]+=delta[:,None]*mat[:3,1]
    p[:,:3]=pos
    dest=folder/'poses'
    dest.mkdir(exist_ok=True)
    n=1
    while (dest/f'pose_{n:03}.ply').exists(): n+=1
    path=dest/f'pose_{n:03}.ply'
    data['save'](path,p)
    print('Mascot pose:',path)
bake()
