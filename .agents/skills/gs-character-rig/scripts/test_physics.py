"""Synthetic alternate skeleton. Run with python -B scripts/test_physics.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,json
import numpy as np
from plyfile import PlyData,PlyElement
def dump(p,o):p.write_text(json.dumps(o),encoding='utf8')
def load(p):return json.loads(p.read_text(encoding='utf8'))
def call(*args,fail=False):
    r=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('physics.py')),*map(str,args)],capture_output=True,text=True,encoding='utf8',errors='replace')
    assert bool(r.returncode)==fail,r.stderr
def test(root):
    rig=root/'v1';rig.mkdir()
    names=['torso','drape_ctrl','clasp_ctrl','boot_ctrl']
    fields='x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split()
    a=np.zeros(80,dtype=[(k,'f4') for k in fields])
    a['z']=np.tile(np.linspace(.85,.25,20),4)
    a['x']=np.repeat([0,.2,-.2,.4],20);a['rot_0']=1;a['opacity']=4;a['scale_0']=-5-np.arange(80)*.001
    dump(rig/'rig_skeleton.json',{'bones':{k:{'head':[0,0,.87],'parent':'torso' if i else None} for i,k in enumerate(names)}})
    dump(rig/'cages.json',{'cages':[{'name':'winter_cape','bone':'drape_ctrl','parent':'torso'},{'name':'pouch','bone':'clasp_ctrl','parent':'torso'}]})
    np.savez(rig/'skin_weights.npz',bone_names=names,weights=np.repeat(np.eye(4),20,axis=0))
    def save(p,v):PlyData([PlyElement.describe(v,'vertex')],text=False).write(str(p))
    def frame(out,i=0):
        v=PlyData.read(str(out/f'frame_{i:05}.ply'))['vertex'].data
        return np.stack([v[k] for k in 'xyz'],1)
    save(rig/'master.ply',a)
    proj=root/'settings'
    call('prepare',rig,proj)
    assert load(proj/'physics.json')['order']==['winter_cape','pouch']
    def bake(name,*args):
        call('bake',rig,root/name,'--project',proj,*args)
        return frame(root/name)
    rest=bake('still','--time',1)
    assert np.array_equal(rest,np.stack([a[k] for k in 'xyz'],1))
    v=bake('moving','--motion',proj/'gust.json','--time',1.6,'--count',2)
    assert np.array_equal(v, bake('repeat','--motion',proj/'gust.json','--time',1.6))
    assert np.array_equal(rest[:21],v[:21]) and v[39,0]>rest[39,0] and np.array_equal(rest[60:],v[60:])
    assert abs(np.linalg.norm(v[40]-v[59])-np.linalg.norm(rest[40]-rest[59]))<1e-6
    scene=load(proj/'gust.json');scene['simulation']['pouch']=False;dump(root/'one.json',scene)
    solo=bake('solo','--motion',root/'one.json','--time',1.6)
    assert np.array_equal(solo[40:],rest[40:]) and np.array_equal(solo[:40],v[:40])
    plan={'groups':{'x':{'profile':'cape','parts':['bone:drape_ctrl']},'y':{'profile':'hair','parts':['bone:drape_ctrl']}}}
    dump(root/'bad.json',plan);call('prepare',rig,root/'reject','--plan',root/'bad.json',fail=True)
    del plan['groups']['y'];plan['colliders']=['bone:boot_ctrl'];dump(root/'plan.json',plan)
    proj=root/'contact';call('prepare',rig,proj,'--plan',root/'plan.json')
    seq=root/'frames';seq.mkdir()
    save(seq/'00.ply',a);save(seq/'01.ply',a);a['x'][60:]=.2;save(seq/'02.ply',a)
    bake('contact_out','--frames',seq)
    assert np.array_equal(frame(root/'contact_out',1),rest)
    assert frame(root/'contact_out',2)[39,2]>rest[39,2]
    save(rig/'master.ply',a[::-1].copy());call('bake',rig,root/'wrong','--project',proj,fail=True)
    print('PASS: inferred cages, neutral, anchors, isolated gust, rigid distances, repeatability, overlap, contact, hash')
if __name__=='__main__':
    with TemporaryDirectory() as tmp:test(Path(tmp))
