"""Prepare, inspect and bake secondary motion without executing code in the input rig."""
import argparse, json, re, hashlib, base64, subprocess, tempfile, shutil, sys
from pathlib import Path
import numpy as np
from plyfile import PlyData
HERE=Path(__file__).resolve().parent
ASSETS=HERE.parent/'assets'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def check(cond,msg):
    if not cond: raise ValueError(msg)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def ply(path):
    f=PlyData.read(str(path))
    a=f['vertex'].data
    xyz=np.stack([a[k] for k in 'xyz'],1).astype('<f4')
    check(len(a)>0 and np.isfinite(xyz).all(),'Invalid positions')
    return f,a,xyz
def category(s):
    for n,pat in [('cape','mantle|cape|cloak|マント|ケープ'),('skirt','dress_hem|skirt|スカート'),('ribbon','ribbon|streamer|リボン'),('bag','satchel|bag|pouch|鞄|バッグ'),('pendant','pendant|charm|ペンダント'),('hair','hair|bangs|ponytail|fringe|毛束|髪'),('tail','^tail(?:_|$)|しっぽ|尻尾')]:
        if re.search(pat,s,re.I):return n
    return 'fixed'
def xyz_list(v):
    return np.asarray(v,float).shape==(3,) and np.isfinite(np.asarray(v,float)).all()
def build(a):
    src=a.rig.resolve()
    path=src/'master.ply'
    sha=digest(path)
    meta=read(src/'meta.json') if (src/'meta.json').exists() else {}
    check(meta.get('master_sha256',sha)==sha,'master.ply changed')
    _,v,xyz=ply(path)
    n=len(v)
    check(meta.get('points',n)==n,'Point count mismatch')
    bones=read(src/'rig_skeleton.json')['bones']
    with np.load(src/'skin_weights.npz',allow_pickle=False) as sw:
        names=sw['bone_names'].tolist();w=sw['weights']
    check(w.shape==(n,len(names)) and len(set(names))==len(names) and set(names)<=bones.keys(),'Bone / point count mismatch')
    check(np.isfinite(w).all() and w.min()>=0 and np.allclose(w.sum(1),1,atol=1e-4),'Invalid skin weights')
    dom=w.argmax(1)
    exp=read(src/'expressions.json') if (src/'expressions.json').exists() else {}
    check(exp.get('sha256',sha)==sha,'Part table mismatch')
    parts=exp.get('parts',{})
    ids={};lookup={}
    for key,t in parts.items():
        i,j=t['start'],t['stop']
        check(0<=i<j<=n,'Bad part '+key)
        ids[key]=np.arange(i,j)
    for key in names:
        ids['bone:'+key]=np.flatnonzero(dom==names.index(key))
    if a.ids:
        with np.load(a.ids,allow_pickle=False) as table:
            for k in table.files:
                t=table[k]
                check(t.ndim==1 and t.dtype.kind in 'iu' and len(t) and t.min()>=0 and t.max()<n and k not in ids,'Invalid IDs '+k)
                ids[k]=np.unique(t)
    mats=read(ASSETS/'materials.json')
    declared=read(a.plan) if a.plan else (read(src/'physics.json') if (src/'physics.json').exists() else {})
    check(declared.get('master_sha256',sha)==sha,'Wrong physics rig')
    spec=declared.get('groups',{})
    cages=read(src/'cages.json').get('cages',[]) if (src/'cages.json').exists() else []
    skip=[]
    if not spec:
        used=set()
        for c in cages:
            k=c['name'];kind=category(k)
            refs=list(c.get('parts',[]))
            if not refs or not all(i in parts for i in refs):
                refs=['bone:'+b for b in c.get('bones',[])+[c.get(t) for t in ('bone','bone_L','bone_R')] if b in names and b!=c.get('parent') and len(ids['bone:'+b])]
            if kind=='fixed' or not refs:skip.append(k);continue
            spec[k]=dict(profile=kind,parts=refs);used.update(refs)
        for k in (parts or {'bone:'+n for n in names}):
            if k in used or k in spec:continue
            kind=category(k.removeprefix('bone:'))
            if kind=='fixed' or not len(ids[k]):continue
            if k.startswith('bone:') and any(k in t['parts'] for t in spec.values()):continue
            spec[k]=dict(profile=kind,parts=[k])
    check(spec,'No unambiguous groups. Supply --plan with parts or bone:<name>. Available: '+str(list(ids)[:50]))
    groups={};owner=np.full(n,-1,np.int32);motion=np.zeros(n,'<f4')
    for no,(k,t) in enumerate(spec.items()):
        check(k not in ('__proto__','constructor','prototype') and isinstance(t.get('parts'),list) and t['parts'],'Bad group '+k)
        refs=t['parts'];idx=np.unique(np.concatenate([ids[key] for key in refs]))
        check(len(idx) and (owner[idx]<0).all(),'Empty or overlapping group '+k)
        owner[idx]=no
        kind=t.get('profile',category(k));values=mats[kind]
        g=dict(zip(['label','material','mode','frequency','damping','windGain','inertia','limit'],values))
        g.update(t)
        check(g['mode'] in ('cloth','spring','kinematic','manual','rigid'),'Unknown mode '+k)
        check(0<=g.get('contactLift',.09)<=.6,'Invalid contactLift')
        g['label']=t.get('label',k)
        axis=np.asarray(g.get('axis',[0,0,-1]),float)
        check(xyz_list(axis) and np.linalg.norm(axis)>0,'Bad axis')
        axis/=np.linalg.norm(axis);g['axis']=axis.tolist()
        u=xyz[idx]@axis
        start,end=np.percentile(u,[1,99])
        if 'anchorY' in t and 'frame' in exp:
            cx,bottom,unit=exp['frame']
            start=(t['anchorY']-bottom)/unit;end=(t['endY']-bottom)/unit
        start,end=g.get('range',[float(start),float(end)])
        g['range']=[start,end]
        if g['mode']!='rigid':
            check(end>start or g['mode']=='kinematic','No free length. Set axis/range for '+k)
            f=np.clip((u-start)/max(1e-9,end-start),0,1)
            motion[idx]=f*f*(2-f)
        else:motion[idx]=1
        default=np.median(xyz[idx[u<=np.percentile(u,5)]],axis=0).tolist()
        if len(refs)==1 and refs[0].startswith('bone:'):default=bones[refs[0][5:]]['head']
        g.setdefault('pivot',default)
        check(xyz_list(g['pivot']),'Invalid pivot')
        g['points']=len(idx);groups[k]=g
        lookup[k]=idx
    colliders=declared.get('colliders',[k for k in parts if re.match(r'^(leg|boot|sock)(L|R|_[LR])',k)])
    solid=np.zeros(n,bool)
    for k in colliders:solid[ids[k]]=True
    check(not np.any(solid&(owner>=0)),'Collider overlaps dynamic group')
    cfg=dict(version=2,master_sha256=sha,count=n,groups=groups,colliders=colliders,skipped=skip)
    out=a.out;out.mkdir(parents=True)

    write(out/'inventory.json',{k:int(len(i)) for k,i in ids.items()})
    np.savez_compressed(out/'bindings.npz',owner=owner,free=motion,solid=solid)
    cfg.update(order=list(groups),bindings_sha256=digest(out/'bindings.npz'))
    write(out/'physics.json',cfg)
    scene=dict(version=1,motion='idle',environment=dict(gravity=9.81,wind=dict(direction=[1,0,0],strength=0,turbulence=.2)),simulation={k:True for k in groups},gusts=[],manual={})
    write(out/'calm.json',scene)
    scene['gusts']=[dict(start=1,duration=1.2,strength=.8)]
    write(out/'gust.json',scene)
    print(n,'points',[(k,g['points']) for k,g in groups.items()],'unassigned cages',skip)
def run(a):
    d=a.project
    cfg=read(d/'physics.json');scene=read(a.motion or d/'calm.json')
    check(scene.get('motion','idle')=='idle' or a.frames,'Supply posed frames for non-idle motion')
    path=a.rig/'master.ply'
    check(digest(path)==cfg['master_sha256'],'Wrong master.ply')
    f,v,x=ply(path)
    check(digest(d/'bindings.npz')==cfg['bindings_sha256'],'Binding mismatch')
    with np.load(d/'bindings.npz',allow_pickle=False) as npz:
        owner,free,solid=[npz[k] for k in ('owner','free','solid')]
    check(cfg.get('version')==2,'Rebuild settings via prepare')
    check(list(cfg['groups'])==cfg['order'],'Group order changed. Rebuild bindings.')
    check(np.isfinite(free).all() and free.min()>=0 and free.max()<=1 and owner.min()>=-1 and owner.max()<len(cfg['order']),'Invalid point bindings')
    check(len(x)==len(owner)==len(free)==len(solid),'Wrong point count')
    if a.op=='preview':
        check(not a.frames,'Preview uses the rest pose. Use bake for posed frames.')
        def enc(p):return base64.b64encode(p.tobytes()).decode()
        c=np.stack([.5+.28209479*v['f_dc_'+str(i)] for i in range(3)]+[1/(1+np.exp(-np.clip(v['opacity'],-30,30)))],1)
        data=dict(cfg=cfg,scene=scene,rest=enc(x),color=enc(np.rint(np.clip(c,0,1)*255).astype('u1')),owner=enc(owner),free=enc(free),solid=enc(solid))
        html=(ASSETS/'viewer.html').read_text(encoding='utf8').replace('/*SOLVER*/',(HERE/'solver.js').read_text(encoding='utf8')).replace('/*SOURCE*/',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c'))
        with a.out.open('x',encoding='utf8') as o:o.write(html)
        return
    files=sorted(a.frames.glob('*.ply')) if a.frames else []
    check(not a.frames or files,'Missing posed PLYs')
    check(0<a.fps<=120 and 1<=a.count<=3600 and 0<=a.time<=3600,'Time or fps outside limits')
    times=[i/a.fps for i in range(len(files))] if files else [a.time+i/a.fps for i in range(a.count)]
    check(times[-1]<=3600,'Motion exceeds one hour')
    check(not a.out.exists(),'Choose an unused output folder')
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        write(t/'job.json',dict(cfg=cfg,scene=scene,times=times,posed=bool(files)))
        for arr,name in [(x,'rest'),(owner,'owner'),(free,'free'),(solid,'solid')]:arr.tofile(t/name)
        for i,src in enumerate(files):
            _,u,y=ply(src)
            check(y.shape==x.shape and u.dtype.names==v.dtype.names,'Topology mismatch '+str(src))
            for k in ('scale_0','scale_1','scale_2','f_dc_0','f_dc_1','f_dc_2'):
                check(np.array_equal(u[k],v[k]),'Point order or appearance changed '+str(src))
            y.tofile(t/('p'+str(i)))
        subprocess.run(['node',str(HERE/'bake.js')],cwd=t,check=True)
        stats=read(t/'stats.json')
        a.out.mkdir(parents=True)
        for i,row in enumerate(stats):
            if files:f,v,x=ply(files[i])
            y=np.fromfile(t/('x'+str(i)),'<f4').reshape(x.shape)
            check(np.isfinite(y).all() and np.array_equal(y[owner<0],x[owner<0]),'Unassigned splats moved')
            for j,g in enumerate(row):
                ids=owner==j
                g['peak']=float(np.linalg.norm(y[ids]-x[ids],axis=1).max())
                if g['quat']!=[1,0,0,0]:
                    from scipy.spatial.transform import Rotation
                    q=np.stack([v['rot_'+str(l)][ids] for l in (1,2,3,0)],1)
                    rot=(Rotation.from_quat(np.roll(g['quat'],-1))*Rotation.from_quat(q)).as_quat()
                    for l,k in enumerate((1,2,3,0)):v['rot_'+str(k)][ids]=rot[:,l]
            for key,val in zip('xyz',y.T):v[key]=val
            f.write(str(a.out/f'frame_{i:05}.ply'))
            if not files and len(times)>1:f,v,x=ply(path)
        write(a.out/'report.json',dict(times=times,frames=stats,source=cfg['master_sha256']))
def main():
    cli=argparse.ArgumentParser()
    subs=cli.add_subparsers(dest='op',required=True)
    for op in ('prepare','preview','bake'):
        cmd=subs.add_parser(op);cmd.add_argument('rig',type=Path);cmd.add_argument('out',type=Path)
        if op=='prepare':
            cmd.add_argument('--plan',type=Path);cmd.add_argument('--ids',type=Path)
        else:
            cmd.add_argument('--project',required=True,type=Path);cmd.add_argument('--motion',type=Path)
            cmd.add_argument('--frames',type=Path);cmd.add_argument('--fps',type=float,default=24)
            cmd.add_argument('--time',type=float,default=0);cmd.add_argument('--count',type=int,default=1)
    a=cli.parse_args()
    if a.op=='prepare':build(a)
    else:run(a)
if __name__=='__main__':main()
