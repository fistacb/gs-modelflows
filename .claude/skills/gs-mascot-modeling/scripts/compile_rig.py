from pathlib import Path
import hashlib,json,re,shutil
import numpy as np
from geometry import build_parts
from shared.ply_io import splat_ply_bytes as ply

here=Path(__file__).parent

def digest(b):
    return hashlib.sha256(b).hexdigest()

def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def compile_rig(cfg,image,out,load=None):
    out.mkdir()
    cx,bottom,unit=cfg['frame']
    if unit<=0 or cfg['step']<=0: raise ValueError('Invalid frame/step')
    def convert(a):
        x,y,z=np.asarray(a).T
        return np.stack([x-cx,-z,bottom-y],axis=-1)/unit
    names=[]
    controls={}
    bones=[]
    def valid(name):
        if not re.fullmatch('[a-zA-Z][a-zA-Z0-9_]{0,47}',name): raise ValueError(name)
    for b in cfg['bones']:
        name=b['name']
        valid(name)
        if name in names or (names and b.get('parent') not in names) or (not names and b.get('parent')):
            raise ValueError('Order bones root first, parent before child: '+name)
        names.append(name)
        a=np.asarray(b['axis'],float)
        if not np.linalg.norm(a) or b['pivot']==b['end']: raise ValueError(name)
        ctrl=b.get('control',name)
        valid(ctrl)
        controls[ctrl]=[-1,1]
        bones.append(dict(name=name,parent=b.get('parent'),pivot=convert(b['pivot']).tolist(),end=convert(b['end']).tolist(),
                          control=ctrl,axis=(a/np.linalg.norm(a)).tolist(),degrees=b['degrees'],
                          lift=(np.array(b.get('lift',[0,0,0]))/unit).tolist()))
    records=build_parts(cfg,image,load)
    info={}
    arrays=[]
    weights=[]
    start=0
    for i,r in enumerate(records):
        pid=r['id']
        valid(pid)
        if pid in info: raise ValueError('Duplicate part '+pid)
        n=len(r['q'])
        a=np.zeros((n,17),'<f4')
        a[:,:3]=convert(r['q'])
        a[:,6:9]=(r['color']/255-.5)/.28209479
        a[:,9]=-20 if r['hidden'] else np.log(49)
        a[:,10:13]=np.log(r['size']/unit)
        a[:,13]=1
        arrays.append(a)
        weights.append(np.tile([i,names.index(r['bone'])],(n,1)))
        info[pid]=dict(index=i,bone=r['bone'],start=start,stop=start+n,hash=digest(a.tobytes()))
        start+=n
    base=np.vstack(arrays)
    (out/'rig.ply').write_bytes(ply(base))
    (out/'static.ply').write_bytes(ply(base[base[:,9]>-10]))
    np.vstack(weights).astype('<u2').tofile(out/'weights.bin')
    # Static export drops closed-eye records; remap ranges for gs-render.
    materials={p['id']:p['material'] for p in cfg['parts'] if 'material' in p}
    if materials:
        ranges={}
        cursor=0
        for rec,arr in zip(records,arrays):
            n=int(np.count_nonzero(arr[:,9]>-10))
            if not n:
                continue
            pid=rec['id']
            ranges[pid]=dict(start=cursor,stop=cursor+n)
            if pid in materials:
                ranges[pid]['material']=materials[pid]
            cursor+=n
        write_json(out/'parts.json',dict(parts=ranges))
    visibility=[]
    keydata={}
    surfaces=[]
    def morph(ctrl,pid,dx,dy,limits):
        valid(ctrl)
        if ctrl in controls and (ctrl not in keydata or controls[ctrl]!=limits): raise ValueError(ctrl)
        controls[ctrl]=limits
        part=info[pid]
        ids=np.arange(part['start'],part['stop'])
        a=np.zeros((len(ids),4),'<f4')
        a.view('<u4')[:,0]=ids
        a[:,1]=dx/unit
        a[:,3]=-dy/unit
        keydata.setdefault(ctrl,[]).append(a)
    for p in cfg.get('features',[]):
        if 'close' not in p: continue
        pid=p['id']
        cx0,cy0,rx,ry=p['ellipse']
        rule=p['close']
        fade=rule.get('fade',.2)
        if not 0<fade<=1: raise ValueError('fade')
        visibility.append(dict(control=rule['name'],open=info[pid]['index'],line=info[pid+'_line']['index'],fade=fade))
        for name in [pid,pid+'_line']:
            ref=info[name]
            record=records[ref['index']]
            x,y,_=record['q'].T
            if name==pid:
                morph(rule['name'],pid,0,cy0+rule.get('shift',0)-y,[0,1])
                if 'gaze' in p:
                    morph(p['gaze'][0],pid,p['gaze'][1],0,[-1,1])
            if 'curve' in p:
                ctl,center,corner=p['curve']
                morph(ctl,name,0,center+(corner-center)*((x-cx0)/rx)**2,[-1,1])
            margin=abs(p.get('gaze',['',0])[1])+cfg['step']
            h=ry+abs(rule.get('arc',0))+abs(rule.get('shift',0))+max(map(abs,p.get('curve',['',0,0])[1:]))+margin
            xs=np.linspace(cx0-rx-margin,cx0+rx+margin,41)
            ys=np.linspace(cy0+h,cy0-h,41)
            X,Y=np.meshgrid(xs,ys)
            table=-record['host'].front(X.ravel(),Y.ravel(),False).reshape(X.shape)/unit
            surfaces.append(dict(range=[ref['start'],ref['stop']],origin=[(xs[0]-cx)/unit,(bottom-ys[0])/unit],
                                 step=[(xs[1]-xs[0])/unit,(ys[0]-ys[1])/unit],map=table.round(7).tolist()))
    keys={}
    for name,arrays in keydata.items():
        data=np.vstack(arrays)
        fn='key_'+name+'.bin'
        data.tofile(out/fn)
        keys[name]=dict(file=fn,records=len(data))
    presets={'neutral':{},**cfg.get('presets',{})}
    for name in presets: valid(name)
    if presets['neutral']: raise ValueError('neutral must be empty')
    rig=dict(version=1,name=cfg['name'],sha256=digest((out/'rig.ply').read_bytes()),frame=cfg['frame'],parts=info,
             bones=bones,keys=keys,controls=controls,visibility=visibility,surfaces=surfaces,presets=presets)
    write_json(out/'skeleton.json',rig)
    for fn in ['runtime.py','blender_import.py','blender_export.py','README.txt']:
        shutil.copyfile(here/fn,out/fn)
    return rig
