"""Portable pose reader for one generated rig. Requires numpy only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
rig = json.loads((root/'skeleton.json').read_text(encoding='utf8'))
blob = (root/'rig.ply').read_bytes()
if hashlib.sha256(blob).hexdigest() != rig['sha256']:
    raise ValueError('Wrong PLY or vertex order')
header = blob[:blob.index(b'end_header\n')+11]
base = np.frombuffer(blob[len(header):], '<f4').reshape(-1,17)
group, bone = np.fromfile(root/'weights.bin','<u2').reshape(len(base),2).T
keys = {}
for name, info in rig['keys'].items():
    keys[name] = np.fromfile(root/info['file'], [('id','<u4'),('delta','<f4',3)])

def deform(values):
    p = base.copy()
    for name, value in values.items():
        lo, hi = rig['controls'][name]
        if not lo <= value <= hi:
            raise ValueError(f'{name} outside [{lo},{hi}]')
        if name in keys:
            k = keys[name]
            p[k['id'],:3] += value*k['delta']
    for rule in rig['visibility']:
        t = values.get(rule['control'],0)
        if not t:
            continue
        a = min(1, (1-t)/rule['fade'])
        for index, alpha in [(rule['open'],a),(rule['line'],1-a)]:
            alpha = np.clip(alpha*.98, 2.0611536e-9, .999)
            p[group==index,9] = np.log(alpha/(1-alpha))
    # Sparse XY morphs are reprojected onto the host surface via a local depth field.
    for table in rig['surfaces']:
        sl = slice(*table['range'])
        if np.array_equal(p[sl,:3], base[sl,:3]):
            continue
        def sample(q):
            data = np.asarray(table['map'])
            x,z = ((q[:,[0,2]]-table['origin'])/table['step']).T
            x = x.clip(0,data.shape[1]-1.0001)
            z = z.clip(0,data.shape[0]-1.0001)
            i,j = x.astype(int),z.astype(int)
            u,v = x-i,z-j
            return (1-v)*((1-u)*data[j,i]+u*data[j,i+1])+v*((1-u)*data[j+1,i]+u*data[j+1,i+1])
        p[sl,1] += sample(p[sl])-sample(base[sl])
    return p

def pose(**values):
    p = deform(values)
    transforms = {}
    for i,b in enumerate(rig['bones']):
        pivot = np.array(b['pivot'])
        t = values.get(b['control'],0)
        a = np.deg2rad(t*b['degrees'][int(t>=0)])
        x,y,z = b['axis']
        K = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        rot = np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)
        trans = pivot-rot@pivot+np.array(b['lift'])*max(0,a)
        if b['parent']:
            R,T = transforms[b['parent']]
            rot,trans = R@rot, R@trans+T
        transforms[b['name']] = rot,trans
        sel = bone==i
        p[sel,:3] = p[sel,:3]@rot.T + trans
    return p

def save(file,p):
    if not np.isfinite(p).all():
        raise ValueError('Non-finite splats')
    with Path(file).open('xb') as f:
        f.write(header)
        f.write(p.astype('<f4').tobytes())

if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('output')
    cli.add_argument('--preset',default='neutral',choices=rig['presets'])
    cli.add_argument('--set',nargs='*',default=[])
    args = cli.parse_args()
    values = dict(rig['presets'][args.preset])
    for arg in args.set:
        name,v = arg.split('=',1)
        values[name] = float(v)
    save(args.output,pose(**values))
