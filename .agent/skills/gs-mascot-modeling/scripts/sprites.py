"""Optional fixed-space animation, stack and co-registered map export."""
from pathlib import Path
import base64,json,runpy
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
from review import project,tile
from compile_rig import write_json

def stack(p,size,span):
    q=(p[:,:3]-[0,0,.5])*[1,-1,1]
    v=np.rint(q*(size/span)+size/2).astype(int)
    if v.min()<1 or v.max()>=size-1: raise ValueError('Stack cropped. Increase span.')
    x,y,z=v.T
    mask=p[:,9]>-2
    index=(x+size*(y+size*z))[mask]
    k,inv=np.unique(index,return_inverse=True)
    color=np.clip(.5+.28209479*p[mask,6:9],0,1)
    vol=np.zeros((size**3,4),'uint8')
    for j in range(3):
        vol[k,j]=np.rint(255*np.bincount(inv,weights=color[:,j])/np.bincount(inv))
    vol[k,3]=255
    vol=vol.reshape(size,size,size,4)
    for sl in vol:
        mask=sl[:,:,3].copy()
        if not mask.any(): continue
        filled=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
        shapes,_=cv2.findContours(filled,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled,shapes,-1,255,-1)
        _,labels=cv2.distanceTransformWithLabels(255-mask,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        missing=(filled>0)&(mask==0)
        sl[missing]=sl[mask>0][labels[missing]-1]
    occ=vol[:,:,:,3]>0
    z,y,x=np.gradient(gaussian_filter(occ.astype('float32'),max(size/72,1.2)))
    norm=np.stack([-x,-y,-z],axis=-1)
    length=np.linalg.norm(norm,axis=3)
    norm/=np.maximum(length[...,None],1e-7)
    norm[length<1e-7]=[0,0,1]
    normals=np.zeros_like(vol)
    normals[occ,:3]=np.rint(127.5*(norm[occ]+1))
    normals[occ,3]=255
    def atlas(a):
        return a.reshape(size//16,16,size,size,4).transpose(0,2,1,3,4).reshape(-1,size*16,4)
    return atlas(vol),atlas(normals)

def export(args):
    folder=args.run
    cfg=json.loads((folder/'design.json').read_text(encoding='utf8'))
    api=runpy.run_path(str(folder/'model/runtime.py'))
    out=args.output
    out.mkdir(parents=True)
    presets=api['rig']['presets']
    seq=cfg.get('animation',[[name,1] for name in presets])
    angles=cfg.get('angles',list(range(0,360,45)))
    size=cfg.get('sprite_size',192)
    span=cfg.get('span',1.35)
    depth=cfg.get('layers',144)
    if not 32<=depth<=256 or depth%16: raise ValueError('layers must be 32..256 in multiples of 16')
    streams=[]
    frames=[]
    poses=[]
    for i,(start,count) in enumerate(seq):
        end=seq[(i+1)%len(seq)][0]
        a,b=presets[start],presets[end]
        if count<1: raise ValueError('frame count')
        for t in np.arange(count)/count:
            u=.5-.5*np.cos(np.pi*t)
            pose={k:(1-u)*a.get(k,0)+u*b.get(k,0) for k in set(a)|set(b)}
            poses.append(pose)
            p=api['pose'](**pose)
            idx=len(poses)-1
            if args.stack:
                atlases=stack(p,depth,span)
                def unpack(a):
                    return a.reshape(depth//16,depth,16,depth,4).transpose(0,2,1,3,4).reshape(depth,depth,depth,4)
                color,norm=map(unpack,atlases)
                occ=color[...,3]>0
                inside=occ.copy()
                for ax in range(3): inside&=np.roll(occ,1,ax)&np.roll(occ,-1,ax)
                z,y,x=np.where(occ&~inside)
                data=np.column_stack((x,y,z,color[z,y,x,:3],norm[z,y,x,:3])).astype('uint8')
                streams.append(base64.b64encode(data.tobytes()).decode('ascii'))
                for name,arr in zip(['stack','stack_normal'],atlases):
                    Image.fromarray(arr).save(out/f'{name}_{idx:03d}.png')
            if args.maps or args.gif:
                views=[project(p,ang,size,span) for ang in (angles if args.maps else [0])]
                if args.gif: frames.append(tile(views[0]))
                if args.maps:
                    color,mask,d,normal=[np.hstack(vals) for vals in zip(*views)]
                    rgba=np.dstack([color,mask.astype('uint8')*255])
                    rgba[~mask]=0
                    Image.fromarray(rgba).save(out/f'color_{idx:03d}.png')
                    rgba[mask,:3]=np.rint((normal[mask]+1)*127.5)
                    Image.fromarray(rgba).save(out/f'normal_{idx:03d}.png')
                    if np.max(abs(d[mask]))>=span/2: raise ValueError('Depth clipped')
                    z16=np.where(mask,1+np.rint(65534*(d/span+.5)),0).astype('uint16')
                    Image.fromarray(z16).save(out/f'depth_{idx:03d}.png')
    fps=cfg.get('fps',12)
    if args.stack:
        tpl=Path(__file__).with_name('stack.tpl').read_text(encoding='utf8')
        packed=json.dumps(dict(name=cfg['name'],fps=fps,data=streams,layers=depth)).replace('<',r'\u003c')
        (out/'stack.html').write_text(tpl.replace('CONFIG',packed),encoding='utf8')
    if args.gif:
        frames[0].save(out/'preview.gif',save_all=True,append_images=frames[1:],duration=round(100/fps)*10,loop=0)
    write_json(out/'sprites.json',dict(poses=poses,fps=fps,angles=angles,size=size,span=span,
               layers=depth,columns=16,order='bottom to top; row major',front='image bottom',
               stack_unit=span/depth,stack_center=[depth/2]*3,normal='RGB right, up, toward camera; stack RGB right, front, up',
               depth='0 background; ((value-1)/65534-0.5)*span, positive toward camera',
               source=api['rig']['sha256']))
