import numpy as np
import cv2
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
from compile_rig import write_json

def project(p,angle,size,span):
    # Orthographic splat projection. Depth is carried with every winning pixel.
    a=np.deg2rad(angle)
    x,y,z=p[:,:3].T
    u=x*np.cos(a)+y*np.sin(a)
    d=x*np.sin(a)-y*np.cos(a)
    px=size*(.5+u/span)
    py=size*(.5+(.5-z)/span)
    valid=p[:,9]>-2
    sigma=np.exp(p[:,10])*size/span
    radius=np.maximum(1,np.rint(sigma*1.25)).astype(int)
    winner=np.zeros(size*size,np.int64)
    # Quantized depth and original ID give deterministic visibility at ties.
    n=len(p)+1
    codes=(np.rint((d+span*2)*65536).astype('int64')*n+np.arange(1,n))
    if codes.min()<=0 or radius.max()>size/4: raise ValueError('Increase review span or check radii')
    X,Y=np.rint(px).astype(int),np.rint(py).astype(int)
    for r in np.unique(radius):
        sel=valid&(radius==r)
        xx,yy,cc=X[sel],Y[sel],codes[sel]
        for dx in range(-r,r+1):
            for dy in range(-r,r+1):
                if dx*dx+dy*dy>r*r+r: continue
                ix,iy=xx+dx,yy+dy
                ok=(ix>=0)&(iy>=0)&(ix<size)&(iy<size)
                np.maximum.at(winner,iy[ok]*size+ix[ok],cc[ok])
    idx=winner.reshape(size,size)%n-1
    mask=idx>=0
    # Close subpixel sampling gaps; never fill larger spaces between limbs.
    holes=(cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))>0)&~mask
    if holes.any():
        y,x=np.where(holes)
        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            missing=idx[y,x]<0
            j,k=y[missing],x[missing]
            idx[j,k]=idx[(j+dy).clip(0,size-1),(k+dx).clip(0,size-1)]
        mask=idx>=0
    colors=np.clip((.28209479*p[:,6:9]+.5)*255,0,255).astype('uint8')
    color=colors[idx]
    dep=np.where(mask,d[idx],0).astype('float32')
    sig=max(1,size/125)
    filt=lambda f:cv2.GaussianBlur(f,(0,0),sig)
    smooth=filt(dep)/np.maximum(filt(mask.astype('float32')),1e-6)
    dy,dx=np.gradient(smooth*size/span)
    normal=np.dstack([-dx,dy,np.ones_like(dx)])
    normal/=np.linalg.norm(normal,axis=2,keepdims=True)
    return color,mask,dep,normal

def tile(view,kind='color',light=-1,span=1.3):
    color,mask,d,n=view
    if kind=='color': img=color.copy()
    elif kind=='normal': img=(n+1)*127.5
    elif kind=='depth': img=np.repeat((127.5+255*d/span)[:,:,None],3,axis=2)
    else:
        strength=.28+.72*np.maximum(0,n@np.array([.74*light,.36,.56]))
        img=strength[:,:,None]*(color if kind=='lit' else np.array([239,226,218]))
    img=np.clip(img,0,255).astype('uint8')
    img[~mask]=[239,245,246]
    if kind=='color':
        img[(cv2.dilate(mask.astype('uint8'),np.ones((3,3),'uint8'))>0)&~mask]=[60,38,52]
    return Image.fromarray(img)

def sheet(rows,path):
    w,h=rows[0][0].size
    out=Image.new('RGB',(len(rows[0])*w,len(rows)*h),'white')
    for i,row in enumerate(rows):
        for j,img in enumerate(row): out.paste(img,(j*w,i*h))
    out.save(path)

def check(cfg,api,folder,ref):
    rig=api['rig']
    base=api['base']
    report={'points':len(base),'warnings':[],'poses':{},'source':rig['sha256']}
    warn=report['warnings'].append
    size=cfg.get('qa_size',288)
    span=cfg.get('span',1.35)
    rows=[]
    groups=api['group']
    editor=rig['parts']
    angles=[0,45,90,135,180,225,270,315]
    poses=dict(rig['presets'])
    for rule in rig['visibility']:
        control=rule['control']
        if not any(p.get(control)==1 for p in poses.values()):
            poses['check_'+control]={control:1}
    for key,pose in poses.items():
        p=api['pose'](**pose)
        if not np.isfinite(p).all(): raise ValueError(key)
        entry={}
        report['poses'][key]=entry
        visible=p[:,9]>-2
        bounds=p[visible,:3]-[0,0,.5]
        extent=max(np.linalg.norm(bounds[:,:2],axis=1).max(),np.abs(bounds[:,2]).max())
        if extent>=span*.5-.01: warn(key+' may clip. Check frame and span.')
        for rule in rig['visibility']:
            value=pose.get(rule['control'],0)
            if value in (0,1):
                for idx,state in [(rule['open'],not value),(rule['line'],bool(value))]:
                    if not np.all(visible[groups==idx]==state): raise ValueError('Opacity mismatch '+key)
        for child,parent in cfg.get('contacts',[]):
            def xyz(name):
                a=editor[name]
                return p[a['start']:a['stop'],:3]
            distance=float(cKDTree(xyz(parent)).query(xyz(child))[0].min())
            entry[child+' -> '+parent]=distance
            if distance>cfg['step']*3/cfg['frame'][2]: warn(key+' inspect contact '+child+' -> '+parent)
        views=[project(p,a,size,span) for a in (angles if key=='neutral' else angles[:5:2])]
        if key=='neutral':
            sheet([[tile(v) for v in views[:4]],[tile(v) for v in views[4:]]],folder/'turn.png')
            sheet([[tile(v,k,l,span) for v in views[:3]] for k,l in [('color',0),('clay',-1),('clay',1),('normal',0),('depth',0)]],folder/'lighting.png')
            # Distinguish the host shape from overlaid pigment and eyelids.
            host_names={f['host'] for f in cfg.get('features',[]) if 'close' in f}
            for name in host_names:
                host=p[groups==editor[name]['index']]
                comparison=[project(host,a,size,span) for a in [0,45,90]]
                sheet([[tile(v,k,l,span) for v in comparison] for k,l in [('clay',-1),('clay',1),('normal',0),('depth',0)]],folder/('surface_'+name+'.png'))
            if ref is not None:
                cx,bottom,unit=cfg['frame']
                scale=unit*span/size
                aligned=ref.transform((size,size),Image.Transform.AFFINE,(scale,0,cx-unit*span/2,0,scale,bottom-unit*(.5+span/2)),Image.Resampling.BICUBIC)
                bg=Image.new('RGB',(size,size),(239,245,246))
                bg.paste(aligned,mask=aligned.getchannel('A'))
                target=np.array(aligned)[:,:,3]>127
                mask=views[0][1]
                iou=float((target&mask).sum()/max(1,(target|mask).sum()))
                report['front_iou']=iou
                if iou<cfg.get('min_iou',.9): warn('Inspect front silhouette')
                diff=np.array(bg)
                diff[target&~mask]=[219,63,82]
                diff[mask&~target]=[12,144,202]
                sheet([[bg,tile(views[0]),Image.fromarray(diff)]],folder/'front.png')
        groupviews=views[::2][:3] if key=='neutral' else views
        row=[tile(v) for v in groupviews]
        ImageDraw.Draw(row[0]).text((4,4),key,fill='black')
        rows.append(row)
    sheet(rows,folder/'poses.png')
    write_json(folder/'report.json',report)
    return report
