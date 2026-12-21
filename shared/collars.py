"""Folded neckline in image coordinates. Positive depth faces the camera."""
import numpy as np
from .texture_sampling import rgb


def collar(item, step, hosts):
    style = item.get("style","round")
    if style not in ("round","stand","frill","sailor"):
        raise ValueError("Unknown collar style")
    neck, torso = (hosts[item[k]] for k in ("neck","host"))
    layers = [torso]+[hosts[k] for k in item.get("over",[])]
    top = min(s.lo for s in layers)
    if not neck.lo <= top <= neck.hi:
        raise ValueError("Neck must overlap shoulder profile")
    nx,nr,nf,nb = neck.fn(top)
    span = torso.hi-torso.lo
    drop = float(item.get("drop",.22))*span
    thick = float(item.get("thickness",max(step*1.5,nr*.13)))
    if not (0<drop<=span and 0<thick<=drop and nr>0 and nf>nb):
        raise ValueError("Invalid collar dimensions")
    high = style=="stand"
    start = max(neck.lo,top-(min(drop,nr*.7) if high else nr*.22))
    end = top+(.14*drop if high else drop)
    sample = np.linspace(top,end,64)
    def cross(s,y):
        return np.moveaxis(s.fn(np.clip(y,s.lo,s.hi)),-1,0)
    radius = max(max(np.max(r),np.max((f-b)/2)) for _,r,f,b in
                 [cross(s,sample) for s in layers if s.lo<=end])
    count = max(64,int(np.ceil(2*np.pi*(radius+3*thick)/step)))
    angle = np.linspace(-np.pi,np.pi,count,endpoint=False)
    sn,cs = np.sin(angle),np.cos(angle)
    a = abs(angle)
    # Two rounded leaves meet under the clasp. The back lies across the shoulders.
    if style=="round":
        length = .70+.30*np.exp(-((a-.53)/.55)**2)-.44*np.exp(-(a/.18)**2)
    elif style=="sailor":
        length = np.where(cs>0,.51+.49*(1-abs(sn)),.75+.25*cs**2)
    elif style=="frill":
        length = .87+.1*np.cos(18*angle)
    else:
        length = np.ones_like(angle)
    hem = top+(end-top)*length
    rows = max(10,int(np.ceil((end-start+radius)*1.4/step)))
    u = np.linspace(0,1,rows)[:,None]
    y = start+u*(hem-start)
    def surface(y):
        cx,r,f,b = cross(neck,y)
        mid = (f+b)/2
        rad = (f-b)/2
        for s in layers:
            sx,sr,sf,sb = cross(s,y)
            # Blend from the neck to each layer, then follow its measured contours.
            blend = np.clip((y-np.maximum(start,s.lo-nr*.45))/
                            max(1e-6,min(nr*.45,s.lo-start)),0,1)
            blend *= np.clip(1+(s.hi-y)/max(thick*2,1e-6),0,1)
            r = r+blend*np.maximum(0,sr+abs(sx-cx)-r)
            rad = rad+blend*np.maximum(0,(sf-sb)/2+abs((sf+sb)/2-mid)-rad)
            cx += blend*(sx-cx)
            mid += blend*((sf+sb)/2-mid)
        return cx,r,mid,rad
    cx,r,mid,rad = surface(y)
    fold = np.sin(np.pi*u)
    ripple = np.cos(18*angle)*u if style=="frill" else np.zeros_like(y)
    lift = thick*(1.45+.85*fold+.62*ripple)
    x,z = cx+(r+lift)*sn,mid+(rad+lift)*cs
    cloth = rgb(item["color"])
    trim = rgb(item.get("trim","e3ad55"))
    shade = .85+.14*fold-.09*sn+.09*cs+.09*ripple-.16*np.exp(-u*14)
    color = shade[:,:,None]*cloth
    color[-max(1,round(rows*.036)):] = trim*(.97-.17*sn[:,None])
    color[:max(1,round(rows*.025))] = trim*.94
    chunks,paints = [],[]
    def add(x,y,z,c):
        chunks.append(np.stack(np.broadcast_arrays(x,y,z),axis=-1).reshape(-1,3))
        paints.append(np.broadcast_to(c,np.broadcast(x,y,z).shape+(3,)).reshape(-1,3))
    add(x,y,z,color)
    # Inner lining, rolled edge and narrow contact shadow below the hem.
    add(x-thick*sn,y,z-thick*cs,cloth*.63)
    for t in np.linspace(0,1,max(3,int(np.ceil(thick/step))+1)):
        for j in (0,-1):
            add(x[j]-t*thick*sn,y[j],z[j]-t*thick*cs,trim*(1-.48*t))
        add(x[-1]-thick*sn,hem+t*thick*.72,z[-1]-thick*cs,cloth*.37)
    if item.get("gem"):
        # Domed stone and raised metallic setting against the front fold.
        size = float(item.get("gem_size",.54))*nr
        if not 0<size<=nr:
            raise ValueError("gem_size must be in (0,1]")
        j = np.argmax(cs)
        k = int(rows*.78)
        gx,gy,gz = x[k,j],y[k,j],np.max(z[k:,j])
        q = np.arange(-size,size+step*.5,step*.65)
        dx,dy = np.meshgrid(q,q)
        dist = np.hypot(dx,dy)/size
        mask = dist<=1
        dx,dy,d = dx[mask],dy[mask],dist[mask]
        shine = np.exp(-((dx/size+.25)**2+(dy/size+.36)**2)*42)
        stone = rgb(item["gem"])*(.73-.32*dy[:,None]/size+.36*d[:,None])
        stone += shine[:,None]*205
        c = np.where((d>.72)[:,None],trim*(.98-.27*dy[:,None]/size),stone)
        add(gx+dx,gy+dy*1.14,gz+size*(.48-.36*d*d)+dy*.85,c)
    q = np.vstack(chunks)
    return q,np.vstack(paints).clip(0,255),np.ones(len(q),bool),np.zeros(len(q),bool)
