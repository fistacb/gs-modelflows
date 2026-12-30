"""Compare what was built with what was drawn, part by part and pixel by pixel."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from place import base


def compare(sheet, parts, builder, out, step):
    """What the model shows otherwise than the drawing. The front view must agree in shape. The side view must agree in
    how thick each part is. The back view must show the same parts. Everything that differs is marked in the picture."""
    wrong = []; tiles = []
    for v in sheet.views():
        deep,who,names = builder.outermost(v,lambda n: builder.sheet.id.get(n.split(".")[0]) is not None or n.startswith("body_"))
        own = lambda n: "neck" if n.startswith("body_") else n.split(".")[0]
        ids = np.array([0]+[sheet.id.get(own(n),0) for n in names]); got = ids[who]; want = sheet.owner[v]
        same = {i+1:base(n) for i,n in enumerate(sheet.names)}; kind = lambda q: np.array([-1]+[sorted(set(same.values())).index(same[i+1]) for i in range(len(same))])[q]
        g,w = kind(got),kind(want)
        off = (g!=w)
        # Narrower than this a difference is the width of a drawn line and of a splat.
        near = nd.binary_opening(off,np.ones((3,3)),iterations=max(2,round(builder.line)))
        lab,k = nd.label(near); pic = sheet.image[v].copy()*.35+160
        for j in range(1,k+1):
            m = lab==j; y,x = np.nonzero(m); s = int(m.sum())
            a = np.bincount(want[m]).argmax(); b = np.bincount(got[m]).argmax(); name = lambda i: sheet.names[i-1] if i else "nothing"
            pic[m] = (220,30,30)
            if a==0 and b:
                # Two views can disagree, as about the corners of a hem. What another view does show there is no mistake.
                n = names[np.bincount(who[m]).argmax()-1]; q = builder.parts[n]; x_,y_ = sheet.place(v,q["p"])
                c,r = np.clip(x_.astype(int),0,want.shape[1]-1),np.clip(y_.astype(int),0,want.shape[0]-1); on = m[r,c]
                if on.any() and own(n) in sheet.id:
                    face = q["n"][on]; votes = []
                    for o in sheet.views():
                        if o==v: continue
                        k_ = builder.sideways(own(n)) if o=="side" else own(n)
                        if k_ is None or not sheet.seen(o,k_): continue
                        look = abs(face[:,0]) if o=="side" else face[:,2]*(1 if o=="front" else -1); seen = look>.7
                        if seen.any(): votes.append((int(seen.sum()),float((sheet.look(sheet.field(o,k_),o,q["p"][on][seen])>-1).mean())))
                    if votes and sum(w for w,_ in votes)>.5*on.sum() and np.average([z for _,z in votes],weights=[w for w,_ in votes])>.9: continue
            if v=="front" and s>=.0005*(want>0).sum(): wrong.append(f"{v}: {name(b)} where {name(a)} is drawn, {s} px around {int(x.mean())},{int(y.mean())}")
        tiles.append(np.clip(pic,0,255).astype(np.uint8))
        if v=="front": continue
        for i,n in enumerate(sheet.names):
            m,h = want==i+1,g==kind(np.array([i+1]))[0]
            if m.sum()<.005*(want>0).sum(): continue
            if v=="back":
                if (h&m).sum()<.5*m.sum(): wrong.append(f"back: {n} is mostly missing, {(h&m).sum()/m.sum():.0%} of it shows")
                continue
            rows_ = np.flatnonzero(m.any(1)&h.any(1)); wide = lambda q: np.array([np.ptp(np.flatnonzero(q[y]))+1 for y in rows_])
            if len(rows_)<.5*m.any(1).sum(): wrong.append(f"side: {n} is mostly missing"); continue
            a,b = wide(m),wide(h); d = float(np.median(b-a)); span = lambda q,k: int(np.ptp(np.flatnonzero(q.any(k))))+1
            if builder.role(n)["shape"]=="flare" and span(m,0)>span(m,1):
                # A leaning plate is wider than high: one row up or down changes the width of a row much, although nothing is thicker. Its whole depth and height are compared.
                lab,_ = nd.label(h,np.ones((3,3))); h = np.isin(lab,np.setdiff1d(lab[m],[0])) # Only what is joined to the drawn place. The same skin shows elsewhere too.
                a = np.array([span(m,0)]); d = max((float(span(h,k)-span(m,k)) for k in (0,1)),key=abs)
            if abs(d)>max(2*builder.line+2,.1*np.median(a)): wrong.append(f"side: {n} is {abs(d):.0f} px too {'thick' if d>0 else 'thin'}, {np.median(a):.0f} px are drawn")
    Image.fromarray(np.concatenate(tiles,1)).save(out/"differences.png")
    return wrong


def bare_head(parts, rows, file, zoom=4.):
    """The head before hair and clothes are laid over it, from the front, 30 and 60 degrees and the side, with light from above in front.
    The shape shows in the light, not in the drawn colors."""
    from shared.gaussian_preview import _tile
    p,n,rgb = (np.vstack([q[k] for q in parts]).astype(float) for k in ("p","n","rgb")); size = np.concatenate([np.full(len(q["p"]),q["step"]*.8*zoom) for q in parts]); y0,y1 = rows
    keep = (p[:,1]>y0-5)&(p[:,1]<y1+5); p,n,rgb,size = p[keep],n[keep],rgb[keep],size[keep]; mid = (p.min(0)+p.max(0))/2; r = np.hypot(np.ptp(p[:,0]),np.ptp(p[:,2]))/2; out = []
    for turn in np.radians((0,30,60,90)):
        c,s = np.cos(turn),np.sin(turn); q = p-mid; x,ahead = q[:,0]*c-q[:,2]*s,q[:,0]*s+q[:,2]*c; light = .4+.6*np.clip((n[:,0]*s+n[:,2]*c)*.75-n[:,1]*.45,0,1)
        out.append(np.asarray(_tile((int(2*r*zoom)//2*2,int((y1-y0)*zoom)//2*2,np.argsort(ahead,kind="stable")[::-1],(x+r)*zoom,(p[:,1]-y0)*zoom,size,np.clip(rgb*light[:,None],0,255),np.full(len(p),.98)))))
    Image.fromarray(np.concatenate(out,1)).save(file)


def beside(sheet, parts, file, rows=None, zoom=1., step=1.25, skip=()):
    """The drawing over the model, view by view, at the same scale. rows limits both to a part of the height."""
    from shared.gaussian_preview import _tile
    p,n,rgb = (np.vstack([q[k] for m,q in parts.items() if m not in skip]) for k in ("p","n","rgb"))
    y0,y1 = rows or (0,next(iter(sheet.owner.values())).shape[0]); top,low = [],[]
    keep = (p[:,1]>y0-5)&(p[:,1]<y1+5); p,rgb = p[keep].astype(float),rgb[keep].astype(float)
    sigma = np.concatenate([np.full(len(q["p"]),q.get("step",step)*.8*zoom) for m,q in parts.items() if m not in skip])[keep]; solid = np.full(len(p),.98)
    for v in sheet.views():
        o = sheet.owner[v]; x,y = sheet.place(v,p); l,r = 0,o.shape[1]
        if rows:
            c = np.flatnonzero((o[int(y0):int(y1)]>0).any(0)); l,r = max(0,c[0]-5),min(o.shape[1],c[-1]+6)
        near = p[:,2] if v=="front" else -p[:,2] if v=="back" else -sheet.facing*p[:,0]
        w,h = int((r-l)*zoom)//2*2,int((y1-y0)*zoom)//2*2
        got = np.asarray(_tile((w,h,np.argsort(-near,kind="stable"),(x-l)*zoom,(y-y0)*zoom,sigma,rgb,solid)))
        size = got.shape[1],got.shape[0]
        top.append(np.asarray(Image.fromarray(sheet.drawn[v][int(y0):int(y1),l:r].astype(np.uint8)).resize(size,Image.Resampling.LANCZOS))); low.append(got)
    Image.fromarray(np.concatenate([np.concatenate(top,1),np.concatenate(low,1)],0)).save(file)
