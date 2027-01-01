"""Compare what was built with what was drawn, part by part and pixel by pixel."""
import re
from types import SimpleNamespace
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import geometry.shape as shape
import infer.sheet as drawn_sheet
from common.names import base
from contracts.schema import kept,read,save,stored
from common.solid import INTO,away,depth_map,views_of

TOWARD = dict(front=1,back=-1)
PLAIN = 30 # From this distance on two colors are seen as different at a glance.
SHARE = .02 # Up to this share of a part single pixels may differ, such as a shine.


TOWARDS = dict(front=[(0,0,1)],back=[(0,0,-1)],side=[(1,0,0),(-1,0,0)]) # Where the viewer stands. The side view stands for both sides of the body.


def colors(sheet, parts, builder, out):
    """How far the color of the model is from the drawn one: {view: {part: (pixels, how far off on average, share of them that is plainly another color)}}.
    Only pixels count that show the same part in both, away from the drawn line around it. The near arm at the side is compared where the front view has it, as it was placed. A place may be off by the width of that line."""
    found = {}; tiles = []; half = int(np.ceil(builder.line))
    for v in sheet.views():
        _,ids,_,_ = shown(sheet,builder,v); own = sheet.owner[v]; pic = sheet.image[v].astype(float); h,w = ids.shape; tot = np.zeros((h,w,3)); n_ = np.zeros((h,w))
        # The depth at a pixel comes from its own splats alone. With that of the pixels around it, a slanting surface would lose half of its pixels here.
        near = TOWARD.get(v,-sheet.facing); deep = np.full(ids.shape,-np.inf); lie = [(q,*at(sheet,v,q["p"],ids.shape),near*q["p"][:,INTO[v]]) for q in parts.values()]
        for _,r,c,ok,d in lie: np.maximum.at(deep,(r[ok],c[ok]),d[ok])
        for q,r,c,ok,d in lie: ok = ok&(d>=deep[r,c]-1); np.add.at(tot,(r[ok],c[ok]),q["rgb"][ok]); np.add.at(n_,(r[ok],c[ok]),1)
        model = tot/np.maximum(n_,1)[...,None]; off = np.min([np.linalg.norm(np.roll(pic,(dy,dx),(0,1))-model,axis=-1) for dy in range(-half,half+1) for dx in range(-half,half+1)],0); mark = pic*.35+160; found[v] = {}
        border = np.zeros(own.shape,bool); border[1:] |= own[1:]!=own[:-1]; border[:-1] |= own[:-1]!=own[1:]; border[:,1:] |= own[:,1:]!=own[:,:-1]; border[:,:-1] |= own[:,:-1]!=own[:,1:]
        inner = nd.distance_transform_edt(np.pad(~border,1))[1:-1,1:-1]+1; same = (inner>builder.line+1)&(own==ids)&(n_>0)
        for i in np.unique(own[same&(own>0)]): m = same&(own==i); bad = m&(off>PLAIN); found[v][sheet.names[i-1]] = int(m.sum()),round(float(off[m].mean()),1),round(float(bad.sum()/m.sum()),3); mark[m] = model[m]; mark[bad] = (220,30,30)
        tiles.append(np.concatenate([pic,mark],1).clip(0,255).astype(np.uint8))
    Image.fromarray(np.concatenate(tiles,1)).save(out/"colors.png")
    return found


def at(sheet, view, p, shape):
    """Row and column of points in a view, and which of them lie in the picture."""
    x,y = sheet.place(view,p); r,c = np.floor(y).astype(int),np.floor(x).astype(int); i,j = np.clip(r,0,shape[0]-1),np.clip(c,0,shape[1]-1); return i,j,(i==r)&(j==c)


def drawn_part(n):
    """The part of the drawing that a built part belongs to. Of the body itself the neck stands for the bare skin."""
    return re.sub("^body_.*","neck",n)


def outermost(sheet, builder, view):
    """The nearest point of all built parts at every pixel of a view, and which part it belongs to."""
    o = sheet.owner[view]; sign = TOWARD.get(view,-sheet.facing); names = list(builder.parts); deep = np.stack([np.full(o.shape,-np.inf),*(depth_map(builder.parts[n]["p"],o.shape,sheet,view,sign) for n in names)])
    return deep.max(0)*sign,deep.argmax(0),names


def shown(sheet, builder, view):
    """What the model shows at every pixel of a view: the built part, the part of the drawing it belongs to, the names of the built parts, and the depth."""
    cache = getattr(builder,"_shown",None)
    if cache is None: cache = builder._shown = {}
    if view not in cache:
        of = dict(neck=0)|sheet.id; deep,who,names = outermost(sheet,builder,view); cache[view] = (who,np.array([0]+[of[drawn_part(n)] for n in names])[who],names,deep) # A neck that is not drawn is skin that should not show.
    return cache[view]


def open_rows(owner, me, hides):
    """The rows in which both ends of a part are its own, and not where something that lies over it begins. me: its number."""
    m = owner==me; rows = np.flatnonzero(m.any(1)); wide = m.shape[1]; l,r = m[rows].argmax(1),wide-1-m[rows][:,::-1].argmax(1); over = np.r_[False,hides[:,me-1]]
    beyond = lambda x: np.where((x>=0)&(x<wide),owner[rows,np.clip(x,0,wide-1)],0); return rows[~over[beyond(l-1)]&~over[beyond(r+1)]]


def seen_better(sheet, builder, view, deep, who, got, names):
    """Pixels where another view tells more about the surface that shows here, and has the part at that place. Two views can disagree, as about the corners of a hem.
    The view that a surface faces more directly tells more about it."""
    out = np.zeros(who.shape,bool); faces = lambda q,v: (q["n"]@np.array(TOWARDS[v]).T).max(1)
    for i in np.unique(who[got>0]):
        n = names[i-1]; q = builder.parts[n]; r,c,on = at(sheet,view,q["p"],who.shape); on &= (who[r,c]==i)&(abs(q["p"][:,INTO[view]]-deep[r,c])<=1)
        for o,name in views_of(sheet,drawn_part(n)): m = on&(faces(q,o)>faces(q,view))&(sheet.look(sheet.field(o,name),o,q["p"])>-1); out[r[m],c[m]] = True
    return out


def compare(sheet, parts, builder, out, step):
    """What the model shows otherwise than the drawing: in every view the same three questions. Is another part seen at a place than the drawn one, does a drawn part fail to show near its place,
    and is it as wide as drawn where nothing covers its ends. Everything that differs is marked in the picture."""
    rows = []; tiles = []; slack = max(2,round(builder.line)) # Narrower than this a difference is the width of a drawn line and of a splat.
    kinds = ["nothing",*sorted({base(n) for n in sheet.names})]; kind = np.array([0]+[kinds.index(base(n)) for n in sheet.names])
    for v in sheet.views():
        who,got,names,deep = shown(sheet,builder,v); want = sheet.owner[v]; g,w = kind[got],kind[want]; pic = sheet.image[v]*.35+160
        lab,k = nd.label(nd.binary_opening((g!=w)&~((want==0)&seen_better(sheet,builder,v,deep,who,got,names)),np.ones((3,3)),iterations=slack)); pic[lab>0] = (220,30,30); tiles.append(np.clip(pic,0,255).astype(np.uint8))
        for j in range(1,k+1): m = lab==j; y,x = np.nonzero(m); a,b = (kinds[np.bincount(q[m]).argmax()] for q in (w,g)); rows.append((m.sum(),0,f"{v}: {b} where {a} is drawn, {int(m.sum())} px around {int(x.mean())},{int(y.mean())}"))
        for i in np.unique(want[want>0]):
            n = sheet.names[i-1]; m,h = want==i,got==i; lost = nd.binary_opening(m&(away(g==kind[i])>2*slack),np.ones((3,3)),iterations=slack); rows.append((lost.sum(),0,f"{v}: {n} does not show at {int(lost.sum())} of the {int(m.sum())} px where it is drawn")) # Further off than two such widths, one for either edge.
            y = np.flatnonzero(m.any(1)&h.any(1)); y = np.intersect1d(np.intersect1d(y,open_rows(want,i,sheet.hides[v])),open_rows(got,i,sheet.hides[v])) # How thick it is shows only where nothing covers one of its ends.
            a,b = (np.array([np.ptp(np.flatnonzero(q[r]))+1 for r in y]) for q in (m,h))
            if builder.roles[base(n)]["shape"]=="flare": a,b = (np.array([np.ptp(np.flatnonzero(q.any(0)))+1]) for q in (m,h)) # Of a leaning plate one row up or down changes the width of a row much, although nothing is wider. All of it is compared.
            d,wide = np.median(b-a),np.median(a); rows.append((abs(d),max(2*builder.line+2,.1*wide),f"{v}: the width of {n} differs by {d:+.0f} px from the {wide:.0f} px that are drawn"))
    Image.fromarray(np.concatenate(tiles,1)).save(out/"differences.png"); return [text for size,limit,text in rows if size>limit]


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
    parts = [parts[m] for m in sorted(parts.keys()-set(skip))]; p,rgb = (np.vstack([q[k] for q in parts]) for k in ("p","rgb"))
    y0,y1 = rows or (0,next(iter(sheet.owner.values())).shape[0]); top,low = [],[]
    keep = (p[:,1]>y0-5)&(p[:,1]<y1+5); p,rgb = p[keep].astype(float),rgb[keep].astype(float)
    sigma = np.concatenate([np.full(len(q["p"]),q.get("step",step)*.8*zoom) for q in parts])[keep]; solid = np.full(len(p),.98)
    for v in sheet.views():
        o = sheet.owner[v]; x,y = sheet.place(v,p); c = np.flatnonzero((o[int(y0):int(y1)]>0).any(0)); l,r = max(0,c[0]-5),min(o.shape[1],c[-1]+6)
        near = TOWARD.get(v,-sheet.facing)*p[:,INTO[v]]
        w,h = int((r-l)*zoom)//2*2,int((y1-y0)*zoom)//2*2
        got = np.asarray(_tile((w,h,np.argsort(-near,kind="stable"),(x-l)*zoom,(y-y0)*zoom,sigma,rgb,solid)))
        size = got.shape[1],got.shape[0]
        top.append(np.asarray(Image.fromarray(sheet.drawn[v][int(y0):int(y1),l:r].astype(np.uint8)).resize(size,Image.Resampling.LANCZOS))); low.append(got)
    Image.fromarray(np.concatenate([np.concatenate(top,1),np.concatenate(low,1)],0)).save(file)


def outlines(sheet, surfaces):
    """Per view and part: drawn pixels that nothing of the part reaches, and places where the part shows on the background. surfaces: {part: its corners}."""
    out = {}; stands = {k:dict(views_of(sheet,k)) for k in surfaces}
    for view,o in sheet.owner.items():
        far = away(o>0); out[view] = {}
        for n in [n for n in sheet.names if sheet.seen(view,n)]:
            p = np.vstack([np.zeros((0,3)),*(q for k,q in surfaces.items() if n in (k,stands[k].get(view)))]); own = o==sheet.id[n]; r,c,on = at(sheet,view,p,o.shape); got = np.zeros(o.shape,bool); got[r[on],c[on]] = True
            got = nd.binary_closing(np.pad(got,2),np.ones((3,3)))[2:-2,2:-2]; past = got&(o==0); out[view][n] = dict(drawn=int(own.sum()),missing=int((own&~got).sum()),outside=int(past.sum()),outside_by=round(float(far[past].max(initial=0)),1))
    return out


def on_surface(made, values):
    """How far the splats of every part lie from the surface that was settled for it, at most, in pixels."""
    return {n:float(np.abs(shape.out(values[n]["value"],q["p"]-np.asarray(values[n]["move"],float))).max()) for n,q in made.items()}


def from_above(ply, picture):
    from shared.gaussian_preview import preview
    from shared.ply_io import read_ply
    q = read_ply(ply)[0]; preview(np.stack([q[k] for k in q.dtype.names],1).astype(np.float32),picture,angles=(0,45,90,180))


def check(work, out):
    """The finished figure beside the drawing. It is read back from the files that were written."""
    cfg = read(work/"placed/placement.json"); floor,rows,table = cfg["floor"],cfg["parts"],cfg["table"]; got = stored(work/"placed/views.npz"); get = lambda k: {v:q for (v,_),q in got[k].items()}; made = {}
    sheet = drawn_sheet.Sheet(get("image"),get("owner"),got[""]["names",""].tolist(),cfg["axes"],get("hides"),get("alien")); sheet.drawn = get("drawn")
    for u in sorted({q["unit"] for q in rows.values()}):
        for n,f in read(out/"units"/u/"unit.json")["files"].items():
            with np.load(out/"units"/u/f) as z: d = z["data"]
            made[n] = dict(p=np.c_[d[:,0]*100,floor-d[:,2]*100,-d[:,1]*100],n=np.c_[d[:,3],-d[:,5],-d[:,4]],rgb=np.clip((d[:,6:9]*.28209479+.5)*255,0,255),step=float(np.exp(d[0,10])*100/.8),host=rows[n]["host"])
    alone = [n for n in made if drawn_part(n) not in {"neck",*sheet.id}]; figure = {n:q for n,q in made.items() if n not in alone}; b = SimpleNamespace(roles=table,parts=figure,line=cfg["line"]) # What is drawn on its own has no place in the views of the figure.
    crown = min(q["p"][:,1].min() for q in figure.values()); chin = cfg["joints"]["chin"][1]; skull = made["face"]["p"][:,1]
    beside(sheet,made,out/"compare.png",None,2.,1.,alone); beside(sheet,made,out/"compare_head.png",(max(0,crown-5),chin+.35*(chin-crown)),4.,1.,alone)
    bare_head([q for n,q in made.items() if rows[n]["unit"]=="body"],(skull.min()-5,skull.max()+.35*np.ptp(skull)),out/"bare_head.png")
    from_above(out/"full/static.ply",out/"preview.png"); from_above(out/"units/body/static.ply",out/"body.png")
    (out/"parts.png").write_bytes((work/"placed/owners.png").read_bytes()) # Which part every pixel was given to, those without a name as well.
    spacing = read(work/"placed/sampling.json")
    tone = colors(sheet,figure,b,out); save(out/"colors.json",tone); away = on_surface(made,kept(work/"placed/values.npz")); save(out/"outlines.json",outlines(sheet,{n:q["p"] for n,q in figure.items()}))
    bad = [*cfg["problems"],*compare(sheet,figure,b,out,1.),*(f"{v}: the color of {n} is off, {s:.0%} of it is plainly another color" for v,e in tone.items() for n,(_,_,s) in e.items() if s>SHARE),
           *(f"the splats of {n} lie up to {d:.1f} px off its surface" for n,d in away.items() if d>spacing[n])]
    save(out/"check.json",bad); print(f"DIFFERENCES: {len(bad)}",*bad,sep="\n")
