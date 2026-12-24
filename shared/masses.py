"""Hair as one mass: its outside measured from every view, and a check of the finished hair against each drawing.

Locks placed one by one give no volume. The outside comes first, then every lock lies on it.
"""
import fnmatch
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from .drawing_parts import simplify, spans
from .fidelity import drawn, owner, placed
from .size_report import kept, views


def pooled(label, names, members):
    """The label map with all members as one part."""
    ids = [names.index(n)+1 for n in members if n in names]
    return (np.where(np.isin(label,ids),ids[0],label),ids[0]) if ids else (label,None)


def core(mask, figure):
    """The mass without flying locks: whatever stands out of the figure and is thin for the size of the mass.

    Hair between a flower and the face is narrow too, but it does not end at the background, so it stays."""
    size = np.ptp(np.flatnonzero(mask.any(1)))+1
    r = max(1,int(round(.02*size)))
    y,x = np.mgrid[-r:r+1,-r:r+1]
    kept = mask&nd.binary_opening(figure,structure=x*x+y*y<=r*r)
    return kept if kept.any() else mask


def loosens(mask):
    """The height below which a mass falls apart into single tips, or None. Seen from behind, where nothing covers it.

    Below it less than half of the width is hair, so one closed body there would be a board between the tips."""
    ys = np.flatnonzero(mask.any(1))
    if len(ys)<3:
        return None
    ys = np.arange(ys[0],ys[-1]+1)
    span = np.array([np.ptp(np.flatnonzero(mask[y]))+1 if mask[y].any() else 0 for y in ys])
    part = mask[ys].sum(1)/np.maximum(span,1)
    # Single gaps do not end the mass.
    part = nd.median_filter(part,size=max(3,len(ys)//30|1),mode="nearest")
    # The last tip alone is dense too, but it is not the mass.
    full = np.flatnonzero((part>=.5)&(span>=span.max()/2))
    return int(ys[full[-1]]) if len(full) and full[-1]<len(ys)-1 else None


def volume(labels, used, members, tolerance=1., inked=None, tips=False):
    """rows [y, left, right, rear, front] of the outside of several parts together.

    tips: go on to the ends of the single tips, as a guide for them. Otherwise the mass ends where they separate.
    inked: per view, the pixels that are not background, so that loops of hair stay open.
    used: the views with their strokes. front needs origin when there is a back view. side needs origin and facing.
    The front view decides the width wherever the background shows its edge. Elsewhere the back view may show more."""
    found = {}
    for v,label in labels.items():
        one,n = pooled(label,list(used[v]["strokes"]),members)
        if n:
            figure = (label>0)&(inked[v] if inked else True)
            keep = core((one==n)&figure,figure)
            # What was cut off is neither hair nor a cover: the mass ends there at the background.
            found[v] = spans(np.where((one==n)&~keep,0,one),n)
    if "front" not in found or "side" not in found:
        raise ValueError(f"{', '.join(members)}: a volume needs strokes in the front and the side view")
    side = used["side"]
    tops = [min(found[v]) for v in ("front","side")]
    ends = [max(found[v]) for v in found]
    ys = np.arange(min(tops),max(ends)+1)
    def edge(v, k):
        """An edge of the mass at every height, and where the background shows it."""
        y = np.array(sorted(found[v]))
        raw = np.array([found[v][q] for q in y],float)
        return np.interp(ys,y,raw[:,k]+(k==1)),np.interp(ys,y,raw[:,2+k]==0,left=0,right=0)>.5
    width = [edge("front",0),edge("front",1)]
    if "back" in found:
        for at in ("front","back"):
            if "origin" not in used[at]:
                raise ValueError(f"{at}: give origin, the image x of the middle of the body")
        middle = used["front"]["origin"]+used["back"]["origin"]
        for i,wider in ((0,np.minimum),(1,np.maximum)):
            (a,shown),(b,free) = width[i],edge("back",1-i)
            b = middle-b
            # A flower or a ribbon hides this edge in front. The back view may show it, or at least more of it.
            width[i] = np.where(shown,a,wider(a,b)),shown|free
    if "origin" in used["front"]:
        # A hat may hide one edge in both views. Heads are alike on both sides.
        (l,lit),(r,rit) = width
        far = 2*used["front"]["origin"]
        width = [(np.where(~lit&rit,np.minimum(l,far-r),l),lit|rit),(np.where(~rit&lit,np.maximum(r,far-l),r),lit|rit)]
    k = (0,1) if side["facing"]==1 else (1,0)
    deep = []
    for i,wider in zip(k,(np.minimum,np.maximum)):
        e,shown = edge("side",i)
        if not shown.any():
            # A hood hides this edge everywhere. The furthest hair in sight is the least there must be.
            shown = e==(e.min() if i==0 else e.max())
        deep.append([(e-side["origin"])*side["facing"],shown,wider])
    half = (width[1][0]-width[0][0])/2
    for one in deep:
        e,shown,wider = one
        if shown.any():
            # Where a sleeve or the body covers this edge, the hair goes on below it.
            one[0] = np.where(shown,e,wider(e,np.interp(ys,ys[shown],e[shown])))
    for one,other in (deep,deep[::-1]):
        e,shown,wider = one
        if shown.any() and not shown[0]:
            # Under a hat the head closes to the rear at the same pace as to the sides.
            n = int(np.argmax(shown))
            middle = (e[n]+other[0][n])/2
            e[:n] = middle+(e[n]-middle)*np.minimum(half[:n]/max(half[n],1),1)
    table = np.c_[width[0][0],width[1][0],deep[0][0],deep[1][0]].astype(float)
    # The tips and gaps of single locks do not shape the mass.
    near = max(3,len(ys)//30|1)
    table = nd.gaussian_filter1d(nd.median_filter(table,size=(near,1),mode="nearest"),near/4,axis=0,mode="nearest")
    # Neither do the waves along hanging hair: as sections they would run around the whole body like rings.
    # The crown keeps its measured curve, so this sets in over the first quarter of the height.
    calm = nd.gaussian_filter1d(table,len(ys)/16,axis=0,mode="nearest")
    hangs = ((ys-ys[0])/max(len(ys)/4,1)-1).clip(0,1)[:,None]
    table = table*(1-hangs)+calm*hangs
    table = np.c_[ys,table]
    if "back" in labels and not tips:
        one,n = pooled(labels["back"],list(used["back"]["strokes"]),members)
        end = loosens((one==n)&(inked["back"] if inked else True)) if n else None
        if end is not None and (ys<=end).sum()>2:
            table = table[ys<=end]
            ys = ys[ys<=end]
    return np.round(table[simplify(table,max(tolerance,.01*len(ys)))],1).tolist()


def check(cloud, cfg, parts, load, path=None):
    """Compare each mass with the drawn one, per view: overlap, and the largest places that are short or too much.

    cfg["reference"]["masses"] = {name: {"parts": ["hair_*"], "front": "mask.png", "side": .., "back": ..}}"""
    spec,used = views(cfg)
    masses = (spec or {}).get("masses",{})
    result,strips = {},[]
    if not masses:
        return result
    sheet = load(spec["sheet"],"RGBA")
    index = np.concatenate([np.full(p["stop"]-p["start"],i) for i,p in enumerate(parts.values())])
    data = kept(np.c_[cloud,index],spec,parts)
    q,index = data[:,:17],data[:,17].astype(int)
    names = list(parts)
    for mass,item in masses.items():
        if set(item)-{"parts","front","side","back"} or not item.get("parts"):
            raise ValueError(f"reference masses {mass}: parts, and a mask for front, side or back")
        own = [i for i,n in enumerate(names) if any(fnmatch.fnmatchcase(n,p) for p in item["parts"])]
        if not own:
            raise ValueError(f"reference masses {mass}: no part matches {item['parts']}")
        for name in [v for v in used if v in item]:
            view = used[name]
            l,t,r,b = view.get("crop",[0,0,sheet.shape[1],sheet.shape[0]])
            want = load(item[name],"L")
            if want.shape!=sheet.shape[:2]:
                raise ValueError(f"reference masses {mass}: {item[name]} must have the size of the sheet")
            want = want[t:b,l:r]>127
            x,y,away,radius = placed(q,cfg,name,view)
            front = owner(x-l,y-t,away,radius,index,want.shape)
            have = np.isin(front,own)
            have = nd.binary_closing(have,iterations=2)|have
            # Differences as thin as the disagreement between two drawings do not count.
            size = np.ptp(np.flatnonzero(want.any(1)))+1
            thin = max(1,round(.02*size))
            places = []
            for kind,mask in (("missing",want&~have),("too much",have&~want)):
                blobs,_ = nd.label(nd.binary_opening(mask,iterations=thin))
                for i,box in enumerate(nd.find_objects(blobs),1):
                    share = (blobs[box]==i).sum()/want.sum()
                    cy,cx = nd.center_of_mass(blobs==i)
                    k = view.get("scale",1)
                    places.append(dict(kind=kind,at=[round(cx+l),round(cy+t)],
                                       y=round((cy+t-view.get("offset_y",0))/view.get("scale_y",k)),share=round(float(share),3)))
            places.sort(key=lambda p:-p["share"])
            result.setdefault(mass,{})[name] = dict(overlap=round(float((want&have).sum()/(want|have).sum()),3),places=places[:6])
            if path is not None:
                strips.append((f"{mass} {name}",sheet[t:b,l:r,:3],drawn(q,x-l,y-t,away,radius,want.shape)[0],want,have,places[:6],(l,t)))
    if path is not None and strips:
        draw(strips,path)
    return result


def draw(strips, path, height=640):
    """Drawing, model, and both masses: red is drawn hair the model lacks, blue is model hair the drawing lacks."""
    rows = []
    for title,image,model,want,have,places,(l,t) in strips:
        ys,xs = np.nonzero(want|have)
        m = 12
        box = [max(0,xs.min()-m),max(0,ys.min()-m),min(want.shape[1],xs.max()+m),min(want.shape[0],ys.max()+m)]
        k = height/(box[3]-box[1])
        both = np.full((*want.shape,3),255.)
        both[want&have] = 150
        both[want&~have] = [225,40,40]
        both[have&~want] = [40,110,230]
        cells = [Image.fromarray(np.uint8(np.clip(a,0,255))).crop(box).resize((round((box[2]-box[0])*k),height),Image.LANCZOS) for a in (image,model,both)]
        row = Image.new("RGB",(sum(c.width+8 for c in cells),height+8),"white")
        x = 0
        for c in cells:
            row.paste(c,(x,0)); x += c.width+8
        pen = ImageDraw.Draw(row)
        pen.text((4,4),title,fill="black",stroke_fill="white",stroke_width=2,font_size=18)
        for n,p in enumerate(places,1):
            u,v = (p["at"][0]-l-box[0])*k+2*(cells[0].width+8),(p["at"][1]-t-box[1])*k
            pen.text((u,v),str(n),fill="black",stroke_fill="white",stroke_width=3,font_size=20,anchor="mm")
        rows.append(row)
    out = Image.new("RGB",(max(r.width for r in rows),sum(r.height for r in rows)),"white")
    y = 0
    for r in rows:
        out.paste(r,(0,y)); y += r.height
    out.save(path)
