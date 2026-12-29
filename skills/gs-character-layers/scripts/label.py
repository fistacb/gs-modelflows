"""Give every drawn pixel one owner, from the answers of the local models alone.

The tagger tells the views apart and which kinds of parts there are. SAM 3 finds each part by its name.
Edges are then moved onto the drawn lines, so a mask of a coarse model ends where the drawing ends.
"""
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
import figures

ROLES = Path(__file__).resolve().parents[1]/"assets/roles.json"
# SAM 3 was trained to answer yes at one half.
SURE = .5


def read(p): return json.loads(Path(p).read_text(encoding="utf8"))


def roles(tags):
    """The kinds of parts the tagger announces. A tag counts in any figure, since each view hides something."""
    table = {k:v for k,v in read(ROLES).items() if k!="about"}
    said = {}
    for q in tags.values():
        for t,s in q.items(): said[t] = max(said.get(t,0),s)
    # A color in front of a tag names the same thing: green_capelet is a capelet.
    for t,s in list(said.items()):
        for k in range(1,t.count("_")+1):
            tail = t.split("_",k)[-1]; said[tail] = max(said.get(tail,0),s)
    level = .35 # The threshold the tagger's author publishes for general tags.
    out = {n:r for n,r in table.items() if r.get("always") or any(said.get(t,0)>=level for t in r.get("tags",[]))}
    out = {n:dict(r) for n,r in out.items() if not any(k in out for k in r.get("unless",[]))}
    for r in out.values():
        # Trousers are not found by the word for tights. The most particular of the sure tags decides which word is asked.
        q = [t for t in r.get("called",{}) if said.get(t,0)>=level]
        if q: r["words"] = [r["called"][q[0]]]
    return out


def name_views(tags):
    """front, side, back and separate items, by what the tagger says about the pose."""
    get = lambda k,*q: max(tags[k].get(t,0) for t in q)
    left = [k for k in tags if get(k,"no_humans")<.5]
    items = [k for k in tags if k not in left]
    if not left: raise ValueError("no person on the sheet")
    out = {}
    for name,words in (("back",("from_behind","facing_away")),("side",("from_side","profile"))):
        best = max(left,key=lambda k:get(k,*words))
        if get(best,*words)>=.35 and len(left)>1: out[name] = best; left.remove(best)
    out["front"] = max(left,key=lambda k:get(k,"looking_at_viewer","straight-on","solo"))
    return out,items


def plan_words(tags, out):
    """What SAM 3 has to look for in every figure."""
    views,items = name_views(tags)
    have = roles(tags); plan = {}
    for k in tags:
        mine = {n:r for n,r in have.items() if (r["on"]=="prop")==(k in items) and (k!=views.get("back") or r.get("behind",True))}
        whole = [w for r in mine.values() if "near" not in r for w in r["words"]]
        groups = {}
        for r in mine.values():
            for w in r["words"] if "near" in r else []: groups.setdefault(tuple(sorted({q for n in r["near"] if n in mine for q in mine[n]["words"]})),[]).append(w)
        zooms = []
        for near,words in groups.items():
            if not near: continue
            # Small parts around the same place share one enlarged picture.
            same = next((z for z in zooms if set(z["around"])&set(near)),None)
            if same: same["around"] = sorted(set(same["around"])|set(near)); same["words"] = sorted(set(same["words"])|set(words))
            else: zooms.append(dict(around=list(near),words=sorted(set(words))))
        plan[k] = dict(whole=sorted(set(whole)),zooms=zooms)
    Path(out).write_text(json.dumps(plan,indent=1),encoding="utf8")
    return plan


def masks_of(folder, view):
    """All candidates of a figure: rows with word, score and scope, and their masks."""
    rows = read(Path(folder)/"found.json")["found"][view] if (Path(folder)/"found.json").exists() else None
    with np.load(Path(folder)/f"{view}.npz") as z: bits = z["bits"]
    return rows,bits


def claims(rows, masks, table, fg, pic=None, skin=None, pairs=False):
    """What each kind of part claims. An enlarged picture knows a small part better than the whole one."""
    out = []
    whole = lambda n: np.logical_or.reduce([np.zeros(fg.shape,bool)]+[m for q,m in zip(rows,masks) if q["word"] in table[n]["words"] and q["score"]>=SURE]) if n in table else np.zeros(fg.shape,bool)
    for n,r in table.items():
        if r["shape"]=="mark": continue
        hit = [i for i,q in enumerate(rows) if q["word"] in r["words"] and q["score"]>=SURE]
        near = [i for i in hit if rows[i]["scope"]!="whole"]
        hit = near or hit
        parent = np.logical_or.reduce([whole(k) for k in r["near"]]) if "near" in r else None
        if parent is not None and parent.any():
            # A small part sits on the thing it was looked for around. Far from it the answer is something else.
            cell = max(fg.shape)/288; reach = nd.distance_transform_edt(~parent)<=2*cell
            hit = [i for i in hit if (masks[i]&reach).any()]
            # Asked for a brim, the model may answer with the whole hat, and give the brim itself a lower score.
            # An answer that holds a smaller one, and is itself nothing but the thing around, names that thing.
            size = [m.sum() for m in masks]; scope = {rows[i]["scope"] for i in hit}
            every = [i for i,q in enumerate(rows) if q["word"] in r["words"] and q["scope"] in scope]
            def smaller(i):
                if (masks[i]&parent).sum()<.9*size[i]: return []
                return [j for j in every if j!=i and (masks[i]&masks[j]).sum()>=.9*size[j] and size[j]<.8*size[i] and (j in hit or size[j]>=.3*size[i])]
            for i in sorted(hit,key=lambda i:-size[i]):
                q = smaller(i)
                if q: hit = [j for j in hit if j!=i]; hit += [] if set(q)&set(hit) else [max(q,key=lambda j:rows[j]["score"])]
                # Where there is no brim or no buckle to see, the answer is only the thing around.
                elif (masks[i]&parent).sum()>.7*(masks[i]|parent).sum(): hit = [j for j in hit if j!=i]
        if pairs and r.get("limb") and hit:
            # Arms and legs come in pairs. Of the second one a weaker answer is enough, if it is about as large and at the mirrored place.
            a = np.logical_or.reduce([masks[i] for i in hit]); big = max(masks[i].sum() for i in hit); lab,_ = nd.label(a)
            if max((masks[i].sum() for i in hit))>.8*a.sum():
                scope = {rows[i]["scope"] for i in hit}
                other = [i for i,q in enumerate(rows) if q["word"] in r["words"] and q["scope"] in scope and i not in hit and not (masks[i]&a).any() and .5*big<masks[i].sum()<2*big]
                y,x = np.nonzero(a); size = max(np.ptp(y),np.ptp(x)); at = lambda m: np.array([np.nonzero(m)[0].mean(),np.nonzero(m)[1].mean()])
                there = np.array([y.mean(),mirror(fg)-x.mean()]); other = [i for i in other if np.linalg.norm(at(masks[i])-there)<size]
                if other: hit.append(max(other,key=lambda i:rows[i]["score"]))
        for i in hit:
            m = masks[i]&fg
            if m.any() and (skin is None or not r.get("skin") or like_skin(pic,m,skin,[q for k,q,_ in out if not table[k].get("skin")]+[masks[j]&fg for j,q in enumerate(rows) if q["score"]>=SURE and any(q["word"] in t["words"] and not t.get("skin") and t["shape"]!="mark" for t in table.values())])): out.append((n,m,rows[i]))
    return out


def mirror(fg):
    """Twice the column of the middle: where the figure turned over covers itself best."""
    rim = fg.any(0).nonzero()[0]; w = fg.shape[1]; best = None
    for twice in range(2*rim[0]+(rim[-1]-rim[0])//2,2*rim[-1]-(rim[-1]-rim[0])//2):
        x = twice-np.arange(w); ok = (x>=0)&(x<w); s = (fg[:,ok]&fg[:,x[ok]]).sum()
        if best is None or s>best[0]: best = s,twice
    return best[1]


def pair_up(found, table, pic, fg):
    """A small part of one arm or leg that the model missed on the other: looked for at the mirrored place, by its color."""
    a = np.asarray(pic,float); w = fg.shape[1]; twice = mirror(fg)
    mid = twice/2; x = np.clip(twice-np.arange(w),0,w-1); out = []
    for n in dict.fromkeys(q[0] for q in found):
        r = table[n]
        if not r.get("limb") or "near" not in r or r.get("skin"): continue
        own = np.logical_or.reduce([m for k,m,_ in found if k==n]); c = np.nonzero(own)[1]
        if min((c<mid).mean(),(c>=mid).mean())>.1: continue
        host = np.logical_or.reduce([np.zeros(fg.shape,bool)]+[m for k,m,_ in found if k in r["near"]])&~own
        if not host.any(): continue
        size = np.sqrt(own.sum()); mine,other = np.median(a[own],0),np.median(a[host],0)
        near = nd.distance_transform_edt(~own[:,x])<size/2
        like = near&fg&~own&(np.linalg.norm(a-mine,axis=2)<np.linalg.norm(a-other,axis=2))
        like = nd.binary_closing(nd.binary_opening(like,iterations=1),iterations=2)&fg; lab,k = nd.label(like)
        if not k: continue
        z = lab==1+np.argmax(np.bincount(lab.ravel())[1:])
        if .5*own.sum()<z.sum()<2*own.sum(): out.append((n,nd.binary_fill_holes(z)&fg,dict(word=n,score=0.,scope="mirrored")))
    return found+out


def like_skin(pic, m, skin, others):
    """A bare neck or hand has the color of the face, and not that of the cloth that the model finds in the same place."""
    a = np.asarray(pic,float); mine = np.median(a[m],axis=0); d = np.linalg.norm(mine-skin)
    for q in others:
        if (q&m).sum()>.5*m.sum() and (q&~m).sum()>m.sum() and np.linalg.norm(mine-np.median(a[q&~m],axis=0))<d: return False
    return True


def settle(found, names, shape, eyes=()):
    """Where claims overlap the smaller thing lies in front: a band on a hat, a buckle on a belt."""
    owner,area = np.zeros(shape,int),np.full(shape,np.inf)
    # An eye that shows is part of the face, also where the answer for the hair runs over it.
    for n,m,_ in list(found)+[("face",m,None) for m in eyes]:
        s = m.sum(); win = m&(s<area); owner[win] = names.index(n)+1; area[win] = s
    return owner


def snap(image, owner, fg, found, names, cell):
    """Move every border onto the nearest strong change of color. cell is how coarse the masks are, in pixels."""
    smooth = np.stack([nd.gaussian_filter(np.asarray(image,float)[...,c],.7) for c in range(3)],-1)
    slope = np.sqrt(sum(nd.sobel(smooth[...,c],axis=k)**2 for c in range(3) for k in (0,1)))
    slope = np.clip(slope/np.quantile(slope[fg],.99),0,1)
    seeds = np.zeros(owner.shape,np.int32)
    for i in range(1,len(names)+1):
        lab,n = nd.label(owner==i)
        for j,s in enumerate(nd.find_objects(lab)):
            m = np.pad(lab[s]==j+1,1); d = nd.distance_transform_edt(m)[1:-1,1:-1]
            if m.sum()<cell*cell: continue # Smaller than one answer of the model.
            seeds[s][d>min(cell,.6*d.max())] = i
    seeds[~fg] = len(names)+1
    out = nd.watershed_ift((slope*65535).astype(np.uint16),seeds,np.ones((3,3)))
    out[~fg] = 0; out[out>len(names)] = 0
    return out


def tips(image, owner, names, table, eyes, cell):
    """Locks of hair are drawn to a point, finer than one answer of the model, so their ends are missed on skin. What has
    the color of the hair next to it, and not that of the skin next to it, is hair. Eyes and brows can be of the same
    color, so the columns of an eye are left alone from its lower edge upward."""
    a = np.stack([nd.gaussian_filter(np.asarray(image,float)[...,c],.5) for c in range(3)],-1); out = owner.copy()
    hair = np.isin(owner,[names.index(n)+1 for n in names if table[n]["shape"]=="hair"])
    skin = np.isin(owner,[names.index(n)+1 for n in names if table[n].get("skin") or n=="face"])
    if not hair.any() or not skin.any(): return out
    keep = np.zeros(owner.shape,bool)
    for m in eyes:
        if m.any(): y,x = np.nonzero(m); w = round(np.ptp(x)/4+cell); keep[:y.max()+round(cell)+1,max(0,x.min()-w):x.max()+w+1] = True
    def local(m):
        m = nd.binary_erosion(m,iterations=2)&~keep; w = nd.gaussian_filter(m.astype(float),3*cell)
        return np.stack([nd.gaussian_filter(a[...,c]*m,3*cell) for c in range(3)],-1)/np.maximum(w,1e-6)[...,None],w>1e-4
    (h,near),(k,_) = local(hair),local(skin)
    apart = np.linalg.norm(h-k,axis=2); like = skin&near&~keep&(np.linalg.norm(a-h,axis=2)<.4*apart)
    lab,n = nd.label(like,np.ones((3,3))); size = np.bincount(lab.ravel()); size[0] = 0
    move = (size>=cell*cell)[lab]
    out[move] = names.index(next(n for n in names if table[n]["shape"]=="hair"))+1
    return out


def close_holes(owner, cell):
    """Light spots inside one part, such as the white of an eye, have the color of the sheet but belong to the part.
    A hole between several parts, as between arm and body, stays open."""
    out = owner.copy(); lab,n = nd.label(owner==0)
    rim = set(np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]]))
    for i,s in enumerate(nd.find_objects(lab)):
        if i+1 in rim: continue
        s = tuple(slice(max(0,q.start-1),q.stop+1) for q in s); m = lab[s]==i+1
        if nd.distance_transform_edt(np.pad(m,1)).max()<cell:
            # Thinner than one answer of the model: a light spot on a border. It goes to the part beside it.
            _,(j,k) = nd.distance_transform_edt(owner[s]==0,return_indices=True); out[s][m] = owner[s][j,k][m]; continue
        around = owner[s][nd.binary_dilation(m,np.ones((3,3)))&~m]; around = around[around>0]
        if not len(around): continue
        c = np.bincount(around)
        # The drawn line around the spot can be split between neighbours, so most of the rim decides, not all of it.
        if c.max()>=.9*len(around): out[s][m] = c.argmax()
    return out


def drop_crumbs(owner, cell):
    """Specks smaller than one answer of the model go to the part around them."""
    out = owner.copy()
    for i in range(1,owner.max()+1):
        lab,n = nd.label(owner==i,np.ones((3,3)))
        if n<2: continue
        size = np.bincount(lab.ravel()); small = np.flatnonzero((size<max(cell*cell,.02*size[1:].sum()))&(size<.5*size[1:].max())); small = small[small>0]
        out[np.isin(lab,small)] = -1
    if (out<0).any():
        _,(y,x) = nd.distance_transform_edt(out<=0,return_indices=True); out = np.where(out<0,out[y,x],out)
    return out


def foreign(before, after):
    """Specks that lie in the middle of their new owner show something in front of it, so their color is not its own.
    One along its border is its own edge, such as a trim."""
    out = np.zeros(before.shape,bool); lab,_ = nd.label(before!=after,np.ones((3,3)))
    for i,s in enumerate(nd.find_objects(lab)):
        s = tuple(slice(max(0,q.start-2),q.stop+2) for q in s); m = lab[s]==i+1; rim = after[s][nd.binary_dilation(m,iterations=2)&~m]
        if len(rim) and (rim==np.bincount(after[s][m]).argmax()).mean()>.7: out[s] |= m
    return out


def far_limbs(found, table, owner, names):
    """Pixels of the far arm or leg in a side view: the smaller of two separate answers for one kind of limb."""
    out = np.zeros(owner.shape,bool)
    for n in names:
        q = sorted([m for k,m,_ in found if k==n],key=lambda m:-m.sum()) if table[n].get("limb") else []
        for m in q[1:]:
            if (m&q[0]).sum()<.5*m.sum():
                # Every pixel of the part goes to the nearer of the two.
                d = lambda a: nd.distance_transform_edt(~a)
                out |= (owner==names.index(n)+1)&(d(m&~q[0])<d(q[0]))
    return out


COLORS = [tuple(int(255*q) for q in __import__("colorsys").hsv_to_rgb((i*.381966)%1,.55+.4*(i%2),1-.35*((i//2)%2))) for i in range(64)]


def picture(crops, owners, names, out, scale=1.):
    """The owners over the drawing, with a list of colors, for a person to check."""
    tiles = []
    for v,im in crops.items():
        a = np.asarray(im,float); o = owners[v]
        c = np.array([(255,255,255)]+COLORS[:len(names)],float)[o]
        edge = nd.grey_erosion(o,size=3)!=nd.grey_dilation(o,size=3)
        mix = np.where(edge[...,None],0,.35*a+.65*c)
        tiles.append(Image.fromarray(np.where((o==0)[...,None]&~edge[...,None],a,mix).astype(np.uint8)))
    w,h = sum(t.width for t in tiles)+150,max(t.height for t in tiles)
    page = Image.new("RGB",(w,h),"white"); x = 0
    for t in tiles: page.paste(t,(x,0)); x += t.width
    d = ImageDraw.Draw(page)
    for i,n in enumerate(names):
        d.rectangle((x+8,8+i*18,x+20,20+i*18),fill=COLORS[i]); d.text((x+26,8+i*18),n,fill="black")
    page.save(out)
