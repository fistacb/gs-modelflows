"""The numbered regions and pieces for the agent to look at: what the local models found, what they left out, and the places of one color in both.

Nothing here knows any kind of garment. The words to look for are the tagger's own tags, written as plain words.
Every pixel of a figure ends up in a numbered region, so nothing drawn can get lost.
"""
import common.assign as assign
from common.label import SAID
import numpy as np
import common.solid as solid_
from PIL import Image,ImageDraw
from scipy import ndimage as nd

SURE = .5  # SAM 3 was trained to answer yes at one half.
BODY = ("face","hair","neck","ear","eye","hand") # Everybody has these, so they are looked for whatever the tagger says.


def words(tags, views, items):
    """{figure: words}. A tag counts in every figure of the person, because each view hides something."""
    said = lambda ks: {t.replace("_"," ") for k in ks for t,s in tags[k].items() if s>=SAID and "(" not in t}
    person = set(tags)-set(items)
    return {k:sorted(said([k])) for k in tags}|dict.fromkeys(person,sorted(said(person)|set(BODY)))


def tiles(size, across=2):
    """Overlapping quarters of a figure, so that a small thing is also looked for enlarged, wherever it is."""
    w,h = size; tall = max(across,round(across*h/w)); out = []
    for j in range(tall):
        for i in range(across):
            l,t = i*w/(across+1)*1,j*h/(tall+1); out.append((int(l),int(t),min(w,int(np.ceil(l+2*w/(across+1)))),min(h,int(np.ceil(t+2*h/(tall+1))))))
    return out


def same(a, b): return (a&b).sum()/max((a|b).sum(),1)


def regions(rows, masks, solid, cell):
    """Numbered regions of one figure. Answers for the same thing become one region with all its words. The smaller of
    two answers lies in front. An answer of which less than half stays when the model's limit is moved a little marks no
    thing: words such as "standing" get those. What no answer covers is cut into connected pieces, which become regions without a word."""
    kept = []
    firm = lambda q: q.get("stable",1.)
    for i in sorted([i for i,q in enumerate(rows) if q["score"]>=SURE and firm(q)>=SURE],key=lambda i:-rows[i]["score"]*firm(rows[i])):
        m = masks[i]&solid
        twin = next((k for k in kept if same(k["mask"],m)>=SURE),None)
        if twin: twin["words"].setdefault(rows[i]["word"],rows[i]["score"])
        else: kept.append(dict(mask=m,words={rows[i]["word"]:rows[i]["score"]}))
    owner = np.zeros(solid.shape,int); kept.sort(key=lambda k:-k["mask"].sum())
    for i,k in enumerate(kept): owner[k["mask"]] = i+1
    for i,k in enumerate(kept):
        # Smaller answers took most of it, as of one for the whole figure. What is left is not one thing.
        if 2*(owner==i+1).sum()<k["mask"].sum(): owner[owner==i+1] = 0
    # Thinner than one answer of the model it is only the seam beside an answer, also where it hangs on something wider.
    for i in range(len(kept)): m = owner==i+1; owner[m&~solid_.opened(m,cell)] = 0
    out = [dict(words=k["words"]) for k in kept]
    lab,n = nd.label(solid_.opened(solid&(owner==0),cell),np.ones((3,3)))
    for i,s in enumerate(nd.find_objects(lab)):
        # Where drawn lines meet, a blot is left that is hardly wider than one answer. What is smaller than two and still a thing is looked for by its name.
        if nd.distance_transform_edt(np.pad(lab[s]==i+1,1)).max()<cell: continue
        out.append(dict(words={})); owner[s][lab[s]==i+1] = len(out)
    y,x = nd.distance_transform_edt(owner==0,return_distances=False,return_indices=True); owner = owner[y,x]*solid
    # Something else can run between two pieces of one answer. Each piece gets its own number, so that each can be named.
    for i in range(len(out)):
        lab,n = nd.label(owner==i+1,np.ones((3,3))); wide = [j+1 for j in range(n) if nd.distance_transform_edt(np.pad(lab==j+1,1)).max()>=cell]
        for j in sorted(wide,key=lambda j:-(lab==j).sum())[1:]: out.append(dict(words=out[i]["words"])); owner[lab==j] = len(out)
    alive = [i+1 for i in range(len(out)) if (owner==i+1).any()]; back = np.zeros(len(out)+1,int); back[alive] = np.arange(len(alive))+1
    return back[owner],[dict(id=f"r{j+1}",words=out[i-1]["words"],area=int((owner==i).sum())) for j,i in enumerate(alive)]


def cell_of(size):
    """How wide one answer of SAM 3 is in a picture of this size: it answers with 288 cells along it."""
    return max(size)/288


def middles(numbers, count):
    """For every number in a picture the row and the column that lie deepest inside of it, and how deep: the largest disc in it."""
    out = np.zeros((count,3))
    for i,s in enumerate(nd.find_objects(numbers,count)): t = nd.distance_transform_edt(np.pad(numbers[s]==i+1,1))[1:-1,1:-1]; y,x = np.unravel_index(t.argmax(),t.shape); out[i] = y+s[0].start,x+s[1].start,t[y,x]
    return out


def pieces(image, owner, solid, cell, ids):
    """The regions cut into pieces: pixels of one region and of one color that hang together. ids: the names of the regions. Returns the number of the piece for every pixel, and a row for every piece.
    What is smaller than one answer of SAM 3 gets no number, and neither do the drawn lines. In every region the largest piece comes first.
    beside: the pieces around it, with the length of the border in pixels. For this alone a pixel without a number counts with the nearest piece, since mostly a drawn line runs between two pieces."""
    drawn = assign.halfway(image,solid); lab = assign.areas(image,drawn).reshape(owner.shape); part = assign.connected((lab>=0)&(owner>0),lambda p,q: (lab[p]==lab[q])&(owner[p]==owner[q]))
    names,first,size = np.unique(part,return_index=True,return_counts=True); ok = (names>=0)&(size>=cell*cell); names,size,of = names[ok],size[ok],owner.ravel()[first[ok]]
    order = np.lexsort((-size,of)); names,size,of = names[order],size[order],of[order]; number = np.zeros(part.size+1,int); number[names] = np.arange(len(names))+1; out = number[part].reshape(owner.shape); nth = np.arange(len(of))-np.searchsorted(of,of)+1 # Outside of all pieces part is -1: the last place, which stays 0.
    j,i = nd.distance_transform_edt(out==0,return_distances=False,return_indices=True); near = np.where(drawn,out[j,i],0); a,b = (np.concatenate([near[p].ravel(),near[q].ravel()]) for p,q in ((np.s_[1:],np.s_[:,1:]),(np.s_[:-1],np.s_[:,:-1])))
    border = (a!=b)&(a>0)&(b>0); pairs,length = np.unique(np.sort(np.stack([a[border],b[border]],1),1),axis=0,return_counts=True); name = [f"{ids[r-1]}.{n}" for r,n in zip(of,nth)]; beside = [{} for _ in name]
    for (p,q),n in zip(pairs-1,length.tolist()): beside[p][name[q]] = beside[q][name[p]] = n
    a = np.asarray(image); at = middles(out,len(name)); boxes = nd.find_objects(out,len(name))
    return out,[dict(id=n,region=ids[of[k]-1],area=int(size[k]),box=[s[1].start,s[0].start,s[1].stop,s[0].stop],color=np.median(a[s][out[s]==k+1],0).tolist(),radius=float(at[k,2]),beside=beside[k]) for k,(n,s) in enumerate(zip(name,boxes))]


def picture(image, numbers, ids, out):
    """The drawing with the border and the name of everything that has a number, for the agent. It is enlarged at least twice, and as far as it takes to keep the names apart."""
    at = middles(numbers,len(ids))[:,:2]; pen = ImageDraw.Draw(Image.new("RGB",(1,1))); size = np.array([np.subtract(q[2:],q[:2])+1 for q in (pen.textbbox((0,0),n,anchor="mm") for n in ids)]).reshape(-1,2)
    with np.errstate(divide="ignore"): need = ((size[:,None]+size[None])/2/abs(at[:,None]-at[None])[...,::-1]).min(-1)
    need[np.diag_indices(len(ids))] = 0; scale = int(np.ceil(need.max(initial=2))); edge = int(np.ceil(size.max(initial=0)/2)) # The names may reach over the edge of the drawing.
    big = np.asarray(image.convert("RGB").resize((image.width*scale,image.height*scale),Image.Resampling.LANCZOS)).copy(); o = numbers.astype(np.int32).repeat(scale,0).repeat(scale,1); big[nd.minimum_filter(o,3)!=nd.maximum_filter(o,3)] = (255,0,0)
    page = Image.new("RGB",(big.shape[1]+2*edge,big.shape[0]+2*edge),"white"); page.paste(Image.fromarray(big),(edge,edge)); d = ImageDraw.Draw(page)
    for n,(y,x) in zip(ids,(at+.5)*scale+edge): d.rectangle(d.textbbox((x,y),n,anchor="mm"),fill="white"); d.text((x,y),n,fill="black",anchor="mm")
    page.save(out)
