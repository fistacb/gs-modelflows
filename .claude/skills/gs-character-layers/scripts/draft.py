"""A first list of regions for the agent to look at: what the local models found, and what they left out.

Nothing here knows any kind of garment. The words to look for are the tagger's own tags, written as plain words, and
later the nouns an agent adds. Every pixel of a figure ends up in a numbered region, so nothing drawn can get lost.
"""
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd

SAID = .35 # The threshold the tagger's author publishes for general tags.
SURE = .5  # SAM 3 was trained to answer yes at one half.
BODY = ("face","hair","neck","ear","eye","hand") # Everybody has these, so they are looked for whatever the tagger says.


def words(tags, views, items):
    """{figure: words}. A tag counts in every figure of the person, because each view hides something."""
    said = lambda ks: {t.replace("_"," ") for k in ks for t,s in tags[k].items() if s>=SAID and "(" not in t and any(c.isalpha() for c in t)}
    person = [k for k in tags if k not in items]; every = said(person)
    return {k:sorted(every|set(BODY)) if k in person else sorted(said([k])) for k in tags}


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
        if not m.any(): continue
        twin = next((k for k in kept if same(k["mask"],m)>=SURE),None)
        if twin: twin["words"].setdefault(rows[i]["word"],rows[i]["score"])
        else: kept.append(dict(mask=m,words={rows[i]["word"]:rows[i]["score"]}))
    owner = np.zeros(solid.shape,int); kept.sort(key=lambda k:-k["mask"].sum())
    for i,k in enumerate(kept): owner[k["mask"]] = i+1
    for i,k in enumerate(kept):
        # Smaller answers took most of it, as of one for the whole figure. What is left is not one thing.
        if 2*(owner==i+1).sum()<k["mask"].sum(): owner[owner==i+1] = 0
    # Thinner than one answer of the model it is only the seam beside an answer, also where it hangs on something wider.
    def thick(m):
        d = nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]; return m&(nd.distance_transform_edt(2*d<cell)<cell/2+1) if (2*d>=cell).any() else np.zeros_like(m)
    for i in range(len(kept)): m = owner==i+1; owner[m&~thick(m)] = 0
    out = [dict(words=k["words"]) for k in kept]
    lab,n = nd.label(thick(solid&(owner==0)),np.ones((3,3)))
    for i,s in enumerate(nd.find_objects(lab)):
        # Where drawn lines meet, a blot is left that is hardly wider than one answer. What is smaller than two and still a thing is looked for by its name.
        if nd.distance_transform_edt(np.pad(lab[s]==i+1,1)).max()<cell: continue
        out.append(dict(words={})); owner[s][lab[s]==i+1] = len(out)
    seam = solid&(owner==0)
    if seam.any() and (owner>0).any():
        _,(y,x) = nd.distance_transform_edt(owner==0,return_indices=True); owner[seam] = owner[y,x][seam]
    # Something else can run between two pieces of one answer. Each piece gets its own number, so that each can be named.
    for i in range(len(out)):
        lab,n = nd.label(owner==i+1,np.ones((3,3))); wide = [j+1 for j in range(n) if nd.distance_transform_edt(np.pad(lab==j+1,1)).max()>=cell]
        for j in sorted(wide,key=lambda j:-(lab==j).sum())[1:]: out.append(dict(words=out[i]["words"])); owner[lab==j] = len(out)
    alive = [i+1 for i in range(len(out)) if (owner==i+1).any()]; back = np.zeros(len(out)+1,int); back[alive] = np.arange(len(alive))+1
    return back[owner],[dict(id=f"r{j+1}",words=out[i-1]["words"],area=int((owner==i).sum())) for j,i in enumerate(alive)]


def picture(image, owner, rows, out, scale=2):
    """The drawing with the border and the number of every region, for the agent."""
    big = image.convert("RGB").resize((image.width*scale,image.height*scale),Image.Resampling.LANCZOS)
    o = np.kron(owner,np.ones((scale,scale),int)); a = np.asarray(big).copy(); a[nd.grey_erosion(o,size=3)!=nd.grey_dilation(o,size=3)] = (255,0,0)
    page = Image.fromarray(a); d = ImageDraw.Draw(page)
    for i,q in enumerate(rows):
        t = nd.distance_transform_edt(o==i+1); y,x = np.unravel_index(t.argmax(),t.shape); b = d.textbbox((x,y),q["id"],anchor="mm")
        d.rectangle(b,fill="white"); d.text((x,y),q["id"],fill="black",anchor="mm")
    page.save(out)
