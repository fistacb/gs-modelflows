"""Everything that is read off the drawing once the parts are known. One file holds it: measurements.json.

Nothing is guessed here. What a view does not show is null, together with the reason, and is left to the estimation.
Lengths are pixels of the sheet: X to the viewer's right from the middle of the front view, Y down, Z toward the viewer.
"""
import numpy as np
from scipy import ndimage as nd
import assign,branch,solid
import sheet as drawn_sheet
from shapes import BODY,CLOTH,SWELLS,LOCKS,PIECES,WHOLE

ROUND = np.ones((3,3),bool)
FACE = dict(outline=range(0,5),brow_right=range(5,8),brow_left=range(8,11),eye_right=range(11,17),eye_left=range(17,23),nose=[23],mouth=range(24,28))


def known(value, real):
    """What is hidden is given as null."""
    return value if real else None


def split(values):
    """The emptiest split of numbers into two groups: the one that keeps both most alike in themselves. The largest of the lower group."""
    v = np.sort(values); n = np.arange(1,len(v)); left = np.cumsum(v)[:-1]; return v[(left**2/n+(v.sum()-left)**2/(len(v)-n)).argmax()]


def big(m, weight=None):
    """The largest piece of a region."""
    lab,_ = nd.label(m); size = np.bincount(lab.ravel(),weight); size[0] = 0; return m&(lab==size.argmax())


def ridges(image, own, line):
    """How much darker every pixel is than both of its sides, and how far that line runs across, 0 to 1. A line from top to bottom gives 0."""
    a = np.asarray(image,float).mean(-1); a = np.where(own,a,np.median(a[own])); yy,xx,xy = (nd.gaussian_filter(a,max(line/2,.7),order=o) for o in ((2,0),(0,2),(1,1)))
    half = np.sqrt(((yy-xx)/2)**2+xy**2); return np.clip((yy+xx)/2+half,0,None)*own,np.clip(.5+(yy-xx)/np.maximum(4*half,np.finfo(float).tiny),0,1)


def lying(sheet, view, name):
    """The pixels of a part, of what lies further in than it, and of what lies over it."""
    o = sheet.owner[view]; i = sheet.id[name]-1; return o==i+1,np.r_[False,sheet.hides[view][i]][o],np.r_[False,sheet.hides[view][:,i]][o]


def other_half(sheet, view, name, line):
    """Where a part that goes around something is open or ends, one looks past what it goes around at the inside of its other half.
    Those pixels say nothing about the half that is nearer.
    The nearer half is one cloth: it hangs together from where it begins, at the paper or at what lies over it, and goes on behind what lies over it.
    What a drawn line or something further in cuts off from it, and what lies beside something further in, is the other half."""
    own,inner,over = lying(sheet,view,name); pic = np.asarray(sheet.image[view],float)[...,:3]; r = int(np.ceil(line))+1
    down = lambda m: np.pad(m,((1,0),(0,0)))[:-1]; past = lambda m,shape: nd.binary_dilation(m,np.ones(shape),r) # r: over the line that is drawn between two parts.
    lab,k = nd.label(own&(assign.ink(pic,sheet.owner[view]>0)<.5)|past(over,(3,3))&(own|over)); begin = own&~down(own)&~down(inner)
    kind = np.zeros(k+1,np.int16); kind[lab[own&past(inner,(1,3))]] = 2; kind[lab[own&nd.binary_dilation(begin,[[0],[0],[1]],2*r,mask=own|begin)]] = 1; kind[0] = 0
    # What is left, such as the lines themselves, goes to the half that it is reached from without crossing darker ones.
    ink = (pic.max()-pic.mean(-1))*own; return own&(nd.watershed_ift((np.iinfo(np.uint8).max*ink/max(ink.max(),1.)).astype(np.uint8),np.where(own,kind[lab],-1).astype(np.int16),np.ones((3,3),int))==2)


def lines(sheet, view, name, half=None):
    """Where the part begins and ends in every column. Its own pixels speak for a stretch of the column, and those of what does not lie over it against one:
    the stretch most of them agree on is the part. Paper between two of its stretches says nothing: the outline turns away there and comes back.
    What lies over it hides how far it goes, so an end is given as the first and the last row it can be at. half: the pixels of its other half."""
    o = sheet.owner[view]; own,_,over = lying(sheet,view,name); other = own&np.asarray(half,bool); mine = own&~other
    gap = (o==0)&np.maximum.accumulate(mine,0)&np.maximum.accumulate(mine[::-1],0)[::-1]; said = np.where(mine,1,np.where(over|other|gap,0,-1)); cols = np.flatnonzero(mine.any(0)); out = [] # A column that shows nothing of it tells nothing.
    for c in cols:
        t = np.r_[0,np.cumsum(said[:,c])]; low = np.minimum.accumulate(t); b = int((t-low).argmax()); a = np.flatnonzero(t[:b+1]==low[b]); k = np.flatnonzero(np.r_[t[b+1:],t[b]-1]!=t[b])[0]
        # At the outline against the paper above it the part may as well turn away. Such a column does not tell where it begins.
        out.append((int(a[0])*bool(o[max(a[0]-1,0),c]),int(a[-1]),b,b+int(k)))
    q = np.array(out,float).T; at = sheet.across(view,cols+.5); i = np.argsort(at)
    return dict(x=at[i].tolist(),begin=q[:2,i].tolist(),end=q[2:,i].tolist())


def rows(sheet, view, name):
    """Per row where the part begins and ends, null where another part hides that end, and how far it is seen at least."""
    out = []; behind = sheet.behind(view,name)
    for y in np.flatnonzero((sheet.owner[view]==sheet.id[name]).any(1)):
        r = drawn_sheet.runs(sheet,view,name,int(y),behind[int(y)]); out += [[int(y),known(a[0],a[2]),known(b[1],b[3]),a[0],b[1]] for a,b in zip(r[:1],r[-1:])]
    return out


def ends(sheet, view, name):
    """The first and the last row, and which part hides the end there if it is not a real one."""
    p = np.pad(sheet.owner[view],1); own = p==sheet.id[name]; over = np.r_[False,sheet.hides[view][:,sheet.id[name]-1]]; y = np.flatnonzero(own.any(1)); out = {}
    for key,at,step in (("top",y[0],-1),("bottom",y[-1],1)):
        met = p[at+step][own[at]]; count = np.bincount(met[over[met]],minlength=2); hid = count.any()
        out[key] = dict(y=known(int(at-1),not hid),seen=int(at-1),hidden_by=known(sheet.names[count.argmax()-1],hid))
    return out


def columns(sheet, view, names):
    """Both ends of a part, or of parts read as one, column by column: (column, then for the upper and the lower end the row of the
    edge, what lies beyond it as a number of the regions or -1 outside of the picture, and the last row that is its own)."""
    p = np.pad(sheet.owner[view],((1,1),(0,0)),constant_values=-1); m = np.isin(p,[sheet.id[n] for n in names]); c = np.flatnonzero(m.any(0)); a = m[:,c].argmax(0); b = len(m)-1-m[::-1,c].argmax(0)
    return np.stack([c,a-1,p[a-1,c],a-1,b,p[b+1,c],b-1],1)


def face_colors(sheet, line, usual, boxes, brows):
    """The colors of the face as one picture, without what lies on it: skin with its blush, carried on under the hair, and on it eyes, brows, nose and mouth as they are drawn. usual: the color of the skin. boxes: eyes, nose and mouth. brows: the pixels their lines run through."""
    pic = sheet.image["front"]; own,_,over = lying(sheet,"front","face"); tone = pic.mean(-1); deep = nd.distance_transform_edt(own); kept = np.zeros(own.shape,bool)
    for a,b,x,y in boxes: kept[int(b):int(y)+1,int(a):int(x)+1] = True
    # A dark spot that touches the line around the skin and is no eye, brow, nose or mouth is the tip of a strand over it: nearer to the color of what lies over the face than to skin.
    dark = own&(tone<(np.mean(usual)+np.median(tone[over&nd.binary_dilation(own,iterations=int(np.ceil(line))+1)]))/2); lab,_ = nd.label(dark,ROUND)
    stray = nd.binary_dilation(np.isin(lab,np.setdiff1d(lab[dark&(deep<=line+1)],lab[nd.binary_dilation(kept,ROUND)])),iterations=max(1,round(line)))&own
    # A brow is a line of the face. It has the color it is drawn with on the skin, and goes on under the hair that lies over it.
    brow,share = np.zeros(own.shape,bool),np.zeros(own.shape)
    for q in filter(None,brows.values()):
        x,y = np.array(q).T; m = np.zeros(own.shape,bool); m[y,x] = True; brow |= m; share = np.maximum(share,np.clip(line/2+1-nd.distance_transform_edt(~m),0,1))
    hue = np.median(np.vstack([pic[brow&own],usual]),0)
    # What is skin and nothing else gives the even color with its blush. The less of it shows around a place, the nearer it is to the usual color.
    plain = own&~kept&~stray&~dark&(deep>line+1)&(share==0); even = np.stack([nd.gaussian_filter(np.where(plain,pic[...,k],usual[k]).astype(float),2*line) for k in range(3)],-1)
    # Beside the hair thin lines belong to it, as far as the line around the skin reaches. What is drawn further in belongs to the face.
    box,full,_ = sheet.ink("front","face",line); drawn = even.copy(); drawn[box] = full; beside = stray|own&~kept&~dark&(deep<=line+1); w = (np.clip((deep-1)/(line+1),0,1)*~beside)[...,None]
    return (drawn*w+even*(1-w))*(1-share[...,None])+hue*share[...,None]


def cuff(sheet, name):
    """The pixels around a hand in front that belong to what lies over it, as far from it as half its height."""
    own,_,over = lying(sheet,"front",name); return over&nd.binary_dilation(own,iterations=max(1,int(np.ptp(np.flatnonzero(own.any(1)))/2)))


def opening(sheet, view, name, inner, small, line, closed):
    """Where a part that may be open shows what lies inside it: signed distance in pixels, positive in the opening. None if it shows nothing. inner: what
    lies inside it. small: what may sit on that, such as a buckle on a belt, and shows in the opening as it does. closed: its foot goes on behind the head, below its last drawn row."""
    o = sheet.owner[view]; own,within,_ = lying(sheet,view,name); seen = np.isin(o,[sheet.id[n] for n in inner])|np.isin(o,[sheet.id[n] for n in small])&within; r = np.flatnonzero(own.any(1)); seen[:r[0]] = False
    if not closed: seen[r[-1]+1:] = False
    seen = nd.binary_opening(seen,iterations=max(1,round(line/2))) # A drawn line lies between two parts. What is thinner than that is no opening.
    return known(nd.gaussian_filter(nd.distance_transform_edt(seen)-nd.distance_transform_edt(~seen),1.),seen.any())


def layers_over(sheet, view, name, holds, gaps, layer):
    """For every pixel in which a part is hidden: how much room the parts drawn over it need there. That is the thickness of the part over it, and of every layer in between.
    holds: for every two parts, by their numbers, whether the first goes around the second. gaps, layer: of every part how far it keeps from what it covers, and its place in the order."""
    me = sheet.id[name]-1; gaps,layer = (np.array([q[n] for n in sheet.names]) for q in (gaps,layer)); between = holds&holds[:,me]; more = np.sum([(between*gaps)[:,layer==k].max(1) for k in np.unique(layer)],0)
    return np.r_[0.,sheet.hides[view][:,me]*holds[:,me]*(gaps+more)][sheet.owner[view]]


def strips(sheet, view, names, low):
    """The strips of a shape together with what is wound around it: [strip, row, then for the left and the right end: its place in columns, whether it is a real
    end and not hidden, whether a band lies there]. low: the last row of the shape in any view, as far as it goes on behind what it meets below. 0 for what ends where it is drawn."""
    o = sheet.owner[view]; ids = [sheet.id[n] for n in names]; over = np.r_[False,sheet.hides[view][:,np.array(ids)-1].all(1)]; over[ids] = False; band = np.isin(o,ids[1:]); wide = o.shape[1]
    # Where it meets another part below it does not end, and what lies in the middle of it lies on it. It goes on there, down to its last row.
    m = np.isin(o,ids); y0 = np.flatnonzero(m.any(1))[0]; cols = np.flatnonzero(m.any(0)); last = len(m)-1-m[::-1][:,cols].argmax(0)
    for c,r in zip(cols,last): m[r+1:low+1,c] |= o[min(r+1,len(o)-1),c]>0
    m = nd.binary_fill_holes(m); out = []
    for i,(a,l,r) in enumerate(branch.strips(m[y0:np.flatnonzero(m.any(1))[-1]+1])):
        y = y0+a+np.arange(len(l)); at = lambda table,x: table[y,np.clip(x,0,wide-1).astype(int)]
        out.append(np.stack([np.full(len(y),i),y,l,~over[at(o,np.floor(l)-1)],at(band,np.floor(l)),r,~over[at(o,np.ceil(r))],at(band,np.ceil(r)-1)],1))
    return np.vstack(out)


def hand(sheet, name, side, line, groove):
    """A hand that two views show: the side view shows its back with the fingers, the front view how thick it is and the thumb. All at the heights of the front view.
    shape: its outline from the side. row: for every row the depth of its middle and half its thickness, across. half: half its thickness at every pixel, thinner at the line beside a finger.
    thumb: where it stands out past the palm in front, how thick it is there. at: the depth of the thumb, how far the outline in front reaches across. turn: first row and height in both views."""
    flat = big(sheet.owner["side"]==sheet.id[side]); edgewise = big(sheet.owner["front"]==sheet.id[name]); fy = np.flatnonzero(edgewise.any(1)); sy = np.flatnonzero(flat.any(1)); thumb = dict(_R=1,_L=-1)[name[-2:]]; both = []
    for y in fy:
        e = np.flatnonzero(edgewise[y]); q = np.split(e,np.flatnonzero(np.diff(e)>1)+1)[::thumb][0]; both.append(sheet.across("front",np.array([q[0],q[-1]+1.]))) # The thumb points toward the body, the fingers hang on the outside.
    mid,thick = np.mean(both,1),np.ptp(both,1)/2
    # The fingers tell how thick the hand is where the thumb makes the row wider.
    outer = mid-thumb*thick; thick = np.minimum(thick,np.median(thick[-len(thick)//2:])); mid = outer+thumb*thick
    soft = lambda q: nd.gaussian_filter1d(q,line,mode="nearest"); y = np.arange(len(flat)); src = np.rint(sy[0]+(y-fy[0])/max(np.ptp(fy),1)*np.ptp(sy)).astype(int); here = lambda t: ((y>=fy[0])&(y<=fy[-1]))[:,None]&t[np.clip(src,0,len(flat)-1)]
    shape = here(flat); t = np.interp(y,fy,soft(thick))[:,None]; half = t*np.tanh(solid.swell(shape&~here(groove))/t); half = np.maximum(half,nd.gaussian_filter(half,line/2)); m = np.interp(y,fy,soft(mid))
    # What stands out past the palm is the thumb. It grows from the front edge of the palm: there its own round side ends.
    cols = sheet.across("front",np.arange(edgewise.shape[1])+.5)[None]; near = nd.binary_dilation(big(nd.binary_opening(edgewise&((cols-m[:,None])*thumb>t))),iterations=2)&edgewise
    round_ = solid.swell(near); palm = np.nonzero(shape[:(fy[0]+fy[-1])//2])[1]; z = float(sheet.across("side",palm+.5).max()-round_.max())
    return {"side/shape":shape,"side/row":np.stack([m,t[:,0]]),"side/half":half,"front/thumb":near*np.maximum(round_,1e-6),"all/at":np.array([z,np.ptp(cols[0][edgewise.any(0)])]),"all/turn":np.array([fy[0],np.ptp(fy),sy[0],np.ptp(sy)],float)}


def tables(sheet, shape, line, boxes, brows, inner, skin, grooves):
    """What the views show of whole parts, as {"view/kind/part": numbers}. shape: how each part is built.
    inner: for every part that can be open, what lies inside it. skin: the parts that are skin.
    shape: its outline, round: half its depth if it is as deep as it is wide, opening: see there. These three are there for every part in every view: empty, 0 and nowhere (-inf) where that view shows no part or no opening.
    seen: the pixels that show it. may: where a part can lie, brim: where that is the far half of a brim, rows: its first and last row."""
    out = {"all/stray/all":np.array(sheet.stray())}; base = lambda n: n.removesuffix("_R").removesuffix("_L"); of = lambda group,names=sheet.names: [n for n in names if shape(n) in group]; ids = lambda names: [sheet.id[n] for n in names]; hands = {}
    for v,o in sheet.owner.items():
        there = [n for n in sheet.names if sheet.seen(v,n)]; near = o[tuple(nd.distance_transform_edt(o==0,return_distances=False,return_indices=True))]; bare = np.isin(np.arange(len(sheet.names)+1),ids(of({"skin"}))); hands[v] = of({"hand"},there)
        out[f"{v}/figure/all"],out[f"{v}/bare/all"],out[f"{v}/skin/all"] = o>0,np.isin(o,ids(of(BODY-{"hand","skin"}))),np.isin(o,ids(skin))
        for n in sheet.names: out[f"{v}/shape/{n}"],out[f"{v}/round/{n}"],out[f"{v}/opening/{n}"] = np.zeros(o.shape,bool),np.zeros(o.shape),np.full(o.shape,-np.inf)
        for n in there:
            own,within,_ = lying(sheet,v,n); r = np.flatnonzero(own.any(1))
            out[f"{v}/may/{n}"],out[f"{v}/brim/{n}"],out[f"{v}/rows/{n}"],out[f"{v}/seen/{n}"],out[f"{v}/shape/{n}"] = (o>0)&~within|np.isin(o,ids([n,*sheet.grown.get(n,())])),sheet.behind(v,n),np.array([r[0],r[-1]]),o==sheet.id[n],own
        gaps = {n:opening(sheet,v,n,inner[n],of({"attached"}),line,shape(n)=="closed") for n in filter(inner.__contains__,there)}; out.update({f"{v}/opening/{n}":q for n,q in gaps.items() if q is not None})
        for n in of(CLOTH,there): out[f"{v}/beside/{n}"] = (o==0)&(near==sheet.id[n]) # The paper that lies nearest to this part.
        for n in of({"skin"},there): # An edge of skin is real beside the paper, or beside something that lies behind it. The other leg may cover it.
            out[f"{v}/clear/{n}"] = ~(bare|np.r_[False,sheet.hides[v][:,sheet.id[n]-1]]|np.array([False]+[base(k)==base(n) for k in sheet.names]))[o]
        for n in of(PIECES,there): out[f"{v}/strips/{n}"] = strips(sheet,v,[n],0) # It lies on others, so it ends where it is drawn.
        for n in of(WHOLE,there): out[f"{v}/shape/{n}"] = big(o==sheet.id[n])
        for n in of({"ear","attached","separate"},there): out[f"{v}/round/{n}"] = solid.swell(out[f"{v}/shape/{n}"]) # As deep as it is wide (only shapes that read round).
        for n in of(SWELLS,there):
            m = out[f"{v}/shape/{n}"]; y,x = np.nonzero(m); at = sheet.across(v,x+.5); side = np.full((2,len(m)),np.nan); np.fmin.at(side[0],y,at-.5); np.fmax.at(side[1],y,at+.5)
            out[f"{v}/span/{n}"] = side # Its two sides at every height.
        for n in of(LOCKS,there): out[f"{v}/locks/{n}"] = solid.swell((o==sheet.id[n])&~grooves[v,n]) # The same, but every strand of it for itself.
    for n in hands["front"]:
        out[f"front/cuff/{n}"] = cuff(sheet,n)
        for s in sorted((k for k in hands.get("side",()) if base(k)==base(n)),key=lambda k: k.endswith({-1:"_R",1:"_L"}[sheet.facing]))[:1]: # The near hand of the side view stands for both.
            for q,t in hand(sheet,n,s,line,grooves["side",s]).items(): v,kind = q.split("/"); out[f"{v}/hand_{kind}/{n}"] = t
    box,full,_ = sheet.ink("front","face",line); out["front/usual/face"] = usual = np.median(full[(sheet.owner["front"]==sheet.id["face"])[box]],axis=0); out["front/picture/face"] = face_colors(sheet,line,usual,boxes,brows)
    return out


def faces(sheet, name, host):
    """The view that a part is made from, and the name it has there: the one that shows most pixels of it, of views that show as many the first. None if no view shows it. host: what it is fixed to, or None.
    What front and back both show is made from the one on whose side it lies. The side view tells that: there the middle of the part lies before or behind the middle of its host, on average over the rows that show both."""
    shown = solid.views_of(sheet,name); side_ = solid.sideways(sheet,name); off = np.zeros(0)
    def middle(n): m = sheet.owner["side"]==sheet.id[n]; ends_ = sheet.across("side",np.stack([m.argmax(1),m.shape[1]-m[:,::-1].argmax(1)])); return np.where(m.any(1),ends_.mean(0),np.nan)
    if side_ and len({"front","back"}&{v for v,_ in shown})==2: off = middle(side_); off = off[np.isfinite(off)]
    other = {("front","back")[int(off.mean()>0)]} if len(off) else {} # The view from the other side.
    cand = [q for q in shown if q[0] not in other]
    if not name.endswith(("_R","_L")) and any(v in ("front","back") for v,_ in cand): cand = [q for q in cand if q[0]!="side"]
    return max(cand,key=lambda q:(sheet.owner[q[0]]==sheet.id[q[1]]).sum(),default=None)


def tip(own):
    """The middle of the last row of a region, as (column, row)."""
    y = np.flatnonzero(own.any(1))[-1]; return [float(np.flatnonzero(own[y]).mean()+.5),float(y+.5)]


def beyond(sheet, line, small=()):
    """For every view, part and end, top and bottom: its last row, and how many columns meet which part right beyond it, "" for the paper.
    A column counts if it ends as near to that row as a drawn line is wide. small: things that only lie on others. What an end meets is what goes on behind them."""
    out = {}; skip = np.r_[False,np.isin(sheet.names,list(small))]; names = ["",*sheet.names]
    for v,o in sheet.owner.items():
        p = np.pad(o,((1,1),(0,0))); y = np.arange(len(p))[:,None]; flat = skip[p]
        # The nearest row above, and below, that shows something else than a small thing.
        up = np.maximum.accumulate(np.where(flat,0,y),0); down = np.minimum.accumulate(np.where(flat,len(p),y)[::-1],0)[::-1]
        for n in [n for n in sheet.names if sheet.seen(v,n)]:
            m = p==sheet.id[n]; c = np.flatnonzero(m.any(0))
            for key,last,first,step,reach in (("top",m[:,c].argmax(0),np.min,-1,up),("bottom",len(m)-1-m[::-1][:,c].argmax(0),np.max,1,down)):
                near = abs(last-first(last))<=line; met = p[reach[last[near]+step,c[near]],c[near]]; out[v,n,key] = int(first(last))-1,{names[a]:int(b) for a,b in zip(*np.unique(met,return_counts=True))}
    return out


def color(sheet, view, name, line):
    box,full,_ = sheet.ink(view,name,line); return np.median(full[(sheet.owner[view]==sheet.id[name])[box]],axis=0).round(1).tolist()


def sides(owner):
    """All pairs of neighbouring pixels with different owners: owner of both and the place between them (x, y)."""
    out = []
    for a,b,dx,dy in ((owner[:,:-1],owner[:,1:],1,0),(owner[:-1],owner[1:],0,1)):
        y,x = np.nonzero(a!=b); p,q = a[y,x],b[y,x]
        out.append(np.c_[np.minimum(p,q),np.maximum(p,q),x+(1+dx)/2,y+(1+dy)/2])
    return np.vstack(out)


def contacts(owner):
    """{(a, b): [length in pixels, x, y]}: how long two parts touch and the middle of that border."""
    s = sides(owner); s = s[s[:,0]>0]; pairs,i = np.unique(s[:,:2],axis=0,return_inverse=True); size = np.bincount(i.ravel()); x,y = (np.bincount(i.ravel(),s[:,k])/size for k in (2,3))
    return {(int(a),int(b)):[int(n),float(u),float(w)] for (a,b),n,u,w in zip(pairs,size,x.round(1),y.round(1))}


def around(owner):
    """[(inner, outer)]: parts that touch one other part and nothing else. They lie on it, or show through a hole in it."""
    a,b = sides(owner)[:,:2].astype(int).T; t = np.zeros((owner.max()+1,)*2,bool); t[a,b] = t[b,a] = True; t[0] = False
    return [(int(i),int(t[i].argmax())) for i in np.flatnonzero((t.sum(1)==1)&~t[:,0])]


def overlaps(owner):
    """The borders of one view: which parts touch and how long, and which lie inside another one.
    Which of two is in front is not measured. The agent sees that in the drawing."""
    return dict(owner=owner,contacts=contacts(owner),around=around(owner))


def iris(image, box):
    """From where to where the dark middle of an eye reaches between its two bright sides, in the rows around its middle. None where it has no bright side."""
    x0,y0,x1,y1 = box; h = (y1-y0)//4; col = np.median(np.asarray(image,float)[y0+h:y1-h,x0:x1].mean(-1),axis=0); hi = col.max()
    i = np.flatnonzero(big(col<(col.min()+hi)/2,hi-col))
    if not len(i): return None
    return [int(x0+i[0]),int(x0+i[-1]+1)]


def marks(image, face, line):
    """What is drawn on the skin, such as eyes, brows, nose and mouth: box, middle and area of each, darkest first.
    A pixel is drawn on when it is further from the usual color of the skin than the skin itself strays from it."""
    m = nd.binary_erosion(np.pad(nd.binary_fill_holes(face),1),ROUND,iterations=int(np.ceil(line))+1)[1:-1,1:-1]
    a = np.asarray(image,float); off = np.linalg.norm(a-np.median(a[face],axis=0),axis=2); lab,_ = nd.label(m&(off>split(off[m])),ROUND); out = []
    for i,s in enumerate(nd.find_objects(lab)):
        y,x = np.nonzero(lab[s]==i+1); w = off[s][y,x]; y0,x0 = s[0].start,s[1].start
        out.append(dict(box=[x0,y0,s[1].stop,s[0].stop],at=[float(np.average(x+x0+.5,weights=w)),float(np.average(y+y0+.5,weights=w))],area=len(y),ink=float(w.sum())))
    return sorted(out,key=lambda q:-q["ink"])


def grooves(image, own, line):
    """Where lines are drawn between the strands of a part. A line is a ridge that is darker than both of its sides.
    Short marks are shine or shade and do not count."""
    ridge,_ = ridges(image,own,line); lab,k = nd.label((ridge>split(ridge[own]))&own,ROUND); long = np.zeros(k+1,bool); size = np.array([0]+[max(q[0].stop-q[0].start,q[1].stop-q[1].start) for q in nd.find_objects(lab)])
    # What parts two strands is longer than a strand is wide there: from one side, or the next line at least as long as itself, to the other.
    far = nd.distance_transform_edt(np.pad(own,1))[1:-1,1:-1]
    for n in np.unique(size[1:])[::-1]:
        same = np.flatnonzero(size==n); long[same] = n>2*nd.median(far,lab,same)+line; far = np.minimum(far,nd.distance_transform_edt(~np.isin(lab,same)))
    return long[lab]


def follow(image, own, points, line, reach):
    """The drawn line that runs past these points, such as a brow: [[x, y]] for every column between the outer two.
    The points of the detector only say where to look. In every column the line lies where the picture has its darkest ridge,
    and it goes on to a neighbouring row in the next column. Drawings show a brow through the hair, so it is followed there too."""
    if len(points)<2: return None # The detector found no such line.
    p = np.array(sorted([float(q[0]),float(q[1])] for q in points)); x = np.arange(int(p[0,0]),int(p[-1,0])+1); ridge,across = ridges(image,own,line); r = int(np.ceil(reach))
    # Only what runs along: a ridge from top to bottom is the edge of a strand.
    mid = np.interp(x,p[:,0],p[:,1]); off = np.arange(-r,r+1); at = np.clip(np.round(mid)[:,None].astype(int)+off,0,len(ridge)-1); got = (ridge*across)[at,x[:,None]]; best = got[0].copy(); back = []
    for i in range(1,len(x)):
        d = int(round(mid[i])-round(mid[i-1])); q = np.stack([np.pad(best,len(off))[len(off)+np.arange(len(off))+d+e] for e in (-1,0,1)]); back.append(q.argmax(0)-1+d); best = q.max(0)+got[i]
    path = [int(best.argmax())]
    for b in back[::-1]: path.append(int(np.clip(path[-1]+b[path[-1]],0,len(off)-1)))
    return np.c_[x,at[np.arange(len(x)),path[::-1]]].tolist()


def hair_and_skin(image, owner, skin, hair, keep, line):
    """Settles by color what lies along the border of hair and skin. Returns the owners.
    A spot in the skin that is as dark as hair and hangs together with the hair is the tip of a strand. A spot in the hair that has
    the color of skin and hangs together with the skin is skin that shows between the strands.
    keep: the eyes. A spot that is part of one stays, and so does the fold of its lid: a line that runs across, nearer to the eye than to the hair.
    The line around the face stays with the face as well: only what reaches further in than a line is wide is a tip."""
    a = np.asarray(image,float); s,h = owner==skin,owner==hair; out = owner.copy(); n = int(np.ceil(line)); one,two = np.median(a[s],0),np.median(a[h],0); like = (a-one)@(two-one)/((two-one)@(two-one))>.5
    _,across = ridges(a,np.ones(s.shape,bool),line); lids = np.zeros(s.shape,bool); eyes,k = nd.label(keep,ROUND); far = nd.distance_transform_edt(~h)
    for i in range(1,k+1): lids |= nd.distance_transform_edt(eyes!=i)<far
    dark = s&like&~nd.binary_dilation((owner!=skin)&~h,iterations=n+1)&~(lids&(across>.5)); tip_ = dark&nd.binary_dilation(dark&(far>line),ROUND,iterations=n)
    for spot,other,to in ((tip_,h,hair),(h&~like,s,skin)):
        lab,_ = nd.label(spot,ROUND); out[np.isin(lab,np.setdiff1d(lab[nd.binary_dilation(other,ROUND)&spot],lab[spot&keep]))] = to
    return out


def nearest(found, point, reach):
    """The drawn mark a guess of the detector points at. The guess only says where to look; the numbers are the mark's."""
    def far(q): l,t,r,b = q["box"]; return np.hypot(max(l-point[0],point[0]-r,0),max(t-point[1],point[1]-b,0))
    return min((k for k in found if far(k)<=reach),key=lambda k:(far(k),-k["ink"]),default=None)


def one_feature(found):
    """One feature out of all the marks its points lead to. A mouth is often drawn darker at its two corners than between them,
    and then either corner alone is not the mouth."""
    q = list({id(k):k for k in filter(None,found)}.values())
    if len(q)<2: return next(iter(q),None)
    box = [f(k["box"][i] for k in q) for i,f in enumerate((min,min,max,max))]
    return dict(box=box,at=[(box[i]+box[i+2])/2 for i in (0,1)],area=sum(k["area"] for k in q),ink=sum(k["ink"] for k in q)) # No mark is the feature by itself, so its middle is that of the whole.


def face_lines(sheet, name="face"):
    """The outline of the face, row by row, by the same reading of edges that every part uses. An edge that hair or a hat
    hides is None. The chin is the lowest row of its skin. At the side: the line of the profile."""
    out = dict(front=None,side=None); which = dict(front=(0,1),side=(1,))
    for v in [v for v in which if sheet.seen(v,name)]:
        ys = np.flatnonzero((sheet.owner[v]==sheet.id[name]).any(1)); out[v] = [[int(y),*(known(float(k),np.isfinite(k)) for k in q)] for y,*q in zip(ys,*(solid.edge(sheet,(v,),name,ys,k) for k in which[v]))]
    out["chin"] = out["front"][-1][0]; return out


def clearance(owner, over_, line):
    """{part: pixels}: how far the outline of a part stands out from what it covers. It is read where the outline of the figure
    steps from the one to the other, as at a hem or a cuff: the least step of all such places is that of the cloth itself.
    over_: pairs of numbers of which the first lies in front of the second."""
    reach = int(np.ceil(line))+1; out = {}
    for o in (np.pad(owner,reach+1),np.pad(owner[:,::-1],reach+1)): # The paper lies to the right, in the second one of what was the left.
        s = np.stack([o[:-1,:-1],o[1:,:-1],o[:-1,1:],o[1:,1:]],-1); q = np.sort(s,-1); y,x = np.nonzero((q[...,0]==0)&((np.diff(q,axis=-1)!=0).sum(-1)==2)&(s[...,2:].min(-1)==0)); s = s[y,x]; y,x = y+1,x+1
        cols = np.arange(o.shape[1])[None]; stop = np.minimum.accumulate(np.where(np.diff(o,axis=1,append=-1)!=0,cols,o.shape[1])[:,::-1],1)[:,::-1]+1 # The column where the piece of a row ends.
        for a,b in over_:
            at = (s==a).any(1)&(s==b).any(1); r = np.r_[y[at]-1-reach,y[at]+reach]; c = np.tile(x[at],2); e = stop[r,c]
            out.setdefault(a,[]).extend((e-c)[(o[r,c]==a)&(o[r,np.minimum(e,o.shape[1]-1)]==0)].tolist())
    return {k:float(min(v)) for k,v in out.items() if v}


def border(owner, a, b):
    """The places (x, y) where two sets of parts meet, such as the hairline between hair and face."""
    s = sides(owner); m = np.isin(s[:,0],a)&np.isin(s[:,1],b)|np.isin(s[:,0],b)&np.isin(s[:,1],a); return s[m][:,2:].tolist()


def missing(sheet, parts):
    """Everything that is asked of every part but not shown: its width from the front, its thickness from the side, where it ends. With the reason."""
    out = []; asked = dict(front="width",side="thickness"); stretches = lambda q: [[int(a[0]),int(a[-1])] for a in np.split(np.array(q),np.flatnonzero(np.diff(q)>1)+1)]
    for n,d in ((n,parts[n]) for n in sheet.names):
        if not d: out.append(dict(part=n,what="all",why="no view shows it")); continue
        out += [dict(part=n,what=asked[v],why=f"not in the {v} view") for v in asked if v not in d]; hidden = {}
        for v in filter(d.__contains__,asked):
            for side,k in (("first",1),("second",2)):
                for q in d[v]["rows"]: hidden.setdefault(f"{asked[v]}, {side} edge",[]).extend([y for y in q[:1] if q[k] is None])
        out += [dict(part=n,what=what,why="hidden",rows=stretches(q)) for what,q in hidden.items() if q]
        out += [dict(part=n,what=key,why="hidden by "+e["hidden_by"]) for key,e in d.get("front",{}).get("ends",{}).items() if e["hidden_by"]]
    return out


def differs(parts):
    """{part: pixels}: how far the back view disagrees with the front about the same edges. The front counts."""
    out = {}
    for n,d in parts.items():
        a,b = (np.array(d.get(v,{}).get("rows",[]),float).reshape(-1,5) for v in ("front","back")); _,i,k = np.intersect1d(a[:,0],b[:,0],return_indices=True); off = abs(a[i]-b[k])[:,1:3]; out[n] = off[np.isfinite(off)]
    return {n:round(float(np.median(q)),2) for n,q in out.items() if len(q)}
