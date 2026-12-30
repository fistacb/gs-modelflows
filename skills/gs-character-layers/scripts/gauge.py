"""Everything that is read off the drawing once the parts are known. One file holds it: measurements.json.

Nothing is guessed here. What a view does not show is null, together with the reason, and is left to the estimation.
Lengths are pixels of the sheet: X to the viewer's right from the middle of the front view, Y down, Z toward the viewer.
"""
import numpy as np
from scipy import ndimage as nd
import solid

ROUND = np.ones((3,3),bool)

FACE = dict(outline=range(0,5),brow_right=range(5,8),brow_left=range(8,11),eye_right=range(11,17),eye_left=range(17,23),nose=[23],mouth=range(24,28))


def other_half(sheet, view, name, line):
    """Below its hem a part that goes around something shows once more, beside what it goes around: there one looks at the inside of its other half.
    Those pixels say nothing about the half that is nearer. None if there are none."""
    me = sheet.id[name]; o = sheet.owner[view]; own = o==me; under = np.r_[False,sheet.hides[view][me-1]][o]
    # Going down a column: once something that lies under the part has shown, whatever follows of the part is the other half.
    passed = np.maximum.accumulate(under&np.maximum.accumulate(own,0),0); m = own&passed
    # A piece counts as a whole, also where nothing lies between it and the hem but a line.
    lab,k = nd.label(nd.binary_opening(m,iterations=max(1,round(line))),np.ones((3,3)))
    # What runs on broadly into the cloth beside it is that cloth.
    near = own&~passed
    for i in range(1,k+1):
        ring = nd.binary_dilation(lab==i,np.ones((3,3)),max(1,round(line))+1)&(lab!=i)
        if (ring&near).sum()>ring.sum()/2: lab[lab==i] = 0
    if not lab.any(): return None
    far = nd.binary_dilation(lab>0,np.ones((3,3)),max(1,round(line)))&m
    # The two halves meet at a drawn line. From the top of every column and from what is known of the other half, each spreads up to that line.
    ink = np.asarray(sheet.image[view],float)[...,:3].mean(-1); ink = np.where(own,np.ptp(ink)-(ink-ink.min()),0); seed = np.zeros(o.shape,np.int16); c = np.flatnonzero(own.any(0))
    seed[own.argmax(0)[c],c] = 1; seed[lab>0] = 2; seed[~own] = -1
    return own&(nd.watershed_ift((np.iinfo(np.uint8).max*ink/max(ink.max(),1.)).astype(np.uint8),seed,np.ones((3,3),int))==2)|far


def lines(sheet, view, name, half=None):
    """Where the part begins and ends in every column. Its own pixels speak for a stretch of the column, and those of what does not lie over it against one:
    the stretch most of them agree on is the part. Paper between two of its stretches says nothing: the outline turns away there and comes back.
    What lies over it hides how far it goes, so an end is given as the first and the last row it can be at."""
    o = sheet.owner[view]; me = sheet.id[name]; own = o==me; over = np.r_[False,sheet.hides[view][:,me-1]][o]; other = np.zeros(o.shape,bool) if half is None else half
    mine = own&~other; gap = (o==0)&np.maximum.accumulate(mine,0)&np.maximum.accumulate(mine[::-1],0)[::-1]; said = np.where(mine,1,np.where(over|other&own|gap,0,-1)); cols = np.flatnonzero((said>0).any(0)); out = [] # A column that shows nothing of it tells nothing.
    for c in cols:
        t = np.r_[0,np.cumsum(said[:,c])]; low = np.minimum.accumulate(t); b = int((t-low).argmax()); a = np.flatnonzero(t[:b+1]==low[b]); k = np.flatnonzero(np.r_[t[b+1:],t[b]-1]!=t[b])[0]
        # At the outline against the paper above it the part may as well turn away. Such a column does not tell where it begins.
        out.append((int(a[0])*bool(o[max(a[0]-1,0),c]),int(a[-1]),b,b+int(k)))
    q = np.array(out,float).T; at = sheet.across(view,cols+.5); i = np.argsort(at)
    return dict(x=at[i].tolist(),begin=q[:2,i].tolist(),end=q[2:,i].tolist())


def rows(sheet, view, name):
    """Per row where the part begins and ends, null where another part hides that end, and how far it is seen at least."""
    out = []
    for y in np.flatnonzero((sheet.owner[view]==sheet.id[name]).any(1)):
        r = solid.runs(sheet,view,name,int(y))
        if r: out.append([int(y),r[0][0] if r[0][2] else None,r[-1][1] if r[-1][3] else None,r[0][0],r[-1][1]])
    return out


def ends(sheet, view, name):
    """The first and the last row, and which part hides the end there if it is not a real one."""
    o = sheet.owner[view]; me = sheet.id[name]; q = np.flatnonzero((o==me).any(1)); over = np.r_[False,sheet.hides[view][:,me-1]]; out = {}
    for key,y,beyond in (("top",q[0],q[0]-1),("bottom",q[-1],q[-1]+1)):
        next_ = o[beyond][o[y]==me] if 0<=beyond<len(o) else np.zeros(1,int)
        hid = next_[over[next_]]; real = len(hid)<=len(next_)/2
        out[key] = dict(y=int(y) if real else None,seen=int(y),hidden_by=None if real else sheet.names[np.bincount(hid).argmax()-1])
    return out


def columns(sheet, view, names):
    """Both ends of a part, or of parts read as one, column by column: (column, then for the upper and the lower end the row of the
    edge, what lies beyond it as a number of the regions or -1 outside of the picture, and the last row that is its own)."""
    o = sheet.owner[view]; m = np.isin(o,[sheet.id[n] for n in names]); c = np.flatnonzero(m.any(0)); a = m[:,c].argmax(0); b = len(m)-1-m[::-1][:,c].argmax(0)
    met = lambda r: np.where((r>=0)&(r<len(o)),o[np.clip(r,0,len(o)-1),c],-1)
    return np.stack([c,a,met(a-1),a,b+1,met(b+1),b],1)


def under_plate(sheet, name, plates):
    """Where the front shows a part come out from under the plate that grows from it: (column from the middle of the part, row) for every such column."""
    o = sheet.owner["front"]; x = np.flatnonzero((o==sheet.id[name]).any(0)); out = []
    for n in plates if len(x) else ():
        me = sheet.id[n]
        for c in x:
            r = np.flatnonzero(o[:,c]==me)
            if len(r) and r[0]+1<len(o):
                end = r[0]+int(np.argmax(np.r_[np.diff(r)>1,True])); q = o[end+1,c] if end+1<len(o) else 0
                if q and sheet.hides["front"][me-1,q-1]: out.append((float(c-(x[0]+x[-1])/2),float(end+1)))
    return out


def face_colors(sheet, line, usual, boxes, brows):
    """The colors of the face as one picture, without what lies on it: skin with its blush, carried on under the hair, and on it eyes, brows, nose and mouth as they are drawn. usual: the color of the skin. boxes: eyes, nose and mouth. brows: the pixels their lines run through."""
    pic = sheet.image["front"]; own = sheet.owner["front"]==sheet.id["face"]; tone = pic.mean(-1); pale = float(np.mean(usual)); deep = nd.distance_transform_edt(own)
    # A dark spot that touches the line around the skin and is no eye, brow, nose or mouth is the tip of a strand over it: nearer to the color of what lies over the face than to skin.
    lies = np.r_[False,sheet.hides["front"][:,sheet.id["face"]-1]][sheet.owner["front"]]&nd.binary_dilation(own,iterations=int(np.ceil(line))+1); dark = own&(tone<(pale+(float(np.median(tone[lies])) if lies.any() else float(tone[own].min())))/2)
    lab,_ = nd.label(dark,np.ones((3,3))); stray = np.zeros(own.shape,bool)
    for i,(r,c) in enumerate(nd.find_objects(lab),1):
        m = lab==i
        if deep[m].min()<=line+1 and not any(a<=c.stop and c.start<=x and b<=r.stop and r.start<=y for a,b,x,y in boxes): stray |= m
    stray = nd.binary_dilation(stray,iterations=max(1,round(line)))&own; brow = np.zeros(own.shape,bool)
    for q in brows.values():
        for x,y in q or []: brow[y,x] = True
    # A brow is a line of the face. It has the color it is drawn with on the skin, and goes on under the hair that lies over it.
    bare = brow&own; hue = np.median(pic[bare if bare.any() else brow],0) if brow.any() else np.asarray(usual,float); share = np.clip(line/2+1-nd.distance_transform_edt(~brow),0,1) if brow.any() else np.zeros(own.shape)
    # What is skin and nothing else gives the even color with its blush. The less of it shows around a place, the nearer it is to the usual color.
    kept = np.zeros(own.shape,bool)
    for a,b,x,y in boxes: kept[max(int(b),0):int(y)+1,max(int(a),0):int(x)+1] = True
    plain = own&~kept&~stray&~dark&(share==0)&(deep>line+1); even = np.stack([nd.gaussian_filter(np.where(plain,pic[...,k],usual[k]).astype(float),2*line) for k in range(3)],-1)
    # Beside the hair thin lines belong to it, as far as the line around the skin reaches. What is drawn further in belongs to the face.
    box,full,_ = sheet.ink("front","face",line); drawn = even.copy(); drawn[box] = full; beside = stray|own&~kept&~dark&(deep<=line+1); w = (np.clip((deep-1)/(line+1),0,1)*~beside)[...,None]
    return (drawn*w+even*(1-w))*(1-share[...,None])+hue*share[...,None]

def pieces(own):
    """The separate pieces of a part in a view: a number for every pixel, and [piece, row, middle column, width] for every row of each."""
    lab,k = nd.label(own,np.ones((3,3))); rows_ = []
    for i in range(1,k+1):
        y,x = np.nonzero(lab==i); rows_ += [[i,t,x[y==t].mean()+.5,np.ptp(x[y==t])+1] for t in np.unique(y)]
    return lab,np.array(rows_,float).reshape(-1,4)


def cuff(sheet, name):
    """The pixels around a hand in front that belong to what lies over it, as far from it as half its height."""
    own = sheet.owner["front"]==sheet.id[name]; over = np.flatnonzero(sheet.hides["front"][:,sheet.id[name]-1])+1
    return np.isin(sheet.owner["front"],over)&nd.binary_dilation(own,iterations=max(1,int(np.ptp(np.flatnonzero(own.any(1)))/2)))


def opening(sheet, view, name, inner, small, line, closed):
    """Where a part that may be open shows what lies inside it: signed distance in pixels, positive in the opening. None if it shows nothing. inner: what
    lies inside it. small: what may sit on that, such as a buckle on a belt, and shows in the opening as it does. closed: its foot goes on behind the head, below its last drawn row."""
    o = sheet.owner[view]; me = sheet.id[name]; sits = [n for n in small if n not in inner and sheet.hides[view][me-1,sheet.id[n]-1]]
    own = o==me; seen = np.isin(o,[sheet.id[n] for n in [*inner,*sits]]); r = np.flatnonzero(own.any(1)); seen[:r[0]] = False
    if not closed: seen[r[-1]+1:] = False
    seen = nd.binary_opening(seen,iterations=max(1,round(line/2))) # A drawn line lies between two parts. What is thinner than that is no opening.
    return nd.gaussian_filter(nd.distance_transform_edt(seen)-nd.distance_transform_edt(~seen),1.) if seen.any() else None


def strips(sheet, view, names, low):
    """The strips of a shape together with what is wound around it: [strip, row, then for the left and the right end: its place in columns, whether it is a real
    end and not hidden, whether a band lies there]. low: the last row of the shape in any view."""
    import branch
    o = sheet.owner[view]; ids = [sheet.id[n] for n in names]; over = np.r_[False,sheet.hides[view][:,np.array(ids)-1].all(1)]; over[ids] = False; band = np.isin(o,ids[1:]); wide = o.shape[1]
    # Where it meets another part below it does not end, and what lies in the middle of it lies on it. It goes on there, down to its last row.
    m = np.isin(o,ids); y0 = np.flatnonzero(m.any(1))[0]; cols = np.flatnonzero(m.any(0)); last = len(m)-1-m[::-1][:,cols].argmax(0)
    for c,r in zip(cols,last): m[r+1:low+1,c] |= o[min(r+1,len(o)-1),c]>0
    m = nd.binary_fill_holes(m); out = []
    for i,(a,l,r) in enumerate(branch.strips(m[y0:np.flatnonzero(m.any(1))[-1]+1])):
        y = y0+a+np.arange(len(l)); at = lambda table,x: table[y,np.clip(x,0,wide-1).astype(int)]
        out.append(np.stack([np.full(len(y),i),y,l,~over[at(o,np.floor(l)-1)],at(band,np.floor(l)),r,~over[at(o,np.ceil(r))],at(band,np.ceil(r)-1)],1))
    return np.vstack(out)


def big(m):
    """The largest piece of a region."""
    lab,k = nd.label(m); return lab==1+np.argmax(np.bincount(lab.ravel())[1:]) if k else m


def hand(sheet, name, side, line, groove):
    """A hand that two views show: the side view shows its back with the fingers, the front view how thick it is and the thumb. All at the heights of the front view.
    shape: its outline from the side. row: for every row the depth of its middle and half its thickness, across. half: half its thickness at every pixel, thinner at the line beside a finger.
    thumb: where it stands out past the palm in front, how thick it is there. at: the depth of the thumb, how far the outline in front reaches across. turn: first row and height in both views."""
    import solid
    flat = big(sheet.owner["side"]==sheet.id[side]); edgewise = big(sheet.owner["front"]==sheet.id[name]); fy = np.flatnonzero(edgewise.any(1)); sy = np.flatnonzero(flat.any(1)); thumb = 1 if name.endswith("_R") else -1; mid,thick = [],[]
    for y in fy:
        e = np.flatnonzero(edgewise[y]); q = np.split(e,np.flatnonzero(np.diff(e)>1)+1); q = q[0] if thumb>0 else q[-1] # The thumb points toward the body, the fingers hang on the outside.
        c = sheet.across("front",np.array([q[0],q[-1]+1.])); mid.append(c.mean()); thick.append(abs(c[1]-c[0])/2)
    mid,thick = np.array(mid),np.array(thick)
    # The fingers tell how thick the hand is where the thumb makes the row wider.
    outer = mid-thumb*thick; thick = np.minimum(thick,np.median(thick[-len(thick)//2:])); mid = outer+thumb*thick
    soft = lambda q: nd.gaussian_filter1d(q,line,mode="nearest"); rows = np.arange(len(flat)); src = np.rint(sy[0]+(rows-fy[0])/max(np.ptp(fy),1)*np.ptp(sy)).astype(int); ok = (rows>=fy[0])&(rows<=fy[-1]); here = lambda t: np.where(ok[:,None],t[np.clip(src,0,len(flat)-1)],False)
    shape = here(flat); own = shape&~here(groove) if groove is not None else shape; t = np.interp(rows,fy,soft(thick))[:,None]; half = t*np.tanh(solid.swell(own)/t); half = np.maximum(half,nd.gaussian_filter(half,line/2)); m = np.interp(rows,fy,soft(mid))
    cols = sheet.across("front",np.arange(edgewise.shape[1])+.5)[None]; rest = nd.binary_opening(edgewise&((cols-m[:,None])*thumb>t)); z = 0.; near = np.zeros_like(edgewise) # What stands out past the palm.
    if rest.any():
        # The thumb grows from the front edge of the palm: there its own round side ends.
        near = nd.binary_dilation(big(rest),iterations=2)&edgewise; palm = np.nonzero(shape[:(fy[0]+fy[-1])//2])[1]; z = float(sheet.across("side",palm+.5).max()-solid.swell(near).max())
    return {"side/shape":shape,"side/row":np.stack([m,t[:,0]]),"side/half":half,"front/thumb":np.where(near,np.maximum(solid.swell(near),1e-6),0),"all/at":np.array([z,np.ptp(cols[0][edgewise.any(0)])]),"all/turn":np.array([fy[0],np.ptp(fy),sy[0],np.ptp(sy)],float)}


def tables(sheet, shape, line, boxes, brows, inner, skin, grooves):
    """What the views show of whole parts, as {"view/kind/part": numbers}. shape: how each part is built.
    inner: for every part that can be open, what lies inside it. skin: the parts that are skin.
    may: where a part can lie, brim: where that is the far half of a brim, cover: which part lies over it, rows: its first and last row."""
    out = {}
    for v,o in sheet.owner.items():
        out[f"{v}/figure/all"] = o>0; out[f"{v}/bare/all"] = np.isin(o,[sheet.id[n] for n in sheet.names if n=="face" or shape(n) in ("ear","neck")])
        out[f"{v}/skin/all"] = np.isin(o,[sheet.id[n] for n in skin])
        for n in sheet.names:
            if not sheet.seen(v,n): continue
            me = sheet.id[n]; ok = np.array([False]+[k==n or k in sheet.grown.get(n,()) or not sheet.hides[v][me-1,i] for i,k in enumerate(sheet.names)]); r = np.flatnonzero((o==me).any(1))
            out[f"{v}/may/{n}"],out[f"{v}/brim/{n}"],out[f"{v}/cover/{n}"],out[f"{v}/rows/{n}"] = ok[o],sheet.behind(v,n),np.where(np.r_[False,sheet.hides[v][:,me-1]][o],o,0),np.array([r[0],r[-1]])
            gap = opening(sheet,v,n,inner[n],[k for k in sheet.names if shape(k)=="attached"],line,shape(n)=="closed") if n in inner else None
            if gap is not None: out[f"{v}/opening/{n}"] = gap
        near = o[tuple(nd.distance_transform_edt(o==0,return_distances=False,return_indices=True))]; bare = [n for n in sheet.names if shape(n)=="skin"]
        for n in sheet.names:
            if sheet.seen(v,n) and shape(n) in ("wrap","tube"): out[f"{v}/beside/{n}"] = (o==0)&(near==sheet.id[n]) # The paper that lies nearest to this part.
            if sheet.seen(v,n) and n in bare: # An edge of skin is real beside the paper, or beside something that lies behind it. The other leg may cover it.
                me = sheet.id[n]; out[f"{v}/clear/{n}"] = np.array([True]+[not sheet.hides[v][i,me-1] and k[:-2 if k[-2:] in ("_R","_L") else None]!=n[:-2 if n[-2:] in ("_R","_L") else None] and k not in bare for i,k in enumerate(sheet.names)])[o]
        for n in sheet.names:
            if sheet.seen(v,n) and shape(n) in ("attached","strand"): out[f"{v}/piece/{n}"],out[f"{v}/course/{n}"] = pieces(o==sheet.id[n])
            if v=="front" and sheet.seen(v,n) and shape(n)=="hand": out[f"{v}/cuff/{n}"] = cuff(sheet,n)
    out["all/stray/all"] = np.array(sheet.stray())
    import solid
    for v,o in sheet.owner.items():
        for n in sheet.names:
            if not sheet.seen(v,n): continue
            out[f"{v}/shape/{n}"] = o==sheet.id[n]
            if shape(n) not in ("ear","hand","strand","attached","separate","closed"): continue
            m = o==sheet.id[n]; m = big(m) if shape(n) in ("ear","hand") else m; y,x = np.nonzero(m); at = sheet.across(v,x+.5); groove = grooves.get((v,n)) if shape(n)=="strand" else None
            out[f"{v}/shape/{n}"] = m; out[f"{v}/round/{n}"] = solid.swell(m) # As deep as it is wide.
            if shape(n)=="strand": out[f"{v}/locks/{n}"] = solid.swell(m&~groove) if groove is not None and (m&~groove).any() else out[f"{v}/round/{n}"] # The same, but every lock of hair for itself.
            low,high = nd.minimum(at,y,np.arange(len(m))),nd.maximum(at,y,np.arange(len(m))); have = m.any(1); out[f"{v}/span/{n}"] = np.stack([np.where(have,low,np.nan)-.5,np.where(have,high,np.nan)+.5]) # Its two sides at every height.
    for n in sheet.names:
        pair = n[-2:] in ("_R","_L"); near = "_L" if sheet.facing<0 else "_R" # The near hand of the side view stands for both.
        for s in ([k for k in (n[:-2]+near,n[:-2]+("_R" if near=="_L" else "_L")) if k in sheet.id] if pair else [n]):
            if shape(n)=="hand" and sheet.seen("front",n) and sheet.seen("side",s):
                for q,t in hand(sheet,n,s,line,grooves.get(("side",s))).items(): out[f"{q.split('/')[0]}/hand_{q.split('/')[1]}/{n}"] = t
                break
    if "front" in sheet.owner and sheet.seen("front","face"):
        box,full,own = sheet.ink("front","face",line); usual = np.median(full[own[box]],axis=0); out["front/usual/face"] = usual
        out["front/picture/face"] = face_colors(sheet,line,usual,boxes,brows)
    return out


def tip(own):
    """The middle of the last row of a region, as (column, row)."""
    y = np.flatnonzero(own.any(1))[-1]; return [float(np.flatnonzero(own[y]).mean()+.5),float(y+.5)]


def beyond(sheet, line, small=()):
    """For every view, part and end, top and bottom: its last row, and how many columns meet which part right beyond it, "" for the paper.
    A column counts if it ends as near to that row as a drawn line is wide. small: things that only lie on others. What an end meets is what goes on behind them."""
    out = {}; skip = np.r_[False,[n in small for n in sheet.names]]
    for v,o in sheet.owner.items():
        rows_ = np.arange(len(o))[:,None]; flat = skip[o]
        # The nearest row above, and below, that shows something else than a small thing.
        up = np.maximum.accumulate(np.where(flat,-1,rows_),0); down = np.minimum.accumulate(np.where(flat,len(o),rows_)[::-1],0)[::-1]
        for n in sheet.names:
            m = o==sheet.id[n]; c = np.flatnonzero(m.any(0))
            if not len(c): continue
            for key,last,step,reach in (("top",m[:,c].argmax(0),-1,up),("bottom",len(m)-1-m[::-1][:,c].argmax(0),1,down)):
                row = int(last.min() if step<0 else last.max()); near = abs(last-row)<=line; y,x = last[near]+step,c[near]; inside = (y>=0)&(y<len(o)); at = np.full(len(y),-1); at[inside] = reach[y[inside],x[inside]]
                ok = (at>=0)&(at<len(o)); q = np.zeros(len(y),int); q[ok] = o[at[ok],x[ok]]; i,k = np.unique(q,return_counts=True); out[v,n,key] = row,{sheet.names[a-1] if a else "":int(b) for a,b in zip(i,k)}
    return out


def color(sheet, view, name, line):
    got = sheet.ink(view,name,line)
    if got is None: return None
    box,full,own = got; return np.median(full[own[box]],axis=0).round(1).tolist()


def sides(owner):
    """All pairs of neighbouring pixels with different owners: owner of both and the place between them (x, y)."""
    out = []
    for a,b,dx,dy in ((owner[:,:-1],owner[:,1:],1,0),(owner[:-1],owner[1:],0,1)):
        y,x = np.nonzero(a!=b); p,q = a[y,x],b[y,x]
        out.append(np.c_[np.minimum(p,q),np.maximum(p,q),x+(1+dx)/2,y+(1+dy)/2])
    return np.vstack(out)


def contacts(owner):
    """{(a, b): [length in pixels, x, y]}: how long two parts touch and the middle of that border."""
    s = sides(owner); s = s[s[:,0]>0]; out = {}
    for a,b in np.unique(s[:,:2],axis=0).astype(int) if len(s) else []:
        q = s[(s[:,0]==a)&(s[:,1]==b),2:]; out[int(a),int(b)] = [len(q),*q.mean(0).round(1).tolist()]
    return out


def calm(owner, line):
    """Every pixel goes to the part that has most of the pixels within a line's width of it. Single stray pixels turn no border then."""
    ids = np.unique(owner); size = 2*max(1,int(round(line)))+1
    return ids[np.argmax([nd.uniform_filter((owner==i).astype(np.float32),size,mode="nearest")+(owner==i)*.5/size**2 for i in ids],0)]


def joined(places, start):
    """Which places of a border are connected with the start. The far side of a thin part is another border."""
    at = np.rint(2*(np.vstack([places,start])-np.vstack([places,start]).min(0))).astype(int)+1; m = np.zeros(at.max(0)[::-1]+2,bool); m[at[:,1],at[:,0]] = True
    lab,_ = nd.label(nd.binary_dilation(m,np.ones((3,3))),np.ones((3,3))); q = lab[at[:,1],at[:,0]]; return np.isin(q[:len(places)],q[len(places):])


def front(owner, line, known=None, touching=None):
    """{(a, b): share}: for parts that touch, how much of what the drawing shows says that a lies in front of b.

    Where three regions meet, the outline of the one in front runs on without a turn, and the border of the other two ends
    at it. The turn is measured over a few widths of the drawn line. A part with another all around it shows no such place.
    What goes around the body also shows its far half, behind the others. That comes out from under them at the background,
    just like something worn below them. So a place at the background counts only for parts that meet nowhere else."""
    known = owner.max() if known is None else known; touching = contacts(owner) if touching is None else touching; owner = calm(owner,line); s = sides(owner); reach = 2*(line+1)+1; votes = {}
    corner = np.zeros(np.array(owner.shape)+1,bool)
    four = np.stack([owner[:-1,:-1],owner[:-1,1:],owner[1:,:-1],owner[1:,1:]],-1); f = np.sort(four,-1)
    corner[1:-1,1:-1] = ((np.diff(f,axis=-1)!=0).sum(-1)==2)
    deep = np.zeros(owner.shape)
    for i in np.unique(owner[owner>0]): deep = np.maximum(deep,nd.distance_transform_edt(np.pad(owner==i,1))[1:-1,1:-1])
    lab,n = nd.label(nd.binary_dilation(corner,ROUND,iterations=max(1,int(round(line)))))
    for i in range(1,n+1):
        y,x = np.nonzero((lab==i)&corner); at = np.array([x.mean(),y.mean()])
        near = s[(abs(s[:,2:]-at)<=reach).all(1)]; near = near[joined(near[:,2:],np.c_[x,y])]; d = near[:,2:]-at; r = np.hypot(*d.T); near,d = near[r>line/2],d[r>line/2]
        three = np.unique(near[:,:2]).astype(int)
        if len(three)!=3: continue
        # A region no wider than a line is a drawn line itself, and tells nothing about the parts beside it.
        around_ = tuple(slice(max(0,int(c-reach)),int(c+reach)+1) for c in at[::-1])
        if min(deep[around_][owner[around_]==i].max(initial=0) for i in three if i)<line+1: continue
        way = {}
        for a,b in ((0,1),(0,2),(1,2)):
            q = d[(near[:,0]==three[a])&(near[:,1]==three[b])]
            if len(q)>=line: v = q.mean(0); way[a,b] = v/max(np.hypot(*v),1)
        if len(way)!=3: continue
        # The outline of region k consists of the two borders it has. -1 is a straight run through the meeting place.
        turn = np.array([float(way[min(k,j),max(k,j)]@way[min(k,l),max(k,l)]) for k,j,l in ((0,1,2),(1,0,2),(2,0,1))])
        k = int(turn.argmin()); sure = np.sort(turn)[1]-turn[k]
        if three[k]==0: continue # The sheet is never in front. The two parts only end at the same place.
        for j in range(3):
            if j!=k and 0<three[j]<=known and three[k]<=known: votes.setdefault((int(three[k]),int(three[j]),bool(three[0]==0)),[]).append(sure)
    out = {}
    for a,b in touching:
        edge = not any((*k,False) in votes for k in ((a,b),(b,a)))
        p,q = (sum(votes.get((*k,edge),[])) for k in ((a,b),(b,a)))
        out[a,b] = None if p+q==0 else float(p/(p+q))
    return out


def around(owner):
    """[(inner, outer)]: parts that touch one other part and nothing else. They lie on it, or show through a hole in it."""
    s = sides(owner); out = []
    for a in np.unique(owner)[1:]:
        q = np.unique(s[(s[:,0]==a)|(s[:,1]==a),:2]); q = q[q!=a]
        if len(q)==1 and q[0]>0: out.append((int(a),int(q[0])))
    return out


def hosts(owners, resting, wraps=(), plates=()):
    """{part: the part it touches longest, over all views}, for the parts that lie on another one, such as a band.
    wraps: those that run around something. A plate such as a brim has nothing to run around."""
    total = {}
    for o in owners:
        for (a,b),t in contacts(o).items(): total[a,b] = total.get((a,b),0)+t[0]
    out = {}
    for a in resting:
        q = {(j if i==a else i):t for (i,j),t in total.items() if a in (i,j) and (j if i==a else i) not in resting and not (a in wraps and (j if i==a else i) in plates)}
        if q: out[a] = max(q,key=q.get)
    return out


def cuts_into(owner, a, b, line):
    """Whether part a was drawn over part b: it juts into b, so that the border of b, stretched straight past it, runs through a.
    Were b the one in front, its own outline would go on evenly there."""
    from scipy.spatial import ConvexHull, Delaunay, QhullError
    m = owner==a; y,x = np.nonzero((owner==b)&nd.binary_dilation(m,iterations=int(line)+2)); inside = np.argwhere(m)[:,::-1]
    try: hull = np.c_[x,y][ConvexHull(np.c_[x,y]).vertices]; n = (Delaunay(hull).find_simplex(inside)>=0).sum()
    except (QhullError,ValueError): return False # Too few pixels, or all in one row.
    return bool(n>len(x)) # Along an even border no more than the strip of pixels beside it lies there.


def again(owner, round_):
    """What goes around something can show its far half too: below its hem, after what it goes around, or at an opening, on both sides of what comes out of it.
    What lies in front of the far half tells nothing about the near one. {(part, the other one): pixels of the part that may be its far half, as seen past the other one}.
    An arm before a coat or a cord before a leg looks the same, so these pixels say nothing about these two, but all they can about everything else."""
    beside = {}; upto = lambda m,axis: np.maximum.accumulate(m,axis)
    for i in round_:
        own = owner==i; above,below = upto(own,0),upto(own[::-1],0)[::-1]
        for j in np.unique(owner[(owner>0)&~own&(above|below)]):
            k = owner==j; into = k&below # It goes on into this part further down, as a leg into a boot.
            m = own&(upto(k&above,0)|upto(into&upto(own,1),1)|upto((into&upto(own[:,::-1],1)[:,::-1])[:,::-1],1)[:,::-1])
            if m.any(): beside[int(i),int(j)] = m
    return beside


def overlaps(owner, line, host=None, small=(), round_=()):
    """The borders of one view, for the placement. host: what each resting part lies on. Such a part ends where the part
    below it ends, which looks as if a neighbour ran over both. So the order of the others is read with every resting
    part taken as a piece of its host. small: the resting parts that do not run around something, such as a star."""
    whole = owner.copy()
    for a,b in (host or {}).items(): whole[owner==a] = b
    touch = contacts(owner); meet = contacts(whole); known = whole.max(); ahead = front(whole,line,known,meet); pairs = {}
    for (i,j),m in again(whole,round_).items(): pairs.setdefault((min(i,j),max(i,j)),[]).append((i,m))
    for k,q in pairs.items():
        if k not in meet: continue
        apart = whole.copy()
        for i,m in q: apart[m] = known+i # A number of its own, above all others.
        ahead[k] = front(apart,line,known,{k:meet[k]})[k]
    # Where a resting part juts into a third one, that shows directly which of the two is in front.
    for a,b in touch:
        for i,j in ((a,b),(b,a)):
            if i in small and i in (host or {}) and j not in host and host[i]!=j and cuts_into(owner,i,j,line): ahead[a,b] = 1. if i==a else 0.
    return dict(owner=owner,contacts=touch,front=ahead,around=around(owner),host=dict(host or {}))


def iris(image, box):
    """From where to where the dark middle of an eye reaches between its two bright sides, in the rows around its middle. None where it has no bright side."""
    x0,y0,x1,y1 = box; h = (y1-y0)//4; a = np.asarray(image,float)[y0+h:y1-h,x0:x1].mean(-1)
    if a.shape[0]<2 or a.shape[1]<4: return None
    col = np.median(a,axis=0); lo,hi = col.min(),col.max(); dark = col<(lo+hi)/2; lab,k = nd.label(dark); size = np.bincount(lab,weights=(hi-col))[1:] if k else []
    if not k or dark.all(): return None
    i = np.flatnonzero(lab==1+int(np.argmax(size))); return [int(x0+i[0]),int(x0+i[-1]+1)]


def marks(image, face, line):
    """What is drawn on the skin, such as eyes, brows, nose and mouth: box, middle and area of each, darkest first.
    A pixel is drawn on when it is further from the usual color of the skin than the skin itself strays from it."""
    m = nd.binary_erosion(np.pad(nd.binary_fill_holes(face),1),ROUND,iterations=int(np.ceil(line))+1)[1:-1,1:-1]
    if not m.any(): return []
    a = np.asarray(image,float); skin = np.median(a[face],axis=0); off = np.linalg.norm(a-skin,axis=2)
    # The emptiest split between skin and ink: the one that keeps both sides most alike in themselves.
    v = np.sort(off[m]); n = np.arange(1,len(v)); left = np.cumsum(v)[:-1]; total = v.sum()
    gain = left**2/n+(total-left)**2/(len(v)-n); cut = v[gain.argmax()]
    ink = m&(off>cut); lab,k = nd.label(ink,ROUND); out = []
    for i,s in enumerate(nd.find_objects(lab)):
        y,x = np.nonzero(lab[s]==i+1); w = off[s][y,x]
        out.append(dict(box=[int(s[1].start),int(s[0].start),int(s[1].stop),int(s[0].stop)],
                        at=[float(np.average(x+s[1].start+.5,weights=w)),float(np.average(y+s[0].start+.5,weights=w))],area=len(y),ink=float(w.sum())))
    return sorted(out,key=lambda q:-q["ink"])


def grooves(image, own, line):
    """Where lines are drawn between the strands of a part. A line is a ridge that is darker than both of its sides.
    Short marks are shine or shade and do not count."""
    a = np.asarray(image,float).mean(-1); a = np.where(own,a,np.median(a[own])); s = max(line/2,.7)
    yy,xx,xy = (nd.gaussian_filter(a,s,order=o) for o in ((2,0),(0,2),(1,1)))
    ridge = np.clip((yy+xx)/2+np.sqrt(((yy-xx)/2)**2+xy**2),0,None)*own
    v = np.sort(ridge[own]); n = np.arange(1,len(v)); left = np.cumsum(v)[:-1]; total = v.sum()
    cut = v[(left**2/n+(total-left)**2/(len(v)-n)).argmax()]; lab,k = nd.label((ridge>cut)&own,ROUND); long = np.zeros(k+1,bool); size = np.array([0]+[max(q[0].stop-q[0].start,q[1].stop-q[1].start) for q in nd.find_objects(lab)])
    # What parts two strands is longer than a strand is wide there: from one side, or the next line at least as long as itself, to the other.
    far = nd.distance_transform_edt(np.pad(own,1))[1:-1,1:-1]
    for n in np.unique(size[1:])[::-1]:
        same = np.flatnonzero(size==n); wide = 2*nd.median(far,lab,same); long[same] = n>wide+line; far = np.minimum(far,nd.distance_transform_edt(~np.isin(lab,same)))
    return long[lab]


def follow(image, own, points, line, reach):
    """The drawn line that runs past these points, such as a brow: [[x, y]] for every column between the outer two.
    The points of the detector only say where to look. In every column the line lies where the picture has its darkest ridge,
    and it goes on to a neighbouring row in the next column. Drawings show a brow through the hair, so it is followed there too."""
    if len(points)<2: return None
    p = np.array(sorted([float(q[0]),float(q[1])] for q in points)); x = np.arange(int(p[0,0]),int(p[-1,0])+1); a = np.asarray(image,float).mean(-1); a = np.where(own,a,np.median(a[own])); s = max(line/2,.7)
    yy,xx,xy = (nd.gaussian_filter(a,s,order=o) for o in ((2,0),(0,2),(1,1))); mean,half = (yy+xx)/2,np.sqrt(((yy-xx)/2)**2+xy**2); ridge = np.clip(mean+half,0,None)
    # Only what runs along: a ridge from top to bottom is the edge of a strand.
    along = ridge*np.clip(.5+(yy-xx)/(4*np.where(half>0,half,1)),0,1)*own; mid = np.interp(x,p[:,0],p[:,1]); off = np.arange(-int(np.ceil(reach)),int(np.ceil(reach))+1)
    rows = np.clip(np.round(mid)[:,None].astype(int)+off,0,a.shape[0]-1); got = along[rows,x[:,None]]; best = got[0].copy(); back = []
    for i in range(1,len(x)):
        d = int(round(mid[i])-round(mid[i-1])); q = np.stack([np.pad(best,len(off))[len(off)+np.arange(len(off))+d+e] for e in (-1,0,1)]); back.append(q.argmax(0)-1+d); best = q.max(0)+got[i]
    j = int(best.argmax()); path = [j]
    for b in back[::-1]: j = int(np.clip(j+b[j],0,len(off)-1)); path.append(j)
    path = np.array(path[::-1]); y = rows[np.arange(len(x)),path]; return [[int(u),int(v)] for u,v in zip(x,y)]


def hair_and_skin(image, owner, skin, hair, keep, line):
    """Settles by color what lies along the border of hair and skin. Returns the owners.
    A spot in the skin that is as dark as hair and hangs together with the hair is the tip of a strand. A spot in the hair that has
    the color of skin and hangs together with the skin is skin that shows between the strands.
    keep: the eyes. A spot that is part of one stays, and so does the fold of its lid: a line that runs across, nearer to the eye than to the hair.
    The line around the face stays with the face as well: only what reaches further in than a line is wide is a tip."""
    a = np.asarray(image,float); s,h = owner==skin,owner==hair; out = owner.copy()
    if not s.any() or not h.any(): return out
    one,two = np.median(a[s],0),np.median(a[h],0); d = two-one; like = (a-one)@d/(d@d)>.5
    tone = a.mean(-1); yy,xx = (nd.gaussian_filter(tone,max(line/2,.7),order=o) for o in ((2,0),(0,2))); lids = np.zeros(s.shape,bool); lab,_ = nd.label(keep,ROUND)
    for i in range(1,lab.max()+1): lids |= nd.distance_transform_edt(lab!=i)<nd.distance_transform_edt(~h)
    past = nd.distance_transform_edt(~h)>line; edge = nd.binary_dilation((owner!=skin)&~h,iterations=int(np.ceil(line))+1); deep = s&like&past&~edge&~(lids&(yy>xx)); tip = s&like&~edge&~(lids&(yy>xx))&nd.binary_dilation(deep,ROUND,iterations=int(np.ceil(line)))
    for spot,other,to in ((tip,h,hair),(h&~like,s,skin)):
        lab,_ = nd.label(spot,ROUND); touch = np.unique(lab[nd.binary_dilation(other,ROUND)&spot]); held = np.unique(lab[spot&keep]); out[np.isin(lab,np.setdiff1d(touch,np.r_[0,held]))] = to
    return out


def nearest(found, point, reach):
    """The drawn mark a guess of the detector points at. The guess only says where to look; the numbers are the mark's."""
    def far(q): l,t,r,b = q["box"]; return np.hypot(max(l-point[0],point[0]-r,0),max(t-point[1],point[1]-b,0))
    q = [k for k in found if far(k)<=reach]
    return min(q,key=lambda k:(far(k),-k["ink"])) if q else None


def one_feature(found):
    """One feature out of all the marks its points lead to. A mouth is often drawn darker at its two corners than between them,
    and then either corner alone is not the mouth."""
    q = [k for i,k in enumerate(found) if k and not any(k is o for o in found[:i])]
    if len(q)<2: return q[0] if q else None
    box = [f(k["box"][i] for k in q) for i,f in enumerate((min,min,max,max))]
    return dict(box=box,at=[(box[i]+box[i+2])/2 for i in (0,1)],area=sum(k["area"] for k in q),ink=sum(k["ink"] for k in q)) # No mark is the feature by itself, so its middle is that of the whole.


def face_lines(sheet, name="face"):
    """The outline of the face, row by row, by the same reading of edges that every part uses. An edge that hair or a hat
    hides is None. The chin is the lowest row of its skin. At the side: the line of the profile."""
    out = {}
    for v,ends in (("front",(0,1)),("side",(1,))):
        if not sheet.seen(v,name): out[v] = None; continue
        ys = np.flatnonzero((sheet.owner[v]==sheet.id[name]).any(1)); e = [solid.edge(sheet,(v,),name,ys,k) for k in ends]
        out[v] = [[int(y),*(None if np.isnan(q[i]) else float(q[i]) for q in e)] for i,y in enumerate(ys)]
    out["chin"] = out["front"][-1][0] if out["front"] else None
    return out


def clearance(owner, front, line):
    """{part: pixels}: how far the outline of a part stands out from what it covers. It is read where the outline of the figure
    steps from the one to the other, as at a hem or a cuff: the least step of all such places is that of the cloth itself.
    front: {(a, b): share} as front() measures it."""
    s = np.stack([owner[:-1,:-1],owner[:-1,1:],owner[1:,:-1],owner[1:,1:]],-1); q = np.sort(s,-1); out = {}; reach = int(np.ceil(line))+1
    for y,x in np.argwhere((q[...,0]==0)&((np.diff(q,axis=-1)!=0).sum(-1)==2))+1:
        a,b = (int(k) for k in np.unique(s[y-1,x-1])[1:]); share = front.get((a,b))
        if share is None or share==.5: continue
        over = a if share>.5 else b; way = 1 if owner[y-1:y+1,min(x,owner.shape[1]-1)].min()==0 else -1 # Toward the sheet.
        for r in (y-1-reach,y+reach):
            if not 0<=r<len(owner): continue
            k = x if way>0 else x-1; n = 0
            while 0<=k<owner.shape[1] and owner[r,k]==over: k += way; n += 1
            if n and 0<=k<owner.shape[1] and owner[r,k]==0: out.setdefault(over,[]).append(n)
    return {k:float(min(v)) for k,v in out.items()}


def border(owner, a, b):
    """The places (x, y) where two sets of parts meet, such as the hairline between hair and face."""
    s = sides(owner); m = np.isin(s[:,0],a)&np.isin(s[:,1],b)|np.isin(s[:,0],b)&np.isin(s[:,1],a); return s[m][:,2:].tolist()


def missing(sheet, parts):
    """Everything that is asked of every part but not shown: its width from the front, its thickness from the side, where it ends. With the reason."""
    out = []; split = lambda q: [[int(a[0]),int(a[-1])] for a in np.split(np.array(q),np.flatnonzero(np.diff(q)>1)+1)]
    for n in sheet.names:
        d = parts[n]
        if not d: out.append(dict(part=n,what="all",why="no view shows it")); continue
        for what,v in (("width","front"),("thickness","side")):
            got = d.get(v,{}).get("rows",[])
            if not got: out.append(dict(part=n,what=what,why=f"not in the {v} view")); continue
            for side,k in (("first",1),("second",2)):
                hid = [q[0] for q in got if q[k] is None]
                if hid: out.append(dict(part=n,what=f"{what}, {side} edge",why="hidden",rows=split(hid)))
        for key in ("top","bottom"):
            e = d.get("front",{}).get("ends",{}).get(key)
            if e and e["y"] is None: out.append(dict(part=n,what=key,why="hidden by "+e["hidden_by"]))
    return out


def differs(parts):
    """{part: pixels}: how far the back view disagrees with the front about the same edges. The front counts."""
    out = {}
    for n,d in parts.items():
        if not {"front","back"}<=set(d): continue
        a,b = ({q[0]:q for q in d[v]["rows"]} for v in ("front","back")); off = [abs(a[y][k]-b[y][k]) for y in a.keys()&b.keys() for k in (1,2) if a[y][k] is not None and b[y][k] is not None]
        if off: out[n] = round(float(np.median(off)),2)
    return out
