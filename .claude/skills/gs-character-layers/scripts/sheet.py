"""The drawing as a table of pixels with an owner each, and what is read off these pixels.

Whoever imports this reads the drawing. The placement gets solid.Views with the values that were measured here.
"""
import functools

import numpy as np
from scipy import ndimage as nd
from solid import Views,covering,edge,evened


def match_profiles(owner, image, offsets, profiles, alien):
    """Use an observed cross section only if it crosses one part boundary.
    A sample must be connected to this pixel through the same visible part."""
    y,x = np.indices(owner.shape)
    best = np.zeros(owner.shape,np.float32)
    color = image.astype(np.float32)
    for (dy,dx),score in zip(offsets,profiles.transpose(2,0,1)):
        for sign in (-1,1):
            valid = (owner!=0)&~alien
            for step in range(1,max(abs(dy),abs(dx))+1):
                i,j = y+sign*np.sign(dy)*step,x+sign*np.sign(dx)*step
                valid &= (i>=0)&(i<len(owner))&(j>=0)&(j<owner.shape[1])
                i,j = i.clip(0,len(owner)-1),j.clip(0,owner.shape[1]-1)
                valid &= (owner[i,j]==owner)&~alien[i,j]
            u,v = y-sign*dy,x-sign*dx
            valid &= (u>=0)&(u<len(owner))&(v>=0)&(v<owner.shape[1])
            u,v = u.clip(0,len(owner)-1),v.clip(0,owner.shape[1]-1)
            other = owner[u,v]
            valid &= (other!=0)&(other!=owner)&~alien[u,v]
            # Reject a third part or a return to this part along the profile.
            crossed = np.zeros_like(valid)
            for step in range(1,max(abs(dy),abs(dx))+1):
                r = (y-sign*np.sign(dy)*step).clip(0,len(owner)-1)
                c = (x-sign*np.sign(dx)*step).clip(0,owner.shape[1]-1)
                crossed |= owner[r,c]==other
                valid &= (owner[r,c]==np.where(crossed,other,owner))&~alien[r,c]
            pick = valid&(score>best)
            best[pick] = score[pick]
            color[pick] = image[i[pick],j[pick]]
    return np.dstack((color,best/255))


class Sheet(Views):
    """The drawing with an owner for every pixel and the axes that place its views in space."""
    def __init__(self, image, owner, names, axes, hides, alien=(), samples=()):
        self.samples = dict(samples)
        self.image,self.owner = {v:np.asarray(q,float) for v,q in image.items()},owner; every = [None,*names]
        super().__init__(axes,names,{**dict.fromkeys(owner,hides),**dict(getattr(hides,"items",tuple)())},{v:{every[i] for i in np.unique(o)}-{None} for v,o in owner.items()},1.,{},{}) # hides[view][a,b]: part a is drawn over part b in that view. line: how wide the drawn line is. Whoever measured it writes it here.
        self.alien = {**dict.fromkeys(owner,np.zeros((1,1),bool)),**dict(alien)}

    def allowed(self, view, name):
        """Pixels where the part may lie: its own, and those of parts that are not known to lie behind it. The paper, and what lies behind it, prove a gap."""
        ok = np.r_[False,~np.asarray(self.hides[view],bool)[self.id[name]-1]]; ok[[self.id[n] for n in (name,*self.grown.get(name,()))]] = True # What grows out of it, as a brim out of its crown, shares a real edge with it and still covers the rest of it.
        return ok[self.owner[view]]&~self.behind(view,name)

    def behind(self, view, name):
        """Pixels of a brim that are its far half, seen past a part. Over the head it is the near half: the hair goes on below it."""
        return self.past(view,name)&~self.skull.get(view,np.zeros(1,bool))

    def past(self, view, name):
        """Pixels of a brim that are seen past a part, in the rows of the part. A brim covers what hangs below its near half. Where nothing of the part comes out below, or where the part or something it hides shows above, that is the far half."""
        o = self.owner[view]; own = o==self.id[name]; below = np.logical_or.accumulate(own[::-1],0)[::-1]; out = np.zeros(o.shape,bool)
        for n in {*self.flares}&{*self.id}-{name,*self.grown.get(name,())}:
            under = np.r_[False,np.asarray(self.hides[view],bool)[self.id[n]-1]]; under[self.id[name]] = True; out |= (o==self.id[n])&(~below|np.logical_or.accumulate(under[o],0))&own.any(1)[:,None]
        return out

    def stray(self):
        """How far front and back usually disagree about the same edge, in pixels, over all parts that both show."""
        ys = range(len(self.owner["front"])); d = [np.nanmedian(np.concatenate([abs(edge(self,("front",),n,ys,k)-edge(self,("back",),n,ys,k)) for k in (0,1)])) for n in self.names]; return float(np.nan_to_num(np.nanmedian(d)))

    @functools.lru_cache(None)
    def field(self, view, name):
        """Signed distance in pixels to where the part may lie, positive inside."""
        return evened(self.allowed(view,name),self.line)

    @functools.lru_cache(None)
    def ink(self, view, name, line):
        """The part's own colors in one view, continued over what hides it."""
        return tint(self,view,name,line)

    @functools.lru_cache(None)
    def border(self, view, name): return borders(self,view,name)


def spread(value, weight, scales):
    """Known colors carried on to where there are none. Each scale counts as much as there are known colors within it: the closest ones first, and the wider scales fill in what is left. A few doubtful pixels beside an edge do not outweigh the clean ones behind them."""
    out = (value*weight[...,None]).sum((0,1))/max(float(weight.sum()),1e-9); out = np.broadcast_to(out,value.shape).copy()
    for s in sorted(scales,reverse=True):
        g = nd.gaussian_filter(weight,s); mean = np.stack([nd.gaussian_filter(value[...,c]*weight,s) for c in range(3)],-1)/np.maximum(g,1e-9)[...,None]; k = np.clip(g,0,1)[...,None]; out = out*(1-k)+mean*k
    return out


def further_in(blank, own, line):
    """For every pixel the row and the column of the one whose color counts for it. Beside the outline against the paper the paper and a light rim are mixed into the colors. A pixel of the part that lies no further from the paper than a drawn line is wide
    stands for the one that lies furthest in, of the pixels of the part within that width, and of those that lie as far in the nearest. On a narrow strand that is its middle. All other pixels stand for themselves."""
    deep = nd.distance_transform_edt(np.pad(~blank,1))[1:-1,1:-1]; i,j = np.indices(own.shape); y,x = np.nonzero(own&(deep<=line)); r = int(np.ceil(line)); off = np.indices((2*r+1,2*r+1)).reshape(2,-1).T-r; far = np.hypot(*off.T); off = off[np.argsort(far,kind="stable")][:(far<=line).sum()]
    rows,cols = (q[:,None]+k for q,k in zip((y,x),off.T)); best = np.pad(np.where(own,deep,-1.),r,constant_values=-1.)[rows+r,cols+r].argmax(1); at = np.arange(len(y)); i[y,x],j[y,x] = rows[at,best],cols[at,best]; return i,j


def tint(sheet, view, name, line):
    """Resolve measured samples within the assigned part, then fill occluded pixels."""
    own = sheet.owner[view]==sheet.id[name]; y,x = np.nonzero(own); pad = int(np.ceil(4*(line+1)))
    box = slice(max(0,y.min()-pad),y.max()+pad+1),slice(max(0,x.min()-pad),x.max()+pad+1); m = own[box]; pic = sheet.image[view][box]; blank = sheet.owner[view]==0
    deep = nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]; edge_ = np.exp(-(np.maximum(deep-1,0)/(line+1))**2); known = m*~np.broadcast_to(sheet.alien[view],own.shape)[box].astype(bool)*1.
    white = np.full((1,3),float(np.iinfo(np.uint8).max)); ink = np.median(pic[m&(deep<=line)],axis=0); paper = np.median(np.r_[sheet.image[view][blank],white],axis=0)
    # Retain paper and ink correction. Cross-part evidence comes from measure only.
    scales = [(line+1)*2**k for k in range(5)]
    i,j = further_in(blank[box],known>0,line); pic,edge_ = pic[i,j],edge_[i,j]; clean = known*(1-edge_+1e-3)
    others = (ink,edge_),(paper,nd.maximum_filter(blank[box],3)[i,j])
    for _ in range(4): # The surface tells what is mixed in, and that tells the surface.
        under = spread(pic,clean,scales); uneven = max(float(np.sum(np.linalg.norm(pic-under,axis=-1)*clean)/clean.sum()),1.); own = pic; pure = 1.
        for other,near in others:
            # How much of another color is mixed in. Only a color that lies on the way from the surface to that one is a mixture. A trim has a hue of its own.
            way,off = other-under,own-under; k = np.clip((way*off).sum(-1)/np.maximum((way**2).sum(-1),1.),0,1); k = k*np.exp(-(np.linalg.norm(off-k[...,None]*way,axis=-1)/uneven)**2)*near; own = own-k[...,None]*way; pure = pure*(1-k)
        clean = known*np.maximum(pure,1e-3)**4
    sure = known
    if view in sheet.samples:
        candidate = sheet.samples[view][box][i,j]
        weight = candidate[...,3]*known
        blend = (1-(1-weight)**3)[...,None]
        own = own*(1-blend)+candidate[...,:3]*blend
        pic = pic*(1-blend)+candidate[...,:3]*blend
        clean = clean*(1-weight)
        sure = known*(1-weight)**2
    return box,np.where(known[...,None]>0,np.clip(own,0,white),spread(pic,clean,scales)),sure


def runs(sheet, view, name, y, behind_row=None):
    """Pieces of a row that background separates, in space, with whether each end is a real edge."""
    row = np.pad(sheet.owner[view][y],1); own = np.flatnonzero(row==sheet.id[name]); near = covering(sheet,view,name)[row]&~np.pad(sheet.behind(view,name)[y] if behind_row is None else behind_row,1)
    _,first = np.unique(np.cumsum(row==0)[own],return_index=True); a,b = own[first],own[np.r_[first[1:]-1,-1]]; turn = sheet.turn(view)
    return sorted((*sorted(sheet.across(view,np.array([i-1.,j]))),*[bool(q) for q in (~near[[i-1,j+1]])[::turn]]) for i,j in zip(a,b))


def borders(sheet, view, name):
    """What the picture shows of both ends of a part, row by row, [row, end, (where it lies in space, what lies beyond it as a number of the
    regions, the column of that pixel, whether that is the far half of a brim)]. Whether something hides the rest there is not said here."""
    o = np.pad(sheet.owner[view],((0,0),(1,1))); far = np.pad(sheet.past(view,name),((0,0),(1,1))); own = o==sheet.id[name]; out = np.full((len(o),2,4),np.nan); y = np.flatnonzero(own.any(1)); a,b = own[y].argmax(1),own.shape[1]-1-own[y,::-1].argmax(1)
    for k,at,c in zip((0,1)[::sheet.turn(view)],(a-1,b),(a-1,b+1)): out[y,k] = np.stack([sheet.across(view,at.astype(float)),o[y,c],c-1,far[y,c]],-1)
    return out
