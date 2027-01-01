"""Which part every drawn pixel shows: the one that fits best, by one calculation for all parts.

Two things speak for a part at a pixel: how near the coarse answer of SAM 3 for it is, and how usual the color of the pixel is in that part, nearby and as a whole.
A place does not speak for itself: its color counts for a part only as far as the part shows that color elsewhere.
Both are chances, so they are multiplied. Pixels of one color that lie side by side are judged together, so that a border comes to lie on a change of color."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as nd
from common.solid import away

BINS = 32
STEP = .2


def guided(guide, r):
    """An average over the neighbourhood that does not run across a change of color (guided filter). Returns the function that takes one picture."""
    box = lambda q: nd.uniform_filter(q,(2*r+1,2*r+1)+(0,)*(q.ndim-2),mode="nearest"); I = guide; m = box(I); C = box(I[...,:,None]*I[...,None,:])-m[...,:,None]*m[...,None,:]
    # A change of color counts as one if it is larger than what the picture varies by within its even places.
    even = np.median(np.trace(C,axis1=2,axis2=3))/3+1e-6; inv = np.linalg.inv(C+even*np.eye(3))
    def run(q):
        mq = box(q); a = np.einsum("...ij,...j",inv,box(I*q[...,None])-m*mq[...,None]); b = mq-(a*m).sum(-1); return (box(a)*I).sum(-1)+box(b)
    return run


def halfway(image, solid_):
    """An edge lies where the color is halfway between the paper and what is drawn there. A pixel at the paper that has less than half of it is paper.
    A mixed pixel has the hue of what is drawn beside it. Pale skin beside a dark line is as light, but has a hue of its own."""
    a = np.asarray(image,float); paper = np.median(a[~solid_],axis=0); d = a-paper; off = np.linalg.norm(d,axis=-1); h,w = off.shape
    y,x = np.nonzero(solid_&nd.binary_dilation(~solid_,np.ones((3,3)))); j,i = np.indices((5,5)).reshape(2,-1)-2; v,u = np.clip(y[:,None]+j,0,h-1),np.clip(x[:,None]+i,0,w-1); k = off[v,u].argmax(1); n = d[v[np.arange(len(y)),k],u[np.arange(len(y)),k]]
    p = d[y,x]; t = (p*n).sum(1)/np.maximum((n*n).sum(1),1e-9); mixed = (t<.5)&(np.linalg.norm(p-t[:,None]*n,axis=1)<=off[y,x]/2); out = solid_.copy(); out[y[mixed],x[mixed]] = False; return out


def ink(image, solid_, line=1.):
    """The drawn lines, 0 to 1: how much darker a thin place is than what lies on both sides of it, against the line around the figure."""
    t = np.asarray(image,float).mean(-1); w = 2*int(np.ceil(line+1))+1; d = nd.grey_closing(t,size=(w,w))-t; rim = solid_&~nd.binary_erosion(solid_,iterations=2)
    return np.clip(d/max(np.quantile(d[rim],.75),1.),0,1)


def spread(m, stop, cell):
    """Like a blur as wide as cell, but it passes a drawn line only as far as the line is faint."""
    q = m.astype(float); down,right = np.minimum(1-stop[1:],1-stop[:-1]),np.minimum(1-stop[:,1:],1-stop[:,:-1])
    for _ in range(int(np.ceil(cell*cell/(2*STEP)))):
        a = down*(q[1:]-q[:-1])*STEP; b = right*(q[:,1:]-q[:,:-1])*STEP; q[:-1] += a; q[1:] -= a; q[:,:-1] += b; q[:,1:] -= b
    return q


def connected(inner, alike):
    """Numbers for the pixels of inner that hang together over neighbours that are alike, -1 elsewhere. alike: takes the two sides of all pairs of neighbours, as index expressions."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    at = np.arange(inner.size).reshape(inner.shape); pairs = []
    for p,q in ((np.s_[1:],np.s_[:-1]),(np.s_[:,1:],np.s_[:,:-1])): ok = inner[p]&inner[q]&alike(p,q); pairs.append((at[p][ok],at[q][ok]))
    i,j = (np.concatenate([k[n] for k in pairs]) for n in (0,1)); lab = connected_components(coo_matrix((np.ones(len(i),bool),(i,j)),(inner.size,)*2),directed=False)[1]
    return np.where(inner.ravel(),lab,-1)


def areas(image, solid_):
    """Places of one color, numbered: neighbours that differ by no more than one bin of the histogram, without the drawn lines."""
    a = np.asarray(image,float); return connected(solid_&(ink(image,solid_)<=.5),lambda p,q: np.linalg.norm(a[p]-a[q],axis=-1)<=256/BINS)


def narrow(lab, shape, cell):
    """The parts of the places of one color that are nowhere wider than the error of SAM 3 on both sides, numbered, -1 elsewhere: small places, and what runs out of a wide place, as skin does between two strands."""
    at = lab.reshape(shape); rim = np.zeros(shape,bool); down,right = at[1:]!=at[:-1],at[:,1:]!=at[:,:-1]; rim[1:] |= down; rim[:-1] |= down; rim[:,1:] |= right; rim[:,:-1] |= right
    core = nd.distance_transform_edt(np.pad(~rim,1,constant_values=False))[1:-1,1:-1]+1>cell; far = away(core); j,i = nd.distance_transform_edt(~core,return_distances=False,return_indices=True)
    return connected((at>=0)&~((far<=cell)&(at[j,i]==at)),lambda p,q: at[p]==at[q])


def across(owner, count):
    """For every part the pixels from which it is reached up, down, left or right as the next part, or as the one behind that. There it may go on under its neighbour."""
    out = np.zeros((count+1,*owner.shape),bool); rows,cols = np.indices(owner.shape)
    for turn in range(4):
        o = np.rot90(owner,turn); h,w = o.shape; first = np.zeros(o.shape,int); second = np.zeros(o.shape,int)
        for x in range(1,w):
            new = o[:,x]!=o[:,x-1]; first[:,x] = np.where(new,o[:,x-1],first[:,x-1]); second[:,x] = np.where(new,first[:,x-1],second[:,x-1])
        for near in (first,second): out[np.rot90(near,-turn),rows,cols] = True
    return out


def complete(image, solid_, dark):
    """How completely a drawn line stops: how dark the line around the figure is on average, against its own darker places. There is a line everywhere, so where it is faint, a line is that faint. dark: from ink."""
    rim = solid_&~nd.binary_erosion(solid_,iterations=2); return float(nd.maximum_filter(dark,3)[rim].mean())


def nearness(image, first, solid_, count, cell):
    """How likely each part is at every pixel by the answer of SAM 3 alone, for a given share of places that it misses. It is off by about one cell. Where it misses a place altogether, a large part is as much likelier to show there as it is larger.
    Where the part does not go on behind a neighbour either, two things had to go wrong."""
    dark = ink(image,solid_); stop = np.where(solid_,dark*complete(image,solid_,dark),1.); total = (first>0).sum(); joined = across(first,count); near = np.zeros((count+1,*first.shape)); size = np.zeros(count+1)
    for k in np.unique(first): m = first==k; near[k] = spread(m,stop,cell); size[k] = m.sum()/total; joined[k] |= m
    return lambda missed: (1-missed)*near+np.where(joined,missed,missed**2)*size[:,None,None]


def missed(far, now):
    """The share of the drawn pixels that show a part although every answer of SAM 3 for it lies further off than its error, as far as the division tells so far. far: for every part where that is so. One pixel more of either kind, so that nothing is ever certain."""
    drawn = now>0; return float((np.take_along_axis(far,now[None],0)[0]&drawn).sum()+1)/float(drawn.sum()+2)


def varies(image, lab):
    """By how many bins two places of one color can differ: neighbours up to one bin apart count as one color (see areas), the bins round off, and the even places of this picture vary by themselves. lab: these places."""
    a = np.asarray(image,float).reshape(-1,3); ok = lab>=0; n = np.bincount(lab[ok])
    var = [np.bincount(lab[ok],a[ok,k]**2)/np.maximum(n,1)-(np.bincount(lab[ok],a[ok,k])/np.maximum(n,1))**2 for k in range(3)]; return float(np.sqrt(np.average(np.maximum(np.mean(var,0),0),weights=n)/(256/BINS)**2+1/3+1/12)) # The square of the deviation of an even spread: from -1 to 1 it is 1/3, over one bin 1/12.


def tones(image, lab, wide):
    """What stays the same however the parts are divided: which color of which place every pixel has, and how alike the colors of one place are. lab: the places of one color. wide: by how many bins one color varies."""
    from scipy.sparse import csr_matrix
    q = np.minimum((np.asarray(image,float).reshape(-1,3)/256*BINS).astype(int),BINS-1); code = ((lab.astype(np.int64)+1)*BINS+q[:,0])*BINS**2+q[:,1]*BINS+q[:,2]; kinds,of = np.unique(code,return_inverse=True); of = of.ravel()
    place,tint = kinds//BINS**3-1,np.stack([kinds//BINS**2%BINS,kinds//BINS%BINS,kinds%BINS],1); d = np.zeros(2*BINS+1); d[BINS] = 1; bell = nd.gaussian_filter1d(d,wide,mode="constant"); rows,cols,much = [],[],[]
    start = np.flatnonzero(np.r_[True,np.diff(place)!=0]); end = np.r_[start[1:],len(place)]
    for i,j in zip(start,end):
        k = np.prod(bell[BINS+tint[i:j,None]-tint[None,i:j]],-1); r,c = np.nonzero(k); rows.append(r+i); cols.append(c+i); much.append(k[r,c])
    number = np.cumsum(np.r_[True,np.diff(place)!=0])-1; none = place<0
    return dict(wide=wide,of=of,tint=tint,number=np.where(none,-1,number),alike=csr_matrix((np.concatenate(much),(np.concatenate(rows),np.concatenate(cols))),(len(kinds),)*2))


def chances(near, now, tone):
    """The two chances for every part at every pixel, multiplied, as logarithms. near: from nearness, which stays the same. now: the parts as they are divided so far, which tell their colors. tone: from tones."""
    of,tint,number = tone["of"],tone["tint"],tone["number"]; count = len(near)-1; many = len(tint); out = np.zeros((count+1,*now.shape),np.float32); least = 1/now.size
    have = np.bincount(of*(count+1)+now.ravel(),minlength=many*(count+1)).reshape(many,-1).astype(float); sizes = have.sum(0); placed = number>=0; n = number.max()+1
    # What a place adds to the color of the part it was given to is taken off again there. Only the largest place of a part stands for the part itself.
    held = np.stack([np.bincount(number[placed],have[placed,k],n) for k in range(count+1)],1); largest = n-1-held[::-1].argmax(0); own = tone["alike"]@have
    for k in range(count+1):
        H = np.bincount(np.ravel_multi_index(tint.T,(BINS,)*3),have[:,k],BINS**3).reshape((BINS,)*3); hit = nd.gaussian_filter(H,tone["wide"],mode="constant")[tuple(tint.T)]; less = placed&(number!=largest[k])
        with np.errstate(divide="ignore"): out[k] = np.log(near[k])+np.log(np.maximum(hit-np.where(less,own[:,k],0),0)/np.maximum(sizes[k]-np.where(less,held[number,k],0),1)+least)[of].reshape(now.shape)
    return out


def as_one(owner, L, thin):
    """What is no wider than the error of SAM 3 goes to one part as a whole: the one that all of its pixels together speak for most. No border inside of it could be told from that error. thin: from narrow."""
    ok = thin>=0; total = np.stack([np.bincount(thin[ok],np.nan_to_num(l.ravel()[ok],neginf=-1e6),thin.max()+1) for l in L])
    out = owner.ravel().copy(); out[ok] = total.argmax(0)[thin[ok]]; return out.reshape(owner.shape)


def owners(image, first, solid_, count, cell, parted=(), held=False):
    """first: the coarse regions, 0 where none is known. solid_: the pixels that are drawn at all. parted: see enclosed. held: the pixels that keep the part they have in first. Goes on until nothing changes any more, or a division comes up again."""
    solid_ = halfway(image,solid_); held = held&solid_; stay = lambda q: np.where(held,first,q)
    a = nd.gaussian_filter(np.asarray(image,float),(.5,.5,0))/255; run = guided(a,int(np.ceil(cell))); o = np.where(solid_,first,0)
    lab = areas(image,solid_); thin = narrow(lab,o.shape,cell); near = nearness(image,o,solid_,count,cell); tone = tones(image,lab,varies(image,lab)); met = set()
    far = np.stack([away(o==k)>cell for k in range(count+1)])
    # At first the share that color alone tells, which is at least as large. Then that of the division itself.
    L = chances(np.ones((count+1,*o.shape)),o,tone); L[0] = -np.inf; share = missed(far,L.argmax(0)*solid_)
    from concurrent.futures import ThreadPoolExecutor
    many = ThreadPoolExecutor() # The parts do not depend on each other.
    while o.tobytes() not in met:
        met.add(o.tobytes()); L = chances(near(share),o,tone); L[0] = -np.inf; top = L.max(0); P = np.exp(L-top); P /= P.sum(0)
        o = stay(as_one(np.where(solid_,np.stack(list(many.map(run,P))).argmax(0),0),L,thin)); share = missed(far,o)
    many.shutdown(); o = stay(beside_lines(image,o,solid_)); kept = stay(worth(o,L,solid_,lab)); return enclosed(kept,parted),kept!=o # A shine or a speck does not show the color of the part it lies on.


def beside_lines(image, owner, solid_):
    """A drawn line has the color of the line and not of a part, so its color does not tell whose it is. Each half of it goes to the colored area that is nearest."""
    dark = solid_&(ink(image,solid_)>.5); area = solid_&~dark
    j,i = nd.distance_transform_edt(~area,return_indices=True)[1]; return np.where(dark,owner[j,i],owner)


def worth(owner, L, solid_, lab):
    """Every separate piece has to explain the drawing better by more than it takes to describe it: its place, and one of three directions for every step of its outline that no change of color shows already. lab: the places of one color.
    Otherwise it is a shine or a speck of the part around it. Both ways are summed up over the piece, and the better one is taken. The drawn lines in it do not count: their color is that of no part."""
    out = owner.copy(); place = np.log(solid_.sum()); at = lab.reshape(owner.shape); told = at>=0; same = [(at[1:]==at[:-1])&(at[1:]>=0),(at[:,1:]==at[:,:-1])&(at[:,1:]>=0)]
    for k in np.unique(owner[owner>0]):
        lab,n = nd.label(owner==k,np.ones((3,3)))
        for i,s in enumerate(nd.find_objects(lab),1):
            s = tuple(slice(max(q.start-1,0),q.stop+1) for q in s); m = lab[s]==i; rim = sum(int((np.diff(m.astype(int),axis=k)!=0)[same[k][tuple(slice(q.start,q.stop-(j==k)) for j,q in enumerate(z))]].sum()) for z in [tuple(slice(q.start,min(q.stop,n_)) for q,n_ in zip(s,owner.shape))] for k in (0,1))
            near = np.unique(owner[s][nd.binary_dilation(m)&~m]); near = near[near>0]; total = {int(j):float(L[j][s][m&told[s]].sum()) for j in near}; total[int(k)] = float(L[k][s][m&told[s]].sum())-place-rim*np.log(3)
            out[s][m] = max(total,key=total.get)
    return out


def enclosed(owner, parted=()):
    """What has the color of the paper but lies in the middle of one single part, such as the white of an eye, is that part. An opening between several parts is none of them.
    parted: the numbers of the parts through which what lies behind them shows. In the middle of these it is paper."""
    out = owner.copy(); lab,n = nd.label(owner==0); grown = nd.grey_dilation(owner,size=3)
    least = np.where(owner>0,owner,owner.max()+1); low = nd.minimum(nd.grey_erosion(least,size=3),lab,range(1,n+1)); high = nd.maximum(grown,lab,range(1,n+1)); edge = np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]])
    one = np.r_[0,np.where(np.equal(low,high),high,0)].astype(int); one[edge] = 0; one[np.isin(one,parted)] = 0; return np.where(owner==0,one[lab],out)
