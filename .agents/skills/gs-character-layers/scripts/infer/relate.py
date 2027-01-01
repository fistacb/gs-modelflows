"""The last part of measuring: which part lies on, around or beside which, as the borders in the drawing, the joints and the answers of the agent
tell it, and what follows from that for the regions: right and left limbs, and the rows of the side view at the heights of the front view.

The placement gets the tables that come out of this. It does not run it."""
import numpy as np
from scipy import ndimage as nd
import contracts.schema as schema
import common.solid as solid
from infer.agent import HANDS
from infer.joints import LIMBS,bones,nearest
from common.names import SIDES,SUFFIX,base,further_in,together,twin
from contracts.shapes import AROUND,BARE,BODY,BONES,CHAIN,CLOTH,FALLS,FIXED,HANGS,HOME,JOINED,LIMB,PARTED,RESTS,onward

SEEN = "measured with the joints of the pose model"


def two_sided(mask, middle):
    """Whether a part is a pair: it has pieces on both sides of the middle of the figure, and none that crosses it."""
    x = [(q[1].start-middle,q[1].stop-middle) for q in nd.find_objects(nd.label(mask,np.ones((3,3)))[0])]
    return any(b<=0 for _,b in x) and any(a>=0 for a,_ in x) and all(b<=0 or a>=0 for a,b in x)


def order(names, votes, root):
    """Layers from pairs (front, behind, weight), the pairs that contradict stronger ones and are left out, and what lies behind each part, near and far.
    root: {part: what it grows out of}. The two are one thing, and have one place in the order."""
    of = {n:root.get(n,n) for n in names}; behind = {n:set() for n in names}; dropped = []
    for a,b,_ in sorted(((of[a],of[b],w) for a,b,w in votes),key=lambda q:-q[2]):
        if a in behind[b]: dropped.append((a,b)); continue
        for n in names: behind[n] |= {k for k in ({b}|behind[b])-{n} if n==a or a in behind[n]}
    row = sorted((n for n in names if n not in root),key=lambda n:len(behind[n])) # What lies behind a part has less behind it. So every part has a number of its own, from the inside out. Whether two parts are known to lie in front of each other is what the last value tells.
    return {n:1+row.index(of[n]) for n in names},dropped,{n:{k for k in names if of[k] in behind[of[n]]} for n in names}


def reject(message):
    raise ValueError(message)


def answers(relations, names, touching, report=reject):
    """What the agent says about pairs of parts: (front, behind), pairs of which neither is in front, and what counts for nothing,
    since only of two parts that touch in the drawing can one see which is in front. touching: pairs of names."""
    said = [(n,m) for n,q in relations.items() for m in q.get("in_front_of",[])]; level = {frozenset((n,m)) for n,q in relations.items() for m in q.get("next_to",[])}
    twice = {q for q in said if q[::-1] in said or frozenset(q) in level}
    if twice: report("relations.json says two things about "+", ".join(f"{a} and {b}" for a,b in sorted(twice)))
    return [q for q in said if frozenset(q) in touching],level&touching,[q for q in [*said,*(tuple(sorted(p)) for p in level)] if frozenset(q) not in touching]


def describe(parts, seen, points, relations=None, report=reject, axes=None):
    """What the placing has to know about every part, from the shapes the agent chose, the measured borders and the joints.

    seen: {view: dict(owner, contacts, around)}, the last two as gauge.py measures them, by number of the part.
    Which of two parts is in front is what the agent says. Pairs it did not speak of, and that do not follow from the others, are handed back.
    What a part is fixed to is what the agent says, or the one part that surrounds it. Parts of which neither tells it are handed back as well.
    Returns the table, the pairs that could not be decided, and where every entry comes from."""
    relations = relations or {}; names = [q["id"] for q in parts]; kind = {q["id"]:q["shape"] for q in parts}; told = {n:relations.get(n,{}) for n in names}
    chains = bones(points); paired = {c for c,segs in chains.items() if len({q[:2] for q in segs})<len(segs)}; shown = seen["front"]["owner"]; front = {n:shown==i+1 for i,n in enumerate(names)}; middle = chains["torso"][0][2][0]
    name = lambda i: names[i-1]; touch = {(name(i),name(j)) for q in seen.values() for a,b in q["contacts"] for i,j in ((a,b),(b,a))}
    # A part belongs to the limb whose bones run nearest to it. The rows between its first and its last pixel are its own, whatever lies on it there.
    on = {n:{**HOME,"separate":"prop"}.get(kind[n]) or nearest(front[n],chains) for n in names}; rows = {n:np.maximum.accumulate(f,1)&np.maximum.accumulate(f[:,::-1],1)[:,::-1] for n,f in front.items()}; limbs = {i+1:on[n] for i,n in enumerate(names) if kind[n] in LIMB}; runs = {}
    origin_f = axes["front"]["origin"] if axes and "front" in axes else middle
    views_xy = [("front",shown,origin_f,1)]+([("back",seen["back"]["owner"],axes["back"]["origin"] if axes and "back" in axes else origin_f,-1)] if "back" in seen else [])
    rows_by_view = {v:{n:np.maximum.accumulate(o==i+1,1)&np.maximum.accumulate((o==i+1)[:,::-1],1)[:,::-1] for i,n in enumerate(names)} for v,o,_,_ in views_xy}
    for n in names:
        runs[n] = {}
        for c,segs in chains.items():
            # Where the sleeve or the hand shows on the bone of an arm, the arm hangs in front of this part and not inside of it.
            others = [i for i,q in limbs.items() if q==c and name(i)!=n]
            for k,s in enumerate(segs):
                x,y = np.linspace(s[2],s[3],int(np.linalg.norm(s[3]-s[2]))+2).T
                hit = False
                for v,o,orig,way in views_xy:
                    free = rows_by_view[v][n]&~np.isin(o,others)
                    xv = np.rint(orig+way*(x-origin_f)).astype(int); yv = y.astype(int)
                    hit |= bool(free[np.clip(yv,0,len(free)-1),np.clip(xv,0,free.shape[1]-1)].any())
                runs[n][c,k] = hit
        runs[n] = {q:chains[q[0]][q[1]] for q,inside in runs[n].items() if inside}
    through = {n:{c for c,_ in runs[n]} for n in names}
    bone = {(c,k):b+s for c,segs in chains.items() for k,(s,b) in zip(range(len(segs)),((s,b) for s in (("",),SUFFIX)[c in paired] for b in (BONES[c] or (c,))[:len(segs)//(1+(c in paired))]))} # The name of every line between two joints. The head has only one.
    for n in names:
        if not front[n].any() and kind[n] not in {*HOME,"separate","strand"}: on[n] = "torso" # The front does not show it, so no bone tells.
        if kind[n]=="wrap": on[n] = next(iter({"torso"}&through[n]),on[n]) # The trunk carries it wherever it runs through it.
    def carried(up):
        """What hangs from what, up to the last one, and with that the limb of every part and the limbs it goes around."""
        chain = {n:[n] for n in names}; around = {n:[] for n in names}
        for _ in names: chain = {n:[*q,up.get(q[-1],q[-1])] for n,q in chain.items()}
        limb = {n:on[q[-1]] for n,q in chain.items()}
        for n in names:
            if kind[n] in AROUND: around[n] = [limb[n]]
            if kind[n]=="wrap": around[n] = sorted({limb[n],*through[n]}) # It goes around every limb that runs through it.
        return chain,limb,around
    # What a part is fixed to, or hangs from. It belongs to the same limb.
    ring = {name(i):name(o) for v in reversed(solid.VIEWS) if v in seen for i,o in seen[v]["around"]}
    up = {n:m for n,m in ring.items() if kind[n] in FIXED and kind[m] not in BODY}; origin = dict.fromkeys(up,"measured"); up |= {n:q["attached_to"] for n,q in told.items() if q.get("attached_to") in names}; origin |= {n:"agent" for n,q in told.items() if q.get("attached_to") in names}
    _,limb,around = carried(up)
    # Which of two parts that touch is in front: what the agent says, then what rests on another part, then what is worn on the body.
    said,level,unused = answers(relations,names,{frozenset(q) for q in touch},report); root = {n:up[n] for n in names if kind[n] in FIXED-RESTS and n in up} # A plate grows out of what it is fixed to: neither is in front.
    level |= {frozenset(q) for q in root.items()}|{frozenset(q) for q in touch if {kind[m] for m in q}<=BODY} # The body is one surface.
    free = sorted(q for q in touch if frozenset(q) not in level and q not in said and q[::-1] not in said)
    why = {q:"agent" for q in said}|{(a,b):"what is worn lies on the body" for a,b in free if kind[b] in BODY and kind[a] not in BODY|{"separate"} and limb[b] in (limb[a],*around[a])}|{q:"it lies on what it is fixed to" for q in up.items() if frozenset(q) not in level and q not in said and q[::-1] not in said}
    while True: # What is fixed to a part lies in front of or behind a third one together with it. One at a time, since each one tells more about the others.
        layer,dropped,behind = order(names,[(*q,dict(agent=2.).get(w,1.)) for q,w in why.items()],root); open_ = sorted(q for q in touch if frozenset(q) not in level and q[1] not in behind[q[0]] and q[0] not in behind[q[1]])
        more = next(((k,m) if m in behind[up[k]] else (m,k) for k,m in open_ if k in up and up[k]!=m and (m in behind[up[k]] or up[k] in behind[m])),None)
        if more is None: break
        why[more] = "as what it is fixed to"
    # A closed ring around one part tells what that part lies on. A band beside a plate is wound around what the plate grows out of.
    for n in (n for n in names if kind[n] in FIXED):
        best = [(m,w) for m,w in ((ring.get(n),"measured"),(told[n].get("attached_to"),"agent")) if m in names and (w=="agent" or kind[m] not in BODY and (m in behind[n] or n in root) and (kind[n],kind[m])!=("band","flare"))]
        if best: up[n],origin[n] = best[0]
    chain,on,around = carried(up); out = {}
    for n in names:
        k = kind[n]; r = out[n] = dict(shape=k,layer=0,on=on[n],limbs=around[n],skin=k in BARE,paired=k in LIMB or on[n] in paired and (k in BARE or two_sided(front[n],middle)),beside=[],said_unit="unit" in told[n],hand=next(iter({told[n].get("attached_to")}&{*HANDS}),None))
        if k=="wrap": r["beside"] = [m+e for c in r["limbs"] if c in paired for i,(e,m) in enumerate((e,m) for e in ("_R","_L") for m in BONES[c][:len(chains[c])//2]) if (c,i) not in runs[n]] # Of a limb it goes only around those bones that run through it.
        r["foot"] = on[n]=="leg" and bool(np.argmin([abs(np.flatnonzero(front[n].any(1))[-1]-y) for y in (max(s[3][1] for s in chains["leg"]),np.flatnonzero(shown.any(1))[-1])])) # Its end is that of the nearest bone: of the shin at the ankle, or of the foot on the floor.
        r["host"] = r["with"] = up.get(n)
    known = {(a,b) for a,b in touch if b in behind[a] and frozenset((a,b)) not in level}; open_ = [q for q in open_ if q[0]<q[1]]
    source = {n:dict(on=SEEN,limbs=SEEN,host=origin.get(n),unit={True:"agent"}.get(out[n]["said_unit"],"estimated"),in_front_of={b:why.get((a,b),"follows from the others") for a,b in sorted(known) if a==n}) for n in names}
    units = {n:"body" for n in names if kind[n] in BODY}|{n:q["unit"] for n,q in told.items() if "unit" in q}
    for n,r in out.items():
        r.update(layer=layer[n],meets=sorted({b for q in known for a,b in (q,q[::-1]) if a==n}),unsure=sorted({b for q in [*level,*open_] for a,b in (tuple(q),tuple(q)[::-1]) if a==n}),unit=next((units[m] for m in chain[n] if m in units),chain[n][-1]))
    for n,r in out.items():
        # Two parts that touch, and neither is in front, are joined at that line. The one ends there and does not go on around the limb of the other.
        r["limbs"] = [c for c in r["limbs"] if c==on[n] or c not in {on[m] for m in r["unsure"]}]; inner = np.isin(shown,[names.index(m)+1 for m in further_in(n,out)])
        # Its upper end is that of the limb that carries it, not of the others that it covers.
        r["from"] = min((s for (c,_),s in runs[n].items() if c in r["limbs"] and c==on[n]),key=lambda s:s[2][1],default=[""])[0]; r["to"] = max((s for (c,_),s in runs[n].items() if c in r["limbs"]),key=lambda s:s[3][1],default=[""]*2)[1]
        # The bones that it covers: those that run through it (and onto the trunk for what falls from the head), and the one that most of it lies nearest to, as a hat lies above the line of the head. What covers one of a pair covers the other. A leg garment that goes on under something further out continues up through the thigh to the hips.
        onto = r["limbs"] or [on[n]]; lines = {(on[n],i):[s] for i,s in enumerate(chains.get(on[n],()))}; over = {bone[q] for q in {q for q in runs[n] if q[0] in onward(onto,FALLS)}|{nearest(front[n],q) for q in [lines] if q}}
        up_leg = "leg" in onto and kind[n] in CLOTH and not r["foot"] and any(m in r["meets"] and n in behind[m] for m in names)
        over |= (({*(("hips",) if not r["paired"] else ()),*(f"thigh{s}" for s in SUFFIX)}) if up_leg else set()); over |= {twin(b) for b in over if r["paired"]}; over |= {k+b.removeprefix(base(b)) for b in over for k in JOINED.get(base(b),())}
        r["covers_bones"] = sorted((over-{*r["beside"]},{HOME.get(kind[n])}&{"head"})[kind[n] in BODY]) # Of the body itself only what lies on the head is held as it is drawn. The rest is there as the estimated body.
        # SAM 3 answers with 288 cells along a picture. Both borders of a gap can be off by one of them, so what is no wider than two is no gap.
        r["open"] = kind[n] in PARTED or kind[n]=="wrap" and bool(solid.opened(rows[n]&inner,2*max(shown.shape)/288).any())
    return out,dict(unfixed=[n for n in names if kind[n] in FIXED and n not in up],undecided=open_,contradicting=dropped,unused=unused,source=source)


def holds(names, roles, grown):
    """What every part goes around, from the inside out: what lies further in, the body before all else, and covers at least one bone that the part covers too, on its own side. A hand covers none of them, so nothing goes around it.
    A band is wound around its host and what that holds, not around unrelated parts on another chain.
    grown: the plates that grow out of a part. It ends before these. The limbs of the body and the ears are named as the placement names them."""
    mine = lambda n: {b for b in roles[base(n)]["covers_bones"] if together(b,n)}; body = {f"body_{b}{s}":{b+s} for b,c in CHAIN.items() for s in (("",),SUFFIX)[c in LIMBS]}|{"body_ear"+s:{"head"} for s in SUFFIX}; out = {}
    for n in sorted(names,key=lambda k:roles[base(k)]["layer"]):
        r = roles[base(n)]; over = mine(n); inner = further_in(base(n),roles)
        if r["shape"]=="band" and r.get("host") in roles:
            host = r["host"]; inner = {host,*further_in(host,roles)}&{*inner}
        out[n] = [k for k,q in {**body,**{k:mine(k) for k in sorted(names,key=lambda k:roles[base(k)]["layer"]) if base(k) in inner and k not in grown.get(n,())}}.items() if q&over]
    return out


def hosts(sheet, roles, relations=None):
    """One attachment on the same side. For a paired host, compare contact in front first, then in the other views."""
    out,asked = {},[]
    for n in sheet.names:
        of = [k for k in sheet.names if base(k)==roles[base(n)].get("host") and together(k,n)]
        if of:
            near = [(nd.binary_dilation(sheet.owner[v]==sheet.id[n]),sheet.owner[v]) for v in sheet.views()]
            contact = {k:tuple((m&(o==sheet.id[k])).sum() for m,o in near) for k in of}
            best = max(contact.values())
            of = [k for k in of if contact[k]==best]
            if len(of)>1:
                side = (relations or {}).get(base(n),{}).get("host_side")
                if not side:
                    asked.append(f'relations.json: {n} ties between {", ".join(of)}. In {base(n)} write "host_side": "R" or "host_side": "L" (figure’s right or left)')
                    continue
                of = [k for k in of if k.endswith("_"+side)]
        if of: out[n], = of
    schema.stop(asked)
    return out


def hiding(names, roles, view="front", facing=1):
    """hides[a,b]: part a is drawn over part b in this view. A part that goes around another hides it if it lies further out.
    In the side view the near arm lies before the trunk and the trunk before the far arm, whatever is worn over what."""
    r = [roles[base(n)] for n in names]; near = dict(side=dict(_R=np.sign(facing),_L=-np.sign(facing))).get(view,{}); deep = [near.get(n[-2:],0) for n in names]; out = np.zeros((len(names),)*2,bool)
    # What touches a part and lies further in, and what in turn lies below that. Of two parts that nothing connects in this way, neither hides the other.
    below = {}
    for n in sorted(roles,key=lambda n:roles[n]["layer"]):
        at = roles[n]["layer"]; under = {roles[m]["layer"] for m in roles[n]["meets"] if roles[m]["layer"]<at}; below[at] = below.get(at,set())|under|{k for m in under for k in below[m]} # A plate and what it grows out of have one layer.
    for i,a in enumerate(r):
        for j,b in enumerate(r):
            same = a["on"]==b["on"]; out[i,j] = b["layer"] in below[a["layer"]] and base(names[j]) not in a["unsure"]
            if deep[i]!=deep[j] and (same and a["on"] in LIMBS or "arm" in (a["on"],b["on"]) and a["on"] not in b["limbs"] and b["on"] not in a["limbs"]): out[i,j] = deep[i]>deep[j] # What hangs down over a leg lies before both legs.
    return out


def split(owner, names, table, left, facing, far=False):
    """Arms and legs become a right and a left part. left: {view: {chain: pixels nearer to the left limb}}, as measured. The side view shows the near one, and far marks pixels of the other."""
    pair = {n:[n+"_"+s for s in SIDES] if table[n]["paired"] else [n,n] for n in names}; out = list(dict.fromkeys(q for p in pair.values() for q in p)); left = {**left,"side":dict.fromkeys(BONES,(facing<0)!=far)}; new = {}
    for v,o in owner.items():
        new[v] = np.zeros_like(o)
        for i,(n,(r,l)) in enumerate(pair.items()): m = o==i+1; new[v][m] = np.where(np.broadcast_to(left[v].get(table[n]["on"],False),o.shape)[m],out.index(l),out.index(r))+1
    return new,out


def table_of(owner, names, roles, axes):
    """Visible runs per row, and at which rows an edge is hidden by a part further out."""
    out = {n:dict(side_axis=None,visible={},hidden={}) for n in names}
    for q in out.values():
        if "side" in axes: q["side_axis"] = [axes["side"]["origin"],axes["side"]["facing"]]
        if "back" in axes: q["back_axis"] = axes["back"]["origin"]
    for v,o in owner.items():
        hides = np.vstack([np.zeros((1,len(names)),bool),hiding(names,roles,v,axes[v].get("facing",1))]); wide = np.pad(o,((0,0),(1,1))); shift = dict(front=axes[v]["origin"]).get(v,0) # The body is described from the middle of the front view on.
        # What the near arm or leg leaves of the far one says nothing about its size.
        for i,n in enumerate(names):
            m = o==i+1
            if not m.any() or v=="side" and n[-2:]==SUFFIX[axes[v]["facing"]>0] and twin(n) in names: continue
            runs = [[int(y),int(a),int(b)] for y in np.flatnonzero(m.any(1)) for a,b in np.flatnonzero(np.diff(np.r_[0,m[y].astype(int),0])).reshape(-1,2)]; first,last = {y:a for y,a,_ in runs[::-1]},{y:b for y,_,b in runs}
            out[n]["visible"][v] = [[y,a-shift,b-shift] for y,a,b in runs]; hid = dict(left=[y for y,a in sorted(first.items()) if hides[wide[y,a],i]],right=[y for y,b in last.items() if hides[wide[y,b+1],i]])
            out[n]["hidden"][v] = [dict(side=s,y=[int(q[0]),int(q[-1])]) for s,ys in hid.items() for q in np.split(np.array(ys,int),np.flatnonzero(np.diff(ys)>1)+1) if len(q)]
    return out


def level(owner, image, alien, names, roles, near):
    """A limb held away from the body is shorter in the front view than the same limb at the side. The rows of every near limb
    in the side view are moved to the rows of the front view, part by part. What it uncovers goes to the part beside it."""
    o,f = owner["side"],owner["front"]; y,x = np.indices(o.shape); rows = lambda q,n: np.nonzero(q==names.index(n)+1)[0]; limbs = {}
    for n in names:
        if n[-2:]==SUFFIX[near<0] and len(rows(o,n)) and len(rows(f,n)): limbs.setdefault(roles[base(n)]["on"],[]).append(n)
    for limb in limbs.values():
        limb.sort(key=lambda n:rows(f,n).mean())
        def touch(q, a, b):
            y_ = np.nonzero(nd.binary_dilation(q==names.index(a)+1,iterations=3)&nd.binary_dilation(q==names.index(b)+1,iterations=3))[0]
            if not len(y_): return (rows(q,a).max()+rows(q,b).min())/2 # The two do not meet in this view.
            return y_.mean()
        a,b = (np.array([rows(q,limb[0]).min(),*(touch(q,*p) for p in zip(limb,limb[1:])),rows(q,limb[-1]).max()+1],float) for q in (f,o)); a[0] = b[0] = min(a[0],b[0])
        if min(np.diff(a).min(),np.diff(b).min())<=0: continue # The parts of this limb do not follow each other downward in both views, so their rows cannot be matched.
        m = np.isin(o,[names.index(n)+1 for n in limb]); src = np.clip(np.interp(y+.5,[*a,a[-1]+len(o)],[*b,b[-1]+len(o)])-.5,0,len(o)-1); i = np.rint(src).astype(int); there = m[i,x]&(y>=a[0]); j,k = nd.distance_transform_edt(m,return_indices=True)[1]
        out,pic,odd = np.where(m,o[j,k],o),image.astype(float).copy(),alien|m; pic[m] = pic[j,k][m]; moved = np.stack([nd.map_coordinates(image[...,c].astype(float),[src,x],order=1) for c in range(image.shape[-1])],-1)
        out[there] = o[i,x][there]; pic[there] = moved[there]; odd[there] = alien[i,x][there]; o,image,alien = out,pic.astype(image.dtype),odd
    return o,image,alien
