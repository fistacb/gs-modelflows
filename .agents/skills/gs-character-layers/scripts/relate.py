"""The last part of measuring: which part lies on, around or beside which, as the borders in the drawing, the joints and the answers of the agent
tell it, and what follows from that for the regions: right and left limbs, and the rows of the side view at the heights of the front view.

The placement gets the tables that come out of this. It does not run it."""
import numpy as np
from scipy import ndimage as nd
import solid
from joints import bones,nearest

SIDES = ("R","L")
BODY = ("head","ear","eye","neck","hand","skin")
NARROW = ("strand","attached","band","hand","ear","separate")
AROUND = ("wrap","tube","closed","flare","band","strand")


def base(n): return n[:-2] if n[-2:] in ("_R","_L") else n


def twin(n): return n[:-2]+("_L" if n.endswith("_R") else "_R") if n[-2:] in ("_R","_L") else n


def two_sided(mask, middle):
    """Whether a part is a pair: it has pieces on both sides of the middle of the figure, and none that crosses it."""
    lab,n = nd.label(mask,np.ones((3,3))); x = [(q[1].start-middle,q[1].stop-middle) for q in nd.find_objects(lab)]
    return any(b<=0 for _,b in x) and any(a>=0 for a,_ in x) and all(b<=0 or a>=0 for a,b in x)


def order(names, votes):
    """Layers from pairs (front, behind, weight). Where the pairs contradict each other the weakest ones give way."""
    behind = {n:set() for n in names}
    def reaches(a, b):
        todo,seen = [a],set()
        while todo:
            k = todo.pop()
            if k==b: return True
            if k not in seen: seen.add(k); todo += behind[k]
        return False
    dropped = []
    for a,b,w in sorted(votes,key=lambda q:-q[2]):
        if reaches(b,a): dropped.append((a,b))
        else: behind[a].add(b)
    level = {}
    def depth(n):
        if n not in level: level[n] = 1+max((depth(k) for k in behind[n]),default=0)
        return level[n]
    return {n:depth(n) for n in names},dropped


def in_front(relations, names, touching):
    """The pairs of which the agent says that the first lies in front of the second, and those of them that count for nothing:
    only of two parts that touch in the drawing can one see which is in front. touching: pairs of numbers, as contacts() gives them."""
    said = [(n,m) for n,q in relations.items() for m in dict.fromkeys([*q.get("in_front_of",[]),*q.get("covers",[])])]
    meet = {frozenset((names[a-1],names[b-1])) for a,b in touching}; twice = {q for q in said if q[::-1] in said}
    if twice: raise ValueError("relations.json says both that "+" and that ".join(f"{a} lies in front of {b}" for a,b in sorted(twice)))
    return [q for q in said if frozenset(q) in meet],[q for q in said if frozenset(q) not in meet]


def describe(parts, seen, points, relations=None):
    """What the placing has to know about every part, from the shapes the agent chose, the measured borders and the joints.

    seen: {view: dict(owner, contacts, front, around)}, the last three as gauge.py measures them, by number of the part.
    Returns the table, the pairs that could not be decided, and where every entry comes from."""
    relations = relations or {}; names = [q["id"] for q in parts if "pattern_of" not in q]; said_front,unused = in_front(relations,names,{q for v in seen.values() for q in v["contacts"]}); kind = {q["id"]:q.get("shape") for q in parts}
    chains = bones(points); own = {n:{v:q["owner"]==i+1 for v,q in seen.items()} for i,n in enumerate(names)}
    touch,ahead = {},{}; sure = set()
    direct = {(a,b) for q in seen.values() for a,b in q["front"] if (a,b) in q["contacts"] and {a,b}&set(q.get("host",{}))} # Shown by the two themselves in some view. That goes before what is only taken over from the part below.
    for v,q in seen.items():
        for (a,b),row in q["contacts"].items():
            a_,b_ = names[a-1],names[b-1]; touch[a_,b_] = touch[b_,a_] = touch.get((a_,b_),0)+row[0]
            # A part that rests on another lies in front of or behind the rest together with it.
            below = q.get("host",{}); i,j = below.get(a,a),below.get(b,b); share = q["front"].get((min(i,j),max(i,j))) if i!=j else None
            if share is not None and i>j: share = 1-share
            if (a,b) in direct: share = q["front"].get((a,b))
            if share is not None: ahead.setdefault((a_,b_),[]).append(((2*share-1)*row[0],row[0]))
    source = {n:{} for n in names}; votes = []; open_ = []; meets = set(); runs = {}
    out = {}
    lies = {i+1:"arm" if kind[n]=="hand" else nearest(own[n]["front"],chains) for i,n in enumerate(names) if kind[n] in ("tube","hand") and own[n].get("front",np.zeros(1)).any()}
    for i,n in enumerate(names):
        f = own[n].get("front",np.zeros((1,1),bool)); view = "front" if f.any() else next((v for v in own[n] if own[n][v].any()),None)
        k = kind[n]; r = out[n] = dict(shape=k,layer=0,covers=[],skin=k in ("ear","neck","hand","skin"))
        if k=="separate": r.update(on="prop",unit=relations.get(n,{}).get("unit",n),hand=relations.get(n,{}).get("attached_to")); continue
        if k in BODY: r.update(on=dict(head="head",ear="head",eye="head",neck="torso",hand="arm",skin="torso")[k],unit="body",limb=k in ("ear","hand")); continue
        # The rows between the first and the last pixel belong to it, whatever lies on it there.
        if view=="front":
            a = np.maximum.accumulate(f,1)&np.maximum.accumulate(f[:,::-1],1)[:,::-1]
            r["on"] = nearest(f,chains); shown_ = seen["front"]["owner"]; r["beside"] = []
            held = {}
            for c,segs in chains.items():
                for at_,s in enumerate(segs):
                    p = s[2]+np.linspace(0,1,int(np.linalg.norm(s[3]-s[2]))+2)[:,None]*(s[3]-s[2]); j,i_ = np.clip(p[:,1].astype(int),0,len(a)-1),np.clip(p[:,0].astype(int),0,a.shape[1]-1)
                    # Where the sleeve or the hand shows on the bone of an arm, the arm hangs in front of this part and not inside of it.
                    past = a[j,i_]&~np.isin(shown_[j,i_],[k for k,m in lies.items() if m==c and k!=i+1])
                    if past.any(): held.setdefault(c,[]).append((float(past.mean()),s))
        else: r["on"] = "head" if k=="strand" else "torso"; held = {}
        if k in AROUND:
            if k=="wrap" and "torso" in held: r["on"] = "torso"
            # A tube follows the one limb it lies on. A wrap goes around every chain that runs through it.
            r["covers"] = [r["on"]] if k!="wrap" else sorted({r["on"],*(c for c in held if c!="head" or r["on"]=="head")})
            # A shoulder under the coat does not put the forearm into it: of an arm or a leg a wrap goes around the bones that run through it.
            if k=="wrap": r["beside"] = [m+("_R" if at_<2 else "_L") for c,two in (("arm",("upper_arm","forearm")),("leg",("thigh","shin"))) if c in r["covers"] for at_,s in enumerate(chains[c]) if not any(s is q for _,q in held.get(c,[])) for m in [two[at_%2]]]
            runs[n] = held; segs = [s for c in r["covers"] for _,s in held.get(c,[])]
            trunk = [s for _,s in held.get("torso",[])] if k=="wrap" else [] # Its upper end is that of the trunk, not of the arms it covers.
            if segs: r["from"] = min(trunk or segs,key=lambda s:s[2][1])[0]; r["to"] = max(segs,key=lambda s:s[3][1])[1]
        source[n]["on"] = source[n]["covers"] = "measured with the joints of the pose model"
        if k=="tube":
            r["limb"] = True; y = np.flatnonzero(f.any(1)); end = np.flatnonzero(seen["front"]["owner"].any(1))
            # A tube around the leg that goes on to the floor holds the foot.
            if r["on"]=="leg" and len(y) and y[-1]>max(s[3][1] for s in chains["leg"]) and y[-1]>=end[-1]-(end[-1]-max(s[3][1] for s in chains["leg"]))/2: r["foot"] = True
        elif r["on"] in ("arm","leg") and view=="front":
            # Two pieces on both sides of the middle are a right and a left one.
            c = float(np.mean([s[2][0] for s in chains["torso"]])); r["limb"] = k!="wrap" and two_sided(f,c)
    # A plate reaches far over other limbs. It belongs where the closed shape sits that it runs around.
    for n in (n for n in names if kind[n]=="flare"):
        q = {m:t for (k,m),t in touch.items() if k==n and kind[m]=="closed"}
        if q: out[n]["on"] = out[max(q,key=q.get)]["on"]; out[n]["covers"] = [out[n]["on"]]; out[n]["limb"] = False
    for a in names:
        for b in names:
            if a>=b or (a,b) not in touch: continue
            q = ahead.get((a,b),[])+[(-t,n_) for t,n_ in ahead.get((b,a),[])]; first = None
            # Every view counts by the length of the border it shows, and by how clearly one of the two outlines goes on there.
            total = sum(t for t,_ in q); agree = total!=0
            body = [k for k in (a,b) if kind[k] in BODY]; told = [q for q in ((a,b),(b,a)) if q in said_front]
            # Everything that is worn, and the hair, goes around the body.
            if told: first,weight = told[0],float("inf"); why = "agent, against the outlines" if agree and (total>0)!=(first==(a,b)) else "agent"
            elif len(body)==1 and out[body[0]]["on"] in (lambda q:{q["on"],*q["covers"],*(["torso"] if q["shape"]=="strand" and q["on"]=="head" and kind[body[0]]=="neck" else [])})(out[b if body[0]==a else a]): first,weight,why = (b if body[0]==a else a,body[0]),float("inf"),"what is worn lies on the body"
            # A plate runs all around what it grows from, so that its far half shows behind things that its near half hides. The views do not settle it by themselves.
            # A band and a plate on the same closed shape lie one beside the other on it. Neither is in front.
            elif agree and {kind[a],kind[b]} not in ({"flare","strand"},{"flare","band"}): first = (a,b) if total>0 else (b,a); weight,why = abs(total),"measured"
            else:
                rest = [k for k in (a,b) if kind[k] in ("attached","band")]; ring = {frozenset((names[i-1],names[o-1])) for v in seen.values() for i,o in v["around"]}
                on = {frozenset((names[i-1],names[o-1])) for v in seen.values() for i,o in v.get("host",{}).items()}|ring
                if len(rest)==1 and frozenset((a,b)) in on: first,weight,why = (rest[0],b if rest[0]==a else a),touch[a,b],"it lies on what it touches longest"
                else: open_.append((a,b))
            if first: votes.append((*first,weight)); meets.add((a,b)); meets.add((b,a)); source[first[0]].setdefault("in_front_of",{})[first[1]] = why
    # A resting part lies in front of or behind a third one together with what it rests on.
    rests = {names[i-1]:names[o-1] for v in seen.values() for i,o in v.get("host",{}).items()}; decided = {frozenset(q[:2]):q for q in votes}
    for a,b in list(open_):
        for k,m in ((a,b),(b,a)):
            q = decided.get(frozenset((rests.get(k),m)))
            if q and (a,b) in open_: first = (k,m) if q[0]==rests[k] else (m,k); votes.append((*first,q[2])); meets.update({(a,b),(b,a)}); source[first[0]].setdefault("in_front_of",{})[first[1]] = "as "+rests[k]; open_.remove((a,b))
    # Strands grow from the scalp. Where neither the drawing nor the agent tells, what closes around the head, and a plate that grows from that, lies over them.
    for a in (n for n in names if kind[n] in ("closed","flare") and out[n]["on"]=="head"):
        for b in (n for n in names if kind[n]=="strand" and out[n]["on"]=="head" and (a,n) not in meets):
            top = decided.get(frozenset((rests.get(a),b))) if kind[a]=="flare" else None; first = (b,a) if top and top[0]==b else (a,b)
            votes.append((*first,1.)); meets.update({(a,b),(b,a)}); source[first[0]].setdefault("in_front_of",{})[first[1]] = "estimated: strands grow from the scalp"; open_ = [q for q in open_ if set(q)!={a,b}]
    # A wrap and a tube that touch, with nothing that tells which one is in front, are joined at that line. The wrap ends there and does not go on around the limb.
    for a,b in (q for p in open_ for q in (p,p[::-1])):
        if kind[a]=="wrap" and kind[b]=="tube" and out[b]["on"] in out[a]["covers"] and out[b]["on"]!=out[a]["on"]:
            out[a]["covers"] = [c for c in out[a]["covers"] if c!=out[b]["on"]]; segs = [s for c in out[a]["covers"] for _,s in runs[a].get(c,[])]; source[a]["covers"] = "measured with the joints of the pose model, up to the seam with "+b
            if segs: out[a]["to"] = max(segs,key=lambda s:s[3][1])[1]
    layer,dropped = order(names,votes)
    for n in names:
        r = out[n]; r["layer"] = layer[n]; f = own[n].get("front",np.zeros((1,1),bool)); k = kind[n]
        if k=="separate" or k in BODY: continue
        a = np.maximum.accumulate(f,1)&np.maximum.accumulate(f[:,::-1],1)[:,::-1]; view = "front" if f.any() else None
        hidden = np.isin(seen["front"]["owner"],[names.index(m)+1 for m in names if layer[m]<layer[n]]) if view=="front" else np.zeros(1,bool)
        # SAM 3 answers with 288 cells along a picture. Both borders of a gap can be off by one of them, so what is no wider than two is no gap.
        r["open"] = k=="strand" or k=="wrap" and bool(solid.opened(a&hidden,2*max(a.shape)/288).any()) if view=="front" else k=="strand"
    # What a part is fixed to, and what comes off together.
    for n in names:
        k = kind[n]; r = out[n]; said = relations.get(n,{})
        if k in BODY or k=="separate": continue
        q = {m:t for (a,m),t in touch.items() if a==n and kind[m] not in BODY and not (k=="band" and kind[m]=="flare")}; ring = [names[o-1] for v in seen.values() for i,o in v["around"] if names[i-1]==n]
        host = ring[0] if ring and kind[ring[0]] not in BODY else said.get("attached_to") or (max(q,key=q.get) if q else None)
        if k in ("attached","band","flare"):
            r["host"] = host; r["said_host"] = said.get("attached_to"); source[n]["host"] = "measured" if ring else "agent" if said.get("attached_to") else "estimated from the longest border"
        elif said.get("attached_to"): r["with"] = said["attached_to"]; source[n]["with"] = "agent"
        r["unit"] = said.get("unit"); r["said_unit"] = bool(said.get("unit")); source[n]["unit"] = "agent" if said.get("unit") else "estimated"
    for n in names:
        # What rests on another part belongs to the same chain of the body.
        if kind[n] in ("attached","band","flare") and out[n].get("host"):
            out[n]["on"] = out[out[n]["host"]]["on"]
            if kind[n] in AROUND: out[n]["covers"] = [out[n]["on"]]
    def unit(n, path=()):
        r = out[n]
        if r["unit"]: return r["unit"]
        up = r.get("host") or r.get("with"); return unit(up,(*path,n)) if up and up not in path else n
    for n in names: out[n]["unit"] = unit(n); out[n].update(meets=sorted(b for a,b in meets if a==n),unsure=sorted((set(q)-{n}).pop() for q in open_ if n in q))
    return out,dict(undecided=open_,contradicting=dropped,unused=unused,source=source)


def hiding(names, roles, view="front", facing=1):
    """hides[a,b]: part a is drawn over part b in this view. A part that goes around another hides it if it lies further out.
    In the side view the near arm lies before the trunk and the trunk before the far arm, whatever is worn over what."""
    r = [dict(roles[base(n)],name=base(n)) for n in names]
    order_ = {}
    for q in roles.values():
        for m in q.get("meets",()):
            if q["on"]!=roles[m]["on"]: k = q["on"],roles[m]["on"]; order_[k] = order_.get(k,0)+np.sign(q["layer"]-roles[m]["layer"])
    # A small thing sits on what it was looked for around, whichever chain of the body that hangs on.
    lies = lambda q: {q["on"],*([roles[q["host"]]["on"]] if q.get("host") in roles else [])}
    def over(a, b):
        # A plate grows out of its root. The line between them is the real edge of both, not something that hides one.
        if a["shape"]=="flare" and (b["name"]==a.get("host") or b.get("host")==a.get("host")): return False
        if b["name"] in a.get("unsure",()): return False # They touch, and nothing tells which one is in front.
        if b["name"] in a.get("meets",()): return a["layer"]>b["layer"] # Read from the drawing.
        if b["on"] in a["covers"] or a["on"] in b["covers"] or lies(a)&lies(b): return a["layer"]>b["layer"]
        return order_.get((a["on"],b["on"]),0)>0 # The two do not touch: as elsewhere between these two chains of the body. Where nothing shows it, neither hides the other.
    out = np.array([[over(a,b) for b in r] for a in r])
    if view=="side":
        near = "_L" if facing<0 else "_R"; deep = lambda n,q: 0 if q["on"] not in ("arm","leg") or n[-2:] not in ("_R","_L") else 1 if n.endswith(near) else -1
        for i,a in enumerate(r):
            for j,b in enumerate(r):
                p,q = deep(names[i],a),deep(names[j],b)
                if p==q or "leg" in (a["on"],b["on"]) and a["on"]!=b["on"] and "arm" not in (a["on"],b["on"]) or a["on"] in b["covers"] and a["on"]!=b["on"] or b["on"] in a["covers"] and a["on"]!=b["on"]: continue
                out[i,j] = p>q
    return out


def inside(name, names, roles):
    """Parts that this one goes around."""
    r = roles[base(name)]; s = name[-2:] if name[-2:] in ("_R","_L") else ""
    return [n for n in names if n!=name and roles[base(n)]["on"] in r["covers"] and roles[base(n)]["layer"]<r["layer"]
            and (not s or n[-2:] not in ("_R","_L") or n.endswith(s))]


def bands_of(names, roles, name):
    """The bands that are wound around a part."""
    return [n for n in names if roles[base(n)]["shape"]=="band" and roles[base(n)].get("host")==base(name)]


def brims(sheet, roles):
    """Which parts are brims, and what each of them grows out of."""
    sheet.flares = [n for n in sheet.names if roles[base(n)]["shape"]=="flare"]
    for n in sheet.flares:
        for k in sheet.names:
            r_,root = roles[base(k)],roles[base(n)].get("host") # A band around the same root goes on below the plate as the root does.
            if base(k)==root or r_["shape"]=="band" and root and r_.get("host")==root: sheet.grown.setdefault(k,[]).append(n)


def split(owner, names, table, left, facing, far=None):
    """Arms and legs become a right and a left part. left: {view: {chain: pixels nearer to the left limb}}, as measured. The side view shows the near one, and far marks pixels of the other."""
    out = [n+"_"+s if table[n].get("limb") else n for n in names for s in (SIDES if table[n].get("limb") else ("",))]; new = {}
    for v,o in owner.items():
        q = np.zeros_like(o); new[v] = q
        for i,n in enumerate(names):
            m = o==i+1
            if not table[n].get("limb"): q[m] = out.index(n)+1; continue
            if v=="side":
                near,other = ("_L","_R") if facing<0 else ("_R","_L")
                q[m] = out.index(n+near)+1
                if far is not None: q[m&far] = out.index(n+other)+1
                continue
            q[m] = np.where(left[v][table[n]["on"]][m],out.index(n+"_L"),out.index(n+"_R"))+1
    return new,out


def table_of(owner, names, roles, axes):
    """Visible runs per row, and at which rows an edge is hidden by a part further out."""
    out = {}
    hides = {v:np.vstack([np.zeros((1,len(names)),bool),hiding(names,roles,v,axes[v].get("facing",1))]) for v in owner}
    for i,n in enumerate(names):
        d = dict(side_axis=[axes["side"]["origin"],axes["side"]["facing"]] if "side" in axes else None,visible={},hidden={})
        if "back" in axes: d["back_axis"] = axes["back"]["origin"]
        for v,o in owner.items():
            m = o==i+1
            # What the near arm or leg leaves of the far one says nothing about its size.
            if not m.any() or v=="side" and n.endswith("_R" if axes[v]["facing"]<0 else "_L") and n[:-2]+("_L" if n.endswith("_R") else "_R") in names: continue
            runs,hid = [],dict(left=[],right=[])
            for y in np.flatnonzero(m.any(1)):
                e = np.flatnonzero(np.diff(np.r_[0,m[y].astype(int),0])).reshape(-1,2)
                runs += [[int(y),int(a),int(b)] for a,b in e]
                for side,x in (("left",e[0,0]-1),("right",e[-1,1])):
                    if 0<=x<o.shape[1] and hides[v][o[y,x],i]: hid[side].append(int(y))
            # The body is described from the middle of the front view on.
            if v=="front": runs = [[y,a-axes[v]["origin"],b-axes[v]["origin"]] for y,a,b in runs]
            d["visible"][v] = runs
            d["hidden"][v] = [dict(side=s,y=[int(q[0]),int(q[-1])]) for s,ys in hid.items() if ys
                              for q in np.split(np.array(ys),np.flatnonzero(np.diff(ys)>1)+1)]
        out[n] = d
    return out


def level_arm(owner, image, alien, names, roles, near):
    """An arm held away from the body is shorter in the front view than the same arm at the side. The rows of the near arm
    in the side view are moved to the rows of the front view, part by part. What it uncovers goes to the part beside it."""
    o,f = owner["side"],owner["front"]; s = "_L" if near<0 else "_R"
    arm = sorted([n for n in names if roles[base(n)]["on"]=="arm" and n.endswith(s) and (o==names.index(n)+1).any() and (f==names.index(n)+1).any()],
                 key=lambda n:np.nonzero(f==names.index(n)+1)[0].mean())
    if not arm: return o,image,alien
    row = lambda q,n: np.nonzero(q==names.index(n)+1)[0]
    def knots(q):
        out = [float(row(q,arm[0]).min())]
        for a,b in zip(arm,arm[1:]):
            m = nd.binary_dilation(q==names.index(a)+1,iterations=3)&nd.binary_dilation(q==names.index(b)+1,iterations=3)
            out.append(float(np.nonzero(m)[0].mean()) if m.any() else (row(q,a).max()+row(q,b).min())/2)
        return np.array(out+[float(row(q,arm[-1]).max()+1)])
    a,b = knots(f),knots(o); a[0] = b[0] = min(a[0],b[0])
    if (np.diff(a)<=0).any() or (np.diff(b)<=0).any(): return o,image,alien
    m = np.isin(o,[names.index(n)+1 for n in arm]); y,x = np.indices(o.shape)
    src = np.clip(np.where(y+.5<a[-1],np.interp(y+.5,a,b),y+.5-a[-1]+b[-1])-.5,0,len(o)-1); i = np.rint(src).astype(int); there = m[i,x]&(y>=a[0])
    _,(j,k) = nd.distance_transform_edt(m,return_indices=True)
    out,pic,odd = np.where(m,o[j,k],o),image.astype(float).copy(),alien|m; pic[m] = pic[j,k][m]
    moved = np.stack([nd.map_coordinates(image[...,c].astype(float),[src,x],order=1) for c in range(3)],-1)
    out[there] = o[i,x][there]; pic[there] = moved[there]; odd[there] = alien[i,x][there]
    return out,pic.astype(image.dtype),odd
