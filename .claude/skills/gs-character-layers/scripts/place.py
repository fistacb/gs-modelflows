"""Logical placement: from owned pixels and joints to parts with a side, an axis, inner parts and a body.

Nothing is read from the drawing here that the measurement did not already decide, and nothing is built.
"""
import numpy as np
from scipy import ndimage as nd
import solid
import form
import branch
import rim
import mesh
from solid import Volume,oval,edge,runs,fill_gaps,smooth,unit
from joints import bones,nearest
from shared.bones import axes as bone_axes,ends as bone_ends,field,melt

SIDES = ("R","L")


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


def base(n): return n[:-2] if n[-2:] in ("_R","_L") else n


BODY = ("head","ear","eye","neck","hand","skin")
NARROW = ("strand","attached","band","hand","ear","separate")
AROUND = ("wrap","tube","closed","flare","band","strand")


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
        r["open"] = k=="strand" or k=="wrap" and bool(nd.distance_transform_edt(np.pad(a&hidden,1)).max()>max(a.shape)/288) if view=="front" else k=="strand"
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


def body_config(owner, names, roles, table, points, frame, step, build):
    """Which measured part tells what about the hidden body. Follows from the chains the parts belong to."""
    from skeleton import outline
    shown = lambda n,v:n in table and v in table[n]["visible"]
    cover = lambda chain,s=None:[n for n in names if chain in roles[base(n)]["covers"] and shown(n,"front")
                                 and (s is None or n[-2:] not in ("_R","_L") or n.endswith(s))]
    cfg = dict(build=build,step=step,frame=frame,head="face",inside={},girth={},depth={},feet={})
    # The slope of the shoulders ends at the bare neck, above the collar.
    cfg["inside"]["torso"] = cover("torso")+[n for n in ("neck",) if cover("torso") and shown(n,"front")]; cfg["inside"]["hips"] = cover("torso")
    for s in SIDES:
        # The shoulder can lie under the cloth of the trunk, where the seam of the sleeve sits lower.
        arm = cover("arm","_"+s); leg = cover("leg","_"+s)
        if arm: cfg["inside"]["upper_arm_"+s] = arm+[n for n in cover("torso") if n not in arm]; cfg["inside"]["forearm_"+s] = arm+[n for n in ("hand_"+s,) if shown(n,"front")]
        if leg: cfg["inside"]["thigh_"+s] = leg; cfg["inside"]["shin_"+s] = leg
        shoe = [n for n in names if roles[base(n)].get("foot") and n.endswith("_"+s) and shown(n,"front")]
        if shoe: cfg["feet"]["foot_"+s] = shoe
        # Tights lie on the skin. They tell how thick the shin is, where both edges show. Trousers do not.
        tight = [n for n in names if roles[base(n)]["shape"]=="tube" and not roles[base(n)].get("foot") and roles[base(n)]["on"]=="leg" and tapers(table[n],points,n[-2:]) and n.endswith("_"+s) and shown(n,"front")]
        if tight:
            n = min(tight,key=lambda n:roles[base(n)]["layer"]); ys = [r[0] for r in table[n]["visible"]["front"]]
            knee,ankle = points["knee_"+dict(R="right",L="left")[s]][1],points["ankle_"+dict(R="right",L="left")[s]][1]
            y = [max(min(ys),knee),min(max(ys),ankle)]
            cfg["girth"]["shin_"+s] = dict(id=n,layers=[n],y=[float(q) for q in y])
        for joint,chain in (("wrist","arm"),("knee","leg")):
            at = points[joint+"_"+dict(R="right",L="left")[s]][1]; best = None
            for n in names:
                if roles[base(n)]["on"]!=chain or not shown(n,"side"): continue
                ys = np.array([r[0] for r in table[n]["visible"]["side"]]); far = max(ys.min()-at,at-ys.max(),0)
                if best is None or (far,ys.max()-ys.min())<best[:2]: best = far,ys.max()-ys.min(),n
            # Both arms and both legs hang alike in a design drawing, and the side view shows only the near one.
            if best: cfg["depth"][joint+"_"+dict(R="right",L="left")[s]] = best[2]
    if shown("neck","front"): cfg["girth"]["neck"] = dict(id="neck",y=neck_rows(table,"front"))
    # A width counts only where both of its edges are seen. skeleton.py needs three of them.
    from skeleton import outline
    whole = lambda g: sum(np.isfinite(e).all() and ("y" not in g or g["y"][0]<=y<=g["y"][1]) for y,e in outline(table,[g["id"]],"front",g.get("y")).items())
    cfg["girth"] = {k:g for k,g in cfg["girth"].items() if whole(g)>=3}
    return cfg


def tapers(row, points, side):
    """Cloth that lies on the leg follows the calf: it is narrower at the ankle than between knee and ankle. Loose cloth
    hangs straight or gets wider."""
    s = dict(_R="right",_L="left")[side]; knee,ankle = points["knee_"+s][1],points["ankle_"+s][1]
    q = {y:b-a for y,a,b in row["visible"].get("front",[]) if knee<=y<=ankle}
    if len(q)<2: return False # One width has no slope.
    y = np.array(sorted(q)); w = np.array([q[i] for i in y],float); return bool(np.polyfit(y,w,1)[0]<0)


def fit_body(owner, names, roles, points, axes, frame, step, build, unit=None):
    """unit: the raster of the pose model. The joints were evened out and measured since, so it can no longer be read off them."""
    import skeleton
    table = table_of(owner,names,roles,axes)
    from skeleton import outline
    cfg = body_config(owner,names,roles,table,points,frame,step,build)
    shows = sum(np.isfinite(q[1]) for q in outline(table,["face"],"side").values()) if "side" in table["face"]["visible"] else 0
    if shows<3:
        # Hair or a hat covers the profile. The outermost skin that shows, or else half the width of the face, tells how far it comes forward.
        d = table["face"]; d["hidden"]["side"] = []
        if "side" not in d["visible"]:
            c,way = d["side_axis"] or (0.,1); d["side_axis"] = [c,way]; d["visible"]["side"] = [[y,c-(b-a)/2,c+(b-a)/2] for y,a,b in d["visible"]["front"]]
    read_ = skeleton.grid
    try:
        if unit: skeleton.grid = lambda points: unit
        rows,shapes,report,problems = skeleton.fit(cfg,table,points)
    finally: skeleton.grid = read_
    drawn_neck(shapes,table); neck_shows(shapes,table); far_limbs(shapes,axes,report)
    return cfg,shapes,report,problems


def far_limbs(shapes, axes, report):
    """The side view shows one arm and one leg. The far ones lie as deep as these, joint by joint."""
    if "side" not in axes: return
    near,far = ("_L","_R") if axes["side"].get("facing",-1)<0 else ("_R","_L"); swap = []
    for n in ("upper_arm","forearm","hand","thigh","shin","foot"):
        if n+near not in shapes or n+far not in shapes: continue
        for k,l in zip(shapes[n+near]["own"],shapes[n+far]["own"]):
            if len(shapes[n+near]["own"])!=len(shapes[n+far]["own"]): break
            swap.append((l,dict(l,a=[*l["a"][:2],k["a"][2]],b=[*l["b"][:2],k["b"][2]])))
    new = lambda l: next((q for o,q in swap if np.array_equal(o["a"],l["a"]) and np.array_equal(o["b"],l["b"])),l)
    for s in shapes.values(): s["own"] = [new(l) for l in s["own"]]; s["near"] = [new(l) for l in s.get("near",[])]
    side = dict(_L="_left",_R="_right")
    for n,q in report["joints"].items():
        if n.endswith(side[far]) and n.replace(side[far],side[near]) in report["joints"]: q["final"] = [*q["final"][:2],report["joints"][n.replace(side[far],side[near])]["final"][2]]


def neck_rows(table, view):
    """[first, last] row of the neck alone. Where its outline bends most, away from the neck, the shoulders begin."""
    q = {}
    for y,a,b in table["neck"]["visible"][view]: q[y] = (min(a,q[y][0]),max(b,q[y][1])) if y in q else (a,b)
    y = np.array(sorted(q)); w = nd.gaussian_filter1d(np.array([np.ptp(q[k]) for k in y],float),1.,mode="nearest"); i = int(w.argmin()); w = w[i:]
    return [int(y[0]),int(y[len(y)-1-int(np.argmax((np.linspace(w[0],w[-1],len(w))-w)[::-1]))])]


def drawn_neck(shapes, table):
    """A bare neck needs no guess: where both of its edges show, its place and thickness are those of the drawing."""
    from skeleton import outline
    if "neck" not in table: return
    limb = shapes["neck"]["own"][0]; a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float); t = np.asarray(limb["t"],float); y = a[1]+t*(b[1]-a[1])
    for view,axis,c,w in (("front",0,"cu","w"),("side",2,"cv","d")):
        if view not in table["neck"]["visible"]: continue
        last = neck_rows(table,"front" if "front" in table["neck"]["visible"] else view)[1]; e = {k:q for k,q in outline(table,["neck"],view).items() if np.isfinite(q).all() and q[1]>q[0] and k<=last}
        if not e: continue
        k = np.array(sorted(e)); q = np.array([e[i] for i in k],float); mid,half = q.mean(1),np.ptp(q,axis=1)/2
        bone = a[axis]+(y-a[1])/(b[1]-a[1])*(b[axis]-a[axis])
        limb[c] = (np.interp(y,k,nd.gaussian_filter1d(mid,2,mode="nearest"))-bone).round(3).tolist(); limb[w] = np.interp(y,k,nd.gaussian_filter1d(half,2,mode="nearest")).round(3).tolist()
    for s in shapes.values():
        # The neighbours melt into the neck as it is now.
        s["near"] = [limb if l["a"]==limb["a"] and l["b"]==limb["b"] else l for l in s["near"]]


def neck_shows(shapes, table):
    """Down to where the neck is as wide as it is drawn: the last row that shows both of its edges, or two thirds of its length."""
    from skeleton import outline
    limb = shapes["neck"]["own"][0]; top,low = limb["a"][1],limb["b"][1]
    both = [k for k,q in outline(table,["neck"],"front").items() if np.isfinite(q).all()] if "front" in table.get("neck",{}).get("visible",{}) else []
    shapes["neck"]["shows"] = float(max(both) if both else top+(low-top)*2/3)


def root_of_neck(shapes):
    """The neck grows wider into the shoulders: its sections go over evenly into the first one of the trunk, as that is under the clothes.
    A round end of the trunk would stand around the neck like a ring."""
    limb,trunk = shapes["neck"]["own"][0],shapes["torso"]["own"][0]; old = np.asarray(limb["t"],float); t = np.linspace(old[0],old[-1],max(len(old),int(abs(limb["b"][1]-limb["a"][1]))+1)); y = limb["a"][1]+t*(limb["b"][1]-limb["a"][1])
    # A shoulder rises to the neck no steeper than it comes in, so the way down is at least as long as the step is wide.
    slope = max(trunk[q][0]-np.interp(shapes["neck"]["shows"],y,np.interp(t,old,limb[q])) for q in ("w","d")); start = min(shapes["neck"]["shows"],y[-1]-max(slope,1.))
    # It arrives there as steep as the trunk goes on. If it came in level, there would be a ledge around the root of the neck.
    way = max(y[-1]-start,1.); k = np.clip((y-start)/way,0,1); fall = np.asarray(trunk["a"])[1]+np.asarray(trunk["t"],float)*(trunk["b"][1]-trunk["a"][1]); new = {}
    for q in ("w","d","cu","cv"):
        on = np.interp(np.minimum(y,start),y,np.interp(t,old,limb[q])); goes = (np.interp(fall[0]+way,fall,trunk[q])-trunk[q][0]); most = 3*abs(trunk[q][0]-on[-1]); goes = np.clip(goes,-most,most) # Steeper than that a cubic curve would swing past its ends.
        new[q] = on+(trunk[q][0]-on)*k*k*(3-2*k)+goes*k*k*(k-1)
    was = [dict(limb),dict(trunk)]; limb.update(t=t.tolist(),**{q:v.tolist() for q,v in new.items()})
    # The trunk goes on upward with the very same sections, so that the two lie in one another and neither ends on the skin.
    up = (y>=start)&(y<y[-1]-.5); A,B,C,D = (np.asarray(q,float) for q in (trunk["a"],trunk["b"],limb["a"],limb["b"])); far = bone_ends(trunk)[1]; h = (y[up]-A[1])/(B[1]-A[1]); rows = dict(w=new["w"][up],d=new["d"][up])
    for q,i in (("cu",0),("cv",2)): rows[q] = C[i]+t[up]*(D[i]-C[i])+new[q][up]-(A[i]+h*(B[i]-A[i]))
    trunk.update({q:[*v.tolist(),*trunk[q]] for q,v in rows.items()},t=[*h.tolist(),*trunk["t"]],cap=[float(min(rows["w"][0],rows["d"][0])) if up.any() else 1.,float(far)])
    for s in shapes.values(): s["near"] = [next((n for n,q in zip((limb,trunk),was) if np.array_equal(l["a"],q["a"]) and np.array_equal(l["b"],q["b"])),l) for l in s.get("near",[])]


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


def slope_of_shoulders(shapes, room=None):
    """The trapezius runs from the side of the neck down to the tip of the shoulder. Without it the trunk goes straight up beside the neck and
    stands on the shoulders like a step. Between these two places the outline is the straight line, or where the clothes leave less room than that,
    the widest line inside of them that only bends outward. room: half the width the clothes leave, for every pixel row."""
    trunk = shapes["torso"]["own"][0]; arms = [shapes[n]["own"][0] for n in ("upper_arm_R","upper_arm_L") if n in shapes]
    if not arms: return
    old = np.asarray(trunk["t"],float); a,b = np.asarray(trunk["a"],float),np.asarray(trunk["b"],float); t = np.linspace(old[0],old[-1],max(len(old),int(abs((old[-1]-old[0])*(b[1]-a[1])))+1)); y = a[1]+t*(b[1]-a[1]); row = {k:np.interp(t,old,trunk[k]) for k in ("w","d","cu","cv")}
    out = float(np.mean([abs(l["a"][0]) for l in arms])); top = float(np.mean([l["a"][1]-bone_ends(l)[0] for l in arms])); start = float(shapes["neck"]["shows"]); slim = float(np.interp(start,y,row["w"]))
    was = dict(trunk); q = np.arange(start,max(top,start+1)+.5); line = np.interp(q,[start,max(top,start+1)],[slim,out]); hull = []
    if room is not None: line[1:-1] = np.minimum(line,np.interp(q,np.arange(len(room))+.5,room)-shapes["torso"]["blend"]*np.log(2))[1:-1] # Where the neck and the trunk lie in one another, the skin that flows over both stands out by that much more.
    for e in zip(q,line):
        while len(hull)>1 and (hull[-1][1]-hull[-2][1])*(e[0]-hull[-2][0])>=(e[1]-hull[-2][1])*(hull[-1][0]-hull[-2][0]): hull.pop()
        hull.append(e)
    # Down to the tip of the shoulder that line is the outline, for the trunk and for the root of the neck inside of it. From there to the armpit
    # the arm goes on, and the trunk comes back to its own width evenly. All at once it would leave a ledge across the chest.
    hull = np.array(hull).T; pit = max(l["a"][1]+bone_ends(l)[0] for l in arms); k = np.clip((y-top)/max(pit-top,1.),0,1); k = k*k*(3-2*k)
    row["w"] = np.where(y<start,row["w"],np.where(y<=top,np.interp(y,*hull),np.maximum(row["w"],out+(row["w"]-out)*k)))
    limb = shapes["neck"]["own"][0]; y_ = limb["a"][1]+np.asarray(limb["t"],float)*(limb["b"][1]-limb["a"][1]); before = dict(limb); limb["w"] = np.where(y_<start,limb["w"],np.interp(y_,*hull)).tolist()
    for e in shapes.values(): e["near"] = [limb if np.array_equal(l["a"],before["a"]) and np.array_equal(l["b"],before["b"]) else l for l in e.get("near",[])]
    trunk.update(t=t.tolist(),**{q:v.tolist() for q,v in row.items()})
    for q in shapes.values(): q["near"] = [trunk if np.array_equal(l["a"],was["a"]) and np.array_equal(l["b"],was["b"]) else l for l in q.get("near",[])]


CELLS = 6e6 # About the largest grid that one part gets, so that a part takes seconds.


def twin(n): return n[:-2]+("_L" if n.endswith("_R") else "_R") if n[-2:] in ("_R","_L") else n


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


class Placer:
    """Settles the shape of every part, from the inside out, and hands over its surface. No splat is laid here.

    A part is first a volume that already keeps clear of what lies inside of it and stays inside of what lies over it.
    So nothing has to be pushed, cut or left out once its surface has been read off."""
    def __init__(self, sheet, roles, shapes, joints, marks, step, line, slim=None, clear=None, features=None):
        self.sheet,self.roles,self.shapes,self.joints,self.marks,self.step,self.line = sheet,roles,shapes,joints,marks,step,line
        self.brows = {}
        self.solids,self.parts,self.notes,self.forms = {},{},{},{}; self.fixed = set(); self.mirrored = {}; self.hats,self.slim,self.strands,self.features = {},slim or {},{},features or {}
        sheet.skin = [n for n in sheet.names if roles[base(n)].get("skin") or n=="face"]
        brims(sheet,roles)
        self.clear = {n:max(float(q),step) for n,q in (clear or {}).items()}
        self.gap = min(self.clear.values(),default=max(line,step)) # Every step in an outline is the cloth and the air under it. The least of them comes closest to the cloth alone. Where the drawing shows no cloth edge over what it covers: the thinnest thing it shows, its line.
        self.ends = {} # Measured: what lies beyond both ends of every part.
        self.columns,self.rims = {},{} # Measured: both ends of every part column by column, and where its foot comes out from under a plate.
        self.half,self.lines = {},{} # Measured: the far half of every part in the views, and the lines it begins and ends at.
        self.over_ = {}; self.middle = float(shapes["torso"]["own"][0]["a"][2])
        self.body()

    def role(self, n): return self.roles[base(n.split(".")[0])]
    def names(self, shape): return sorted([n for n in self.sheet.names if self.role(n)["shape"]==shape and self.shown(n)],key=lambda n:self.role(n)["layer"])
    def shown(self, n): return any(self.sheet.seen(v,n) for v in self.sheet.views())
    def gap_of(self, n):
        """How far this part keeps from what it covers: as measured on it, or else as usual in this drawing. A hem that stands out tells nothing about the cloth above it."""
        return min(self.clear.get(n,self.gap),self.gap)

    def make(self, name, m, color, fine=None, **note):
        """The settled surface of a part, with a color for every corner. The corners are as close as the pixels, so no drawn color is lost.
        A splat is round and reaches out over the surface by about two spacings. Shapes with narrow ends and gaps get half the spacing, or that would fill them."""
        if fine is None: fine = .5 if name.split(".")[0] in self.sheet.names and self.role(name)["shape"] in NARROW else 1.
        m = mesh.refine(m,self.step*fine); self.parts[name] = dict(m,rgb=np.clip(color(m["p"],m["n"]),0,255),step=self.step*fine); self.notes.setdefault(name,{}).update(note)

    # ---- the body

    def room_in(self, view):
        """Where a view leaves room for the body: inside of the clothes, and where skin is drawn."""
        return np.any([self.body_room(k,view) for k in self.shapes if k not in ("cranium","head")],axis=0)|np.isin(self.sheet.owner[view],[self.sheet.id[k] for k in self.sheet.names if self.role(k).get("skin") or k=="face"])

    def half_room(self):
        """Half the width of that room around the middle of the figure in front, for every pixel row. Rows without any clothes set no limit."""
        room = self.room_in("front"); x = self.sheet.across("front",np.arange(room.shape[1])+.5); far = np.where(room,np.inf,abs(x)[None])
        side = [np.where(room.any(1),far[:,k].min(1,initial=np.inf),np.inf) for k in (x<0,x>=0)]; return np.minimum(*side)

    def body(self):
        # The face is lit from the front. Its most usual color is that of the skin.
        box,full,own = self.sheet.ink("front","face",self.line); self.skin = np.median(full[own[box]],axis=0)
        self.bare = [n for n in self.sheet.names if self.role(n)["shape"]=="skin" and self.shown(n)]
        self.drawn_limbs(); self.confine(); self.drawn_limbs(); root_of_neck(self.shapes); slope_of_shoulders(self.shapes,self.half_room()) # What makes the hidden part narrower does not change the part that shows.
        inner = {}
        for view in ("front","side"):
            if view not in self.sheet.owner: continue
            room = self.room_in(view)
            head_ = np.arange(len(room))[:,None]<self.joints["chin"][1]; inner[view] = solid.signed(room|head_)+(0. if view=="front" else self.sheet.stray())
        # Where limbs flow into each other the skin stands out further than either. Seen in a view it may still not reach out of the clothes.
        # What does is taken back together with all that is around it, so that the body keeps its own soft form and gets no print of a collar or a hem.
        push,plain_,own_ = {},{},{}
        for turn in range(8):
            last = turn+1==8 or turn>0 and not more; more = False
            for n,shape in self.shapes.items():
                if n=="cranium": continue
                lo = np.min([np.minimum(l["a"],l["b"]) for l in shape["own"]],0); hi = np.max([np.maximum(l["a"],l["b"]) for l in shape["own"]],0)
                wide = max(max(np.max(l["w"])+np.max(np.abs(l["cu"])),np.max(l["d"])+np.max(np.abs(l["cv"])),*l.get("cap",[0])) for l in shape["own"])
                at = lambda v: np.stack([k.ravel() for k in np.meshgrid(*(v.line(k) for k in (1,2,0)),indexing="ij")],1)[:,[2,0,1]]
                same = lambda l,k: np.array_equal(l["a"],k["a"]) and np.array_equal(l["b"],k["b"]); near,blend = list(shape.get("near",[])),float(shape["blend"])
                # The two legs meet each other below the hips. So the neighbours of a neighbour count as well, and every limb sees the same skin at a joint.
                for k,q in self.shapes.items():
                    if k not in (n,"head","cranium") and any(same(l,e) for l in q["own"] for e in shape.get("near",[])): near += [l for l in q.get("near",[]) if not any(same(l,e) for e in [*shape["own"],*near,*self.shapes["head"]["own"]])]
                if n=="neck": near = [l for l in near if not any(np.array_equal(l["a"],k["a"]) and np.array_equal(l["b"],k["b"]) for k in self.shapes["head"]["own"])] # The neck goes on up into the head. The jaw of that is drawn, and not where the usual one is.
                def skin(v, plain=False):
                    """Signed distance to the skin. Neighbours flow into each other, so the skin lies further out at a joint than either limb alone."""
                    q = at(v); key = n,plain,v.h,v.v.shape
                    if key not in plain_:
                        f = np.min([field(l,q) for l in shape["own"]],0)
                        if not plain:
                            close = abs(f)<4*blend+2*v.h; f[close] = melt(shape["own"]+near,q[close],blend)
                            # The sections of two limbs meet at an angle, which leaves a line all around the joint. Skin runs on over it as softly as limbs flow into each other.
                            f = nd.gaussian_filter(f.reshape(v.v.shape),blend/v.h,mode="nearest").ravel()
                        plain_[key] = np.maximum(f,q[:,1]-shape["floor"]) if "floor" in shape else f
                    f = plain_[key]
                    if not plain:
                        for view,far in push.items(): f = f+self.sheet.look(far,view,q)
                    return f.reshape(v.v.shape)
                drawn = n=="head" or n.startswith("hand") and n in self.sheet.id and self.shown(n)
                # What the clothes go around is the same form that is drawn.
                v = Volume(lo-wide-4-2*blend,hi+wide+4+2*blend,2.); v.fill(-skin(v,drawn)); self.solids["body_"+n] = v
                # The round end of a limb inside of its neighbour is no skin. The neighbour has the skin there.
                q = at(v); inside_ = np.flatnonzero(v.v.ravel()>=.5); mine = np.zeros(v.v.size,bool); mine[inside_] = np.min([field(l,q[inside_]) for l in shape["own"]],0)<=np.min([field(l,q[inside_]) for l in near],0) if near else True; own_[n] = mine.reshape(v.v.shape)
                if not last: continue
                # A hand that shows in no view is still there, with the shape the body table gives it.
                if drawn: continue
                wide += 2*blend; v = self.grid(lo-wide,hi+wide); v.fill(-skin(v)); m = mesh.wrap(v)
                if near: m = mesh.ends(m,np.min([field(l,m["p"]) for l in near],0)-np.min([field(l,m["p"]) for l in shape["own"]],0)+self.step)
                self.make("body_"+n,m,self.bare_color)
            if last: continue
            for view,room in inner.items():
                body_ = np.zeros(room.shape,bool)
                for n,v in self.solids.items():
                    if n.startswith("body_head") or n.startswith("body_hand"): continue
                    Y,A = np.nonzero(own_[n.removeprefix("body_")].any(2 if view=="side" else 1)); q = np.stack([0*Y,v.line(1)[Y],v.line(2)[A]] if view=="side" else [v.line(0)[A],v.line(1)[Y],0*Y],1); x,y = self.sheet.place(view,q); r,c = np.floor(y).astype(int),np.floor(x).astype(int); ok = (r>=0)&(c>=0)&(r<room.shape[0])&(c<room.shape[1]); body_[r[ok],c[ok]] = True
                body_ = nd.binary_closing(body_,np.ones((3,3)),iterations=2); out_ = np.where(body_,np.maximum(-room,0),0); most = float(np.quantile(out_[out_>0],.9)) if (out_>self.step).any() else 0. # Skin that stands out by more than the distance of two splats is seen.
                if most<=self.step: continue
                size = 2*int(np.ceil(most))+1; push[view] = push.get(view,0)+nd.gaussian_filter(nd.maximum_filter(np.minimum(out_,most),size),2*most); more = True; self.notes.setdefault("body",{})["narrowed_"+view] = round(float(push[view].max()),1)

    def bare_color(self, p, n):
        """Skin has the color it is drawn with where it shows, and the most usual color of the face elsewhere."""
        rgb = np.tile(self.skin,(len(p),1)).astype(float); sheet = self.sheet
        for v in ("side","back","front"):
            if v not in sheet.owner: continue
            ahead = n[:,2] if v=="front" else -n[:,2] if v=="back" else abs(n[:,0])
            for k in self.bare:
                if not sheet.seen(v,k): continue
                x,y = sheet.place(v,p); o = sheet.owner[v]; r,c = np.floor(y).astype(int),np.floor(x).astype(int); ok = (r>=0)&(c>=0)&(r<o.shape[0])&(c<o.shape[1])&(ahead>np.sqrt(.5)); ok[ok] = o[r[ok],c[ok]]==sheet.id[k]
                if ok.any(): rgb[ok] = solid.paint(sheet,k,p[ok],n[ok],self.line,(v,))
        return rgb

    def drawn_limbs(self):
        """Arms and legs whose skin shows are as thick as they are drawn, section by section. Cloth gives the body no shape.
        From the last section that shows, the shape goes over into the estimated one toward the next joint."""
        sheet = self.sheet; changed = []; found = {}
        for name,shape in self.shapes.items():
            if name[:-2] not in ("upper_arm","forearm","thigh","shin"): continue
            for l in shape["own"]:
                a,size,e,u,w_ = bone_axes(l); old = np.asarray(l["t"],float); t = np.linspace(old[0],old[-1],max(len(old),int(np.ceil((old[-1]-old[0])*size/2))+1))
                new = dict(l,t=t.tolist(),**{k:np.interp(t,old,l[k]) for k in ("w","cu","d","cv")})
                for view,axis,half,off in (("front",u,"w","cu"),("side",w_,"d","cv")):
                    if view not in sheet.owner: continue
                    if view=="side" and name.endswith("_R" if sheet.facing<0 else "_L"): continue # The near one stands for both, below.
                    got = self.sections_of(view,name[-2:],a,size*e,axis,t,new[half],new[off])
                    if got is not None: found[name[:-2],view,name[-2:]] = got
                changed.append((name,l,new))
        for name,l,new in changed:
            t = np.asarray(new["t"])
            for view,half,off in (("front","w","cu"),("side","d","cv")):
                got = found.get((name[:-2],view,name[-2:])) or (found.get((name[:-2],view,twin(name)[-2:])) if view=="side" else None)
                if got is None: continue
                ok,scale,move = got; at = np.flatnonzero(ok); s = max(1.,self.line/2)
                scale = nd.gaussian_filter1d(np.interp(t,t[ok],scale[ok]),s,mode="nearest"); move = nd.gaussian_filter1d(np.interp(t,t[ok],move[ok]),s,mode="nearest")
                fade = np.interp(np.arange(len(t)),[-1,at[0],at[-1],len(t)],[0,1,1,0]); new[off] = new[off]*1.+move*fade; new[half] = new[half]*(1+(scale-1)*fade)
                self.notes.setdefault("body_"+name,{})[half] = f"measured in the {view} view over {round(float(ok.mean()),2)} of its length, the rest estimated toward the next joint"
            for k in ("w","cu","d","cv"): new[k] = np.asarray(new[k]).tolist()
        def swap(l): return next((n for _,q,n in changed if np.array_equal(q["a"],l["a"]) and np.array_equal(q["b"],l["b"])),l)
        for shape in self.shapes.values(): shape["own"] = [swap(l) for l in shape["own"]]; shape["near"] = [swap(l) for l in shape.get("near",[])]

    def sections_of(self, view, s, a, bone, axis, t, half, off):
        """(which sections show both edges, their width against the usual one, how far their middle is moved)."""
        sheet = self.sheet; o = sheet.owner[view]; h,w = o.shape; ids = {}
        for n in self.bare: ids[sheet.id[n]] = 0.
        ok = np.zeros(len(t),bool); scale,move = np.ones(len(t)),np.zeros(len(t))
        if not ids: return None
        for i,k in enumerate(t):
            far = np.ceil(2*half[i]+abs(off[i]))+2; reach = np.arange(-far,far+1); x,y = sheet.place(view,a+k*bone+reach[:,None]*axis); r,c = np.floor(y).astype(int),np.floor(x).astype(int)
            if (r<0).any() or (c<0).any() or (r>=h).any() or (c>=w).any(): continue
            line = o[r,c]; mid = int(np.argmin(abs(reach-off[i])))
            if line[mid] not in ids: continue
            j0 = j1 = mid
            while j0>0 and line[j0-1]==line[mid]: j0 -= 1
            while j1<len(line)-1 and line[j1+1]==line[mid]: j1 += 1
            if j0==0 or j1==len(line)-1: continue
            # An edge is real beside the paper, or beside something that lies behind it. The other leg may cover it.
            real = lambda q: q==0 or not sheet.hides[view][q-1,line[mid]-1] and base(sheet.names[q-1])!=base(sheet.names[line[mid]-1]) and q not in ids
            if not real(line[j0-1]) or not real(line[j1+1]): continue
            wide = (reach[j1]-reach[j0]+1)/2-ids[line[mid]]
            if wide<=self.step: continue
            ok[i] = True; scale[i] = wide/half[i]; move[i] = (reach[j1]+reach[j0])/2-off[i]
        return (ok,scale,move) if ok.any() else None

    def confine(self):
        """Clothes tell where the body cannot be, never what shape it has. The sections keep the form that anatomy gives them.
        Only one factor for the thickness and one shift per joint are free, and both change evenly from joint to joint. The body
        gets as thick as the clothes leave room for, at most as thick as estimated and at least as the slimmest of the table."""
        from scipy.optimize import linprog
        nodes = dict(torso=("neck","waist"),hips=("waist","seat"),upper_arm=("shoulder","elbow"),forearm=("elbow","wrist"),thigh=("hip","knee"),shin=("knee","ankle"),foot=("ankle","toe"))
        sheet = self.sheet; new = {}
        for view,pick,wide,off in (("front",3,"w","cu"),("side",4,"d","cv")):
            if view not in sheet.owner: continue
            rows,least,ids = [],{},{}; limbs = []
            for name,shape in self.shapes.items():
                s = name[-2:] if name[-2:] in ("_R","_L") else ""; k = nodes.get(name.removesuffix(s) if s else name)
                if k is None: continue
                l = shape["own"][0]; ends_ = [ids.setdefault(q+s,len(ids)) for q in k]; limbs.append((name,l,ends_)); room = self.body_room(name,view)
                for i in ends_: least[i] = max(least.get(i,0.),self.slim.get(name,1.))
                rows += [(*ends_,*q) for q in self.sections_in(room,view,l,pick,wide,off,k[1]=="toe")]
            if not rows: continue
            # Per joint a factor and a shift, per section how far it stands out on either side. What stands out counts on both sides,
            # what the body loses once: a limb gets thinner where most of it has no room, not because of one dent in a hem.
            n,m = len(ids),len(rows); weigh = np.array([q[-1] for q in rows]); A,B = np.zeros((2*m+2*n,3*n+m)),np.zeros(2*m+2*n); cost = np.r_[np.zeros(2*n),2*weigh,np.full(n,1/2)]
            for i,(p,q,t,half,mid,lo,hi,much) in enumerate(rows):
                cost[p] -= much*half*(1-t); cost[q] -= much*half*t
                for j,sign,end in ((2*i,1,hi),(2*i+1,-1,-lo)): A[j,[p,q]] = half*(1-t),half*t; A[j,[n+p,n+q]] = sign*(1-t),sign*t; A[j,2*n+i] = -1; B[j] = end-sign*mid
            # The last columns are the sizes of the shifts, so that the body stays where its joints are if it fits there.
            for i in range(n): A[2*m+2*i,[n+i,2*n+m+i]] = 1,-1; A[2*m+2*i+1,[n+i,2*n+m+i]] = -1,-1
            size = max(r[3] for r in rows); best = linprog(cost,A,B,bounds=[(min(least[i],1.),1.) for i in range(n)]+[(-size,size)]*n+[(0,None)]*(m+n))
            if not best.success: self.notes.setdefault("body",{})["room_"+view] = "not solved: "+best.message; continue
            x = best.x
            for name,l,(p,q) in limbs:
                t = np.clip(np.asarray(l["t"],float),0,1); now = new.setdefault(name,(l,dict(l)))[1]; k = x[p]*(1-t)+x[q]*t
                now[wide] = (np.asarray(l[wide])*k).tolist(); now[off] = (np.asarray(l[off])+x[n+p]*(1-t)+x[n+q]*t).tolist(); self.notes.setdefault("body_"+name,{})["room_"+view] = [round(float(x[p]),2),round(float(x[q]),2)]
                if "cap" in l: now["cap"] = [float(c*k[i]) if view=="front" else now["cap"][i] for i,c in enumerate(l["cap"])]
        for view,pick,wide,off in (("front",3,"w","cu"),("side",4,"d","cv")):
            if view not in sheet.owner: continue
            # One factor for a joint leaves single places, such as the slope from the neck to the shoulder, outside of the clothes. There the
            # section gives way on that side alone, all the way: what is hidden lies inside of what hides it. A limb changes its thickness over
            # a length like its own thickness, so it gives way that evenly, and across a joint as one limb. A dent as short as a hem would be
            # the print of the clothes. The clothes stay a limit: nothing gets thicker by this.
            seen_ = {}
            for name,(l,now) in new.items():
                got = np.array(self.sections_in(self.body_room(name,view),view,now,pick,wide,off,every=True,slack=-.5))
                if len(got): k,half,mid,lo,hi,_ = got.T; seen_[name] = k,half,np.clip([lo-(mid-half),mid+half-hi],0,half*3/4)
            for name,(k,half,out_) in seen_.items():
                l,now = new[name]; s = name[-2:] if name[-2:] in ("_R","_L") else ""; first,last = nodes[name.removesuffix(s) if s else name]
                nearby = lambda want,at: next((seen_[n+s][2] for n,q in nodes.items() if n+s in seen_ and q[at]==want and "toe" not in q),out_[:,:0]) # A foot points another way than the shin.
                before,after = (nearby(first,1),nearby(last,0)) if last!="toe" else (out_[:,:0],out_[:,:0]); even = float(np.median(half))/self.step; whole = np.hstack([before,out_,after])
                low_,high_ = (nd.gaussian_filter1d(nd.maximum_filter1d(q,4*int(np.ceil(even))+1,mode="nearest"),even,mode="nearest")[before.shape[1]:before.shape[1]+len(k)] for q in whole)
                old = np.asarray(now["t"],float); t = np.unique(np.r_[old,k]); more = {q:np.interp(t,old,np.asarray(now[q],float)) for q in ("w","d","cu","cv")}; a_,b_ = np.interp(t,k,low_),np.interp(t,k,high_)
                more[wide] = more[wide]-(a_+b_)/2; more[off] = more[off]+(a_-b_)/2; now.update(t=t.tolist(),**{q:e.tolist() for q,e in more.items()}); self.notes["body_"+name]["cut_"+view] = round(float(max(low_.max(),high_.max())),1)
        for name,(l,now) in new.items():
            if name.startswith("foot") and "side" in sheet.owner:
                # No other limb goes on from the toes. The whole foot gets as long as its footwear leaves room for.
                room = self.body_room(name,"side"); ax = bone_axes(now); far = np.arange(0,2*ax[1],self.step); mid = [np.interp(far/ax[1],now["t"],now[k]) for k in ("cu","cv")]
                x,y = sheet.place("side",ax[0]+far[:,None]*ax[2]+mid[0][:,None]*ax[3]+mid[1][:,None]*ax[4]); r,c = (np.clip(np.floor(q).astype(int),0,e-1) for q,e in ((y,room.shape[0]),(x,room.shape[1]))); ok = np.flatnonzero(room[r,c])
                long_ = now["t"][-1]*ax[1]+bone_ends(now)[1]
                if len(ok) and far[ok[-1]]<long_: a = np.asarray(now["a"],float); now["b"] = (a+(np.asarray(now["b"],float)-a)*far[ok[-1]]/long_).tolist()
        swap = lambda l: next((now for old,now in new.values() if old is l or np.array_equal(old["a"],l["a"]) and np.array_equal(old["b"],l["b"])),l)
        for shape in self.shapes.values(): shape["own"] = [swap(l) for l in shape["own"]]; shape["near"] = [swap(l) for l in shape.get("near",[])]

    def sections_in(self, room, view, l, pick, wide, off, free=False, every=False, slack=None):
        """[(t, half, middle, from, to)]: every section of a limb and the stretch of the room it lies in. Near a joint two limbs
        share one outline, so a section counts the less the closer to it it lies, against its own width. free: no other limb goes on from its end. The last value is that weight."""
        sheet = self.sheet; h,w = room.shape; ax = bone_axes(l); a,size,e,u = ax[0],ax[1],ax[2],ax[pick]; t = np.linspace(0,1,max(3,int(np.ceil(size/self.step))+1)); half,mid = (np.interp(t,l["t"],l[k]) for k in (wide,off)); out = []
        for k,q,m in zip(t,half,mid):
            reach = np.arange(np.floor(m-2*q),np.ceil(m+2*q)+1); x,y = sheet.place(view,a+k*size*e+reach[:,None]*u); r,c = np.floor(y).astype(int),np.floor(x).astype(int); ok = (r>=0)&(r<h)&(c>=0)&(c<w); ok[ok] = room[r[ok],c[ok]]
            lab,n = nd.label(ok); share = [((lab==j)&(abs(reach-m)<=q)).sum() for j in range(1,n+1)]
            if n and max(share): z = reach[lab==1+int(np.argmax(share))]; out.append((k,q,m,z[0],z[-1],1. if every else min((k if free else min(k,1-k))*size/q,1.)))
        if not out: return out
        # An outline is as exact as its line is wide. A step in it that is shorter than that is none.
        out = np.array(out,float); size = 2*int(np.ceil(self.line))+1; more = self.line if slack is None else slack; out[:,3] = nd.median_filter(out[:,3],size,mode="nearest")-.5-more; out[:,4] = nd.median_filter(out[:,4],size,mode="nearest")+.5+more; return out.tolist()

    def body_room(self, name, view):
        """Where a limb of the body may lie in a view: inside of what goes around it, less the thickness of all that, or where its skin shows.
        The far arm and leg have the picture of the near ones."""
        sheet = self.sheet; s = name[-2:] if name[-2:] in ("_R","_L") else ""; chain = dict(upper_arm="arm",forearm="arm",thigh="leg",shin="leg",foot="leg").get(name.removesuffix(s) if s else name,"torso")
        far = np.full(sheet.owner[view].shape,-np.inf)
        for n in sheet.names:
            r = self.role(n); e = n[-2:] if n[-2:] in ("_R","_L") else ""
            if s and e and s!=e or not (chain in r["covers"] or r.get("skin") and r["on"]==chain): continue
            k = self.sideways(n) if view=="side" else n
            if k is None or not sheet.seen(view,k): continue
            far = np.maximum(far,sheet.field(view,k)-(0. if r.get("skin") else self.gap_of(n)+self.layers_over(k,view)))
        return far>0 if np.isfinite(far).any() else (sheet.owner[view]>0)&(sheet.solid[view]>self.gap)

    def sideways(self, n):
        """Whose picture in the side view stands for this part. The near arm or leg stands for both."""
        near = "_L" if self.sheet.facing<0 else "_R"
        q = [n,twin(n)] if n.endswith(near) or twin(n)==n else [twin(n),n]
        return next((k for k in q if k in self.sheet.id and self.sheet.seen("side",k)),None)

    def within(self, name):
        """Solids this part goes around."""
        r = self.role(name); s = name[-2:] if name[-2:] in ("_R","_L") else ""
        limbs = dict(arm=["upper_arm","forearm"],leg=["thigh","shin","foot"],torso=["torso","hips","neck"],head=[])
        own = []
        for c in r["covers"]:
            for k in limbs[c]: own += ["body_"+k+e for e in ([s] if s else ["_R","_L"])] if c in ("arm","leg") else ["body_"+k]
        own = [n for n in own if n.removeprefix("body_") not in r.get("beside",[])]+inside(name,self.sheet.names,self.roles)
        return {n:self.solids[n] for n in own if n in self.solids}

    def host(self, name):
        """The part a band is wound around: the one its role names, or else the outermost it goes around."""
        h = self.role(name).get("host"); inner = self.within(name)
        q = [n for n in self.solids if base(n)==h and (n==h or n[-2:]==name[-2:])]
        if q: return q[0]
        return max(inner,key=lambda n:-1 if n.startswith("body_") else self.role(n)["layer"]) if inner else "face"

    def plan(self):
        """What is settled before anything is built: what each part goes around, its rows, and whether it may be open.
        A part that is not open is a closed shell. Views that disagree about it then change its size, never make a hole."""
        out = {}
        for n in self.sheet.names:
            r = self.role(n)
            if not self.shown(n) or r["shape"] in ("eye","attached","neck","skin"): continue
            top,low,_ = self.rows(n); out[n] = dict(around=sorted(self.within(n)),rows=[top,low],open=bool(r.get("open")),unit=self.unit_of(n))
        return out

    def rows(self, name):
        """The rows a part covers, continued under what hides it."""
        o = self.sheet.owner; y = [np.flatnonzero((o[v]==self.sheet.id[n]).any(1)) for v in self.sheet.views() for n in {name,self.sideways(name)} if n and (v=="side")==(n!=name or self.sideways(name)==name and v=="side")]
        y = np.concatenate([q for q in y if len(q)]); lo,hi = int(y.min()),int(y.max())
        if self.sheet.seen("front",name):
            # The front decides where a part ends: at the background, or on something the part is drawn over. The other
            # views count for an end that something hides there. What may be open, like hair, can also go on behind.
            for key in ("top","bottom"):
                row,met = self.ends["front",name,key]; hid = sum(c*(1 if q and (not self.sheet.hides["front"][self.sheet.id[name]-1,self.sheet.id[q]-1] or self.role(name).get("open")) else -1) for q,c in met.items())
                if hid<0: lo,hi = (row,hi) if key=="top" else (lo,row)
        r = self.role(name); s = dict(R="_right",L="_left").get(name[-1],"") if name[-2:] in ("_R","_L") else ""
        at = lambda k: self.joints[k+s][1] if k+s in self.joints else np.mean([self.joints[k+e][1] for e in ("_right","_left")]) if k+"_right" in self.joints else self.joints.get(k,[0,None])[1]
        top,low = lo,hi; hold = self.within(name)
        if r.get("from") and self.covered(name,0,lo) and at(r["from"]) is not None:
            # A sleeve begins at the top of the shoulder and not at its joint.
            top = at(r["from"]); first = [v for n,v in hold.items() if n.startswith("body_upper_arm")] if r["from"]=="shoulder" else []
            if first: top = min(v.line(1)[np.flatnonzero((v.v>.5).any((1,2)))[0]] for v in first)
        if r["shape"]=="strand" and hold and self.covered(name,0,lo):
            top = min(v.line(1)[np.flatnonzero((v.v>.5).any((1,2)))[0]] for v in hold.values())-self.gap_of(name)
        if r.get("to") and self.covered(name,1,hi) and at(r["to"]) is not None: low = at(r["to"])
        return min(lo,int(top)),max(hi,int(low)),lo

    def covered(self, name, end, row):
        """Whether more of the columns end under another part that can be taken off than not, in the views where the part ends at this row."""
        got = [(abs(self.ends[v,n,key][0]-row),v,n,self.ends[v,n,key][1]) for key in [("top","bottom")[end]] for v in self.sheet.views() for n in [self.sideways(name) if v=="side" else name] if (v,n,key) in self.ends]
        least = min(q[0] for q in got); hid = lambda v,n,q: q and self.sheet.hides[v][self.sheet.id[q]-1,self.sheet.id[n]-1] and self.unit_of(q)!=self.unit_of(n)
        return sum(c*(1 if hid(v,n,q) else -1) for d,v,n,met in got if d==least for q,c in met.items())>0

    def sections(self, name, ys, hold, flare):
        side = self.sideways(name)
        sheet = self.sheet; pad = self.gap_of(name)
        none = np.full(len(ys),np.nan)
        both = [edge(sheet,("front","back"),name,ys,k,True) for k in (0,1)]+[edge(sheet,("side",),side,ys,k,True) if side else (none,none) for k in (0,1)]
        e,least = [q[0] for q in both],[q[1] for q in both]
        got = []
        for v in hold.values():
            full = v.v>.5
            Y,Z,X = v.line(1),v.line(2),v.line(0)
            for i in np.flatnonzero(full.any((1,2))):
                a = np.flatnonzero(full[i].any(0)); b = np.flatnonzero(full[i].any(1)); got.append((Y[i],X[a[0]],X[a[-1]],Z[b[0]],Z[b[-1]]))
        need = None
        if got:
            got = np.array(got); need = []
            for k,f,start in ((1,np.minimum,np.inf),(2,np.maximum,-np.inf),(3,np.minimum,np.inf),(4,np.maximum,-np.inf)):
                q = np.full(len(ys),start); i = np.clip(np.rint(got[:,0]-ys[0]).astype(int),0,len(ys)-1)
                ok = (got[:,0]>=ys[0]-1)&(got[:,0]<=ys[-1]+1); f.at(q,i[ok],got[ok,k])
                have = np.isfinite(q); need.append(np.interp(ys,ys[have],q[have]) if have.any() else None)
            if any(q is None for q in need): need = None
        out = []
        for k,q in enumerate(e):
            sign = 1 if k%2 else -1; known = np.isfinite(q)
            if flare and known.any():
                # Below its widest place an open garment does not turn inward. Its hem is cut there, by the views.
                # Only its lower half counts: above that the widest place can be the shoulders.
                i = len(q)//2+np.nanargmax(sign*q[len(q)//2:]) if np.isfinite(q[len(q)//2:]).any() else np.nanargmax(sign*q); q = q.copy(); q[i:] = q[i]; known[i:] = True
            ends = [None,None]
            if need is not None: ends = [need[k][0]+sign*pad,need[k][-1]+sign*pad]
            full = fill_gaps(ys.astype(float),np.nan_to_num(q),known,ends) if known.any() else None
            m = np.isfinite(least[k])&~known
            if full is not None: full[m] = (np.maximum if sign>0 else np.minimum)(full[m],least[k][m])
            out.append(full)
            self.notes.setdefault(name,{}).setdefault("edges_seen",{})[("left","right","back","front")[k]] = round(float(known.mean()),2)
        for a,b in ((0,1),(2,3)):
            other = (2,3) if a==0 else (0,1)
            for k,sign in ((a,-1),(b,1)):
                if out[k] is not None: continue
                if need is not None: out[k] = need[k]+sign*pad
                elif out[other[0]] is not None and out[other[1]] is not None:
                    c = 0. if a==0 else self.middle; out[k] = c+sign*(out[other[1]]-out[other[0]])/2
                else:
                    # Every edge is covered. The outermost pixels that show are the least it can be.
                    v = "side" if a==2 else next((v for v in ("front","back") if sheet.seen(v,name)),None); s = side if v=="side" else name; c = 0. if a==0 else self.middle
                    at = sheet.across(v,np.nonzero(sheet.owner[v]==sheet.id[s])[1]+.5) if s and v in sheet.owner and sheet.seen(v,s) else np.array([c-pad,c+pad])
                    out[k] = np.full(len(ys),float(at.max() if sign>0 else at.min())); self.notes.setdefault(name,{})["width"] = "estimated from its outermost drawn pixels"
        if need is not None and self.role(name)["shape"]=="strand":
            # Where a hat hides the outline of the hair, there is at least the head with hair on it.
            out = [np.where(np.isfinite(e[k]),q,(np.minimum if k%2==0 else np.maximum)(q,need[k]+(pad if k%2 else -pad))) for k,q in enumerate(out)]
        out = [smooth(q,np.clip(len(ys)/40,1,4)) for q in out]
        for a,b in ((0,1),(2,3)):
            m = (out[a]+out[b])/2; h = np.maximum((out[b]-out[a])/2,self.step); out[a],out[b] = m-h,m+h
        return out

    def grid(self, low, high):
        low,high = np.asarray(low,float),np.asarray(high,float)
        h = max(1.,(np.prod(high-low)/CELLS)**(1/3))
        return Volume(low,high,h)

    def planes(self, names, p, which=(0,1)):
        """The height of the upper and lower edge of a ring, fitted through these edges in all views, each at its depth.
        Both lean and bend alike: y = a*x+b*z+d*z*z+c, returned as (a, b, d, c of each). None if too little is seen."""
        sheet = self.sheet; ids = [sheet.id[n] for n in names]; ends = [[],[]]; ahead = [[],[]]
        for v in sheet.views():
            o = sheet.owner[v]; m = np.isin(o,ids); over = np.r_[False,sheet.hides[v][:,np.array(ids)-1].all(1)]; over[ids] = False
            if not m.any(): continue
            sign = dict(front=1,back=-1,side=-sheet.facing)[v]; deep = solid.depth_map(p,o.shape,sheet,v,sign)
            q = self.columns[v,"+".join(names)]; c = q[:,0].astype(int); a = sheet.across(v,c+.5)
            for j in which:
                y,met,i = q[:,1+3*j:4+3*j].T.astype(int); z = sign*deep[i,c]; ok = (met>=0)&~over[met]&np.isfinite(z)
                if j==1 and self.names("flare") and which==(1,): ok &= met!=0 # A hanging tip, not the foot.
                ends[j] += [(z_,a_,y_) if v=="side" else (a_,z_,y_) for a_,y_,z_ in zip(a[ok],y[ok],z[ok])]; ahead[j] += [v=="front"]*int(ok.sum())
        if not all(ends[j] for j in which): return None
        q = np.array(sum((ends[j] for j in which),[]),float); g = np.repeat(np.arange(len(which)),[len(ends[j]) for j in which])
        A = np.c_[q[:,:2],q[:,1]**2,np.eye(len(which))[g]]; w = np.ones(len(q))
        for _ in range(20): # Each step trusts the points that lie far off less.
            f,*_ = np.linalg.lstsq(A*w[:,None],q[:,2]*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(A@f-q[:,2]),.5))
        # The height of the ring and its lean across are those of the front. The other views tell how it runs in depth.
        k = np.concatenate([ahead[j] for j in which]).astype(bool)
        B = np.c_[A[:,0],A[:,3:]]*k[:,None]; y = (q[:,2]-A[:,1:3]@f[1:3])*k; w = np.ones(len(y)); t = np.r_[f[0],f[3:]]; y = y-B@t; d = 0*t
        for _ in range(20): d,*_ = np.linalg.lstsq(B*w[:,None],y*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(B@d-y),.5))
        t = t+d; f = np.r_[t[0],f[1:3],t[1:]]
        return f

    def foot_at(self, x, z, crown):
        """The height at which this crown ends."""
        f = self.hats[crown]["foot"]; return f[0]*x+f[1]*z+f[2]*z*z+f[3]

    # ---- the room of a part, and where its surface ends

    def layers_over(self, name, view):
        """For every pixel in which this part is hidden: how much room the parts drawn over it need there."""
        if (name,view) not in self.over_:
            sheet = self.sheet; o = sheet.owner[view]; need = np.zeros(len(sheet.names)+1); me = sheet.id[name]-1
            for i,n in enumerate(sheet.names):
                if n==name or not sheet.hides[view][i,me]: continue
                inner = set(inside(n,sheet.names,self.roles)); between = {self.role(k)["layer"]:k for k in inner if name in inside(k,sheet.names,self.roles)}
                need[i+1] = self.gap_of(n)+sum(self.gap_of(k) for k in between.values()) if name in inner else 0.
            self.over_[name,view] = need[o]
        return self.over_[name,view]

    def no_slits(self, free):
        """What is no wider than a drawn line, between the part and an opening of it, proves no gap. A gap would go through the whole depth."""
        k = max(1,round(self.line/2)); m = np.pad(free>0,2*k,mode="edge"); return np.maximum(free,solid.signed(nd.binary_closing(m,iterations=k)[2*k:-2*k,2*k:-2*k]))

    def limit(self, name, v):
        """The room a part has: inside of what the front and the side view show of it, and inside of what lies over it, less
        the thickness of that. The shape is made in that room. An opening is room: the part runs behind it."""
        sheet = self.sheet; gaps = self.openings(name) if self.role(name).get("open") or self.role(name)["shape"]=="closed" else {}; room = np.ones_like(v.v); X,Y,Z = v.line(0),v.line(1),v.line(2)
        for view in ("front","side"):
            s = self.sideways(name) if view=="side" else name
            if s is None or view not in sheet.owner or not sheet.seen(view,s): continue
            side = view=="side"; q = Z if side else X; y,a = np.meshgrid(Y,q,indexing="ij"); p = np.stack([0*a,y,a] if side else [a,y,0*a],-1)
            free = sheet.field(view,s)-self.layers_over(s,view)
            if view in gaps: free = self.no_slits(np.maximum(free,gaps[view]))
            far = sheet.look(free,view,p)+(sheet.stray() if side else 0.)
            t = np.clip(.5+far/(2*v.h),0,1).astype(np.float32); room = np.minimum(room,t[:,:,None] if side else t[:,None,:])
        return room

    def strip(self, own, look, least):
        """Half the thickness of what is drawn, for every column of a volume. It ends evenly at the outline, not at the corners of the pixels."""
        _,(j,i) = nd.distance_transform_edt(~own,return_indices=True); return np.minimum(np.maximum(look(solid.swell(own)[j,i]),least),4*look(solid.evened(own,self.line)))

    def reach(self, name, v):
        """Every drawn pixel of the part has the part behind it. What the sections miss, such as a thin tip, goes on at the depth of the nearest place, as thick as it is wide."""
        sheet = self.sheet
        for view in ("front","side"):
            s = self.sideways(name) if view=="side" else name
            if s is None or not sheet.seen(view,s): continue
            axis = 2 if view=="side" else 1; full = v.v>=.5; there = full.any(axis); X = v.line(2 if view=="side" else 0); y,a = np.meshgrid(v.line(1),X,indexing="ij")
            own = sheet.owner[view]==sheet.id[s]; look = lambda t: sheet.look(t,view,np.stack([0*a,y,a] if view=="side" else [a,y,0*a],-1))
            miss = (look(own.astype(float))>=.5)&~there
            if not miss.any() or not there.any(): continue
            D = v.line(0 if view=="side" else 2); first,last = full.argmax(axis),full.shape[axis]-1-np.flip(full,axis).argmax(axis); mid = (D[first]+D[last])/2
            if view=="side" and name.endswith(("_R","_L")) is False: mid = np.where(there,mid,0.)
            _,(j,i) = nd.distance_transform_edt(~there,return_indices=True); mid = mid[j,i]; half = self.strip(own,look,v.h); half = np.where(there,np.minimum(half,(D[last]-D[first])/2),half) # Where there is something already it gets no thicker.
            shape = half[:,:,None]-abs(D[None,None]-mid[:,:,None]) if view=="side" else half[:,None]-abs(D[None,:,None]-mid[:,None])
            v.fill(shape)

    def far_half(self, view, name):
        """Where a view shows the inside of the other half of a part, as measured. Signed distance, positive in it. None if it shows none."""
        m = self.half.get((view,name)); return solid.signed(m) if m is not None and m.any() else None

    def edges(self, name, p, n):
        """How far every place of the shape lies inside of the surface of the part. It ends where the view it faces shows that it ends: at a hem, or at an opening."""
        sheet = self.sheet; out = np.full(len(p),np.inf); shape = self.role(name)["shape"]; limb = shape=="tube" and sheet.seen("front",name)
        # All views look level. The cut end of a cloth looks up or down: it belongs to the front or to the back half.
        cut = abs(n[:,1])>np.sqrt(.5); half = None
        if shape in ("wrap","tube"):
            # Whether a place lies on the front or on the back half, whichever way it faces.
            row = np.round(p[:,1]).astype(int); row -= row.min(); lo,hi = np.full(row.max()+1,np.inf),np.full(row.max()+1,-np.inf); np.minimum.at(lo,row,p[:,2]); np.maximum.at(hi,row,p[:,2])
            half = p[:,2]-(lo+hi)[row]/2
        top = cut&(n[:,1]<0) if half is not None else np.zeros(len(p),bool) # On a shoulder the cloth looks up. Its outline against the paper is no end of it.
        n = np.where(cut[:,None],np.c_[0*n[:,:2],np.where(p[:,2]>=np.median(p[:,2]),1.,-1.)],unit(n*[1,0,1]))
        for view in sheet.views():
            s = self.sideways(name) if view=="side" else name
            # An arm that is held out ends higher in the front view than in the side view.
            if s is None or not sheet.seen(view,s) or limb and view=="side": continue
            k = 0 if view=="side" else 2; ahead = abs(n[:,k]) if view=="side" else n[:,k]*(1 if view=="front" else -1)
            if view=="side" and shape!="strand": ahead = np.where(cut,1.,ahead) # The side view tells how far down each half goes. Strands have no common hem.
            loose = (0. if view=="front" else sheet.stray())+.5
            field = sheet.field(view,s); other = self.far_half(view,s) if view!="side" and shape=="wrap" else None
            if other is not None: field = np.minimum(field,-other)
            out = np.where((ahead>np.sqrt(.5))&~top,np.minimum(out,sheet.look(field,view,p)+loose),out)
            if half is None: continue
            # Cloth that faces sideways, in a fold or along an arm, still ends where the front or the back shows that another part begins.
            # The paper beside a part is only its outline: there counts the part that is nearest.
            o = sheet.owner[view]; near = o[tuple(nd.distance_transform_edt(o==0,return_distances=False,return_indices=True))]
            rest = sheet.allowed(view,s)|(o==0)&(near==sheet.id[s])
            if other is not None: rest &= other<=0
            mine = top&(ahead>np.sqrt(.5))|(view!="side")&(ahead<=np.sqrt(.5))&(half>=0 if view=="front" else half<0)
            out = np.where(mine,np.minimum(out,sheet.look(solid.signed(rest),view,p)+loose),out)
        return np.minimum(out,self.gap)

    def openings(self, name):
        """Per view, where a part that may be open shows what lies inside it. Signed distance in pixels, positive in the opening."""
        sheet = self.sheet; out = {}; inner = [n for n in sheet.names if n in self.within(name) or self.role(n).get("skin") or n=="face"]
        for v in sheet.views():
            s = self.sideways(name) if v=="side" else name
            if s is None or not sheet.seen(v,s): continue
            # What sits on the things inside, such as a buckle on a belt, shows in the opening as they do.
            sits = [n for n in sheet.names if n not in inner and self.role(n)["shape"]=="attached" and sheet.hides[v][sheet.id[s]-1,sheet.id[n]-1]]
            own = sheet.owner[v]==sheet.id[s]; seen = np.isin(sheet.owner[v],[sheet.id[n] for n in inner+sits if self.role(n)["layer"]<self.role(name)["layer"] or self.role(n).get("skin")])
            r = np.flatnonzero(own.any(1)); seen[:r[0]] = False
            if self.role(name)["shape"]!="closed": seen[r[-1]+1:] = False # The foot of a closed shape goes on behind the head, below its last drawn row.
            # A drawn line lies between two parts. What is thinner than that is no opening.
            seen = nd.binary_opening(seen,iterations=max(1,round(self.line/2)))
            if seen.any(): out[v] = nd.gaussian_filter(nd.distance_transform_edt(seen)-nd.distance_transform_edt(~seen),1.)
        return out

    def layered(self, name):
        """Sections through the measured edges, around everything the part covers. Returns the volume and where its surface ends."""
        top,low,seen = self.rows(name); ys = np.arange(top,low+1); hold = self.within(name); pad = self.gap_of(name)
        x0,x1,z0,z1 = self.sections(name,ys,hold,False)
        m = 6+pad; lo,hi = np.array([x0.min(),top,z0.min()]),np.array([x1.max(),low,z1.max()])
        beyond = 4; v = self.grid(lo-m,hi+m)
        oval(v,np.r_[ys[0]-beyond,ys,ys[-1]+beyond],*(np.r_[q[0],q,q[-1]] for q in (x0,x1,z0,z1)))
        held = self.around(name,v,hold,pad,(top-beyond,low+beyond))
        Y = v.line(1); v.v[(Y<top-beyond)|(Y>low+beyond)] = 0; held = np.minimum(held,v.v)
        # Whatever the views leave open, the part goes around what it holds. Nothing can come out of it.
        v.v = np.maximum(np.minimum(v.v,self.limit(name,v)),held)
        self.reach(name,v)
        cut = lambda p: np.minimum(p[:,1]-top+.5,low+1.5-p[:,1])
        self.solids[name] = v
        return v,cut

    def around(self, name, v, hold, pad, rows=None):
        """The shape also goes around what it holds. That may push it out where it already is, not make it sprout a limb of its own."""
        keep = v.v; v.v = np.zeros_like(keep)
        for s in hold.values(): v.add(s,pad)
        if rows and "torso" in self.role(name)["covers"]:
            # The ends of the shoulders lie under the cloth of the trunk, also where the arm itself does not.
            for n in ("body_upper_arm_R","body_upper_arm_L"):
                if n in self.solids and n not in hold: v.add(self.solids[n],pad)
        # A tube holds nothing but its own limb, so it goes around all of it between its ends.
        if rows and self.role(name)["shape"]!="tube": v.v = np.where((nd.distance_transform_edt(keep<.5)*v.h if keep.any() else np.inf)<4*pad,v.v,0)
        held = v.v; v.v = np.maximum(held,keep); return held

    def paint(self, name, p, n, only=None):
        return solid.paint(self.sheet,name,p,n,self.line,only,self.sideways(name))

    def finish(self, name, v, cut, soft=1., **note):
        """From the volume to the surface: up to the ends of the part, and up to its edges in the views."""
        m = mesh.wrap(v,soft)
        if cut is not None: m = mesh.ends(m,np.minimum(cut(m["p"]),self.edges(name,m["p"],m["n"])))
        if not len(m["f"]): raise ValueError(name+": nothing is left between its measured ends")
        self.make(name,m,lambda p,n:self.paint(name,p,n),**note)

    def lying_on(self, solid_, ys):
        """The sides of a solid at every height: left, right, back and front."""
        full = solid_.v>.5; Y,Z,X = solid_.line(1),solid_.line(2),solid_.line(0); some = np.flatnonzero(full.any((1,2))); out = []
        for q,axis in ((X,1),(Z,2)):
            m = full[some].any(axis); out += [np.interp(ys,Y[some],q[m.argmax(1)]),np.interp(ys,Y[some],q[m.shape[1]-1-m[:,::-1].argmax(1)])]
        return out

    def free(self, name, ys, cx, cz):
        """How far from its axis a part can be at most, to the left, right, back and front: as far as the views show it or something that lies over it."""
        out = []
        for view,c in (("front",cx),("side",cz)):
            s = self.sideways(name) if view=="side" else name; lo,hi = np.full(len(ys),np.inf),np.full(len(ys),np.inf)
            if s is not None and view in self.sheet.owner and self.sheet.seen(view,s):
                # In every row the stretch its own pixels lie in. What lies over it needs its own thickness there.
                i = ys.astype(int); lab = nd.label(self.sheet.allowed(view,s),[[0,0,0],[1,1,1],[0,0,0]])[0][i]; mine = np.where(self.sheet.owner[view][i]==self.sheet.id[s],lab,0)
                # Where something hides all of a row, it is the stretch around the axis: the part stays inside of what lies over it there too.
                at = np.clip(np.floor(self.sheet.place(view,np.stack([0*c,ys,c] if view=="side" else [c,ys,0*c],1))[0]).astype(int),0,lab.shape[1]-1); hid = ~(mine>0).any(1); mine[hid,at[hid]] = lab[hid,at[hid]]; m = (lab>0)&np.stack([np.isin(q,k[k>0]) for q,k in zip(lab,mine)])
                some = m.any(1); first,last = m.argmax(1),m.shape[1]-1-m[:,::-1].argmax(1); need = self.layers_over(s,view)[i]; row = np.arange(len(i)); a,b = self.sheet.across(view,first+need[row,first]),self.sheet.across(view,last+1-need[row,last])
                lo[some],hi[some] = (c-np.minimum(a,b))[some],(np.maximum(a,b)-c)[some]
            out += [np.maximum(q,0) for q in (lo,hi)]
        up = 2*int(np.ceil(self.gap_of(name)))+1; return [nd.maximum_filter1d(q,up,mode="nearest") for q in out]

    def around_axis(self, name):
        """Goes around its axis: what it holds, how wide and deep it is at every height, and the lines it begins and ends at settle it. See form.py."""
        sheet = self.sheet; top,low,_ = self.rows(name); ys = np.arange(top,low+1.); hold = self.within(name); pad = self.gap_of(name); shape = self.role(name)["shape"]
        if shape=="band": host = self.host(name); hold = {host:self.solids[host]} # It lies on the one thing it is wound around, as thick as cloth.
        x0,x1,z0,z1 = self.lying_on(hold[host],ys) if shape=="band" else self.sections(name,ys.astype(int),hold,shape=="wrap"); cx,cz,hx,hz = (x0+x1)/2,(z0+z1)/2,(x1-x0)/2,(z1-z0)/2; count = int(np.ceil(2*np.pi*max(hx.max(),hz.max())/self.step))
        if shape=="band" and host in self.forms: cx,cz = (np.interp(ys,self.forms[host]["ys"],self.forms[host][k]) for k in ("cx","cz"))
        r = form.section(hx,hz,count); most = form.frame(*self.free(name,ys,cx,cz),count)
        if shape=="band": r = 0*r # As wide as what it lies on, and no wider.
        for v in hold.values():
            i,j,k = np.nonzero(v.v>.5); inner = form.first_out(v,ys,cx,cz,count) if shape=="band" else form.holding(np.stack([v.line(0)[k],v.line(1)[i],v.line(2)[j]],1),ys,cx,cz,count); w = 2*int(np.ceil(v.h))+1; up = w+2*int(np.ceil(pad))
            inner = nd.maximum_filter(inner,(up,w),mode=("nearest","wrap")); r = np.maximum(r,np.minimum(np.where(inner>0,inner+pad,0),np.inf if shape=="band" else most))
        r = nd.gaussian_filter(r,self.line,mode=("nearest","wrap"))
        line = {v:{k:(np.array(q["x"]),form.settled(*np.clip(q[k],top-1,low+1),self.line,j)) for j,k in enumerate(("begin","end"))} for v,q in self.lines[name].items()}
        shown = next(line[v] for v in ("front","back","side") if v in line); both = {k:{v:line.get(v,shown)[k] for v in ("front","back")} for k in ("begin","end")}
        f = self.forms[name] = dict(ys=ys,cx=cx,cz=cz,radius=r,half=hx,blur=2*self.line+1,**both)
        if shape=="band":
            # It lies between the ends of what it is wound around, and before a plate that grows from there.
            lo,hi = form.extent(self.parts[host]["p"],ys,cx,cz,count); grown = [n for n in self.names("flare") if n in self.parts and self.role(n).get("host")==base(host)]; self.notes.setdefault(name,{})["between"] = [host,*grown]
            for n in grown:
                q = self.parts[n]["p"]; q = q[np.hypot(q[:,0]-np.interp(q[:,1],ys,cx),q[:,2]-np.interp(q[:,1],ys,cz))<=r.max(0)[form.toward(q,ys,cx,cz,count)]+self.step]; a,b = form.extent(q,ys,cx,cz,count)
                lo,hi = (lo,np.minimum(hi,a)) if np.median(a+b)>top+low else (np.maximum(lo,b),hi)
            f["within"] = lo,hi
        m = form.around(f)
        lo,hi = np.array([x0.min(),top,z0.min()]),np.array([x1.max(),low,z1.max()]); v = self.grid(lo-6-pad,hi+6+pad); v.fill(form.depth(f,v)); self.solids[name] = v
        # Every view draws the hem at its own height. A color is read at the same share of the way down to it.
        def look(view, p):
            u = p[:,2] if view=="side" else p[:,0]; return top+(p[:,1]-top)*(np.interp(u,*line[view]["end"])-top)/np.maximum(form.line_at(f,"end",p)-top,1.) if view in line else p[:,1]
        self.make(name,m,lambda p,n: solid.paint(sheet,name,p,n,self.line,None,self.sideways(name),look))

    # ---- the head

    def figure_row(self, view, ys, at):
        """From where to where the figure reaches in a view, row by row, around the given places."""
        o = self.sheet.owner[view]>0; lo,hi = np.full(len(ys),np.nan),np.full(len(ys),np.nan)
        x,y = self.sheet.place(view,np.stack([at,ys,0*ys] if view!="side" else [0*ys,ys,at],1)); col,row = np.floor(x).astype(int),np.floor(y).astype(int)
        for i,(r,c) in enumerate(zip(row,col)):
            if not (0<=r<len(o) and 0<=c<o.shape[1]) or not o[r,c]: continue
            off = np.flatnonzero(~o[r]); a = off[off<c].max()+1 if (off<c).any() else 0; b = off[off>c].min() if (off>c).any() else o.shape[1]
            lo[i],hi[i] = sorted(self.sheet.across(view,np.array([a,b],float)))
        return lo,hi

    def centre_line(self, ys, usual):
        """The middle of the face at every height: through the measured eyes, nose, mouth and chin. A turned head has a leaning one."""
        q = []; f = self.features; at = lambda k: f[k]["at"] if f.get(k) else None; o = self.sheet.axes["front"]["origin"]
        if at("eye_right") and at("eye_left"): q.append(np.mean([at("eye_right"),at("eye_left")],0)-[o,0])
        q += [np.array(at(k))-[o,0] for k in ("nose","mouth") if at(k)]
        q.append(np.array(self.chin_tip)-[o,0])
        q = np.array([*q,[usual[0],ys[0]]]); self.notes.setdefault("face",{})["middle"] = "measured at "+str(len(q)-1)+" places, estimated at the top"; return straight(q[:,1],q[:,0],ys)

    def head(self):
        sheet = self.sheet; limb = self.shapes["head"]["own"][0]
        a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float)
        t = np.asarray(limb["t"]); Y = a[1]+t*(b[1]-a[1])
        cx,cz = a[0]+np.asarray(limb["cu"]),a[2]+np.asarray(limb["cv"])
        w,d = np.asarray(limb["w"]),np.asarray(limb["d"])
        top = Y[0]-limb["cap"][0] if "cap" in limb else Y[0]
        chin = self.joints["chin"][1]; front_ = sheet.owner["front"]
        # The skull does not reach out of what is drawn over it.
        col = int(np.clip(sheet.place("front",np.array([cx[0],0,0]))[0],0,front_.shape[1]-1)); above = np.flatnonzero(front_[:,col]>0)
        if len(above): top = max(top,above[0]+(self.gap if front_[above[0],col]!=sheet.id["face"] else 0)); top = min(top,chin-2)
        ys = np.arange(int(np.floor(top)),int(round(chin))+1)
        full = lambda q: np.interp(ys,Y,q)
        X,Z = full(cx),full(cz)
        # The vault of a skull is one even curve. The table has it in a few steps. The square of the width of a round top grows evenly
        # from nothing, so that is what is joined and smoothed. Then the top has no edge where the table ends.
        n = max(1,int(len(ys)/16)); keep_ = Y>top
        def vault(q):
            v = np.interp(ys,np.r_[top,Y[keep_]],np.r_[0,q[keep_]**2]); return np.sqrt(np.clip(nd.gaussian_filter1d(np.r_[-v[4*n:0:-1],v,np.full(4*n,v[-1])],n)[4*n:-4*n],0,None))
        W,D = vault(w),vault(d)
        # Where the drawing shows the outline of the face it replaces the usual one.
        def blend(seen, usual, axis, at_edge=False):
            """From the last row that shows, the skull goes on upward in the proportion that is drawn there. It does not go back to the usual one, or the head of this style would get narrow under its hair."""
            k = np.isfinite(seen)
            if not k.any(): return usual
            i = np.flatnonzero(k); off = np.interp(ys,ys[k],nd.gaussian_filter1d((seen-usual)[k],2,mode="nearest")); n = max(3,len(i)//8); top_ = i[:(len(i)+1)//2] # The upper half of what shows, up to its widest place.
            top_ = i[:1] if at_edge else top_ # The profile has the nose in it. There only the last row that shows tells how the forehead goes on.
            scale = float(np.nanmax((seen-axis)[top_]/np.where(abs((usual-axis)[top_])<1,np.nan,(usual-axis)[top_]))); wide = axis+(usual-axis)*(scale if np.isfinite(scale) and scale>0 else 1.)
            join = np.clip((ys-ys[i[0]])/max(n,1),0,1); return wide*(1-join)+(usual+off)*join
        # A face has two like halves. Where hair hides one edge, the other tells how wide it is there, and the skin
        # that still shows on the hidden side is the least it can be.
        (l,l_least),(g_,g_least) = (edge(sheet,("front",),"face",ys,k,True) for k in (0,1)); C = self.centre_line(ys,X)
        # Below the ears the hair can also hang behind the face, and then the border to it is the outline of the cheek and the jaw. Strands
        # in front of the face do not leave the same width on both sides of its middle, an outline does. So a row counts the more the more
        # alike its two sides are, against how exact an outline is.
        eyes = [y for q in self.marks.values() for _,y in q.get("eye",[])]; ears_ = [np.nonzero(sheet.owner[v]==sheet.id[n])[0].max()+1 for n in sheet.names if base(n)=="ear" for v in ("side","front") if v in sheet.owner and sheet.seen(v,n)][:1]; a_,b_ = C-np.where(np.isfinite(l),l,l_least),np.where(np.isfinite(g_),g_,g_least)-C
        mid_ = float(np.mean(eyes)) if eyes else float(ys[0]+chin)/2; from_ = ears_[0] if ears_ else (mid_+chin)/2; alike = np.nan_to_num(np.exp(-((a_-b_)/(self.line+1))**2))*np.clip((ys-from_)/self.line+2,0,1)
        if alike.any():
            # Hair hides the cheek, but the jaw that shows below it is the lower part of the same curve. That runs on up to the eyes, where a
            # face is widest: one oval through the measured rows, as pointed or as full as they are.
            u_ = np.clip((ys-mid_)/(chin-mid_),0,1); w_ = np.nan_to_num((a_+b_)/2); best = None
            for p_ in np.arange(1,4,1/16):
                f_ = (1-u_**p_)**(1/p_); size_ = float((alike*f_*w_).sum()/max((alike*f_*f_).sum(),1e-9)); miss = float((alike*(f_*size_-w_)**2).sum()); best = min(best,(miss,p_,size_)) if best else (miss,p_,size_)
            _,p_,size_ = best; hid = ys>=mid_; cheek = size_*(1-u_**p_)**(1/p_) # What shows of the skin is the least it can be.
            l,g_ = np.where(hid&~np.isfinite(l),C-np.fmax(cheek,a_),l),np.where(hid&~np.isfinite(g_),C+np.fmax(cheek,b_),g_)
            self.notes.setdefault("face",{})["cheek"] = f"estimated: the measured curve of the jaw goes on to the eyes, {size_:.0f} px on each side there"
        left,right = C-l,g_-C; left,right = np.where(np.isfinite(left),left,right),np.where(np.isfinite(right),right,left)
        x0,x1 = blend(C-left,X-W,X),blend(C+right,X+W,X)
        lo,hi = self.figure_row("front",ys,C); x0 = np.where(np.isfinite(l),x0,np.fmax(x0,np.minimum(lo+self.gap,C))); x1 = np.where(np.isfinite(g_),x1,np.fmin(x1,np.maximum(hi-self.gap,C)))
        x0,x1 = np.fmin(x0,np.where(np.isfinite(l),np.nan,l_least)),np.fmax(x1,np.where(np.isfinite(g_),np.nan,g_least))
        half = np.maximum((x1-x0)/2,.5); X = (x0+x1)/2
        if eyes:
            # From the eyes to the chin the outline is one curve that bends outward only. Where hair hides it, what shows of the skin is the least it can be.
            i = int(np.clip(np.searchsorted(ys,np.mean(eyes)),0,len(ys)-3)); hull = []
            for q in zip(ys[i:].astype(float),half[i:]):
                while len(hull)>1 and (hull[-1][1]-hull[-2][1])*(q[0]-hull[-2][0])<=(q[1]-hull[-2][1])*(hull[-1][0]-hull[-2][0]): hull.pop()
                hull.append(q)
            n = (chin-np.mean(eyes))/16; even = half.copy(); even[i:] = np.interp(ys[i:],*np.array(hull).T); keep = np.clip((ys[-1]-ys)/(4*n),0,1)*np.clip((ys-ys[0])/(4*n),0,1); half = np.maximum(even*(1-keep)+nd.gaussian_filter1d(even,n,mode="nearest")*keep,.5); X = nd.gaussian_filter1d(X,2*n,mode="nearest")
        grown = np.where(W>1,half/np.maximum(W,1),1.)
        seen,least = edge(sheet,("side",),"face",ys,1,True)
        first = np.flatnonzero(np.isfinite(seen)); first = first[0] if len(first) else 0; style = float(np.median(grown[first:first+max(3,len(ys)//8)])) # How much wider than usual this head is where it shows. It is as much deeper behind.
        front,back = blend(seen,Z+D,Z,True),Z-D*style
        if "side" in sheet.owner:
            lo,hi = self.figure_row("side",ys,Z); front = np.where(np.isfinite(seen),front,np.fmin(front,np.maximum(hi-self.gap,Z))); back = np.fmax(back,np.minimum(lo+self.gap,Z))
        # Hair hides the forehead, but the skin that shows beside it is a lower bound for how far it comes forward.
        front = np.fmax(front,np.where(np.isfinite(seen),np.nan,least))
        # First the plain face, then the nose on it. The nose is lower than the way from the eyes to the chin, so an opening of that
        # length takes it away, and what is left is one smooth line from the forehead to the chin.
        eye = [y for q in self.marks.values() for _,y in q.get("eye",[])]; high = chin-np.mean(eye) if eye else len(ys)/2
        rough = np.minimum(front,nd.grey_opening(front,max(3,int(high)))); lips = self.features.get("mouth"); lips = float(lips["box"][1]) if lips else chin-high/3
        # What stands out furthest between the eyes and the mouth is the tip of the nose. The nose begins at the deepest place between it and the brows, the bridge,
        # and ends right below its tip. From the bridge to the lips the plain face runs straight. Everywhere else the drawn profile is the face itself.
        between = (ys>chin-high)&(ys<lips); at_ = int(np.argmax(np.where(between,front-rough,-np.inf))); tip_y = float(ys[at_]); foot_ = tip_y+max(lips-tip_y,2.)/3
        brow_ = [y for q in self.brows.values() for _,y in q or []]; up = np.flatnonzero((ys>=(np.mean(brow_) if brow_ else chin-high))&(ys<=tip_y)); root = float(ys[up[np.argmin(front[up])]]) if len(up) else tip_y; line_ = nd.gaussian_filter1d(front,self.line,mode="nearest"); g_ = lambda y: float(np.interp(y,ys,line_))
        low_lip = max(lips,foot_,root+1); nose = (ys>root)&(ys<low_lip); plain = np.where(nose,np.interp(ys,[root,low_lip],[g_(root),g_(low_lip)]),line_); plain = nd.gaussian_filter1d(plain,self.line,mode="nearest"); end = np.clip((ys[-1]-ys)/max(high/8,1),0,1); plain = plain+(front-plain)*(1-end) # The tip of the chin is measured, not smoothed.
        bump = np.where(nose,np.maximum(front-plain,0),0)
        bump[:at_+1] = np.minimum.accumulate(bump[:at_+1][::-1])[::-1] # From its bridge the nose rises to its tip once, without a hump.
        # The line of the profile runs from the tip of the nose down to the lips, but the nose ends right below its tip. Between it and the mouth lies the plain face.
        bump = bump*np.where(ys<=tip_y,1.,np.clip((foot_-ys)/max(foot_-tip_y,1.),0,1)); high_ = bump.max(); bump = nd.gaussian_filter1d(bump,self.line,mode="nearest"); bump = bump*high_/max(float(bump.max()),1e-6) # The tip stays as far out as it was measured.
        wide = np.maximum(bump,self.line) # Low and narrow at the bridge, wider toward its tip: at every height about as wide as it stands out.
        # The line where the face turns into the side of the head: in front of the ear, down to the corner of the jaw, forward to the
        # chin. Every section is widest there. Behind it the jaw ends below the ear, then runs forward along its lower edge.
        ear = [n for n in sheet.names if base(n)=="ear" and sheet.seen("side",n)] if "side" in sheet.owner else []
        if ear: r_,c_ = np.nonzero(sheet.owner["side"]==sheet.id[ear[0]]); z_ = sheet.across("side",c_+.5); lobe,ear_z,ear_front = float(r_.max()+1),float(z_.mean()),float(z_.max())
        else: lobe,ear_z,ear_front = float(self.joints["skull"][1]),float(np.interp(self.joints["skull"][1],ys,Z)),float(np.interp(self.joints["skull"][1],ys,Z)); self.notes.setdefault("face",{})["jaw"] = "estimated below the axis of the skull, as no view shows the ear"
        lobe = min(lobe,chin-4); mouth = self.features.get("mouth"); corner = float(np.clip(mouth["at"][1] if mouth else (lobe+chin)/2,lobe+1,chin-2)) # The corner of the jaw lies at the height of the mouth.
        tip = float(plain[-1])-float(np.interp(chin-(chin-corner)/4,ys,half)) # The chin is about as deep as it is wide.
        turn = np.interp(ys,[ys[0],lobe,corner,chin],[ear_front,ear_front,ear_front,(float(plain[-1])+tip)/2]); jaw = np.interp(ys,[lobe,corner,chin],[ear_z,ear_z,tip])
        low_ = ys>lobe; fade = np.clip((ys-(lobe-(chin-lobe)/2))/((chin-lobe)/2),0,1); back = np.where(low_,jaw,back*(1-fade)+np.minimum(ear_z,np.maximum(back,ear_z if low_.any() else back))*fade)
        # What the side view shows of the jaw is not cut away, also where hair hides how far it goes on behind.
        drawn,least_ = edge(sheet,("side",),"face",ys,0,True); back = np.where(low_,np.fmin(back,np.where(np.isfinite(drawn),drawn,least_)),back); back = np.where(low_&np.isfinite(drawn)&(ys>corner),drawn,back)
        back = nd.gaussian_filter1d(back,self.line,mode="nearest"); turn = nd.gaussian_filter1d(turn,(chin-lobe)/4,mode="nearest"); turn = np.clip(turn,back+(plain-back)/4,plain-(plain-back)/4)
        soft = max((chin-corner)/4,1.); under = np.sqrt(np.clip(1-np.clip((ys-(chin-soft))/soft,0,1)**2,0,1)); back = turn+(back-turn)*under # The chin is round from below too. Its front is measured.
        self.notes.setdefault("face",{}).update(jaw_corner=[round(ear_z,1),round(corner,1)],wider_than_usual=round(style,2))
        power = self.roundness(ys,X,half,plain,turn)
        hollow = self.sockets(ys,X,half,plain,turn,power)
        if hollow:
            from scipy.interpolate import PchipInterpolator
            bend_ = PchipInterpolator(*hollow[:2]); a_,b_ = hollow[2]; deep_ = np.clip(1-np.maximum(np.maximum(a_-ys,ys-b_),0)/((b_-a_)/2),0,1); deep_ = deep_*deep_*(3-2*deep_) # It runs out over half the height of the eye.
        # The last row of skin is not yet the tip: the two sides of the outline still run toward each other there, and they go on as they do until they meet.
        run = max(int(high)//16,2); tipped = min(half[-1]/max(float((-np.diff(half[-1-run:])).max()),.5),self.line+1)
        v = self.grid([x0.min()-6,ys[0]-4,back.min()-6],[x1.max()+6,ys[-1]+tipped+4,front.max()+8])
        gx,gz = v.line(0),v.line(2)
        for i,y in enumerate(v.line(1)):
            close = 1-max(y-ys[-1],0)/tipped
            if y<ys[0] or close<=0: continue
            g = lambda q: float(np.interp(y,ys,q))
            u = (gx-g(X))/max(g(half)*close,.5); c = g(turn); fore,rear = max((g(plain)-c)*close,.5),max((c-g(back))*close,.5); s = np.where(gz>c,(gz-c)/fore,(gz-c)/rear)[:,None]; pw = np.where(s>0,g(power),2.)
            ahead = g(bump)*np.exp(-((gx-g(C))/g(wide))**2) # The nose stands on the middle line of the face, wherever hair leaves its two edges.
            s = np.where(s>0,(gz[:,None]-c)/np.maximum(fore+ahead,.5)[None],s)
            u = abs(u); side_ = u
            if hollow and g(deep_)>0: side_ = np.where(u<1,u+g(deep_)*(bend_(np.minimum(u,1))-u),u)
            r = (np.where(s>0,side_[None],u[None])**pw+abs(s)**pw)**(1/pw)
            v.v[i] = np.clip(.5+(1-r)*min(g(half),fore,rear)/(2*v.h),0,1)
        self.solids["face"] = v; own = sheet.owner["front"]==sheet.id["face"]
        # A dark spot that touches the line around the skin and is no eye, brow, nose or mouth is the tip of a strand over it.
        tone = sheet.image["front"].mean(-1); lies = np.r_[False,sheet.hides["front"][:,sheet.id["face"]-1]][sheet.owner["front"]]&nd.binary_dilation(own,iterations=int(np.ceil(self.line))+1); pale = float(self.skin.mean()); dark = own&(tone<(pale+(float(np.median(tone[lies])) if lies.any() else float(tone[own].min())))/2); lab,k_ = nd.label(dark,np.ones((3,3))); inside_ = nd.distance_transform_edt(own); stray = np.zeros(own.shape,bool); boxes = [q["box"] for q in self.features.values() if q] # Nearer to the color of what lies over the face than to skin.
        for i in range(1,k_+1):
            m = lab==i; yy,xx = np.nonzero(m)
            if inside_[m].min()<=self.line+1 and not any(a_<=xx.max()+1 and xx.min()<=c_ and b_<=yy.max()+1 and yy.min()<=d_ for a_,b_,c_,d_ in boxes): stray |= m
        stray = nd.binary_dilation(stray,iterations=max(1,round(self.line)))&own
        # A brow is a line of the face. It has the color it is drawn with on the skin, and goes on under the hair that lies over it.
        brow = np.zeros(own.shape,bool)
        for q in self.brows.values():
            for x_,y_ in q or []: brow[y_,x_] = True
        far_ = nd.distance_transform_edt(~brow) if brow.any() else np.full(own.shape,np.inf); bare_ = brow&own; hue_ = np.median(sheet.image["front"][bare_ if bare_.any() else brow],0) if brow.any() else self.skin; line_ = np.clip(self.line/2+1-far_,0,1)
        # What is skin and nothing else gives the even color with its blush. It goes on under the hair and closes every place where hair lay on it: the less of it shows around a place, the nearer it is to the usual color.
        # Beside the hair thin lines are its lines and its shade, not the face's. Eyes, brows and mouth stay as they are drawn.
        kept = np.zeros(own.shape,bool)
        for a_,b_,c_,d_ in boxes: kept[max(int(b_),0):int(d_)+1,max(int(a_),0):int(c_)+1] = True
        plain_ = own&~kept&~stray&~dark&(line_==0)&(inside_>self.line+1); s_ = 2*self.line; g_ = lambda q: nd.gaussian_filter(q.astype(float),s_); even = np.stack([g_(np.where(plain_,sheet.image["front"][...,c],self.skin[c])) for c in range(3)],-1)
        beside = stray|own&~kept&~dark&(inside_<=self.line+1) # As far as the line around the skin reaches. What is drawn further in belongs to the face.
        def color(p, n):
            # Eyes, brows and mouth are drawn for the front view. The side view may only color what the front cannot see.
            rgb = solid.paint(sheet,"face",p,n,self.line,("front",)); x,y = sheet.place("front",p); at = [y-.5,x-.5]
            # Under the hair the face has the color of skin. The drawn colors end where the face does, with its shades fading out.
            shows = nd.map_coordinates(nd.gaussian_filter(own.astype(float),2*self.line),at,order=1)
            t = np.clip(n[:,2:]/.3,0,1)*np.clip((shows-.25)/.5,0,1)[:,None]; base_ = np.stack([nd.map_coordinates(even[...,c],at,order=1,mode="nearest") for c in range(3)],-1); f_ = np.clip(n[:,2:]/.3,0,1); base_ = base_*f_+self.skin*(1-f_); rgb = rgb*t+base_*(1-t)
            k = nd.map_coordinates(nd.gaussian_filter(own.astype(float),1.),at,order=1)*np.clip((n[:,2]-.3)/.3,0,1)
            pic = np.stack([nd.map_coordinates(sheet.image["front"][...,c],at,order=1,mode="nearest") for c in range(3)],-1)
            k *= np.clip((nd.map_coordinates(nd.distance_transform_edt(own),at,order=1)-self.line-1)/1.5,0,1) # The line around the face is no color of its skin.
            hair = nd.map_coordinates(beside.astype(float),at,order=1)[:,None]; rgb = rgb*(1-k[:,None])+pic*k[:,None]; rgb = rgb*(1-hair)+base_*hair
            b_ = (nd.map_coordinates(line_,at,order=1)*np.clip((n[:,2]-.3)/.3,0,1))[:,None]; return rgb*(1-b_)+hue_*b_
        # The eyes and the mouth are the smallest things on the figure, so the face has places twice as close.
        self.make("face",mesh.wrap(v,1.5),color,fine=1/2,curve=dict(rows=[int(ys[0]),int(ys[-1])],power=np.round(power,2).tolist()))
        self.face = dict(ys=ys,X=X,half=half,front=plain,back=back,turn=turn)

    def sockets(self, ys, X, half, front, mid, power):
        """The eyes lie in hollows. Both ends of an eye and of its iris are seen from in front and from the side, so they are places of the face.
        Returns the share of the half width at each of them, the share at which a face without hollows is as deep, and the rows of the eyes."""
        a,b = (self.marks.get(v,{}).get("span",[]) for v in ("front","side"))
        if not a or not b: return None
        q = b[0]; y = float(np.mean([e["y"] for e in a])); g = lambda t: float(np.interp(y,ys,t)); p = g(power); got = []
        for k in ("eye","iris"):
            if q[k] is None or any(e[k] is None for e in a): continue
            # Toward the nose is in front, toward the temple is behind.
            near = [sorted(abs(x-g(X)) for x in e[k]) for e in a]; got += [(float(np.mean([n[i] for n in near]))/g(half),(q[k][1-i]-g(mid))/(g(front)-g(mid))) for i in (0,1)]
        got = sorted((u,(1-s**p)**(1/p)) for u,s in got if 0<u<1 and 0<s<1); keep = []
        for u,w in got: # Going outward the face only falls back.
            if not keep or u>keep[-1][0]+1e-3 and w>keep[-1][1]+1e-3: keep.append((u,w))
        if len(keep)<2: return None
        u,w = np.array([(0,0),*keep,(1,1)],float).T; self.notes.setdefault("face",{})["sockets"] = f"measured at {len(keep)} places of the eye"
        return u,w,[float(np.mean([e["rows"][i] for e in a])) for i in (0,1)]

    def roundness(self, ys, X, half, front, mid):
        """How flat the face is, height by height: what both views show, an eye or the corner of the mouth, lies on one curve only."""
        a,b = (self.marks.get(v,{}) for v in ("front","side")); pairs = [(x,y,max(b["eye"],key=lambda e:e[0])[0]) for x,y in a.get("eye",[])] if a.get("eye") and b.get("eye") else []
        mouth = self.features.get("mouth"); o = self.sheet.axes["front"]["origin"]
        if mouth:
            l,t,r,low = mouth["box"]; y = mouth["at"][1]; near = [q for q in b.get("marks",[]) if q["rows"][0]<low and q["rows"][1]>t] # The mark at the height of the mouth.
            if near: q = max(near,key=lambda q:q["z"][1]); pairs += [(x-o,y,q["z"][0]) for x in (l,r)]
        got = {}
        for x,y,z in pairs:
            g = lambda t: float(np.interp(y,ys,t)); u = abs(x-g(X))/g(half); s = (z-g(mid))/(g(front)-g(mid))
            if not (0<u<1 and 0<s<1): continue
            f = lambda p: u**p+s**p-1
            if f(2.)<=0: got.setdefault(round(y),[]).append(2.); continue # Rounder than an oval no head is.
            lo,hi = 2.,2.
            while f(hi)>0 and hi<len(ys): hi *= 2
            for _ in range(40):
                m = (lo+hi)/2; lo,hi = (m,hi) if f(m)>0 else (lo,m)
            got.setdefault(round(y),[]).append(lo)
        if not got: self.notes.setdefault("face",{})["curvature"] = "estimated: an oval"; return np.full(len(ys),2.)
        k = np.array(sorted(got),float); self.notes.setdefault("face",{})["curvature"] = f"measured at {len(k)} heights"
        return np.interp(ys,k,[np.mean(got[int(i)]) for i in k])

    def bulge(self, view, mask, mid, half, margin=2.):
        """The volume behind an outline of one view. mid and half: depth of its middle and half its thickness, for every pixel."""
        sheet = self.sheet; y,x = np.nonzero(mask); a = np.sort(sheet.across(view,np.array([x.min(),x.max()+1.]))); d = [(mid-half)[mask].min(),(mid+half)[mask].max()]
        lo,hi = ([d[0],y.min(),a[0]],[d[1],y.max()+1,a[1]]) if view=="side" else ([a[0],y.min(),d[0]],[a[1],y.max()+1,d[1]])
        size = np.subtract(hi,lo)+2*margin; v = Volume(np.subtract(lo,margin),np.add(hi,margin),max(self.step/2,(np.prod(size)/CELLS)**(1/3))); self.behind(v,view,mask,mid,half); return v

    def behind(self, v, view, mask, mid, half):
        """Fill a volume behind an outline."""
        side = view=="side"; q,D = v.line(2 if side else 0),v.line(0 if side else 2); y,a = np.meshgrid(v.line(1),q,indexing="ij"); p = np.stack([0*a,y,a] if side else [a,y,0*a],-1)
        _,(j,i) = nd.distance_transform_edt(~mask,return_indices=True); look = lambda t: self.sheet.look(t[j,i],view,p)
        far = self.sheet.look(solid.evened(mask,self.line),view,p)
        h,m = np.minimum(look(half),4*far),look(mid) # The outline is that of the view, the thickness ends there within a quarter of itself.
        rows = np.flatnonzero((h>-v.h).any(1))
        if len(rows):
            r = slice(rows[0],rows[-1]+1); part = Volume.__new__(Volume); part.h = v.h; part.v = v.v[r]
            part.fill(h[r][:,:,None]-abs(D[None,None]-m[r][:,:,None]) if side else h[r][:,None]-abs(D[None,:,None]-m[r][:,None]))

    def ear(self, name):
        s = self.sideways(name); sheet = self.sheet
        if s is None: return self.front_ear(name)
        mask = big(sheet.owner["side"]==sheet.id[s]); y,x = np.nonzero(mask); z = sheet.across("side",np.arange(mask.shape[1])+.5); own = np.sort(z[np.unique(x)])
        sign = -1 if name.endswith("_R") else 1; front = sheet.owner["front"]==sheet.id[name]; col = sheet.across("front",np.nonzero(front)[1]+.5)
        thick = max(np.ptp(col)+1 if len(col) else 0,2*self.line)/2; half = thick*np.tanh(solid.swell(mask)/thick)
        # Its front edge sits on the placed face. How far its back edge stands out is seen from the front.
        face = solid.depth_map(self.parts["face"]["p"],mask.shape,sheet,"side",sign); bed = face[mask&np.isfinite(face)]
        if not len(bed): bed = np.array([(sign*self.parts["face"]["p"][:,0]).max()]); self.notes.setdefault(name,{})["root"] = "estimated: the widest place of the head"
        # The head gets narrower toward the jaw, and the ear leans with it: one straight line along the side of the head, height by height.
        near = [(i,np.nanmax(np.where(mask[i],face[i],np.nan))) for i in np.unique(y) if np.isfinite(face[i][mask[i]]).any()]; rows_ = np.arange(len(mask))
        root = straight(*np.array(near or [(y.mean(),np.median(bed))],float).T,rows_)
        out_ = max(0.,float(np.median([(sign*col[np.nonzero(front)[0]==i]).max()+.5-root[i] for i in np.unique(np.nonzero(front)[0])]))-half.max()) if len(col) else 0.
        k = np.clip((own[-1]-z)/max(np.ptp(own),1),0,1); mid = sign*(root[:,None]+out_*k)
        self.make(name,mesh.wrap(self.bulge("side",mask,mid,half)),lambda p,n: solid.paint(sheet,s,p,n,self.line,("side",)))

    def front_ear(self, name):
        """Place and outline are those of the front view. No view shows how deep it lies, so it sits in the middle of the side of the head."""
        sheet = self.sheet
        if not sheet.seen("front",name): return
        m = sheet.owner["front"]==sheet.id[name]; y = np.nonzero(m)[0].mean(); f = self.face; z = float(np.interp(y,f["ys"],(f["front"]+f["back"])/2))
        self.make(name,mesh.wrap(self.bulge("front",m,np.full(m.shape,z),solid.swell(m))),lambda p,n: solid.paint(sheet,name,p,n,self.line,("front",)),depth="estimated: the middle of the side of the head")

    def hidden_ears(self):
        """An ear that no view shows is there too: as anatomy has it, from the height of the eyes to the foot of the nose, on the
        side of the head above the corner of the jaw. The heights are those measured in this drawing."""
        f,g = self.face,self.features; eye = [y for q in self.marks.values() for _,y in q.get("eye",[])]; chin = f["ys"][-1]
        top = float(np.mean(eye)) if eye else float(np.mean(f["ys"])); low = g["nose"]["box"][3] if g.get("nose") else (top+chin)/2
        tall = max((low-top)/2,2*self.step); y = (top+low)/2; at = lambda k: float(np.interp(y,f["ys"],f[k])); z = (at("front")+at("back"))/2; pts = self.parts["face"]["p"]
        for s,sign in (("_R",-1),("_L",1)):
            if any(self.shown(n) for n in self.sheet.names if base(n)=="ear" and n.endswith(s)): continue
            other = next((q for n,q in self.parts.items() if n.split(".")[0]=="ear"+twin("x"+s)[1:]),None)
            if other is not None: # The one that was measured, on the other side.
                self.parts["body_ear"+s] = {**other,**mesh.turned(dict(p=other["p"]*[-1,1,1],n=-other["n"]*[-1,1,1],f=other["f"]))}; self.notes["body_ear"+s] = dict(shape="estimated: the mirror image of the other ear"); continue
            near = pts[(abs(pts[:,1]-y)<tall)&(abs(pts[:,2]-z)<tall/2)]
            if not len(near): continue
            side = float((near[:,0]*sign).max()); size = np.array([self.line,tall,tall/2]); mid = np.array([sign*side,y,z])
            v = Volume(mid-size-2,mid+size+2,self.step/2); Y,Z,X = np.meshgrid(v.line(1),v.line(2),v.line(0),indexing="ij"); r = np.sqrt(sum(((q-c)/k)**2 for q,c,k in zip((X,Y,Z),mid,size)))
            v.fill((1-r)*size.min()); self.make("body_ear"+s,mesh.wrap(v),lambda p,n: np.tile(self.skin,(len(p),1)),shape="estimated from the eyes, the nose and the side of the head")

    # ---- hands

    def hand(self, name):
        """The side view shows the back of the hand with its fingers, the front view its thickness and the thumb."""
        sheet = self.sheet; s = self.sideways(name)
        if not sheet.seen("front",name) or s is None: return self.one_view_hand(name,s)
        flat = big(sheet.owner["side"]==sheet.id[s]); edgewise = big(sheet.owner["front"]==sheet.id[name])
        fy = np.flatnonzero(edgewise.any(1)); sy = np.flatnonzero(flat.any(1)); thumb = 1 if name.endswith("_R") else -1; mid,thick = [],[]
        for y in fy:
            q = pieces_of(edgewise[y]); q = q[0] if thumb>0 else q[-1] # The thumb points toward the body, the fingers hang on the outside.
            c = sheet.across("front",np.array([q[0],q[-1]+1.])); mid.append(c.mean()); thick.append(abs(c[1]-c[0])/2)
        mid,thick = np.array(mid),np.array(thick)
        # The fingers tell how thick the hand is where the thumb makes the row wider.
        cap = np.median(thick[-len(thick)//2:]); outer = mid-thumb*thick; thick = np.minimum(thick,cap); mid = outer+thumb*thick
        soft = lambda q: nd.gaussian_filter1d(q,self.line,mode="nearest"); rows = np.arange(len(flat)); turn = lambda y: sy[0]+(y-fy[0])/max(np.ptp(fy),1)*np.ptp(sy)
        # The rows of the side view at the heights of the front view.
        src = np.rint(turn(rows)).astype(int); ok = (rows>=fy[0])&(rows<=fy[-1]); here = lambda t: np.where(ok[:,None],t[np.clip(src,0,len(flat)-1)],False)
        shape = here(flat); line = self.strands.get(("side",s)); own = shape&~here(line) if line is not None else shape # A finger ends at the line drawn beside it.
        t = np.interp(rows,fy,soft(thick))[:,None]; half = t*np.tanh(solid.swell(own)/t); half = np.maximum(half,nd.gaussian_filter(half,self.line/2)); m = np.tile(np.interp(rows,fy,soft(mid))[:,None],(1,shape.shape[1]))
        cols = sheet.across("front",np.arange(edgewise.shape[1])+.5)[None]; rest = edgewise&((cols-m[:,:1])*thumb>t); rest = nd.binary_opening(rest) # What stands out past the palm.
        v = self.bulge("side",shape,m,half,margin=2.+np.ptp(cols[0][edgewise.any(0)])); near = None
        if rest.any():
            near = nd.binary_dilation(big(rest),iterations=2)&edgewise; palm = np.nonzero(shape[:(fy[0]+fy[-1])//2])[1]; z = float(np.quantile(sheet.across("side",palm+.5),.75)) # In front of the middle of the palm.
            self.behind(v,"front",near,np.full(near.shape,z),solid.swell(near))
        self.wrist(name,v)
        def color(p, n):
            look = p.copy(); look[:,1] = turn(p[:,1]-.5)+.5; rgb = solid.paint(sheet,s,look,n,self.line,("side",))
            t = np.clip((abs(n[:,:1])-.3)/.4,0,1); return rgb*t+self.skin*(1-t) # The lines between the fingers are drawn on their back only.
        self.make(name,mesh.wrap(v),color)

    def wrist(self, name, v):
        """Under a cuff the hand is no thicker than the wrist it comes from. From the edge of the cuff on it grows to its own thickness."""
        sheet = self.sheet; arm = self.parts.get("body_forearm"+name[-2:]); over = [i+1 for i in np.flatnonzero(sheet.hides["front"][:,sheet.id[name]-1])]
        m = np.isin(sheet.owner["front"],over)&nd.binary_dilation(sheet.owner["front"]==sheet.id[name],iterations=max(1,int(np.ptp(np.flatnonzero((sheet.owner["front"]==sheet.id[name]).any(1)))/2)))
        if arm is None or not m.any(): return
        p = arm["p"]; own = self.sheet.owner["front"]==sheet.id[name]; y,x = np.nonzero(own); hand = np.array([sheet.across("front",x+.5).mean(),y.mean()]); end = p[np.argsort(np.linalg.norm(p[:,:2]-hand,axis=1))[:max(len(p)//8,16)],2]
        a,b = float(end.min()),float(end.max()); X,Y,Z = v.line(0),v.line(1),v.line(2); yy,xx = np.meshgrid(Y,X,indexing="ij"); out = np.maximum(-sheet.look(solid.signed(m),"front",np.stack([xx,yy,0*xx],-1)),0)
        room = np.minimum(b+out[:,None]-Z[None,:,None],Z[None,:,None]-a+out[:,None]); v.v = np.minimum(v.v,np.clip(.5+room/(2*v.h),0,1).astype(np.float32))

    def one_view_hand(self, name, s):
        """Only one view shows this hand. Its outline is that of the view, and the other direction comes from the hand of the body."""
        sheet = self.sheet; v = next(v for v in ("front","back","side") if (s if v=="side" else name) and sheet.seen(v,s if v=="side" else name)); own = s if v=="side" else name
        l = self.shapes[name]["own"][0]; axis = 0 if v=="side" else 2; thick = float(np.max(l["w" if axis==0 else "d"])); centre = (l["a"][axis]+l["b"][axis])/2
        m = sheet.owner[v]==sheet.id[own]; half = thick*np.tanh(solid.swell(m)/thick)
        self.make(name,mesh.wrap(self.bulge(v,m,np.full(m.shape,float(centre)),half)),lambda p,n: solid.paint(sheet,own,p,n,self.line,(v,)),thickness="estimated from the hand of the body")

    def held(self, name):
        """A separate thing in a hand of the figure. It lies as deep as the hand it is drawn nearest to, and is as thick as it is wide."""
        sheet = self.sheet; v = max((v for v in sheet.views() if sheet.seen(v,name)),key=lambda v:(sheet.owner[v]==sheet.id[name]).sum())
        m = sheet.owner[v]==sheet.id[name]; y,x = np.nonzero(m); axis = 0 if v=="side" else 2; near = {}
        for s in ("_R","_L"):
            q = self.parts.get("hand"+s,self.parts.get("body_hand"+s))["p"]; px,py = sheet.place(v,q)
            near[s] = (float(np.hypot(x-np.median(px),y-np.median(py)).min()),float(np.median(q[:,axis])))
        s = min(near,key=lambda k:near[k][0]); half = solid.swell(m)
        self.make(name,mesh.wrap(self.bulge(v,m,np.full(m.shape,near[s][1]),half)),lambda p,n: solid.paint(sheet,name,p,n,self.line,(v,)),hand="the nearest in the "+v+" view"); self.parts[name]["bone"] = "hand"+s

    # ---- closed shapes and the plates that grow from them

    def under_of(self, name):
        """The part of the body that a shape sits on: the face on the head, or else the limb or the trunk nearest to its middle row."""
        r = self.role(name)
        if r["on"]=="head": return self.solids["face"]
        top,low,_ = self.rows(name); s = name[-2:] if name[-2:] in ("_R","_L") else ""; stems = dict(arm=("upper_arm","forearm"),leg=("thigh","shin","foot"),torso=("torso","hips","neck")).get(r["on"],("torso",))
        q = [self.solids[n] for n in self.solids if n.startswith("body_") and any(n=="body_"+k+e for k in stems for e in (s,"_R","_L",""))]
        return min(q,key=lambda v:abs(np.mean(v.line(1)[[0,-1]])-(top+low)/2)) if q else self.solids["face"]

    def strips(self, view, names, ys):
        """The strips of a shape and its bands in a view: (first row, last row, one side, other side), the sides given for all rows. An edge that something hides goes on as it was last seen."""
        sheet = self.sheet; o = sheet.owner[view]; ids = [sheet.id[n] for n in names]; over = np.r_[False,sheet.hides[view][:,np.array(ids)-1].all(1)]; over[ids] = False; band = np.isin(o,ids[1:]); out = []; wide = o.shape[1]
        # Where it meets another part below it does not end, and what lies in the middle of it lies on it. It goes on there, down to its last row.
        m = np.isin(o,ids); rows_ = np.flatnonzero(m.any(1)); y0 = rows_[0]; cols = np.flatnonzero(m.any(0)); last = len(m)-1-m[::-1][:,cols].argmax(0)
        for c,r in zip(cols,last): m[r+1:int(ys[-1])+1,c] |= o[min(r+1,len(o)-1),c]>0
        m = nd.binary_fill_holes(m)
        rows_ = np.flatnonzero(m.any(1))
        for a,l,r in branch.strips(m[y0:rows_[-1]+1]):
            y = y0+a+np.arange(len(l)); q = []
            for e,inside_,beyond in ((l,np.floor(l),np.floor(l)-1),(r,np.ceil(r)-1,np.ceil(r))):
                known = ~over[o[y,np.clip(beyond,0,wide-1).astype(int)]]; known |= not known.any(); under = band[y,np.clip(inside_,0,wide-1).astype(int)]
                e = e+np.where(under,self.gap,0)*(1 if inside_ is not None and beyond[0]<inside_[0] else -1) # Under a band the shape ends just below the surface of the band.
                q.append(smooth(np.interp(ys,y[known],sheet.across(view,e)[known]),1.))
            q = np.array(q); out.append((int(y[0]),int(y[-1]),q.min(0),q.max(0)))
        return out

    def closed(self, name):
        """A closed round shape, one section per row. A tip that hangs beside it is a piece of its own in both views."""
        sheet = self.sheet; hold = self.within(name)
        top,low,_ = self.rows(name); bands = bands_of(self.sheet.names,self.roles,name)
        for n in bands: low = max(low,self.rows(n)[1])
        ys = np.arange(top,low+1); whole = [name,*bands]; got = {v:self.strips(v,whole,ys) for v in sheet.views() if any(sheet.seen(v,n) for n in whole)}
        # Across, the front view goes first and then the back view. Without a side view it is as deep as it is wide, and the other way round.
        wide = next((got[v] for v in ("front","back") if v in got),None); deep = got.get("side"); f = self.under_of(name); c = [0.,self.middle] if self.role(name)["on"]=="head" else [float(np.mean(f.line(k)[[0,-1]])) for k in (0,2)]
        as_ = lambda q,c: [(a,b,c-(r-l)/2,c+(r-l)/2) for a,b,l,r in q]
        if wide is None: wide = as_(deep,c[0]); self.notes.setdefault(name,{})["edge"] = "estimated from the other direction"
        if deep is None: deep = as_(wide,c[1]); self.notes.setdefault(name,{})["edge"] = "estimated from the other direction"
        both = [(*wide[a],*deep[b]) for a,b in branch.pairs(wide,deep)]
        lo = [min(q[2].min() for q in both),top,min(q[6].min() for q in both)]; hi = [max(q[3].max() for q in both),low,max(q[7].max() for q in both)]
        v = self.grid(np.array(lo)-8,np.array(hi)+8); trunk = None
        both = sorted(both,key=lambda q:-q[1]); q = both[0]; self.forms[name] = dict(ys=ys.astype(float),cx=(q[2]+q[3])/2,cz=(q[6]+q[7])/2) # The one that goes down furthest is the trunk. What is wound around the shape has the same axis.
        for a,b,x0,x1,a_,b_,z0,z1 in both:
            oval(v,ys[(ys>=min(a,a_))&(ys<=max(b,b_))],*(q[(ys>=min(a,a_))&(ys<=max(b,b_))] for q in (x0,x1,z0,z1))); trunk = v.v.copy() if trunk is None else trunk
        crown = self.role(name)["on"]=="head"
        if not crown:
            # Nothing comes out of it below: it is closed all around, and what lies under it only holds it.

            v.v = np.minimum(v.v,self.limit(name,v)); self.hats[name] = dict(foot=np.array([0.,0.,0.,float(low)])); self.hats[name].update(self.ring_of((trunk>.5).any(0),v)); self.solids[name] = v; self.reach(name,v); self.finish(name,v,None); return
        # The head comes out of it below. Its foot is slanted: measured along the lower edge of the shape and its band.
        line = self.planes(whole,mesh.wrap(v)["p"],(1,))
        if line is None: line = np.array([0.,0.,0.,float(low)]); self.notes.setdefault(name,{})["foot"] = "estimated: level, at its last drawn row"
        line = self.behind_rim(name,line,v.line(2)[np.flatnonzero((trunk>.5).any((0,2)))])
        self.hats[name] = dict(foot=line)
        Yg,Zg,Xg = v.line(1)[:,None,None],v.line(2)[None,:,None],v.line(0)[None,None]
        shell = v.v; v.v = np.zeros_like(shell)
        for s in {**hold,**{n:q for n,q in self.solids.items() if n=="face" and crown}}.values(): v.add(s,self.gap_of(name))
        near = nd.distance_transform_edt(shell<.5)*v.h; v.v = np.minimum(np.maximum(shell,np.where(near<4*self.gap,v.v,0)),self.limit(name,v))
        # Where the shape itself, without its tip, ends there, a plate starts.
        cut = ((trunk>.5)&(abs(self.foot_at(Xg,Zg,name)-Yg)<=2*v.h)).any(0)
        if not cut.any(): cut = (trunk>.5).any(0); self.notes.setdefault(name,{})["ring"] = "estimated from its widest place"
        self.hats[name].update(self.ring_of(cut,v))
        self.solids[name] = v
        self.reach(name,v); self.finish(name,v,lambda p: self.foot_at(p[:,0],p[:,2],name)-p[:,1])


    def behind_rim(self, name, line, deep):
        """A plate that rises toward the viewer hides the foot it grows from. In front the foot is then at least as low as the plate is seen
        to go on, down to what comes out from under it. The back of the foot keeps its height."""
        ends = self.rims.get(name,[])
        if not ends: return line
        a,b = float(deep[-1]),float(deep[0]); at = lambda z: line[1]*z+line[2]*z*z+line[3]; u_,w_ = np.array(ends).T; short = max(float(np.polyfit(u_,w_,min(2,len(np.unique(u_))-1))[-1])-at(a),0.) # One curve through all these places, read at the middle.
        self.notes.setdefault(name,{})["foot"] = f"measured where the head comes out from under its plate, {short:.0f} px below the foot that shows at the side"
        return np.array([line[0],line[1]+short/(a-b),line[2],line[3]-short*b/(a-b)])

    def ring_of(self, cut, v):
        """The line around a level section of a solid: 720 places, one for every half degree, and its middle."""
        lab,k = nd.label(cut)
        zz,xx = np.nonzero(lab==1+np.argmax(np.bincount(lab.ravel())[1:])); xx,zz = v.line(0)[xx],v.line(2)[zz]
        cx,cz = (xx.min()+xx.max())/2,(zz.min()+zz.max())/2; wx,wz = max(np.ptp(xx)/2,1),max(np.ptp(zz)/2,1)
        h = np.linspace(-np.pi,np.pi,721)[:-1]; turn = np.arctan2((zz-cz)/wz,(xx-cx)/wx); far = np.hypot((zz-cz)/wz,(xx-cx)/wx)
        reach = np.zeros(72); np.maximum.at(reach,np.clip(((turn+np.pi)/(2*np.pi)*72).astype(int),0,71),far)
        reach = np.interp(h,-np.pi+(np.arange(72)+.5)*2*np.pi/72,nd.gaussian_filter1d(reach,1,mode="wrap"),period=2*np.pi)
        return dict(ring=np.stack([cx+wx*reach*np.cos(h),0*h,cz+wz*reach*np.sin(h)],-1),mid=np.array([cx,0,cz]))

    def root_of(self, name):
        """The line a flaring plate grows from: the foot of the closed shape, or else the section of what it lies on at the plate's upper end."""
        host = self.host(name)
        if host in self.hats: return host
        v = self.solids[host]; y = np.clip(self.rows(name)[0],v.line(1)[0],v.line(1)[-1]); i = int(np.argmin(abs(v.line(1)-y))); full = (v.v>=.5).any((1,2))
        if not full[i]: i = int(np.flatnonzero(full)[np.argmin(abs(np.flatnonzero(full)-i))])
        self.hats[name] = dict(foot=np.array([0.,0.,0.,float(v.line(1)[i])]),**self.ring_of(v.v[i]>=.5,v)); self.notes.setdefault(name,{})["root"] = "estimated from the section of "+host
        return name

    def flare(self, name):
        sheet = self.sheet; me = sheet.id[name]; root = self.root_of(name); foot = self.hats[root]; seen = {}; ends = {}
        joint = [sheet.id[n] for n in sheet.names if base(n)==base(root) or self.role(n).get("host")==base(root) and n!=name]
        for v in sheet.views():
            if not sheet.seen(v,name): continue
            o = sheet.owner[v]; m = o==me; cols = np.flatnonzero(m.any(0)); u = sheet.across(v,cols+.5); ends[v] = (float(u.min())-.5,float(u.max())+.5)
            first,last = m[:,cols].argmax(0),len(m)-1-m[::-1][:,cols].argmax(0)
            # A line where it meets what it grows from is no rim.
            above,below = o[np.clip(first-1,0,len(o)-1),cols],o[np.clip(last+1,0,len(o)-1),cols]
            other = (below>0)&~np.isin(below,joint); k = np.rint(u-u.min()).astype(int); seen[v] = u.min()+np.arange(k.max()+1),np.array([(a,b,kind) for kind,y,ok in ((rim.UPPER,first,above==0),(rim.LOWER,last+1,below==0),(rim.REACH,last+1,other),(rim.CLEAR,last+1,other)) for a,b in zip(k[ok],y[ok])],float).reshape(-1,3)
        mine = sheet.owner["side"]==me if "side" in ends else None; across = next((ends[v] for v in ("front","back") if v in ends),None)
        if across is None: across = tuple(foot["mid"][0]+np.array([-.5,.5])*np.ptp(ends["side"]))
        zb,zf = ends.get("side",tuple(foot["mid"][2]+np.array([-.5,.5])*np.ptp(across)))
        if mine is None: self.notes.setdefault(name,{})["depth"] = "estimated from its width in front"
        root_ = foot["ring"].copy(); root_[:,1] = self.foot_at(root_[:,0],root_[:,2],root)
        plan,bend = rim.solve(seen,(across[0]+across[1])/2,np.ptp(across)/2,zf,zb,root_,foot["mid"],sheet.facing); turn_ = np.linspace(0,2*np.pi,4*int(np.ceil(np.ptp(across))))[:-1]; x_,z_ = rim.place(turn_,plan); outer = np.c_[x_,rim.waves(turn_)@bend,z_]
        k = np.linspace(*across,len(turn_)); lines_ = outer[:len(turn_)//2],outer[len(turn_)//2:]; t_ = np.minimum(*(np.interp(k,*(q[np.argsort(q[:,0])][:,:2].T)) for q in lines_)) # Its outline in front.
        # The upper outline of the plate in the side view, for its bend.
        top_line = [(float(sheet.across("side",c+.5)),float(np.flatnonzero(mine[:,c])[0])) for c in np.flatnonzero(mine.any(0))] if mine is not None else [(zb,np.inf),(zf,np.inf)]
        # Two places to a splat along the rim, so that the widest plate is as closed as a small one.
        round_ = np.linalg.norm(np.diff(np.r_[outer,outer[:1]],axis=0),axis=1).sum(); h = np.linspace(-np.pi,np.pi,int(np.ceil(2*round_/self.step))+1)[:-1]
        mid = foot["mid"]; at = np.linspace(-np.pi,np.pi,len(foot["ring"])+1)[:-1]; ring = np.stack([np.interp(h,at,foot["ring"][:,i],period=2*np.pi) for i in range(3)],-1); ring[:,1] = self.foot_at(ring[:,0],ring[:,2],root)
        ang = np.arctan2((outer[:,2]-mid[2])/(zf-zb),(outer[:,0]-mid[0])/np.ptp(k)); o = np.argsort(ang)
        edge_ = np.stack([nd.gaussian_filter1d(np.interp(h,ang[o],outer[o,i],period=2*np.pi),4*self.line/self.step,mode="wrap") for i in range(3)],-1)
        wide = np.linalg.norm(edge_-ring,axis=1).max(); s = np.linspace(-self.gap/wide,1,int(2*wide))[:,None,None]
        g = ring+(edge_-ring)*s
        # The side view shows how the plate bulges between its root and its rim. That holds in the plane of that view and fades to the sides.
        q = np.array(sorted(top_line)); share = np.clip(abs(np.sin(h)),0,1)[None]**2; t = s[...,0]
        up = np.interp(g[...,2],q[:,0],smooth(q[:,1],self.line) if mine is not None else q[:,1])-g[...,1]; up = np.where((g[...,2]>zb)&(g[...,2]<zf),np.minimum(up,0),0); up = np.minimum(np.maximum(up,np.interp(g[...,0],k,t_)-g[...,1]),0) # Never above its outline in front.
        clear = np.clip(t/max(self.gap/wide,1e-6)/4,0,1)*np.clip((1-t)*wide/self.gap/4,0,1) # The two ends keep their measured places.
        g[...,1] += nd.gaussian_filter(up*share*clear,(self.line,2*self.line/self.step),mode=("nearest","wrap"))
        # Two sides, half the thickness of the cloth from the middle, that meet in the rim.
        n = mesh.net(g,True)["n"].reshape(g.shape); n = np.where(n[...,1:2]>0,-n,n); t = self.gap_of(name)/2; thick = t*np.sqrt(np.clip(1-np.clip((s*wide-wide+t)/t,0,1)**2,0,1))
        m = mesh.net(np.concatenate([g+n*thick,(g-n*thick)[::-1]]),True); up_ = (m["n"].reshape(-1,*g.shape[1:])[:len(g)]*n).sum()>0
        self.make(name,mesh.tidy(m if up_ else mesh.turned(m)),lambda p,n:self.paint(name,p,n)) # Its edge was measured in the views, so nothing goes on past it.


    # ---- strands

    def strand(self, name):
        """Strands that go around the head: a cover of the scalp, and on it one round strand for every stretch between two
        drawn lines, in every view. Their crests run through the measured outline."""
        sheet = self.sheet; whole,cut = self.layered(name); shell = mesh.wrap(whole,1.)["p"]; found = []
        for view in sheet.views():
            s = self.sideways(name) if view=="side" else name
            if s is None or not sheet.seen(view,s): continue
            own = sheet.owner[view]==sheet.id[s]; line = self.strands.get((view,s)); half = solid.swell(own&~line if line is not None else own); found.append((view,own,half))
        # As deep as half a usual strand below the crests lies the cover that they all rest on.
        t = float(np.median(np.concatenate([h[(h>0)&(h>=nd.maximum_filter(h,3))] for _,_,h in found])))
        inner = (nd.distance_transform_edt(np.pad(whole.v>=.5,1))[1:-1,1:-1,1:-1]-.5)*whole.h; v = Volume.__new__(Volume); v.low,v.h = whole.low,whole.h
        v.v = np.minimum(np.clip(.5+(inner-t)/(2*v.h),0,1),whole.v).astype(np.float32)
        scalp = Volume.__new__(Volume); scalp.low,scalp.h,scalp.v = whole.low,whole.h,np.zeros_like(v.v)
        for n,q in {**self.within(name),"face":self.solids["face"]}.items(): scalp.add(q,self.gap_of(name))
        v.v = np.maximum(v.v,np.minimum(scalp.v,whole.v)) # The head stays covered.
        for view,own,half in found:
            for sign in ((1,-1) if view=="side" else (1 if view=="front" else -1,)):
                deep = solid.depth_map(shell,own.shape,sheet,view,sign); have = np.isfinite(deep)
                if not (have&own).any(): continue
                _,(j,i) = nd.distance_transform_edt(~have,return_indices=True); crest = nd.gaussian_filter(np.where(have,deep,0)[j,i],self.line); half_ = np.maximum(half,self.step/2)
                self.behind(v,view,own,sign*(crest-half_),half_)
        v.v = np.minimum(v.v,self.limit(name,v)); self.reach(name,v); self.solids[name] = v; self.behind_skin(name,v); self.before_face(name,v)
        self.finish(name,v,cut,.5,strand=round(2*t,1))

    # ---- what lies on others

    def before_face(self, name, v):
        """A pixel of hair in the front view shows hair of the front half, not the inside of the hair behind the head. Where the side view shows
        skin at the depth of the strands above and below, the strand lies as far forward as the side view leaves room for it."""
        sheet = self.sheet
        if not sheet.seen("front",name): return
        X,Y,Z = v.line(0),v.line(1),v.line(2); face = self.parts["face"]["p"][:,2]; ahead = Z>(face.min()+face.max())/2; y,a = np.meshgrid(Y,X,indexing="ij")
        own = sheet.owner["front"]==sheet.id[name]; look = lambda t: sheet.look(t,"front",np.stack([a,y,0*a],-1))
        last = lambda m: m.shape[1]-1-m[:,::-1].argmax(1)
        full = (v.v>=.5)&ahead[None,:,None]; there = full.any(1); miss = (look(own.astype(float))>=.5)&~there
        if not miss.any() or not there.any(): return
        _,(j,i) = nd.distance_transform_edt(~there,return_indices=True); crest = Z[last(full)][j,i]
        room = Volume.__new__(Volume); room.low,room.h,room.v = v.low,v.h,self.limit(name,v).astype(np.float32); self.behind_skin(name,room)
        free = (room.v>=.5)&ahead[None,:,None]&(Z[None,:,None]<=crest[:,None]); ok = miss&free.any(1); front = Z[last(free)]
        half = np.where(free.any(1),self.strip(own,look,v.h),-v.h); add = Volume.__new__(Volume); add.low,add.h,add.v = v.low,v.h,np.zeros_like(v.v)
        add.fill(half[:,None]-abs(Z[None,:,None]-(front-half)[:,None])); v.v = np.maximum(v.v,np.minimum(add.v,room.v))
        self.notes.setdefault(name,{})["front_strands_moved_back"] = round(float(ok.sum()/max(1,(look(own.astype(float))>=.5).sum())),3)

    def behind_skin(self, name, v):
        """Where a view shows skin, nothing of the hair lies between it and the viewer. The hair there is the one behind the head."""
        sheet = self.sheet; X,Y,Z = v.line(0),v.line(1),v.line(2); face = self.parts["face"]["p"]; mid = [(face[:,k].min()+face[:,k].max())/2 for k in (0,2)]
        skin = [sheet.id[n] for n in sheet.names if n=="face" or self.role(n)["shape"] in ("ear","neck")]
        for view in ("front","side"):
            if view not in sheet.owner: continue
            m = np.isin(sheet.owner[view],skin)
            if not m.any(): continue
            side = view=="side"; q = Z if side else X; y,a = np.meshgrid(Y,q,indexing="ij"); far = sheet.look(solid.evened(m,self.line),view,np.stack([0*a,y,a] if side else [a,y,0*a],-1))-(sheet.stray() if side else 0.)
            free = np.clip(.5-far/(2*v.h),0,1).astype(np.float32); ahead = (-sheet.facing*(X-mid[0]) if side else Z-mid[1]); back = np.clip(.5-ahead/(2*v.h),0,1).astype(np.float32)
            v.v = np.minimum(v.v,np.maximum(free[:,:,None],back[None,None]) if side else np.maximum(free[:,None],back[None,:,None]))

    def outermost(self, view, chosen=None):
        """The nearest point of all built parts at every pixel of a view, and which part it belongs to."""
        o = self.sheet.owner[view]; k = 0 if view=="side" else 2; sign = dict(front=1,back=-1,side=-self.sheet.facing)[view]
        deep,who = np.full(o.shape,-np.inf),np.zeros(o.shape,int)
        names = list(self.parts); size = max(1,int(np.ceil(self.step)))
        for i,n in enumerate(names):
            if chosen and not chosen(n): continue
            d = solid.depth_map(self.parts[n]["p"],o.shape,self.sheet,view,sign); m = d>deep; deep[m] = d[m]; who[m] = i+1
        return deep*sign,who,names

    def attached(self, name):
        """Plates, and strands that do not go around the head, such as cords. Each drawn piece is made once, from the view that shows most of it."""
        if name in self.fixed: return
        self.fixed.add(name); sheet = self.sheet; found = []; round_ = self.role(name)["shape"]=="strand"; other_ = twin(name) if name[-2:] in ("_R","_L") else None
        if other_ in sheet.names and "side" in sheet.owner and sheet.seen("side",other_) and not sheet.seen("side",name): self.attached(other_) # What the side view shows of the near limb comes first. The far one has its mirror image.
        used = [dict(q,views={"side"}) for q in self.mirrored.pop(name,[])]
        for v in sheet.views():
            lab,k = nd.label(sheet.owner[v]==sheet.id[name],np.ones((3,3)))
            for j in range(1,k+1): m = lab==j; y = np.flatnonzero(m.any(1)); found.append((int(m.sum()),v,m,y[0],y[-1]+1))
        count = 0
        for _,v,m,a,b in sorted(found,key=lambda q:-q[0]):
            # The same piece appears at the same height in another view: the one that shares most of its height. Every piece is drawn once in a view. Front and back show the same one only if it lies at the side, where the side view shows it too.
            share = [0. if v in q["views"] or q["views"]|{v}=={"front","back"} else (min(b,q["low"])-max(a,q["top"]))/(max(b,q["low"])-min(a,q["top"])) for q in used]
            if share and max(share)>0:
                q = used[int(np.argmax(share))]; q["views"].add(v)
                if "mirror" in q and q["key"] not in self.parts: self.make_mirrored(q,float(sheet.across(v,np.nonzero(m)[1].mean()+.5)))
                continue
            sign = dict(front=1,back=-1,side=-sheet.facing)[v]; under = lambda k: k.startswith("body_") or k.split(".")[0]!=name and self.role(k)["shape"]!="separate" and (self.role(k)["shape"]!="flare" or self.role(name).get("host")==base(k)) and (v!="side" or self.role(name)["on"]=="arm" or self.role(k)["on"]!="arm") and not sheet.hides[v][sheet.id[k.split(".")[0]]-1,sheet.id[name]-1]
            deep,who,names = self.outermost(v,under); ok = m&np.isfinite(deep)
            if not ok.any(): _,(j_,i_) = nd.distance_transform_edt(~np.isfinite(deep),return_indices=True); deep,who = deep[j_,i_],who[j_,i_]; ok = m # Nothing lies right under it, so it keeps the depth of the nearest thing.
            host = names[int(np.bincount(who[ok])[1:].argmax())]; said_ = [k for k in names if k.split(".")[0] in (self.role(name).get("said_host"),str(self.role(name).get("said_host"))+name[-2:])]; host = said_[0] if said_ and host not in said_ else host; half = solid.swell(m); line = self.strands.get((v,name))
            if round_ and line is not None and (m&~line).any(): half = np.maximum(solid.swell(m&~line),self.step/2)*m
            # The side view shows how thick a piece is and how it leans, height by height.
            z,thick = self.profile(name,m,a,b,"front" if v=="side" else "side")
            if v=="side": z = thick = None # Its own view shows no depth. Where the front shows it, it is turned that way below.
            if not round_: t = max((thick if thick else self.gap_of(name))/2,self.step/2); half = t*np.tanh(half/t)
            elif thick: half = half*max(thick,self.step)/max(2*float(half.max()),self.step) # Round across, but as deep as the side view shows it.
            mid = sign*(self.seat(m,ok&(who==names.index(host)+1),ok,sign*deep,half,None if z is None else sign*z,round_)+half)
            near_ = []
            if v=="side" and "front" in sheet.owner:
                lab_,k_ = nd.label(sheet.owner["front"]==sheet.id[name],np.ones((3,3))); near_ = [q for q in (lab_==i for i in range(1,k_+1)) if min(b,np.nonzero(q)[0].max()+1)>max(a,np.nonzero(q)[0].min())]
            if near_: mid = np.full(m.shape,float(np.median(mid[m]))) # It gets its place below, as a whole.
            count += 1; key = f"{name}.{count}"; used.append(dict(key=key,views={v},top=a,low=b)); self.make(key,mesh.wrap(self.bulge(v,m,mid,half)),lambda p,n: solid.paint(sheet,name,p,n,self.line,(v,)),host=host,view=v,depth="measured" if z is not None else "estimated from what lies under it"); self.parts[key]["host"] = host
            if near_:
                # A piece on a round host faces between the two views. How wide it is in each of them tells which way. It lies where the front view shows it.
                shown = max(near_,key=lambda q:min(b,np.nonzero(q)[0].max()+1)-max(a,np.nonzero(q)[0].min())); r_,c_ = np.nonzero(shown); f_,s_ = float(np.ptp(c_)+1),float(np.ptp(np.nonzero(m)[1])+1); full_ = float(np.hypot(f_,s_)); to = np.array([sign*s_,0,f_])/full_ # Outward.
                front_ = self.outermost("front",lambda k: k==host)[0]; row_ = int(np.median(r_)); there = np.flatnonzero(np.isfinite(front_[row_]))
                if len(there):
                    q = self.parts[key]; mid_ = (q["p"].min(0)+q["p"].max(0))/2; at_ = there[abs(there-np.median(c_)).argmin()]
                    spin = np.array([[to[0]*sign,0,-to[2]*sign],[0,1,0],[to[2]*sign,0,to[0]*sign]]); flat_ = (q["p"]-mid_)*[1,1,full_/s_]; deep_ = np.ptp(q["p"][:,0])/2
                    centre = np.array([float(sheet.across("front",np.median(c_)+.5)),mid_[1],float(front_[row_,at_])]); q["p"] = flat_@spin.T+centre+to*deep_; q["n"] = unit(q["n"]*[1,1,s_/full_])@spin.T
            if v=="side" and self.role(name)["on"] in ("leg","arm") and twin(host) in self.parts and twin(host)!=host:
                # The far limb carries the same one, mirrored.
                other = twin(host); piece = dict(mirror=key,host=host,other=other,key=key+"m",top=a,low=b,drawn=float(sheet.across("front",np.nonzero(shown)[1].mean()+.5)) if near_ else None)
                if twin(name) in sheet.names and twin(name)!=name: self.mirrored.setdefault(twin(name),[]).append(piece)
                else: self.make_mirrored(piece)
        for q in used:
            if "mirror" in q and q["key"] not in self.parts: self.make_mirrored(q) # Neither the front nor the back shows it.

    def make_mirrored(self, piece, at=None):
        """The far limb carries the same one, mirrored. at: where the front or the back shows it across. Without that it lies on its limb as the near one does on the other."""
        q = self.parts[piece["mirror"]]; mine,far = (np.median(self.parts[k]["p"][:,0]) for k in (piece["host"],piece["other"])); x = far-(q["p"][:,0]-mine)
        if at is not None and piece["drawn"] is not None: x = at-(q["p"][:,0]-piece["drawn"])
        self.parts[piece["key"]] = {**q,**mesh.turned(dict(p=np.c_[x,q["p"][:,1:]],n=-q["n"]*[-1,1,1],f=q["f"])),"host":piece["other"]}
        self.notes[piece["key"]] = dict(host=piece["other"],shape="the mirror image of "+piece["mirror"],across="estimated" if at is None else "measured")

    def profile(self, name, m, a, b, view="side"):
        """The same piece in the other view: its middle at every row, and how thick it is. None where that view does not show it."""
        sheet = self.sheet; s = self.sideways(name) if view=="side" else name
        if s is None or view not in sheet.owner or not sheet.seen(view,s): return None,None
        lab,k = nd.label(sheet.owner[view]==sheet.id[s],np.ones((3,3))); best = None
        for i in range(1,k+1):
            y,x = np.nonzero(lab==i); shared = min(y.max()+1,b)-max(y.min(),a)
            if shared>0 and (best is None or shared>best[0]): best = shared,y,sheet.across(view,x+.5)
        if best is None: return None,None
        _,y,z = best; rows = np.unique(y); mid = np.array([z[y==t].mean() for t in rows]); thick = float(np.median([np.ptp(z[y==t])+1 for t in rows]))
        return np.interp(np.arange(len(m)),rows,nd.gaussian_filter1d(mid,self.line,mode="nearest")),thick

    def seat(self, m, on, ok, bed, half, measured, hangs=False):
        """How far toward the viewer the back of a piece lies, for every pixel. It follows what it lies on as closely as its own
        width lets it bend, passes outside of everything below it, and goes on level where nothing is under it."""
        on = on if on.any() else ok; y,x = np.nonzero(on); w = np.ones(len(y)); A = np.c_[y,x,np.ones(len(y))]; d = bed[on]
        for _ in range(20): c,*_ = np.linalg.lstsq(A*w[:,None],d*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(A@c-d),self.step)) # Each step trusts the places that lie far off less.
        rows,cols = np.indices(m.shape); flat = c[0]*rows+c[1]*cols+c[2]; s = max(float(solid.radius(m)[0].max()),1.); k = nd.gaussian_filter(on.astype(float),s)
        full = flat+np.where(k>1e-3,nd.gaussian_filter(np.where(on,bed-flat,0),s)/np.maximum(k,1e-3),0)
        _,(j,i) = nd.distance_transform_edt(~on,return_indices=True); full = np.where(on,full,full[j,i])
        if measured is not None:
            have = m.any(1); mean = np.array([(full+half)[r][m[r]].mean() if have[r] else 0. for r in range(len(m))]); shift = np.where(have,measured-mean,0.)
            if hangs:
                # Its upper end is fixed to what it hangs from. From there it goes over to where the side view shows it.
                r = np.flatnonzero(have); shift = shift*np.clip((np.arange(len(m))-r[0])/max(len(r)/4,1),0,1)
            full = full+shift[:,None]
        return full+max(float((bed-full)[on].max()),0.) if measured is None else np.maximum(np.maximum(full,nd.gaussian_filter(np.where(ok&(bed>full),bed,full),self.line)),np.where(ok,bed,-np.inf)) # Smoothing does not take it below what it lies on.

    def outlines(self):
        """Per view and part: drawn pixels that nothing of the part reaches, and places where the part shows on the background."""
        sheet = self.sheet; out = {}
        for view in sheet.views():
            o = sheet.owner[view]
            for n in sheet.names:
                own = o==sheet.id[n]
                if not own.any(): continue
                got = np.zeros(o.shape,bool)
                for k,q in self.parts.items():
                    if k.split(".")[0]!=n and not (view=="side" and self.sideways(k.split(".")[0])==n if k.split(".")[0] in sheet.id else False): continue
                    x,y = sheet.place(view,q["p"]); r,c = np.floor(y).astype(int),np.floor(x).astype(int); ok = (r>=0)&(c>=0)&(r<o.shape[0])&(c<o.shape[1]); got[r[ok],c[ok]] = True
                got = nd.binary_closing(np.pad(got,2),np.ones((3,3)))[2:-2,2:-2]
                far = nd.distance_transform_edt(o==0); miss = own&~got; past = got&(o==0)
                out.setdefault(view,{})[n] = dict(drawn=int(own.sum()),missing=int(miss.sum()),outside=int(past.sum()),outside_by=round(float(far[past].max()),1) if past.any() else 0.)
        return out

    def unit_of(self, n):
        if n.startswith("body_"): return "body"
        host = self.parts.get(n,{}).get("host") if "." in n else None
        # A small piece comes off with what it lies on, unless the agent saw that it does not.
        return self.unit_of(host) if host and not host.startswith("body_") and not self.role(n).get("said_unit") else self.role(n)["unit"]

    def covers_scalp(self, name):
        """Whether these strands grow from the scalp. What they are fixed to tells it. Where nobody said that, those do that have the most of the skull to themselves."""
        said = {n:self.role(n).get("with") for n in self.names("strand") if self.role(n)["on"]=="head"}
        if said.get(name): return self.role(said[name])["shape"]=="head"
        open_ = [n for n,k in said.items() if not k]; return name==max(open_,key=self.of_skull) and self.of_skull(name)>0

    def of_skull(self, name):
        """How many pixels of the skull show these strands, in front and behind."""
        return sum(int((self.sheet.skull[v]&(self.sheet.owner[v]==self.sheet.id[name])).sum()) for v in self.sheet.skull)

    def crossing(self):
        """Where a part comes out of one that goes around it, although no view shows it there. [(inner, outer, share, by how many pixels)]"""
        out = []
        for n in self.parts:
            if n not in self.solids or n.startswith("body_") or n=="face" or self.role(n)["shape"]=="band": continue
            v = self.solids[n]; m = self.parts[n]["p"]; lo,hi = m[:,1].min()+self.gap,m[:,1].max()-self.gap; far = None
            for k in self.within(n):
                if k not in self.parts: continue
                q = self.parts[k]["p"]; q = q[(q[:,1]>lo)&(q[:,1]<hi)]
                if not len(q): continue
                if far is None: far = (nd.distance_transform_edt(v.v<.5))*v.h
                at = (q-v.low)/v.h; d = nd.map_coordinates(far,[at[:,1],at[:,2],at[:,0]],order=1,mode="nearest"); past = d>self.gap+v.h
                for other in self.solids: # Under another garment that goes around it too it does not come out.
                    if past.any() and other!=n and other in self.parts and not other.startswith("body_") and other!="face" and self.role(other)["shape"]!="band" and (k in self.within(other) or k.startswith("body_") and self.role(other)["shape"] in ("wrap","tube")): past &= self.solids[other].at(q)<.5
                # What a view shows of it there is drawn so.
                for view in self.sheet.views():
                    s = self.sideways(k) if view=="side" else k; ids = [self.sheet.id[a] for a in ([s] if s in self.sheet.id else self.sheet.skin if k.startswith("body_") else [])]
                    x,y = self.sheet.place(view,q); o = self.sheet.owner[view]; r,c = np.clip(y.astype(int),0,o.shape[0]-1),np.clip(x.astype(int),0,o.shape[1]-1); past &= ~np.isin(o[r,c],ids)
                if past.any(): out.append((k,n,round(float(past.mean()),3),round(float(d[past].max()),1)))
        return out

    def run(self):
        """Every part after all that it lies on or goes around."""
        self.head(); done = set()
        for v in ("front","back"):
            if v in self.sheet.owner: self.sheet.skull[v] = nd.binary_dilation(np.isfinite(solid.depth_map(self.parts["face"]["p"],self.sheet.owner[v].shape,self.sheet,v,1 if v=="front" else -1)),iterations=int(np.ceil(self.gap)))
        names = sorted([n for n in self.sheet.names if self.shown(n)],key=lambda n:self.role(n)["layer"]); self.failed = {}
        for n in names:
            if self.role(n)["shape"] in ("ear","hand"): getattr(self,self.role(n)["shape"])(n); done.add(n)
        self.hidden_ears(); last = [n for n in names if self.role(n)["shape"]=="separate"]
        def settle(n):
            if n in done or n in last: return
            done.add(n); r = self.role(n); s = r["shape"]
            for k in [*inside(n,self.sheet.names,self.roles),*(k for k in names if s=="band" and self.role(k)["shape"]=="flare" and self.role(k).get("host")==r.get("host")),*(k for k in names if base(k)==r.get("host") and (k==base(k) or k[-2:]==n[-2:] or n[-2:] not in ("_R","_L")))]:
                if k in names: settle(k)
            try: form(n,r,s)
            except ValueError as e: self.failed[n] = str(e) # Reported with the result. The other parts are made all the same.
        def form(n, r, s):
            if s in ("wrap","tube","band"): self.around_axis(n)
            elif s=="strand" and r["on"]=="head" and self.covers_scalp(n): self.strand(n)
            elif s in ("closed","flare"): getattr(self,s)(n)
            elif s in ("strand","attached"): self.attached(n)
        for n in names: settle(n)
        for n in last: self.held(n)
        return self.parts


def straight(x, y, at):
    """The straight line that comes closest to these places. A single place gives a level one."""
    mid = np.mean(x); return np.linalg.lstsq(np.c_[np.ones(len(x)),np.asarray(x)-mid],np.asarray(y),rcond=None)[0]@np.stack([np.ones(len(at)),np.asarray(at)-mid])


def big(m):
    """The largest piece of a region."""
    lab,k = nd.label(m); return lab==1+np.argmax(np.bincount(lab.ravel())[1:]) if k else m


def pieces_of(row):
    e = np.flatnonzero(row); return np.split(e,np.flatnonzero(np.diff(e)>1)+1)


def item(owner, image, names, step, line):
    """Something drawn once, on its own. It is as thick as it is wide, everywhere."""
    sheet = solid.Sheet({"front":image},{"front":owner},names,{"front":dict(origin=float(np.nonzero(owner)[1].mean()))},np.zeros((len(names),)*2,bool))
    b = Placer.__new__(Placer); b.sheet,b.step,b.line,b.parts,b.notes,b.fixed = sheet,step,line,{},{},set()
    for i,n in enumerate(names):
        m = owner==i+1
        if m.any(): b.make(n,mesh.wrap(b.bulge("front",m,np.zeros(m.shape),solid.swell(m))),lambda p,q: solid.paint(sheet,n,p,q,line),fine=.5)
    return b.parts
