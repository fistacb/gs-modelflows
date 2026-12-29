"""Evidence -> constrained layout -> immutable independent units -> review."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy import ndimage as nd
from scipy.special import gamma

def engine():
    """The repository with shared and skills: named by GS_MODELFLOWS, or the one this script lies in."""
    named = os.environ.get("GS_MODELFLOWS")
    for folder in [Path(named)] if named else Path(__file__).resolve().parents:
        if (folder/"shared/bones.py").is_file() and (folder/"skills/gs-character-modeling/scripts").is_dir(): return folder
    raise SystemExit("set GS_MODELFLOWS to the repository that holds shared and skills")

ROOT = engine()
MODEL = ROOT/"skills/gs-character-modeling/scripts"
sys.path[:0] = [str(ROOT),str(MODEL),str(ROOT/"skills/gs-character-rig/scripts")]
import measured_design as tools
import wardrobe
import landmarks
from shared.cloth import fabric

def require(ok, why):
    if not ok:
        raise ValueError(why)

def save(path, data):
    with path.open("x",encoding="utf8") as out:
        json.dump(data,out,ensure_ascii=False,indent=2,allow_nan=False)

def evidence(raw):
    # Neither derived rows nor their interpolated endpoints enter the solver.
    out = {}
    for name,d in raw.items():
        e = {k:d[k] for k in ("visible","hidden","side_axis","back_axis","lit","color","regions","inferred_runs","bones") if k in d}
        e["area_px"] = {view:sum(r-l for y,l,r in runs) for view,runs in e.get("visible",{}).items()}
        e["geometry"] = {}
        for view,runs in e.get("visible",{}).items():
            if not runs: continue
            y,l,r=np.asarray(runs,float).T
            width=r-l
            x=(r+l-1)/2
            cx,cy=np.average([x,y],weights=width,axis=1)
            varx,vary,cross=np.average([(x-cx)**2+(width**2-1)/12,(y-cy)**2,(x-cx)*(y-cy)],axis=1,weights=width)
            e["geometry"][view]=dict(bbox=[l.min(),y.min(),r.max(),y.max()+1],
                centroid=[cx,cy],axis_degrees=float(np.degrees(np.arctan2(2*cross,varx-vary))/2))
        out[name] = e
    return out

def intervals(data, view):
    by = {}
    for y,l,r in data.get("visible",{}).get(view,[]):
        require(r>l,f"empty {view} interval")
        if view=="side":
            origin,sign = data["side_axis"]
            l,r = sorted((sign*(l-origin),sign*(r-origin)))
        if view=="back":
            axis = data["back_axis"]
            l,r = axis-r,axis-l
        by.setdefault(y,[]).append((l,r))
    return {y:sorted(v) for y,v in by.items()}

def span(runs):
    return min(a for a,b in runs),max(b for a,b in runs)

def visible_edge(d,y,side,view="front"):
    return not any(e["side"]==side and e["y"][0]<=y<=e["y"][1]
                   for e in d.get("hidden",{}).get(view,[]))

def depth_edges(d,y):
    """Whether the side view shows the true back and front edge at a height."""
    left,right=(visible_edge(d,y,k,"side") for k in ("left","right"))
    return [left,right] if d["side_axis"][1]>0 else [right,left]

def covers(unit,n):
    c = unit["covers"].get(n,[])
    return (c["parts"],c.get("y")) if isinstance(c,dict) else (c,None)

def collect(cfg,table,guides):
    owners,order,work = {},{},{}
    for u,item in cfg["wardrobe"].items():
        require(u!="body" and u.isidentifier(),f"invalid unit {u}")
        for n in item["parts"]:
            require(n not in owners,f"{n}: duplicate unit")
            owners[n],order[n] = u,item["order"]
    used = set()
    for s in sorted(cfg["parts"],key=lambda p:(p["id"] in owners,order.get(p["id"],0))):
        n = s["id"]
        require(n not in work and n.isidentifier(),f"{n}: duplicate or invalid ID")
        require(s["bone"].isidentifier(),f"{n}: write the bone as upper_arm_R, not {s['bone']}")
        require((n in owners)==(s["layer"] not in ("base","face")),f"{n}: check owner")
        key = s.get("source",n)
        d = table.get(key,{})
        if key in table:
            used.add(key)
        why = s.get("estimate",{})
        if why:
            require(why.get("reason") and why.get("basis") and all(k in table for k in why["basis"]),f"{n}: explain inference using measured IDs")
        require(not set(s)&set("rows hidden_rows depth_ratio depth_center center radii samples locks exponent".split()),f"{n}: raw dimensions forbidden")
        under,band = covers(cfg["wardrobe"][owners[n]],n) if n in owners else ([],None)
        require(all(k in work for k in under) and ("host" not in s or s["host"] in work),f"{n}: order supports before dependents")
        kind = s.get("kind","profile")
        if n in owners and kind in ("profile","cloth","shell","panel"):
            require(bool(under)!=bool(s.get("host")),f"{n}: choose covers or host")
        require(s.get("structure") and s.get("meaning"),f"{n}: describe identity and shape reasoning")
        if s.get("face"):
            require(isinstance(s["structure"],dict),f"{n}: describe face interpretation")
            face = s["face"]
            used.update([face["turn"],*face["singles"].values()])
            for pair in face["pairs"].values(): used.update(pair)
            require(all(s["structure"].get(k) for k in ("style","cranium","eyes","cheeks","nose","mouth","jaw")),f"{n}: missing face analysis")
        if "guide" in why:
            require(why["guide"] in guides,f"{n}: missing inference guide")
        guide = guides.get(why.get("guide"),{})
        record = dict(source=key,origin="measured+inferred" if why else "measured",
                      meaning=s["meaning"],structure=s["structure"],estimate=why,under=under)
        p = {k:s[k] for k in ("id","bone","layer","kind","host","side","fabric","shade_color","opening","facing","direction","up","thumb","ends","surface","look","mass","line_color","shine","trim","flutes","hem","curl","spread") if k in s}
        color = next((d[k][v] for v in ("front","side","back") for k in ("lit","color") if v in d.get(k,{})),None)
        if not color or s["layer"]=="base" and "color_from" in why:
            donor = table.get(why.get("color_from"),{})
            color = donor.get("lit",{}).get("front") or donor.get("color",{}).get("front")
        require(color,f"{n}: missing measured material or color_from")
        p["color"] = color
        p["paint"] = dict(observed_runs=d["visible"]) if d.get("visible") else dict(views=[])
        if not d.get("visible"): record["origin"]="inferred"
        gap = s.get("gap",cfg["step"])
        require(np.isfinite(gap) and gap>=0,f"{n}: invalid gap")
        if "gap" in s: require(s.get("gap_basis"),f"{n}: explain gap")
        if kind=="cloth": p["thickness"]=fabric(p,cfg["step"])[0]
        if kind=="shell":
            p.update(thickness=cfg["step"],inner_color=color)
        work[n] = dict(spec=s,p=p,d=d,guide=guide,record=record,band=band,under=under,
                       gap=gap,pad=gap+p.get("thickness",0),limits={})
        used.update(why.get("basis",[]))
        used.update(k for k in why.get("anchors",[]) if k in table)
        if s.get("kind")=="cloth" and s.get("opening"):
            require(s["opening"] is True,f"{n}: specify opening=true; angles are solved from front observations")
        for mark in s.get("relief_marks",[]):
            if mark in table: used.add(mark)
    require(not set(owners)-set(work),"missing wardrobe parts")
    require(not set(table)-used-set(cfg.get("excluded",{})),"unassigned measurements: "+str(set(table)-used-set(cfg.get("excluded",{}))))
    for n,a in work.items():
        s=a["spec"]
        if s.get("pair"):
            b=work[s["pair"]]
            require(a["record"]["source"]!=b["record"]["source"] and a["d"] and b["d"],f"{n}: measure both sides independently")
    return work

def estimate(a,table):
    s,d,g = a["spec"],a["d"],a["guide"]
    n=s["id"]
    front,side = intervals(d,"front"),intervals(d,"side")
    mated = {}
    gf,gs = intervals(g,"front"),intervals(g,"side")
    why = s.get("estimate",{})
    if "anchors" in why:
        # The interpreter identifies anatomical cross-links. Coordinates
        # and dimensions are computed from the actual traced regions.
        from scipy.interpolate import PchipInterpolator
        samples=[]
        for key in why["anchors"]:
            require(key in table,f"{n}: anchor {key} was not measured")
            mark=table[key]
            fm,sm=intervals(mark,"front"),intervals(mark,"side")
            require(fm and sm,f"{n}: {key} needs a front and side landmark")
            h=int(round(tools.centroid({key:mark},key,"front")[1]))
            samples.append([h,*span([pair for group in fm.values() for pair in group]),
                              *span([pair for group in sm.values() for pair in group])])
        heights=np.array([r[0] for r in samples])
        require(len(samples)>=2 and np.all(np.diff(heights)>0),f"{n}: order anchors from top to bottom")
        curve=PchipInterpolator(heights,np.asarray(samples)[:,1:],axis=0,extrapolate=False)
        for h in range(int(heights[0]),int(heights[-1])+1):
            l,r,b,f=curve(h)
            gf.setdefault(h,[(float(l),float(r))])
            gs.setdefault(h,[(float(b),float(f))])
        a["record"]["anchor_samples"]=samples
    if "depth_from" in why:
        gs=intervals(table[why["depth_from"]],"side")
        mate=intervals(table[why["depth_from"]],"front")
        if s.get("pair")==why["depth_from"] and front and mate:
            # The other one of a pair may stand a little higher or lower. Its ends match the ends of this one.
            own,other=(min(front),max(front)),(min(mate),max(mate))
            mated={y:h for y in range(own[0],own[1]+1)
                   if (h:=int(round(other[0]+(y-own[0])*(other[1]-other[0])/(own[1]-own[0])))) in gs}
            gs={y:gs[h] for y,h in mated.items()}
    if why.get("back_as_guide"):
        gf=intervals(d,"back")
    for key,pick,keep in (("starts_with",min,lambda y,h:y>=h),("ends_with",max,lambda y,h:y<=h)):
        if key in why:
            # A hidden end lies behind the edge of the part that hides it.
            require(gf and why[key] in table,f"{n}: {key} needs a guide and a measured part")
            h=pick(intervals(table[why[key]],"front"))
            gf={y:q for y,q in gf.items() if keep(y,h)}
    if "below" in why:
        # A hidden neckline or cuff starts under the lowest row where the skin above it is seen.
        require(gf and why["below"] in table,f"{n}: below needs a guide and a measured part")
        top=max(intervals(table[why["below"]],"front"))+1
        require(not front or top<=min(front),f"{n}: seen above {why['below']}")
        gf={y:q for y,q in gf.items() if y>=top}
    ys=sorted(set(front)|set(gf))
    require(len(ys)>=3,f"{n}: need front or an inferred guide")
    require(ys==list(range(ys[0],ys[-1]+1)),f"{n}: disconnected heights. Split or explain with a guide")
    rows,proof={},{}
    for y in ys:
        obs=front.get(y,[])
        hint=gf.get(y,[])
        l,r=span(obs or hint)
        fixed=[bool(obs) and visible_edge(d,y,k) for k in ("left","right")]
        if len(obs)>1 and why.get("between")=="opening":
            require(s.get("kind")=="cloth" and s.get("opening"),f"{n}: use cloth with opening or separate panels")
        if len(obs)>1:
            require(why.get("between") in ("continuous","opening"),f"{n} y={y}: classify gap or separate panels")
        if hint:
            gl,gr=span(hint)
            if not fixed[0]: l=min(l,gl)
            if not fixed[1]: r=max(r,gr)
        if not all(fixed):
            require(why,f"{n} y={y}: reason for hidden edges required")
        if y in side:
            back,fore=span(side[y])
            zsource="side"
        elif y in gs:
            back,fore=span(gs[y])
            zsource="guide"
        elif why.get("interpolate_side") and side and min(side)<y<max(side):
            h=sorted(side)
            back,fore=[float(np.interp(y,h,q)) for q in zip(*(span(side[k]) for k in h))]
            zsource="interpolated"
        elif why.get("follow_support") and a["under"]:
            back=fore=None
            zsource="support"
        else:
            raise ValueError(f"{n} y={y}: missing depth evidence or explained estimate")
        rows[y]=[l,r,back,fore]
        proof[y]=dict(visible=obs,fixed=fixed,depth=zsource,initial=list(rows[y]))
        proof[y]["depth_fixed"]=depth_edges(d,y) if zsource=="side" else depth_edges(table[why["depth_from"]],mated[y]) if zsource=="guide" and y in mated else [False,False]
    a.update(rows=rows,proof=proof)
    a["record"]["bounds"]=proof

def shared(a,y):
    return not a["band"] or a["band"][0]<=y<=a["band"][1]

def mouths(work):
    """A tube around a slanted limb ends in slanted openings. Rows there cross only a corner of it, so they enclose nothing.
    Their height follows from the slant of the bone. A vertical limb has none."""
    for n,a in work.items():
        if "rows" not in a or a["p"].get("kind","profile") not in ("profile","shell"): continue
        # A skirt over both legs hangs from the waist. Only clothes on one arm or leg are cut square to it.
        sides={work[k]["p"].get("bone","")[-2:] for k in a["under"]}
        if sides not in ({"_R"},{"_L"}): continue
        cut=0.
        for k in a["under"]:
            for limb in work[k].get("guide",{}).get("bones",{}).get("own",[])[:1]:
                d=np.subtract(limb["b"],limb["a"])
                across=abs(d[0])/np.linalg.norm(d[:2])
                if across>abs(d[1])/np.linalg.norm(d[:2]): continue
                cut=max(cut,max(r-l for l,r,_,_ in a["rows"].values())*across*abs(d[1])/np.linalg.norm(d[:2]))
        if not cut: continue
        lo,hi=a["band"] or (min(a["rows"]),max(a["rows"]))
        lo,hi=max(lo,min(a["rows"])+cut),min(hi,max(a["rows"])-cut)
        require(lo<hi,f"{n}: too short to enclose a slanted limb by rows. Use kind bones with estimate.around")
        a["band"]=[int(np.ceil(lo)),int(np.floor(hi))]
        a["record"]["openings"]=dict(height=float(cut),encloses=a["band"])

def constrain(work):
    # Propagate the intersection of all enclosing layers before making any part.
    for n,a in reversed(list(work.items())):
        if "rows" not in a: continue
        for y,row in a["rows"].items():
            lo,hi=a["limits"].get(y,(-np.inf,np.inf))
            e=a["proof"][y]
            l,r=row[:2]
            if not e["visible"]:
                width=min(r-l,hi-lo)
                l=min(max(l,lo),hi-width)
                r=l+width
            else:
                first,last=span(e["visible"])
                if not e["fixed"][0]: l=min(first,max(lo,l))
                if not e["fixed"][1]: r=max(last,min(hi,r))
            require(lo<=l<r<=hi,f"{n} y={y}: front observations conflict with cover, check classification")
            row[:2]=l,r
            if not shared(a,y): continue
            for k in a["under"]:
                b=work[k]
                if y not in b.get("rows",{}): continue
                left,right=b["limits"].get(y,(-np.inf,np.inf))
                # An edge is known to half a pixel. A hidden support that touched it exactly would leave no room for its depth.
                pad=a["pad"]+(0 if b["proof"][y]["visible"] else .5)
                b["limits"][y]=(max(left,(l if e["fixed"][0] else lo)+pad),
                                min(right,(r if e["fixed"][1] else hi)-pad))

def settle(n,a,work):
    p=a["p"]
    for y,row in a["rows"].items():
        e=a["proof"][y]
        inside=[work[k]["rows"][y] for k in a["under"] if shared(a,y) and y in work[k].get("rows",{})]
        if inside:
            pad=a["pad"]
            l=min(q[0] for q in inside)-pad
            r=max(q[1] for q in inside)+pad
            if not e["fixed"][0]: row[0]=min(row[0],l)
            if not e["fixed"][1]: row[1]=max(row[1],r)
            require(row[0]<=l and row[1]>=r,f"{n} y={y}: visible width cannot enclose supports")
            b=min(q[2] for q in inside)-pad
            f=max(q[3] for q in inside)+pad
            row[2]=b if row[2] is None else min(row[2],b)
            row[3]=f if row[3] is None else max(row[3],f)
        if row[2] is None:
            # A slanted opening encloses nothing at this height, but the cloth still lies against the limb there.
            near=[work[k]["rows"][y] for k in a["under"] if y in work[k].get("rows",{})]
            if near: row[2],row[3]=min(q[2] for q in near)-a["pad"],max(q[3] for q in near)+a["pad"]
        require(row[2] is not None and row[3]>row[2],f"{n} y={y}: unsupported depth")
        lo,hi=a["limits"].get(y,(-np.inf,np.inf))
        require(lo<=row[0]<row[1]<=hi,f"{n} y={y}: incompatible nesting")
        e["resolved"]=list(row)
    p["rows"]=[[y,*row] for y,row in a["rows"].items()]

def skin(b,ys,step):
    """Surface points of a part around bones, a list per height: sections by height alone miss a turned foot."""
    from shared.bones import refit,rings
    p=b["p"]
    q=np.vstack([rings(l,step) for l in p["bones"]["own"]])
    if "bone_rows" in p: q=refit(q,p["bone_rows"],p["rows"])
    if "clip" in p["bones"]: q=q[(q[:,1]>=p["bones"]["clip"][0])&(q[:,1]<=p["bones"]["clip"][1])]
    at=np.rint(q[:,1]).astype(int)
    lists=[q[at==int(y)][:,[0,2]] for y in ys]
    # Rings stand a step apart, so a height between two of them takes both.
    for i,y in enumerate(ys):
        if not len(lists[i]): lists[i]=q[abs(q[:,1]-y)<=step][:,[0,2]]
    full=np.full((len(ys),max(1,*map(len,lists)),2),np.nan)
    for i,v in enumerate(lists): full[i,:len(v)]=v
    return full

def least_depth(xz,row,free,pad,power):
    """The shallowest oval of the given width that holds the points. A seen edge stays, a free one only moves out."""
    l,r,b,f=row
    xz=xz[np.isfinite(xz[:,0])]
    z=xz[:,1]
    u=np.minimum(abs(xz[:,0]-(l+r)/2)/max((r-l)/2-pad,1e-6),.999)
    k=(1-u**power)**(1/power)
    b,f=b+pad,f-pad
    if free[0] and free[1]:
        c=np.linspace(z.min(),z.max(),61)
        h=np.maximum((abs(z[:,None]-c)/k[:,None]).max(0),np.maximum(c-b,f-c))
        i=h.argmin(); b,f=c[i]-h[i],c[i]+h[i]
    elif free[0]: b=min(b,((2*z-f*(1-k))/(1+k)).min())
    elif free[1]: f=max(f,((2*z-b*(1-k))/(1+k)).max())
    return b-pad,f+pad

def surround(a,work,step=1.):
    """Unseen edges move out until the oval section holds every support. Edges seen in a drawing stay."""
    p=a["p"]
    held=set()
    if p.get("kind","profile") not in ("profile","shell","cloth") or p.get("folds") or p.get("opening"): return held
    ys=np.array(sorted(a["rows"]),float)
    rows=np.array([a["rows"][int(y)] for y in ys])
    proof=[a["proof"][int(y)] for y in ys]
    fixed=np.array([[*e["fixed"],*e["depth_fixed"]] for e in proof])
    pad=a["gap"]+p.get("thickness",0)
    limit=np.array([[*a["limits"].get(int(y),(-np.inf,np.inf)),-np.inf,np.inf] for y in ys])
    points,used,hosts=[],np.zeros(len(ys),bool),[]
    n=len(tools.SECTION_ANGLES)
    for k in a["under"]:
        if "bones" in work[k]["p"]:
            full=skin(work[k],ys,step)
            inside=np.isfinite(full[:,0,0])&np.array([shared(a,y) for y in ys])
            if not inside.any(): continue
            full[~inside]=np.nan
            points.append(full); used|=inside; hosts.append((k,inside)); held.add(k)
            continue
        if "rows" not in work[k]: continue
        host=tools.profile(work[k]["p"])
        inside=np.array([shared(a,y) and host.lo<=y<=host.hi for y in ys])
        if not inside.any(): continue
        q=host.place(np.tile(tools.SECTION_ANGLES,inside.sum()),np.repeat(ys[inside],n)).reshape(inside.sum(),n,3)
        full=np.full((len(ys),n,2),np.nan)
        full[inside]=q[:,:,[0,2]]
        points.append(full); used|=inside; hosts.append((k,inside))
    if not points: return held
    whole_points=np.concatenate(points,1)
    points=whole_points[used]
    free,limit=~fixed[used],limit[used]
    sign=np.array([-1,1,-1,1])
    best=None
    for power in np.arange(p.get("exponent",2.),tools.MAX_POWER+1e-9,tools.POWER_STEP):
        box=rows[used].copy()
        for _ in range(200):
            half=np.stack([box[:,1]-box[:,0],box[:,3]-box[:,2]],1)/2-pad
            middle=np.stack([box[:,0]+box[:,1],box[:,2]+box[:,3]],1)/2
            over=np.nanmax((abs(points-middle[:,None])/np.maximum(half,1e-6)[:,None]).__pow__(power).sum(2),1)**(1/power)
            short=np.maximum(over-1,0)
            if short.max()<=0: break
            step=(short[:,None]*np.maximum(half,1)*1.05+1e-3)*(short>0)[:,None]
            moved=box+sign*np.repeat(step,2,1)*free
            moved=np.where(sign<0,np.maximum(moved,limit),np.minimum(moved,limit))
            if np.allclose(moved[short>0],box[short>0],atol=1e-6,rtol=0): break
            box=moved
        for i in np.flatnonzero((short>0)|(~free[:,:2]).all(1)):
            if free[i,2:].any(): box[i,2:]=least_depth(points[i],np.r_[box[i,:2],rows[used][i,2:]],free[i,2:],pad,power)
        half=np.stack([box[:,1]-box[:,0],box[:,3]-box[:,2]],1)/2-pad
        middle=np.stack([box[:,0]+box[:,1],box[:,2]+box[:,3]],1)/2
        over=np.nanmax((abs(points-middle[:,None])/np.maximum(half,1e-6)[:,None]).__pow__(power).sum(2),1)**(1/power)
        short=np.maximum(over-1,0)
        # Edges are read to the pixel. An estimated body may give way by that much, never more.
        if (short*half.max(1)).max()>1: continue
        # The least cloth: area of the superellipse over all rows.
        area=float((half[:,0]*half[:,1]).sum()*gamma(1+1/power)**2/gamma(1+2/power))
        if best is None or area<best[0]: best=(area,power,box)
    if best is None:
        if held: raise tools.ClearanceError(f"{p['id']}: seen edges leave no room for {', '.join(sorted(held))}. Check masks, hidden edges and layer order")
        return held
    _,power,box=best
    final=rows.copy(); final[used]=box
    # A step from one height to the next would show as a ring, so growth spreads to its neighbours.
    grown=np.maximum(sign*(final-rows),0)
    wider=np.maximum(grown,nd.uniform_filter1d(nd.maximum_filter1d(grown,9,axis=0),9,axis=0))
    whole=np.array([[*a["limits"].get(int(y),(-np.inf,np.inf)),-np.inf,np.inf] for y in ys])
    spread=rows+sign*wider
    spread=np.where(sign<0,np.maximum(spread,whole),np.minimum(spread,whole))
    final=np.where(fixed,rows,spread)
    for y,q in zip(ys.astype(int),final):
        a["rows"][y][:]=[float(v) for v in q]
        a["proof"][y]["resolved"]=list(a["rows"][y])
    p["exponent"]=float(power)
    p["rows"]=[[y,*row] for y,row in a["rows"].items()]
    middle=np.stack([final[:,0]+final[:,1],final[:,2]+final[:,3]],1)/2
    half=np.stack([final[:,1]-final[:,0],final[:,3]-final[:,2]],1)/2-pad
    over=np.zeros(len(ys))
    over[used]=np.nanmax((abs(points-middle[used][:,None])/np.maximum(half[used],1e-6)[:,None]).__pow__(power).sum(2),1)**(1/power)
    for k,inside in hosts:
        b=work[k]
        if b.get("spec",{}).get("layer")!="base": continue
        for i in np.flatnonzero(inside&(over**power>1+tools.CLEARANCE_TOL)):
            y=int(ys[i])
            if "proof" not in b or y not in b["rows"] or b["proof"][y]["visible"]: continue
            c=np.repeat(middle[i],2); old=np.array(b["rows"][y])
            new=c+(old-c)/over[i]
            b["rows"][y][:]=new.tolist(); b["proof"][y]["resolved"]=new.tolist()
            b["record"]["trimmed"]=max(b["record"].get("trimmed",0.),float(abs(new-old).max()))
        if "rows" in b["p"]: b["p"]["rows"]=[[y,*row] for y,row in b["rows"].items()]
    return held

def hem(a):
    """A hem seen a little from above ends in a curve. The cloth keeps its width there and each angle ends at its own height."""
    p,d=a["p"],a["d"]
    if p.get("opening") or "hem" in p or not a["proof"][max(a["rows"])]["visible"]: return
    # The widest row is where the sides end. Everything drawn below it is the near or far edge of the hem.
    wide=max(q[1]-q[0] for q in a["rows"].values())
    base=max(y for y,q in a["rows"].items() if q[1]-q[0]==wide)
    if base==max(a["rows"]): return
    def low(view):
        out={}
        for y,runs in intervals(d,view).items():
            for i,j in runs:
                for x in range(int(np.ceil(i)),int(np.floor(j))+1): out[x]=max(out.get(x,y),y)
        return out
    a["hem"]=(base,low("front"),low("back"))
    for y in [y for y in a["rows"] if y>base]:
        a["rows"].pop(y); a["proof"].pop(y)

def hem_curve(a):
    if "hem" not in a: return
    base,near,far=a["hem"]; p=a["p"]
    l,r=a["rows"][base][:2]; w=(r-l)/2
    turn=np.radians(np.arange(-180,181,15)); drop=[]
    where=tools.profile(p).place(turn,np.full(len(turn),float(base)))[:,0]
    for t,x in zip(turn,where):
        view=near if np.cos(t)>=-1e-9 or not far else far
        # A leg in front of the far edge leaves holes. The lowest pixel within one knot counts.
        q=[y for k,y in view.items() if abs(k-x)<=max(1,w*np.radians(15)/2)]
        drop.append(max(0.,max(q)-base) if q else 0.)
    drop[0]=drop[-1]=max(drop[0],drop[-1])
    p["hem"]=[[round(float(np.degrees(t)),6),float(v)] for t,v in zip(turn,drop)]
    a["record"]["hem"]=dict(base=base,drop=p["hem"])

def opening(a):
    # Do not turn one tiny run into a shut collar.
    p,s=a["p"],a["spec"]
    if not p.get("opening"): return
    require(s.get("estimate",{}).get("between")=="opening" and not p.get("facing"),"use panels for a non-frontal slit")
    knots=[]
    for y,row in a["rows"].items():
        runs=a["proof"][y]["visible"]
        c=(row[0]+row[1])/2
        r=(row[1]-row[0])/2
        left=[b for l,b in runs if b<=c]
        right=[l for l,b in runs if l>=c]
        if not left or not right or any(l<c<b for l,b in runs):
            continue
        ratio=np.array([(c-max(left))/r,(min(right)-c)/r])
        knots.append([y,*np.degrees(np.arcsin(np.clip(ratio,0,1)**(p.get("exponent",2)/2)))])
    require(len(knots)>=2 and knots[0][0]==min(a["rows"]) and knots[-1][0]==max(a["rows"]),
            p["id"]+": unobserved opening endpoint; measure the opening or split free panels")
    p["opening"]=knots

def sleeve(a,work,table,step):
    """Clothes on a slanted limb go around its bones. Widths are read square to each bone instead of by height."""
    from shared.bones import axes,field,rings
    p,why=a["p"],a["spec"]["estimate"]
    n=p["id"]
    y,l,r=tools.pixel_runs({n:a["d"]},n,"front")
    dots=np.concatenate([np.c_[np.arange(i,j)+.5,np.full(j-i,h+.5)] for h,i,j in zip(y.astype(int),l.astype(int),r.astype(int))])
    deep=intervals(a["d"],"side") or (intervals(table[why["depth_from"]],"side") if "depth_from" in why else {})
    limbs=[work[k]["guide"]["bones"]["own"][0] for k in why["around"]]
    side=[l for k in why["around"] for l in work[k]["guide"]["bones"]["own"][1:]]
    place=[]
    for limb in limbs:
        o,d=np.array(limb["a"][:2]),np.subtract(limb["b"],limb["a"])[:2]
        t=(dots-o)@d/(d@d)
        place.append((t,np.linalg.norm(dots-o-np.clip(t,0,1)[:,None]*d,axis=1)))
    owner=np.argmin([q for _,q in place],0)
    own,grown=[],0.
    for i,limb in enumerate(limbs):
        a3,size,e,u,v=axes(limb)
        t=place[i][0]; mine=owner==i
        if not mine.any(): continue
        # An inner joint is shared by both bones. The outer ends are where the cloth was seen, or hidden, under another part.
        first=float(t[mine].min()) if i==0 and not why.get("from_joint") else 0.
        last=float(t[mine].max()) if i==len(limbs)-1 else 1.
        grid=np.linspace(first,last,max(3,int(np.ceil((last-first)*size/(2*step)))+1))
        flat=np.linalg.norm(u[:2])
        off=(dots-np.array(limb["a"][:2]))@(u[:2]/flat)/flat
        half=(grid[1]-grid[0])/2
        base=np.array([[np.interp(g,limb["t"],limb[k]) for k in ("w","d","cu","cv")] for g in grid])
        w,d,cu,cv=base.T
        # How far the cloth stands off the limb on its four sides, where it is seen.
        room=np.full((len(grid),4),np.nan)
        for k,g in enumerate(grid):
            q=off[mine&(abs(t-g)<=half)]
            if len(q): room[k,:2]=cu[k]-w[k]-q.min(),q.max()-cu[k]-w[k]
            at=a3+g*size*e
            row=deep.get(int(round(at[1])))
            if row and len(q): zb,zf=span(row); room[k,2:]=cv[k]-d[k]-(zb-at[2])/v[2],(zf-at[2])/v[2]-cv[k]-d[k]
        for q in room.T:
            seen=np.flatnonzero(np.isfinite(q))
            if not len(seen): q[:]=a["pad"]; continue
            # Hidden cloth leaves the joint close to the skin and widens evenly to where it is seen.
            if seen[0]>0 and q[seen[0]]>a["pad"]: q[0]=a["pad"]; seen=np.r_[0,seen]
            q[:]=np.interp(grid,grid[seen],q[seen])
            # Pixel rows cut a slanted edge into stairs.
            q[:]=nd.uniform_filter1d(nd.median_filter(q,3,mode="nearest"),3,mode="nearest")
        room=np.maximum(room,a["pad"])
        low,high=cu-w-room[:,0],cu+w+room[:,1]
        back,fore=cv-d-room[:,2],cv+d+room[:,3]
        if not deep:
            round_=np.maximum((high-low)/2,d+a["pad"]); back,fore=np.minimum(back,cv-round_),np.maximum(fore,cv+round_)
        # The oval has to hold the limb off its axes too. Its depth grows where the seen width leaves too little room.
        turn=np.linspace(0,2*np.pi,73)[:,None]
        across=abs(cu+(w+a["pad"]/2)*np.cos(turn)-(low+high)/2)/((high-low)/2)
        require((across<1).all(),f"{n}: seen width cuts into {why['around'][i]}")
        need=(abs(cv+(d+a["pad"]/2)*np.sin(turn)-(back+fore)/2)/np.sqrt(1-across**2)).max(0)
        grow=np.maximum(0,need-(fore-back)/2)
        back,fore=back-grow,fore+grow
        grown=max(grown,float(grow.max()))
        own.append(dict(a=list(limb["a"]),b=list(limb["b"]),t=grid.tolist(),w=((high-low)/2).tolist(),d=((fore-back)/2).tolist(),
                        cu=((high+low)/2).tolist(),cv=((fore+back)/2).tolist(),cap=[step/10,step/10]))
    require(own,n+": nothing seen around its bones")
    for k,limb in zip(why["around"],limbs):
        # The skin must lie inside wherever this cloth reaches.
        q=rings(limb,step,caps=False)
        for c in own:
            o,size,e,_,_=axes(c); t=(q-o)@e/size
            inside=(t>c["t"][0])&(t<c["t"][-1])&(np.linalg.norm(np.subtract(c["a"],limb["a"]))<1e-6)
            require(not inside.any() or (field(c,q[inside])<0).all(),f"{n}: cannot enclose {k}")
    # Shoulders branch off the torso. Their cloth is hidden or drawn as one piece, so it stands off evenly.
    own+=[dict(l,w=[v+a["pad"] for v in l["w"]],d=[v+a["pad"] for v in l["d"]]) for l in side]
    p.update(kind="bones",bones=dict(own=own,near=[],blend=work[why["around"][0]]["guide"]["bones"]["blend"]))
    clip=[-np.inf,np.inf]
    for key,pick,i,add in (("below",max,0,1),("starts_with",min,0,0),("ends_with",max,1,1)):
        if key in why:
            require(why[key] in table,f"{n}: {key} needs a measured part")
            clip[i]=(max,min)[i](clip[i],pick(intervals(table[why[key]],"front"))+add)
    if np.isfinite(clip).any(): p["bones"]["clip"]=[float(np.clip(v,-1e6,1e6)) for v in clip]
    from shared.bones import extent
    a["rows"]={y:q for y,q in extent(own).items() if clip[0]<=y<=clip[1]}
    a["record"]["limb"]=dict(origin="measured+inferred",around=why["around"],depth_grown=grown)

def detail(a,work,table,locks,step,image):
    p,s,d=a["p"],a["spec"],a["d"]
    kind=p["kind"]
    if kind=="panel":
        tools.place_panel(p,d,[work[k]["p"] for k in a["under"]],step,a["gap"],a["record"])
        return
    if kind=="strand":
        if s.get("role")=="brow":
            p.update(locks=[tools.measured_brow(d,p["id"])],look="plain",contact=0,paint={"views":[]})
        else:
            p["locks"]=locks[s["lock_file"]][s.get("lock_group",p["id"])]
        require(p["locks"] and (p.get("host") or all(len(l["path"][0])==3 for l in p["locks"])),p["id"]+": missing depth for lock")
        return
    if kind=="bones" and "around" in s.get("estimate",{}):
        sleeve(a,work,table,step)
        return
    if kind=="bones":
        # A limb close to horizontal has no usable sections by height. It follows its bone alone.
        require("bones" in a["guide"],p["id"]+": bones need the guide of a skeleton limb")
        p.update(bones=a["guide"]["bones"])
        a["record"]["limb"]=dict(origin="inferred",guide=s["estimate"]["guide"])
        return
    y,l,r=tools.pixel_runs({"part":d},"part","front")
    if kind=="decal":
        require("host" in p,"decals require a host")
        p.update(center=[float(l.min()+r.max())/2,float(y.min()+y.max()+1)/2],
                 radii=[float(r.max()-l.min())/2,float(np.ptp(y)+1)/2],
                 front=image,paint={"views":[]},surface="plain",contact=0)
        if "regions" in d:
            p.pop("front")
            p.update(decal_runs=d["visible"]["front"],decal_sheet=image)
        p["step"]=min(step,min(p["radii"])/max(p["radii"])*step)
        if "gap" in s: p["lift"]=a["gap"]
        host=tools.profile(work[p["host"]]["p"])
        host.front(np.r_[l,r-1],np.r_[y,y])
        return
    require(kind in ("hand","tube_x"),"unsupported part "+kind)
    side=intervals(d,"side") or intervals(a["guide"],"side")
    require(side,p["id"]+": missing side or guide")
    z=float(np.median([np.mean(span(v)) for v in side.values()]))
    along=np.arange(l.min(),r.max())
    mask=(l[:,None]<=along)&(along<r[:,None])
    require(mask.any(0).all(),"disconnected horizontal part")
    top=np.where(mask,y[:,None],np.inf).min(0)
    bottom=np.where(mask,y[:,None]+1,-np.inf).max(0)
    if kind=="tube_x":
        p.update(x=[float(l.min()),float(r.max())],y=float(np.median(top+bottom)/2),z=z,r=float(np.median(bottom-top)/2))
    else:
        if work.get(s.get("estimate",{}).get("forearm"),{}).get("p",{}).get("kind")=="bones" or "bones" in work.get(s.get("estimate",{}).get("forearm"),{}).get("guide",{}): return
        require(p["direction"] in ([1,0,0],[-1,0,0]),"hand direction")
        i=0 if p["direction"][0]>0 else -1
        p.update(wrist=[float(along[i]),float(top[i]+bottom[i])/2,z],length=float(r.max()-l.min()),width=float(bottom[i]-top[i]))

def anatomy(p,s,table,guides,log):
    # Reasoning identifies surface landmarks. Their footprints and depths come
    # from traceable regions, never a universal head or body ratio.
    ids=s.get("relief_marks",[])
    if not ids: return
    host=tools.profile(p)
    features=[]
    for name in ids:
        if name in guides:
            require(s.get("estimate"),"inferred landmark needs a reason")
        d=table[name] if name in table else guides[name]
        front=intervals(d,"front")
        side=intervals(d,"side")
        require(front and side,f"{name}: need both landmark views")
        x,y=tools.centroid({name:d},name,"front")
        left,right=span([v for row in front.values() for v in row])
        height=max(front)-min(front)+1
        depth=float(np.median([np.mean(span(v)) for h,v in side.items()]))
        features.append((x,y,(right-left)/2,height/2,depth))
    x,y,w,h,z=np.asarray(features).T
    basis=np.exp(-((x[:,None]-x)/w)**2-((y[:,None]-y)/h)**2)
    amplitude=np.linalg.solve(basis,z-host.front(x,y))
    p["relief"]=np.c_[x,y,w,h,amplitude].tolist()
    log["relief"]=dict(ids=ids,targets=features,derived=p["relief"])

def join_panels(work,units,step):
    """Connect only matching outer margins. Never bridge an interior opening."""
    for unit in units.values():
        groups={}
        for name in unit["parts"]:
            a=work[name]
            p=a["p"]
            if p.get("kind")!="panel" or a["spec"].get("free_edge"):
                continue
            key=(a["spec"].get("join",a["record"]["source"]),p["bone"])
            g=groups.setdefault(key,{})
            require(p["side"] not in g,f"{key}: ambiguous panel pairing")
            g[p["side"]]=a
        for key,g in groups.items():
            if len(g)!=2:
                require(not any(v["spec"].get("join") for v in g.values()),f"{key}: missing opposite panel")
                continue
            front,back=g["front"],g["back"]
            def edges(a):
                result={}
                for x,y,z in a["p"]["samples"]:
                    row=result.setdefault(y,[(x,z),(x,z)])
                    row[0]=min(row[0],(x,z))
                    row[1]=max(row[1],(x,z))
                return result
            left,right=edges(front),edges(back)
            require(left.keys()==right.keys(),f"{key}: align seam heights")
            supports=[tools.profile(work[k]["p"]) for k in set(front["under"]+back["under"]) if "rows" in work[k]["p"]]
            walls=[]
            gap=max(front["gap"],back["gap"])
            thick=front["p"]["thickness"]
            for y in sorted(left):
                # The rear and front outer contours must correspond. A
                # single isolated strip cannot establish a second edge.
                for sign,(x,z),(u,b) in zip((-1,1),left[y],right[y]):
                    require(z>b,f"{key}: crossed seam at {y}")
                    length=np.hypot(x-u,z-b)
                    t=np.linspace(0,1,int(np.ceil(length/step))+1)
                    xx=x+(u-x)*t
                    zz=z+(b-z)*t
                    inner=xx-sign*thick
                    for host in supports:
                        if host.lo<=y<=host.hi:
                            cx,r,f,rear=host.fn(y)
                            # Each seam may pass outside the support or in
                            # front/behind it, but may not cut through it.
                            overlap=(zz>rear-gap)&(zz<f+gap)
                            if overlap.any():
                                require(np.all(sign*(inner[overlap]-cx)>=r+gap),
                                    f"{key}: side wall would cross support at y={y}, split or remeasure edge")
                    walls.extend(np.c_[xx,np.full_like(xx,y),zz,inner].tolist())
            require(walls,f"{key}: empty seam")
            front["p"]["side_walls"]=walls
            front["record"]["joined_to"]=back["p"]["id"]
            front["record"]["seam_samples"]=len(walls)


def layout(cfg,table,guides,sources,locks,root,points=None):
    scales={}
    while True:
        try:
            return solve(cfg,table,guides,sources,locks,root,points,scales)
        except tools.ClearanceError as exc:
            name=getattr(exc,"axis",None)
            if name is None: raise
            # Resolve the entire dependency chain. Stop below half a source pixel.
            scale=scales.get(name,1.)/2
            if exc.displacement/2<.5: raise
            scales[name]=scale

def solve(cfg,table,guides,sources,locks,root,points,scales):
    work=collect(cfg,table,guides)
    axes=[a["spec"]["estimate"]["axis_points"] for a in work.values() if a["spec"].get("estimate",{}).get("axis_points")]
    shared_joints={pair[0] for pair in axes}&{pair[1] for pair in axes}
    step=cfg["step"]
    require(step>0 and np.isfinite(step),"invalid sampling step")
    for a in work.values():
        if a["p"].get("kind","profile") in ("profile","shell","cloth"):
            estimate(a,table)
            landmarks.refine(a,points or {},scales.get(a["p"]["id"],1.),shared_joints)
    for a in work.values():
        if a["p"].get("kind")=="cloth" and "rows" in a: hem(a)
    mouths(work)
    constrain(work)
    for n,a in work.items():
        s,p,log=a["spec"],a["p"],a["record"]
        if "rows" not in a:
            detail(a,work,table,locks,step,sources["parts"]["image"])
            landmarks.wrist(a,work,points or {})
            continue
        settle(n,a,work)
        held=surround(a,work,step)
        if p.get("kind")=="cloth": hem_curve(a)
        if s["layer"]=="base" and "bones" in a["guide"] and p.get("kind","profile")=="profile" and not s.get("face"):
            # Splats go around the bones. Sections trimmed or widened by observation move them along.
            p.update(bones=a["guide"]["bones"],bone_rows=[[y,*span(q),*span(intervals(a["guide"],"side")[y])]
                     for y,q in intervals(a["guide"],"front").items()])
        if "host" in p:
            side=p.pop("side")
            tools.mount(p,tools.profile(work[p["host"]]["p"]),a["gap"],side,log)
        if s.get("face"):
            p.update(face=tools.measured_face(s,table,root,sources,log),surface="plain",contact=0,paint={"views":[]})
            tools.resolve_face_depth(p,step,log)
        anatomy(p,s,table,guides,log)
        if p.get("kind")=="cloth": opening(a)
        for k in a["under"]:
            if k in held or "rows" not in work[k]["p"]: continue
            try:
                tools.enclose(p,work[k]["p"],a["gap"],a["band"])
            except tools.ClearanceError as exc:
                if work[k]["spec"].get("estimate",{}).get("axis_points"):
                    exc.axis=k
                    exc.displacement=max(abs(e["landmark_proposal"][0]-e["initial"][0])
                        for e in work[k]["proof"].values() if "landmark_proposal" in e)
                raise
        for y,l,r,b,f in p["rows"]:
            a["rows"][y]=[l,r,b,f]
            a["proof"][y]["resolved"]=[l,r,b,f]
    profiles={n:tools.profile(a["p"]) for n,a in work.items() if "rows" in a["p"]}
    # Check declared visibility after solving all layers. Never erase a foreground
    # observation or fix an impossible cover by cutting generated samples.
    for n,a in work.items():
        if "proof" not in a or not a["under"]: continue
        sheet=None
        if a["p"].get("opening"):
            from shared.cloth import Sheet
            sheet=Sheet(a["p"],tools.profile(a["p"]))
        for k,b in work.items():
            if k==n or "proof" not in b: continue
            declared=k in a["under"]
            if not declared and b["p"]["layer"]!="base": continue
            for y,e in b["proof"].items():
                if y not in a["rows"] or not e["visible"]: continue
                l,r=a["rows"][y][:2]
                # A boundary drawn within one spacing of the points cannot be told apart in the model.
                if declared and min(y-min(a["rows"]),max(a["rows"])-y)<step: continue
                overlap=[(max(x,l),min(z,r)) for x,z in e["visible"] if x<r and z>l]
                if not overlap: continue
                if not declared or not shared(a,y):
                    # Reject only a proven obstruction, not a mere overlap of boxes.
                    outer=profiles[n]
                    inner=profiles[k]
                    xs=np.concatenate([np.arange(x,z)+.5 for x,z in overlap])
                    xs=xs[(xs<r)&(xs<b["rows"][y][1])]
                    if not len(xs): continue
                    yy=np.full_like(xs,y)
                    blocked=outer.front(xs,yy)>inner.front(xs,yy)
                    if not blocked.any(): continue
                    overlap=[(x,x) for x in xs[blocked]]
                if sheet is not None:
                    c,w=(l+r)/2,(r-l)/2
                    limits=[c-w*np.sin(np.radians(sheet.end_gap(y)))**sheet.p.power,
                            c+w*np.sin(np.radians(sheet.gap(y)))**sheet.p.power]
                    require(all(limits[0]<=x+np.spacing(float(abs(x))) and z<=limits[1]+np.spacing(float(abs(z))) for x,z in overlap),f"{n}: aperture hides {k} at {y}")
                else:
                    raise ValueError(f"{n}: closed cover would hide visible {k} at {y}. Check cover span or use panels")
    join_panels(work,cfg["wardrobe"],step)
    parts=[a["p"] for a in work.values()]
    design={k:cfg[k] for k in ("frame","step","reference","projection","seed") if k in cfg}
    design["parts"]=parts
    groups={k:v["parts"] for k,v in cfg["wardrobe"].items()}
    worn={n for group in groups.values() for n in group}
    trace=dict(mode="new",parts={n:a["record"] for n,a in work.items()},sources=sources,
               wardrobe=cfg["wardrobe"],units=dict(body=[n for n in work if n not in worn],**groups))
    return design,trace

def one_run(root,sources,sheet,measured):
    """Every input must come from this drawing, this measurement and this folder. Nothing from earlier work."""
    own=(root.resolve(),Path(__file__).resolve().parents[1])
    for name,proof in sources.items():
        for f,digest in proof.get("inputs",{}).items():
            p=Path(f).resolve()
            require(any(d in p.parents for d in own),f"{name}: {p} lies outside this work folder. Measure it anew from the drawing")
            require(p.name!="parts.json" or digest==measured,f"{name}: made from another measurement, {p}")
        if "image" in proof:
            require(proof["inputs"][proof["image"]]==sheet,f"{name}: made from another drawing")

def plan(file,project,reason):
    root=file.parent
    cfg=tools.read(file)
    number=1
    while (project/f"v{number}").exists(): number+=1
    require(number<=3,"two corrections already used")
    if number>1:
        prior=project/f"v{number-1}"
        require(reason and (prior/"audit.json").exists(),"finish prior assembly and describe the cause")
        review=tools.read(prior/"review.json")
        require(review.get("cause") and review.get("evidence"),"review prior render before correction")
    else: require(not reason,"first run does not take a correction")
    raw,proof=tools.verified(root/cfg["measurements"])
    if proof.get("mode")=="masks":
        import regions
        regions.inspect_masks(root/cfg["measurements"],cfg,proof)
    else:
        require(cfg.get("legacy_strokes") is True,"new plans require inspected masks")
    table=evidence(raw)
    sources={"parts":proof,"intent":{"inputs":{str(file):tools.digest(file)}}}
    guides={}
    if "guides" in cfg:
        # The skeleton body and hand-reasoned guides may come from separate files.
        files=cfg["guides"] if isinstance(cfg["guides"],list) else [cfg["guides"]]
        measured_marks=tools.read(Path(proof["marks"]))
        for i,f in enumerate(files):
            key="guides" if len(files)==1 else f"guides/{i}"
            data,sources[key]=tools.verified(root/f)
            more=evidence(data)
            if proof.get("mode")=="masks":
                # Hidden bodies come from the skeleton, never from an outline drawn by hand.
                made=any(Path(p).name=="body.json" and Path(p).parent.name=="assets" for p in sources[key]["inputs"])
                hidden={s["estimate"]["guide"] for s in cfg["parts"] if s["layer"]=="base" and "guide" in s.get("estimate",{})}
                require(made or not hidden&set(more),f"{f}: make the hidden body with the body command")
            require(not set(more)&(set(table)|set(guides)),"inference guides must have distinct IDs")
            guides.update(more)
            guide_marks=tools.read(Path(sources[key]["marks"]))
            require(measured_marks.get("frame")==guide_marks.get("frame")==cfg["frame"],"guide frame does not match drawing")
            for view in ("front","side","back"):
                if view in guide_marks and view in measured_marks:
                    for k in ("origin","facing"):
                        require(guide_marks[view].get(k)==measured_marks[view].get(k),"guide axes differ")
    locks={}
    for k,v in cfg.get("lock_files",{}).items():
        locks[k],sources["locks/"+k]=tools.verified(root/v)
    points=landmarks.bind(cfg,root,proof,sources) if "landmarks" in cfg else {}
    one_run(root,sources,proof["inputs"][proof["image"]],tools.digest(root/cfg["measurements"]))
    design,trace=layout(cfg,table,guides,sources,locks,root,points)
    if proof.get("mode")=="masks":
        trace["mask_regions"]={k:d["regions"] for k,d in table.items()}
        trace["excluded"]=cfg.get("excluded",{})
        for p in design["parts"]:
            n=p["id"]
            source=trace["parts"][n]["source"]
            if source in table and not p.get("face") and "views" not in p.get("paint",{}):
                require(p.get("paint",{}).get("observed_runs")==table[source]["visible"],
                        n+": material lost observed intervals")
    if "reference" in cfg and not cfg["reference"].get("sheet"):
        raise ValueError("reference sheet required")
    if "reference" in cfg:
        ref=(root/cfg["reference"]["sheet"]).resolve()
        require(tools.digest(ref)==proof["inputs"][proof["image"]],"reference differs from measurement")
    if "projection" in cfg:
        require(tools.digest(root/cfg["projection"]["sheet"])==proof["inputs"][proof["image"]],"projection differs from measurement")
    trace.update(version=number,correction=reason)
    if number>1:
        old=tools.read(project/f"v{number-1}"/"measurement.json")
        require(old["sources"]["parts"]["image"]==proof["image"] and
                old["sources"]["parts"]["inputs"][proof["image"]]==proof["inputs"][proof["image"]],
                "cannot change the reference during correction")
        missing=set(old["parts"])-set(trace["parts"])
        require(not missing or all(cfg.get("replaced",{}).get(k) in trace["parts"] for k in missing),
                f"missing parts without replacements: {missing}")
    folder=project/f"v{number}"
    folder.mkdir(parents=True)
    save(folder/"observations.json",table)
    save(folder/"estimates.json",guides)
    tools.save(design,trace,file,folder)
    save(folder/"checksums.json",{f:tools.digest(folder/f) for f in
        ("measurement.json","observations.json","estimates.json","design.json","plan.json")})
    print(folder)

def main():
    cli=argparse.ArgumentParser()
    sub=cli.add_subparsers(dest="cmd",required=True)
    for cmd in ("views","detect","segment","measure","body","plan","build","review","dress"):
        p=sub.add_parser(cmd)
        p.add_argument("path",type=Path)
        if cmd in ("views","detect","segment","measure","body","plan","review"): p.add_argument("out",type=Path)
        if cmd=="detect":
            p.add_argument("--runtime",type=Path,required=True)
            p.add_argument("--device",choices=("cpu","cuda"),required=True)
        if cmd=="segment":
            p.add_argument("--runtime",type=Path,required=True)
            p.add_argument("--grid",type=int,required=True)
        if cmd=="dress": p.add_argument("out",type=Path); p.add_argument("units",nargs="*")
        if cmd=="plan": p.add_argument("--correction")
    a=cli.parse_args()
    path=a.path.resolve()
    if a.cmd in ("build","review","dress"):
        for key,digest in tools.read(path/"checksums.json").items():
            require(tools.digest(path/key)==digest,f"{key} changed after planning")
    if a.cmd=="views":
        import regions
        regions.views(path,a.out.resolve())
    elif a.cmd=="detect":
        landmarks.detect(path,a.out.resolve(),a.runtime.resolve(),a.device)
    elif a.cmd=="segment":
        import regions
        regions.segment(path,a.out.resolve(),a.runtime.resolve(),a.grid)
    elif a.cmd=="measure":
        require(not a.out.exists(),"use a new measurement folder")
        if "regions" in tools.read(path):
            import regions
            regions.measure(path,a.out.resolve())
        else:
            subprocess.run([sys.executable,"-B",str(MODEL/"measure_parts.py"),str(path),str(a.out.resolve())],check=True)
        raw,_=tools.verified(a.out/"parts.json")
        save(a.out/"observations.json",evidence(raw))
    elif a.cmd=="body":
        import skeleton
        skeleton.run(path,a.out.resolve())
    elif a.cmd=="plan":
        plan(path,a.out.resolve(),a.correction)
    elif a.cmd=="dress":
        trace=wardrobe.unit_plan(path)
        require(set(a.units)<=set(trace["wardrobe"]),"unknown unit")
        body=path/"units/body/static.ply"
        original=tools.digest(body)
        target=a.out.resolve()
        target.mkdir(parents=True)
        save(target/"selection.json",dict(base=str(path/"set/base.json"),
            items=[str(path/"set/items"/(u+".json")) for u in a.units]))
        wardrobe.dress(path/"set/body_only.json",target/"bare")
        report=wardrobe.dress(target/"selection.json",target/"dressed",target/"bare")
        require(tools.digest(body)==original,"base changed")
        require(not report["problems"],str(report["problems"]))
    elif a.cmd=="build":
        trace=wardrobe.unit_plan(path)
        for unit in trace["units"]:
            if not (path/"units"/unit).exists(): wardrobe.make_unit(path,unit)
        wardrobe.assemble_units(path)
    else:
        trace=wardrobe.unit_plan(path)
        report=tools.read(path/"audit.json")
        review=tools.read(a.out)
        for key in ("front","side","back","quarter","face","outfit","bare","collisions","cause","evidence"):
            require(review.get(key),f"missing review {key}")
        review.update(unresolved=report.get("unfinished",{}),metrics=report.get("fidelity",{}),
                      remaining=3-trace["version"])
        if trace["version"]>1:
            old=tools.read(path.parent/f"v{trace['version']-1}"/"review.json")
            review["metric_change"]={v:values["shows"]-old["metrics"][v]["shows"]
                for v,values in review["metrics"].items() if v in old["metrics"] and "shows" in values and "shows" in old["metrics"][v]}
        save(path/"review.json",review)
        print(json.dumps(review,ensure_ascii=False))

if __name__=="__main__":
    main()
