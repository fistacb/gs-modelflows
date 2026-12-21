"""Fit a reusable, measured outfit from an audited static build to a wardrobe body."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator

import character_layers  # locate installed shared modules
import character_audit
from shared.ply_io import splat_ply_bytes


def load(folder):
    character_audit.read(folder)
    meta = json.loads((folder/"parts.json").read_text(encoding="utf-8"))
    if (folder/"audit.json").exists():
        if json.loads((folder/"audit.json").read_text(encoding="utf-8"))["status"] != "passed":
            raise ValueError("Unapproved input: "+str(folder))
    raw = (folder/"static.ply").read_bytes().split(b"end_header\n",1)[1]
    data = np.frombuffer(raw,"<f4").reshape(-1,17)
    blocks = {}
    for k,p in meta["parts"].items():
        a = data[p["start"]:p["stop"]]
        if hashlib.sha256(a.tobytes()).hexdigest()!=p["hash"]:
            raise ValueError("Stale part: "+k)
        blocks[k] = a
    return meta,blocks


def xyz(a,frame):
    x,floor,unit = frame
    return a[:,[0,2,1]].astype(float)*[unit,-unit,-unit]+[x,floor,0]


def measure(meta, blocks):
    anchors = meta["wardrobe"]["anchors"]
    bones = meta["rig"].get("bones",{})
    def rows(k):
        return np.array(meta["parts"][anchors[k]]["rows"],float)
    torso = rows("chest")
    top,end = torso[[0,-1],0]
    grid = np.linspace(top,end,201)
    bands = PchipInterpolator(torso[:,0],torso[:,1:])(grid)
    widths = bands[:,1]-bands[:,0]
    wi = 82+widths[82:136].argmin()
    ci = 18+widths[18:wi].argmax()
    def section(i):
        l,r,b,f = bands[i]
        w,d = r-l,f-b
        if min(w,d)<=0:
            raise ValueError("Empty fitting section")
        return dict(y=grid[i],center=(l+r)/2,width=w,depth=d,
                    circumference=np.pi*(3*(w+d)-np.sqrt((3*w+d)*(w+3*d)))/2)
    def joint(k):
        if k in bones and "head" in bones[k]:
            return bones[k]["head"][:2]
        y,l,r,_,_ = rows(k)[0]
        return [(l+r)/2,y]
    result = dict(waist=section(wi),chest=section(ci),top=top,limbs={})
    for side in ("_L","_R"):
        for first,nxt in (("upper_arm","forearm"),("forearm","hand"),("thigh","shin"),("shin","foot")):
            k = first+side
            a,b = np.array([joint(k),joint(nxt+side)])
            length = np.linalg.norm(b-a)
            if length<1e-6:
                raise ValueError("Coincident joints: "+k)
            tangent = (b-a)/length
            pts = xyz(blocks[anchors[k]],meta["frame"])
            radial = (pts[:,:2]-a)@np.array([-tangent[1],tangent[0]])
            result["limbs"][k] = dict(start=a.tolist(),end=b.tolist(),length=length,
                width=np.ptp(radial),depth=np.ptp(pts[:,2]))
    result["neck_width"] = np.max(rows("neck")[:,2]-rows("neck")[:,1])
    result["shoulders"] = np.linalg.norm(np.subtract(joint("upper_arm_L"),joint("upper_arm_R")))
    return result


def axes(spec):
    a,b = np.array([spec["start"],spec["end"]])
    u = (b-a)/spec["length"]
    return a,np.array([u,[-u[1],u[0]]]).T


def sleeve(pts,source,target,width):
    a,rot = axes(source)
    b,new = axes(target)
    uv = (pts[:,:2]-a)@rot
    span = np.ptp(uv[:,1])
    uv[:,1] -= (uv[:,1].min()+uv[:,1].max())/2
    scale = max(width,target["width"]*1.1)/span
    depth = max(width,target["depth"]*1.1)/np.ptp(pts[:,2])
    stretch = target["length"]/source["length"]
    uv *= [stretch,scale]
    return np.c_[b+uv@new.T,pts[:,2]*depth],max(stretch,scale,depth)


def outline(pts, y, band):
    local = pts[abs(pts[:,1]-y)<=band]
    return np.ptp(local[:,0]) if len(local) else 0.


def seat(pts,host,spacing,gap,flex_top=0):
    """Translate a rigid accessory just enough to clear its full overlapping footprint."""
    from scipy.spatial import cKDTree
    face = host[host[:,2]>=np.median(host[:,2])]
    dist,index = cKDTree(face[:,:2]).query(pts[:,:2],k=6)
    overlap = dist[:,0]<spacing
    if not overlap.any():
        raise ValueError("Accessory outside support surface")
    surface = face[index[overlap],2].max(axis=1)
    shift = float((surface+gap-pts[overlap,2]).max())
    pts[:,2] += shift
    if not 0<=flex_top<=1:
        raise ValueError("flex_top must be a fraction of the accessory height")
    if flex_top:
        h=(pts[:,1]-pts[:,1].min())/max(np.ptp(pts[:,1])*flex_top,1e-8)
        pull=np.minimum(0,surface+gap-pts[overlap,2])
        pts[overlap,2]+=np.clip(1-h[overlap],0,1)**2*pull
    return dict(shift=shift,remaining=float(np.maximum(0,surface-pts[overlap,2]).max()),
                coverage=float(overlap.mean()))


def fit(source,target,pattern,out):
    ref,old = load(source)
    meta,base = load(target)
    src,dst = measure(ref,old),measure(meta,base)
    shells = pattern["shells"]
    sleeves = pattern["sleeves"]
    attached = pattern["attachments"]
    ids = shells+list(sleeves)+list(attached)
    if len(ids)!=len(set(ids)) or not set(ids)<=set(ref["wardrobe"]["garments"]):
        raise ValueError("Choose unique garment parts only")
    if set(ids)&set(meta["wardrobe"]["base"]):
        raise ValueError("Cannot replace body parts")
    keep = set(pattern.get("keep",[]))
    keep.update(k for k in meta["wardrobe"]["garments"] if meta["parts"][k]["bone"] in pattern.get("keep_bones",[]) and k not in ids)
    unknown=set(meta["wardrobe"]["garments"])-set(ids)-keep-set(pattern.get("replace",[]))
    if unknown:
        raise ValueError("Choose keep or replace for: "+str(sorted(unknown)))
    if keep&set(ids) or not keep<=set(meta["wardrobe"]["garments"]):
        raise ValueError("Invalid retained garment")
    spec = np.array(pattern["sections"],float)
    if (spec.ndim!=2 or spec.shape[1]!=3 or len(spec)<4 or not np.isfinite(spec).all()
            or (np.diff(spec[:,0])<=0).any() or (spec[:,1:]<=0).any()):
        raise ValueError("Expected increasing [height,width,depth] design sections")
    sy,sw,sd = spec.T
    waist = pattern["waist_y"]
    if not sy[0]<waist<sy[-1]:
        raise ValueError("Waist outside reference")
    refw = np.interp(waist,sy,sw)
    w = dst["waist"]["width"]*pattern["ease"]
    if not 1<=pattern["ease"]<=1.6 or not 0<pattern["tolerance"]<=.2:
        raise ValueError("Invalid ease or tolerance")
    unit = w/refw
    center = dst["waist"]["center"]
    # Vertical fit above the belt follows the body. Below it the drawing sets the length.
    wy = dst["waist"]["y"]
    top = dst["top"]-dst["neck_width"]*pattern.get("neck_overlap",0)
    def height(y):
        return wy+(y-waist)*np.where(y<waist,(wy-top)/(waist-sy[0]),unit)
    points = {k:xyz(old[k],ref["frame"]) for k in ids}
    def envelope(names):
        return np.vstack([points[k] for k in names])
    body = envelope(shells)
    belt = points[pattern["belt"]]
    by = (belt[:,1].min()+belt[:,1].max())/2
    def design_y(y):
        return np.interp(y,[body[:,1].min(),by,body[:,1].max()],[sy[0],waist,sy[-1]])
    # Register the source outline to the pattern at independent cross sections.
    knots = np.interp(sy,[sy[0],waist,sy[-1]],[body[:,1].min(),by,body[:,1].max()])
    band = np.ptp(body[:,1])*.012
    ty = height(sy)
    chest = np.array(meta["parts"][meta["wardrobe"]["anchors"]["chest"]]["rows"])
    l,r,b,f = PchipInterpolator(chest[:,0],chest[:,1:])(ty.clip(chest[0,0],chest[-1,0])).T
    # Size the pattern against the limiting torso section, not just the narrowest belt.
    upper = (sy>=pattern["chest_start"]) & (sy<=waist)
    required = np.max((r-l)[upper]*1.04/sw[upper])
    unit = max(unit,required)
    ty = height(sy)
    if unit*refw > dst["waist"]["width"]*pattern["max_ease"]:
        raise ValueError("Torso requires more waist ease than allowed")
    dense = np.unique(np.r_[knots,np.linspace(knots[0],knots[-1],90)])
    sizes = np.array([np.ptp(body[abs(body[:,1]-y)<=band],axis=0) for y in dense])
    if (sizes[:,[0,2]]<=0).any():
        raise ValueError("Gap in source garment")
    samples = np.interp(dense,knots,sy)
    l,r,b,f = PchipInterpolator(chest[:,0],chest[:,1:])(height(samples).clip(chest[0,0],chest[-1,0])).T
    width = np.maximum(np.interp(samples,sy,sw)*unit,(r-l)*1.04)
    depth = np.maximum(np.interp(samples,sy,sd)*unit,(f-b)*1.06)
    fx = PchipInterpolator(dense,width/sizes[:,0])
    fz = PchipInterpolator(dense,depth/sizes[:,2])
    coords,scales = {},{}
    origin = src["waist"]["center"]
    for name in shells:
        x,y,z = points[name].T
        coords[name] = np.c_[center+(x-origin)*fx(y),height(design_y(y)),z*fz(y)]
        scales[name] = np.maximum(fx(y),fz(y))
    for name,px in sleeves.items():
        joint = ref["parts"][name]["bone"]
        coords[name],scales[name] = sleeve(points[name],src["limbs"][joint],dst["limbs"][joint],px*unit)
    mounts = {}
    for name,rule in attached.items():
        pts = points[name]
        x,y,z = pts.T
        anchor = np.array(rule.get("anchor",[.5,.5,.5]))
        pivot = pts.min(0)+anchor*np.ptp(pts,axis=0)
        h = pivot[1].clip(knots[0],knots[-1])
        scale = rule["width"]*unit/np.ptp(x) if "width" in rule else fx(h)
        dest = np.array([center+(pivot[0]-origin)*fx(h),height(design_y(h)),pivot[2]*fz(h)])
        if "at" in rule:
            dest[:2] = [center+rule["at"][0]*unit,height(rule["at"][1])]
        if rule.get("mount"):
            # Project the suspension point to the nearest patch of the fitted host.
            host = coords[rule["mount"]]
            dist = np.linalg.norm(host[:,:2]-dest[:2],axis=1)
            face = host[dist<=np.partition(dist,39)[39],2]
            dest[2] = face.max()+unit*rule.get("stand_off",0)
        coords[name] = (pts-pivot)*scale+dest
        scales[name] = scale
        if rule.get("mount"):
            mounts[name] = seat(coords[name],coords[rule["mount"]],unit*2,unit*rule.get("stand_off",0),rule.get("flex_top",0))
    actual = np.vstack([coords[k] for k in shells])
    checks = []
    def check(key,expected,got):
        checks.append(dict(key=key,expected=float(expected),actual=float(got),
                           error=float(abs(got/expected-1))))
    for y,expected in pattern["checks"]:
        check("width@"+str(y),expected*unit,outline(actual,height(y),unit*1.6))
    check("hem/waist",max(sw)/refw,np.ptp(actual[:,0])/np.ptp(coords[pattern["belt"]][:,0]))
    check("length",unit*(sy[-1]-waist),actual[:,1].max()-wy)
    for name,px in sleeves.items():
        a,rot = axes(dst["limbs"][ref["parts"][name]["bone"]])
        check(name,px*unit,np.ptp(((coords[name][:,:2]-a)@rot)[:,1]))
    for y,expected in pattern.get("depth_checks",[]):
        check("depth@"+str(y),expected*unit,outline(actual[:,[2,1,0]],height(y),unit*1.6))
    from shared.outfits import sleeve_clearance
    contact = {}
    skirts = [k for k in shells if ref["parts"][k].get("outfit_physics")=="skirt"]
    if skirts:
        floor = np.vstack([coords[k] for k in skirts])[:,[0,2,1]]
        for k in sleeves:
            arm = coords[k][:,[0,2,1]]
            before = sleeve_clearance(floor,arm,unit*.6,correct=True)
            after = sleeve_clearance(floor,arm,unit*.6)
            contact[k] = dict(before=before,after=after)
            coords[k] = arm[:,[0,2,1]]
    for name,rule in attached.items():
        if "width" in rule:
            check("width:"+name,rule["width"]*unit,np.ptp(coords[name][:,0]))
    failed = [c["key"] for c in checks if c["error"]>pattern["tolerance"]]
    for k,record in mounts.items():
        if record["remaining"]>unit*.01 or record["coverage"]<.5:
            failed.append("mount:"+k)
    for k,record in contact.items():
        if record["after"]>unit*.05 or record["before"]>unit*sleeves[k]*.25:
            failed.append("contact:"+k)
    out.mkdir(parents=True,exist_ok=False)
    def write(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    write("fit.json",dict(body=dst,source=src,contact=contact,mounts=mounts,checks=checks,review=failed,unit=unit))
    overlay(out,actual,center,ty,sw*unit,unit)
    if failed:
        write("audit.json",dict(status="failed",review=failed))
        raise ValueError("Pattern review required: "+str(failed))
    parts,layers,blocks = {},{},[]
    start = 0
    for k in meta["wardrobe"]["base"]+[n for n in base if n in keep]+ids:
        changed = k in coords
        g = ref if changed else meta
        p = dict(g["parts"][k])
        block = base[k] if not changed else old[k].copy()
        if changed:
            pos = coords[k]
            cx,floor,size = meta["frame"]
            block[:,:3]=((pos-[cx,floor,0])/[size,-size,-size])[:,[0,2,1]]
            ratio = scales[k]*ref["frame"][2]/size
            block[:,10:13]+=np.log(np.asarray(ratio).reshape(-1,1))
            x,y,z = pos.T
            if k in sleeves and skirts:
                p["clearance"] = dict(parts=skirts,margin=.6*unit/size)
            p["rows"] = [[y[s].mean(),x[s].min(),x[s].max(),z[s].min(),z[s].max()]
                         for s in np.array_split(y.argsort(),min(12,len(y)))]
        for layer,indices in g["layers"].items():
            if p["index"] in indices:
                layers.setdefault(layer,[]).append(len(parts))
        p.update(index=len(parts),start=start,stop=start+len(block),
                 hash=hashlib.sha256(block.tobytes()).hexdigest())
        blocks.append(block)
        start+=len(block)
        parts[k]=p
    meta.update(parts=parts,layers=layers)
    meta["wardrobe"].update(selected=pattern["name"],garments=list(parts)[len(meta["wardrobe"]["base"]):])
    if meta.get("face_fit",{}).get("keys"):
        shutil.copyfile(target/"face_keys.npz",out/"face_keys.npz")
    write("parts.json",meta)
    data=np.vstack(blocks)
    (out/"static.ply").write_bytes(splat_ply_bytes(data))
    character_audit.read(out)
    character_layers.preview(data,out/"preview.png")
    write("audit.json",dict(status="passed"))


def overlay(out,points,cx,ys,widths,unit):
    img=Image.new("RGB",(640,760),"#23283a")
    draw=ImageDraw.Draw(img)
    scale=min(560/max(widths),670/np.ptp(ys))
    for j in range(670):
        y=ys[0]+j/scale
        if y>ys[-1]:
            break
        xs=points[abs(points[:,1]-y)<=unit,0]
        if len(xs):
            draw.line((320+(xs.min()-cx)*scale,60+j,320+(xs.max()-cx)*scale,60+j),fill="#5379aa")
    for side in [-1,1]:
        draw.line([(320+side*w*scale/2,60+(y-ys[0])*scale) for w,y in zip(widths,ys)],
                  fill="#ffe290",width=3)
    draw.text((22,18),"DESIGN  /  gold      FIT  /  blue",fill="white")
    img.save(out/"outline.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ["source","target","pattern","out"]:
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    fit(args.source,args.target,json.loads(args.pattern.read_text(encoding="utf-8-sig")),args.out)
