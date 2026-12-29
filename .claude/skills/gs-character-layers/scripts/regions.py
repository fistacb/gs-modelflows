"""CPU MobileSAM proposals. IDs are local to each view, never semantic labels."""
from pathlib import Path
import json, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from shared.size_report import rgb
from measured_design import read, digest

HASHES={"encoder":"580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749",
        "decoder":"8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe"}
VIEWS=("front","side","back")

def check(ok,msg):
    if not ok: raise ValueError(msg)

def write(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def sessions(runtime):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads= min(4, os.cpu_count() or 1)
    for name,h in HASHES.items():
        path=runtime/(name+".onnx")
        check(digest(path)==h,"unexpected MobileSAM export: "+name)
        yield ort.InferenceSession(str(path),options,providers=["CPUExecutionProvider"])

def propose(pic,fg,models,grid,prompts):
    enc,dec=models
    w,h=pic.size
    size=tuple(round(n*1024/max(w,h)) for n in (w,h))
    emb=enc.run(None,{"input_image":np.asarray(pic.resize(size,Image.Resampling.BILINEAR),np.float32)})[0]
    queries=[]
    nx,ny=[max(1,round(n*grid/max(w,h))) if grid else 0 for n in (w,h)]
    for y in np.arange(ny)+.5:
        for x in np.arange(nx)+.5:
            i,j=int(x*w/nx),int(y*h/ny)
            if fg[j,i]: queries.append([[i,j,1]])
    found=[]
    for q,pts in enumerate(queries+prompts):
        check(pts and any(p[2]==1 for p in pts) and all(0<=x<w and 0<=y<h and l in (0,1) for x,y,l in pts),"invalid local prompt")
        points=np.asarray(pts+[[0,0,-1]],np.float32)
        masks,scores=dec.run(["masks","iou_predictions"],dict(image_embeddings=emb,
            point_coords=(points[None,:,:2]*np.float32(size)/[w,h]).astype("f"),
            point_labels=points[None,:,2],mask_input=np.zeros((1,1,256,256),"f"),
            has_mask_input=np.zeros(1,"f"),orig_im_size=np.float32([h,w])))
        for logits,score in zip(masks[0],scores[0]):
            m=(logits>0)&fg
            if not all(m[int(y),int(x)]==l for x,y,l in pts): continue
            found.append((q>=len(queries),float(score),m,pts))
    kept=[]
    for manual,score,m,pts in sorted(found,key=lambda a:a[:2],reverse=True):
        area=int(m.sum())
        if not area: continue
        if any(np.array_equal(m,k) or (not manual and min(area,n)>=.9*max(area,n)
               and np.count_nonzero(m&k)>=.9*np.count_nonzero(m|k)) for k,n,_ in kept): continue
        kept.append((m,area,dict(score=score,points=pts)))
    return kept

def gallery(pic,items,out,v):
    for i,(mask,area,meta) in enumerate(items):
        if i%20==0: page=Image.new("RGB",(900,1000),"white")
        a=np.array(pic)
        a[~mask]=a[~mask]//5+200
        a[mask&~nd.binary_erosion(mask)]=[255,0,64]
        tile=Image.fromarray(a)
        if "zoom" in meta:
            tile=tile.crop(meta["zoom"])
            k=min(178/tile.width,222/tile.height)
            tile=tile.resize((max(1,int(tile.width*k)),max(1,int(tile.height*k))))
        tile.thumbnail((178,222))
        x,y=(i%5)*180,(i%20//5)*250
        page.paste(tile,(x+(180-tile.width)//2,y+22))
        ImageDraw.Draw(page).text((x+10,y+3),f"{v} #{i+1}  {area}px",fill="black")
        if i%20==19 or i==len(items)-1: page.save(out/f"{v}-{i//20+1}.png")

def figure(cfg,im,v):
    """The part of the sheet that shows one view, and what of it is not background."""
    view=cfg[v]
    l,t,r,b=view["crop"]
    check(0<=l<r<=im.width and 0<=t<b<=im.height,"bad crop")
    crop=np.asarray(im)[t:b,l:r]
    fg=crop[:,:,3]>127
    settings={**cfg,**view}
    if "background" in settings:
        fg &= np.abs(crop[:,:,:3].astype(float)-rgb(settings["background"])).sum(2)>settings.get("threshold",40)
        fg=nd.binary_fill_holes(fg)&(crop[:,:,3]>127)
    elif fg.all():
        raise ValueError("opaque image requires background color")
    check(fg.any(),v+": empty view")
    return fg

def mirrored(a,b):
    """Sum of two x positions, in pixel edges, at which a covers most of b turned left to right."""
    n=a.shape[1]+b.shape[1]
    # Row by row correlation of a with the mirror of b is a plain convolution of both.
    both=np.fft.irfft((np.fft.rfft(a.astype(float),n,axis=1)*np.fft.rfft(b.astype(float),n,axis=1)).sum(0),n)
    best=np.flatnonzero(np.rint(both)==np.rint(both).max())
    return float(best.mean())+1

def frame(cfg,im):
    """Axes, floor and height read from the silhouettes. Nobody enters them by eye."""
    check("front" in cfg,"front view required")
    masks={v:figure(cfg,im,v) for v in VIEWS if v in cfg}
    low=max(cfg[v]["crop"][1] for v in masks); high=min(cfg[v]["crop"][3] for v in masks)
    rows={v:np.flatnonzero(m.any(1))+cfg[v]["crop"][1] for v,m in masks.items()}
    left={v:cfg[v]["crop"][0] for v in masks}
    origin={"front":left["front"]+mirrored(masks["front"],masks["front"])/2}
    if "back" in masks:
        level=lambda v:masks[v][low-cfg[v]["crop"][1]:high-cfg[v]["crop"][1]]
        origin["back"]=left["front"]+left["back"]+mirrored(level("front"),level("back"))-origin["front"]
    if "side" in masks:
        # Depth zero is a convention shared by all parts. The middle of the figure keeps it inside the body.
        m=masks["side"]; m=m[m.any(1)]
        middle=(m.argmax(1)+m.shape[1]-m[:,::-1].argmax(1))/2
        origin["side"]=left["side"]+float(np.round(np.median(middle)*2)/2)
    top,floor=int(rows["front"][0]),int(rows["front"][-1])+1
    return dict(frame=[origin["front"],floor,floor-top],origin=origin,
                span={v:[int(y[0]),int(y[-1])+1] for v,y in rows.items()})

def views(path,out):
    """Complete a draft of crops, background and prompts with measured axes."""
    cfg=read(path)
    sheet=(path.parent/cfg["sheet"]).resolve()
    found=frame(cfg,Image.open(sheet).convert("RGBA"))
    given=[k for k in ("frame",) if k in cfg]+[v for v in VIEWS if "origin" in cfg.get(v,{})]
    check(not given,"measured, not entered: "+", ".join(given))
    cfg["frame"]=found["frame"]
    for v,x in found["origin"].items(): cfg[v]["origin"]=x
    cfg["sheet"]=os.path.relpath(sheet,out.parent).replace("\\","/")
    write(out,cfg)
    print(json.dumps(found))

def segment(path,out,runtime,grid):
    cfg=read(path)
    check(grid>0,"check grid")
    sheet=(path.parent/cfg["sheet"]).resolve()
    found=frame(cfg,Image.open(sheet).convert("RGBA"))
    check(list(cfg.get("frame",[]))==found["frame"] and all(cfg[v].get("origin")==x for v,x in found["origin"].items()),
          f"frame and origins differ from the drawing, use the views command: {found}")
    models=tuple(sessions(runtime))
    im=Image.open(sheet).convert("RGBA")
    out.mkdir(parents=True)
    manifest=dict(model=HASHES,grid=grid,inputs={str(p):digest(p) for p in (path,sheet)},config=str(path),views={})
    for v in VIEWS:
        if v not in cfg: continue
        view=cfg[v]
        l,t,r,b=view["crop"]
        fg=figure(cfg,im,v)
        pic=im.crop((l,t,r,b)).convert("RGB")
        items=propose(pic,fg,models,grid,view.get("prompts",[]))
        for zoom in view.get("zooms",[]):
            # The model sees a fixed number of pixels, so small features need a crop of their own.
            x,y,u,z=zoom["crop"]
            check(0<=x<u<=r-l and 0<=y<z<=b-t and zoom["prompts"],"zoom needs a crop inside the view and prompts")
            inside=[[[i-x,j-y,k] for i,j,k in q] for q in zoom["prompts"]]
            for m,area,meta in propose(pic.crop((x,y,u,z)),fg[y:z,x:u],models,0,inside):
                full=np.zeros_like(fg); full[y:z,x:u]=m
                items.append((full,area,dict(meta,points=[[i+x,j+y,k] for i,j,k in meta["points"]],zoom=zoom["crop"])))
        check(items,f"{v}: no candidates, refine grid or prompts")
        # Explicitly expose any foreground missed by all proposals for review.
        residual=fg & ~np.logical_or.reduce([m for m,_,_ in items])
        if residual.any(): items.append((residual,int(residual.sum()),dict(residual=True)))
        gallery(pic,items,out,v)
        file=out/(v+".npz")
        np.savez_compressed(file,bits=np.packbits([fg]+[m for m,_,_ in items],axis=2))
        manifest["views"][v]=dict(sha256=digest(file),candidates=[meta for _,_,meta in items])
        print(v,len(items),flush=True)
    write(out/"regions.json",manifest)
    write(out/"assignment.json",dict(regions="regions.json",sha256=digest(out/"regions.json"),
        views={v:[] for v in manifest["views"]}))


def sides(parts,front):
    """A part wholly on one side of the body in front is on the other side of the sheet from behind."""
    for name,d in parts.items():
        if not {"front","back"}<=set(d["visible"]): continue
        ends=[]
        for v in ("front","back"):
            runs=d["visible"][v]
            l,r=min(q[1] for q in runs),max(q[2] for q in runs)
            if v=="back": l,r=d["back_axis"]-r,d["back_axis"]-l
            ends.append(1 if l>=front else -1 if r<=front else 0)
        check(ends[0]*ends[1]>=0,name+": left and right are swapped between front and back")

def side_of(line,x,y):
    """On which side of a line of points a pixel lies. The first and last stretch go on straight."""
    p=np.asarray(line,float)
    check(p.ndim==2 and p.shape[1]==2 and len(p)>=2 and (np.abs(np.diff(p,axis=0)).sum(1)>0).all(),"cut: at least two different points")
    x,y=np.asarray(x,float),np.asarray(y,float)
    best=np.full(x.shape,np.inf)
    side=np.zeros(x.shape)
    for i,(a,b) in enumerate(zip(p,p[1:])):
        d=b-a
        t=((x-a[0])*d[0]+(y-a[1])*d[1])/(d@d)
        t=np.clip(t,-np.inf if i==0 else 0,np.inf if i==len(p)-2 else 1)
        far=np.hypot(x-a[0]-t*d[0],y-a[1]-t*d[1])
        near=far<best
        best=np.where(near,far,best)
        side=np.where(near,np.sign(d[0]*(y-a[1])-d[1]*(x-a[0])),side)
    return side

def stroke(image,points):
    """Pixels of a thin drawn line through the given points, or of a dot at one point. It follows the darkest way."""
    import heapq
    from shared.drawing_parts import lab
    points=[tuple(int(np.floor(v)) for v in p[::-1]) for p in points]
    h,w=image.shape[:2]
    check(points and all(0<=j<h and 0<=i<w for j,i in points),"line outside the view")
    q=np.array(points); pad=8
    t,l=np.maximum(q.min(0)-pad,0); b,r=np.minimum(q.max(0)+pad+1,(h,w))
    light=lab(image[t:b,l:r]).reshape(b-t,r-l,3)[...,0].astype(float)
    # Darker than what lies on both sides of it.
    dark=nd.grey_closing(light,(7,7))-light
    check(dark.max()>0,"no line here")
    cost=1/(dark/dark.max()+.02)
    way=[]
    q=[(j-t,i-l) for j,i in points]
    for start,end in zip(q,q[1:]):
        best={start:0.}; back={}; heap=[(0.,start)]
        while heap:
            c,at=heapq.heappop(heap)
            if at==end: break
            if c>best[at]: continue
            for dj in (-1,0,1):
                for di in (-1,0,1):
                    to=(at[0]+dj,at[1]+di)
                    if to==at or not (0<=to[0]<b-t and 0<=to[1]<r-l): continue
                    n=c+cost[to]*np.hypot(dj,di)
                    if n<best.get(to,np.inf): best[to]=n; back[to]=at; heapq.heappush(heap,(n,to))
        at=end
        while at!=start: way.append(at); at=back[at]
        way.append(start)
    if not way:
        near=np.hypot(*(np.indices(dark.shape)-np.array(q[0])[:,None,None]))
        way=[np.unravel_index(np.where(near<=2,dark,-1).argmax(),dark.shape)]
    core=np.zeros(dark.shape,bool); core[tuple(np.array(way).T)]=True
    # The line reaches as far as half its own darkness, next to its centre.
    level=np.median(dark[core])/2
    body=core|(nd.binary_dilation(core,np.ones((3,3)))&(dark>=level))
    out=np.zeros((h,w),bool); out[t:b,l:r]=body
    return out

def observed(own,inferred,hidden):
    """Filled pixels say nothing about where a part ends against its neighbour. Against the background the outline itself
    is seen, so filled pixels there stay. Interior gaps stay too: they lie between observed pixels."""
    out=own.copy()
    for e in hidden:
        for y in range(e["y"][0],e["y"][1]+1):
            x=np.flatnonzero(out[y])
            for i in x if e["side"]=="left" else x[::-1]:
                if not inferred[y,i]: break
                out[y,i]=False
    return out

def measure(path,out):
    from shared.drawing_parts import visible_runs, spans, edges
    spec=read(path)
    index=(path.parent/spec["regions"]).resolve()
    check(digest(index)==spec["sha256"],"candidate set changed")
    data=read(index)
    inputs=data["inputs"].copy()
    check(all(digest(Path(k))==h for k,h in inputs.items()),"source changed")
    extra=spec.get("supplement")
    if extra:
        more=(path.parent/extra["regions"]).resolve()
        check(digest(more)==extra["sha256"],"changed additional candidates")
        extra=read(more)
        inputs[str(more)]=digest(more)
        inputs.update(extra["inputs"])
        check(all(digest(Path(k))==h for k,h in inputs.items()),"changed supplemental inputs")
    marks=Path(data["config"])
    cfg=read(marks)
    sheet=(marks.parent/cfg["sheet"]).resolve()
    im=Image.open(sheet).convert("RGB")
    image=np.asarray(im)
    check(set(spec["views"])==set(data["views"])==set(cfg).intersection(VIEWS),"view mismatch")
    out.mkdir(parents=True)
    parts={}
    report={}
    for v,info in data["views"].items():
        file=index.parent/(v+".npz")
        check(digest(file)==info["sha256"],"candidate masks changed")
        inputs[str(file)]=info["sha256"]
        view=cfg[v]
        l,t,r,b=view["crop"]
        with np.load(file,allow_pickle=False) as archive:
            masks=np.unpackbits(archive["bits"],axis=2,count=r-l).astype(bool)
        fg=masks[0]
        if extra:
            other=read(Path(extra["config"]))
            check(other[v]["crop"]==view["crop"] and (Path(extra["config"]).parent/other["sheet"]).resolve()==sheet,
                  "misaligned supplement")
            file2=more.parent/(v+".npz")
            check(digest(file2)==extra["views"][v]["sha256"],"additional masks changed")
            inputs[str(file2)]=digest(file2)
            with np.load(file2,allow_pickle=False) as archive:
                more_masks=np.unpackbits(archive["bits"],axis=2,count=r-l).astype(bool)
            check(np.array_equal(more_masks[0],fg),"supplement foreground mismatch")
            masks=np.concatenate([masks,more_masks[1:]])
        label=np.zeros(fg.shape,np.int32)
        names=[]
        used=set()
        stats={}
        for row in spec["views"][v]:
            name=row["id"]
            line=row.get("line")
            ids=row.get("take",[])
            check(bool(line)!=bool(ids),name+": give either take or line")
            check(name.isidentifier() and name not in names and row["meaning"].strip(),"missing meaning or repeated ID")
            cut=row.get("cut")
            # Parts of one connected surface share a mask when each keeps its own side of a line.
            check(len(ids)==len(set(ids)) and (cut or not used.intersection(ids)) and
                  all(type(i)==int and 0<i<len(masks) for i in ids),"invalid or reused candidate")
            if not cut: used.update(ids)
            region=(stroke(image[t:b,l:r],np.asarray(line,float)-[l,t]) if line else masks[ids].any(0))&fg
            if cut:
                j,i=np.mgrid[t:b,l:r]
                keep=side_of(cut["line"],*np.asarray(cut["keep"],float).reshape(2,1))[0]
                check(keep!=0,name+": keep lies on the cut")
                region&=side_of(cut["line"],i+.5,j+.5)==keep
            if row.get("component"):
                tags,num=nd.label(region,np.ones((3,3)))
                region=tags==np.argmax(np.bincount(tags.ravel())[1:])+1
            if row.get("solid"):
                # Threads one or two pixels wide along a neighbour's outline belong to that outline.
                region=nd.binary_opening(region,np.ones((3,3)))
            own=region&(label==0)
            check(own.any(),name+": empty after overlap")
            names.append(name)
            label[own]=len(names)
            stats[name]=dict(pixels=int(own.sum()),overlap=int((region&~own).sum()))
        missing=fg&(label==0)
        completed=missing.copy()
        filled=0
        if spec.get("complete")=="nearest" and label.any():
            # No assigned mask is changed. Never cross disconnected background.
            blobs,count=nd.label(fg,np.ones((3,3)))
            for j,box in enumerate(nd.find_objects(blobs),1):
                component=blobs[box]==j
                valid=(label[box]>0)&component
                if not valid.any():
                    if component.sum()==1 and spec.get("discard_singletons"):
                        fg[box][component]=False
                    continue
                indices=nd.distance_transform_edt(~valid,return_distances=False,return_indices=True)
                gap=component&missing[box]
                label[box][gap]=label[box][tuple(indices)][gap]
                filled+=int(gap.sum())
            completed &= fg
            completion=out/(v+"-completion.png")
            Image.fromarray(np.uint8(completed)*255).save(completion)
            inputs[str(completion)]=digest(completion)
            missing=fg&(label==0)
        report[v]=dict(unassigned=int(missing.sum()),completed=filled,parts=stats)
        preview=image[t:b,l:r].copy()
        preview[missing]=[255,0,255]
        overlay=Image.fromarray(preview)
        draw=ImageDraw.Draw(overlay)
        full=np.zeros(image.shape[:2],np.int32)
        full[t:b,l:r]=label
        for i,name in enumerate(names,1):
            local=label==i
            y,x=np.unravel_index(nd.distance_transform_edt(local).argmax(),local.shape)
            draw.text((int(x),int(y)),name,anchor="mm",fill="white",stroke_width=2,stroke_fill="black")
            if name=="background": continue
            own=full==i
            entry=parts.setdefault(name,{})
            if filled:
                inferred=np.zeros_like(own)
                inferred[t:b,l:r]=completed&local
                entry.setdefault("inferred_runs",{})[v]=visible_runs(inferred)
            entry.setdefault("regions",{})[v]=spec["views"][v][i-1]
            if v=="side":
                check(view["facing"] in (-1,1),"side facing")
                entry["side_axis"]=[view["origin"],view["facing"]]
            if v=="back": entry["back_axis"]=view["origin"]+cfg["front"]["origin"]
            hidden=[e for e in edges(spans(full,i),names,least=1) if e["by"]!="background"]
            if hidden: entry.setdefault("hidden",{})[v]=hidden
            if filled: own=observed(own,inferred,hidden)
            check(own.any(),name+": only filled pixels")
            entry.setdefault("visible",{})[v]=visible_runs(own)
            inner=nd.binary_erosion(own&~inferred if filled and (own&~inferred).any() else own)
            pixels=image[inner if inner.any() else own]
            tone=pixels.mean(1)
            for key,sample in (("color",pixels),("lit",pixels[tone>=np.median(tone)])):
                entry.setdefault(key,{})[v]="%02x%02x%02x"%tuple(np.median(sample,axis=0).astype(int))
        preview=np.array(overlay)
        preview[(nd.maximum_filter(label,3)!=nd.minimum_filter(label,3))&~missing]=[255,40,20]
        Image.fromarray(preview).save(out/(v+".png"))
        inputs[str((out/(v+".png")).resolve())]=digest(out/(v+".png"))
    for prop in spec.get("props",[]):
        name=prop["id"]
        l,t,r,b=prop["crop"]
        check(name.isidentifier() and name not in parts and 0<=l<r<=im.width and 0<=t<b<=im.height,"bad accessory")
        for v in data["views"]:
            x,y,u,z=cfg[v]["crop"]
            check(r<=x or l>=u or b<=y or t>=z,"accessory overlaps figure crop")
        mask=np.zeros(image.shape[:2],bool)
        mask[t:b,l:r]=np.abs(image[t:b,l:r].astype(float)-rgb(cfg["background"])).sum(2)>cfg["threshold"]
        check(mask.any(),"missing accessory")
        color="%02x%02x%02x"%tuple(np.median(image[mask],axis=0).astype(int))
        parts[name]=dict(visible=dict(front=visible_runs(mask)),regions=dict(front=prop),color=dict(front=color))
    write(out/"coverage.json",report)
    if any(s["unassigned"] for s in report.values()):
        raise ValueError("unassigned foreground (magenta); inspect coverage.json and refine")
    check(parts,"empty assignment")
    sides(parts,cfg["front"]["origin"])
    write(out/"parts.json",parts)
    for f in (path,index,out/"coverage.json"): inputs[str(f.resolve())]=digest(f)
    write(out/"parts.source.json",dict(mode="masks",data=digest(out/"parts.json"),marks=str(marks),
        image=str(sheet),inputs=inputs))
    write(out/"inspection.json",dict(source=digest(out/"parts.source.json"),
        views={v:"" for v in report},identity="",accepted=False))

def inspect_masks(path,cfg,proof):
    review=path.parent/"inspection.json"
    decision=read(review)
    marks=read(Path(proof["marks"]))
    check(decision["source"]==digest(path.with_suffix(".source.json")) and decision["accepted"] is True
          and decision["identity"].strip() and set(decision["views"])==set(marks).intersection(VIEWS)
          and all(x.strip() for x in decision["views"].values()),"inspect mask boundaries and identities first")
    check(cfg["frame"]==marks["frame"],"measurement frame mismatch")
    for view in set(marks).intersection(VIEWS):
        for key in ("origin","crop","facing"):
            if key in cfg.get("reference",{}).get(view,{}):
                check(cfg["reference"][view][key]==marks[view].get(key),"reference axis mismatch")
    check(all(x.strip() for x in cfg.get("excluded",{}).values()),"explain excluded regions")
    for f in (path,path.with_suffix(".source.json"),review):
        proof["inputs"][str(f.resolve())]=digest(f)
