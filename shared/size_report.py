"""Compare a model with its drawing: widths and depths in pixels, and one sheet with both side by side.

This advises. It never rejects a model, because the views of a drawing disagree with each other too.
"""
import fnmatch
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from .closeup import fit, missing
from .gaussian_preview import preview
from .texture_sampling import rgb

ANGLE = dict(front=0,side=90,back=180)


def views(cfg):
    """The reference block, or the same information from a projection."""
    if "reference" in cfg:
        spec = dict(cfg["reference"])
    elif "projection" in cfg:
        spec = {k:v for k,v in cfg["projection"].items() if k in ("sheet","background","threshold","front","back")}
        if "right" in cfg["projection"]:
            spec["side"] = cfg["projection"]["right"]
    else:
        return None,{}
    # A side colored from a larger drawing alone has no place on the sheet to compare with.
    return spec,{k:spec[k] for k in ANGLE if k in spec and "origin" in spec[k]}


def solid(spec, view, image):
    mask = image[:,:,3]>127
    if "background" in spec:
        mask &= np.abs(image[:,:,:3].astype(float)-rgb(spec["background"])).sum(2)>spec.get("threshold",40)
    if "crop" in view:
        l,t,r,b = view["crop"]
        window = np.zeros_like(mask)
        window[t:b,l:r] = True
        mask &= window
    return nd.binary_fill_holes(nd.binary_closing(mask))


def silhouette(cloud, cfg, name, view, shape):
    cx,floor,unit = cfg["frame"]
    across = {"front":cloud[:,0],"side":cloud[:,1],"back":-cloud[:,0]}[name].astype(float)*unit*view.get("scale",1)
    if name=="side" and view.get("facing",-1)==1:
        across = -across
    x = np.rint(view["origin"]+across).astype(int)
    y = np.rint((floor-cloud[:,2].astype(float)*unit)*view.get("scale_y",view.get("scale",1))+view.get("offset_y",0)).astype(int)
    mask = np.zeros(shape,bool)
    ok = (x>=0)&(y>=0)&(x<shape[1])&(y<shape[0])
    mask[y[ok],x[ok]] = True
    grow = max(1,int(np.ceil(np.exp(np.median(cloud[:,10]))*unit*1.3)))
    return nd.binary_fill_holes(nd.binary_closing(mask,iterations=grow+1)|mask)


def kept(cloud, spec, parts):
    """Leave out parts the drawing shows elsewhere or not at all, such as a prop beside the figure."""
    keep = np.ones(len(cloud),bool)
    for pattern in spec.get("skip",[]):
        hit = [p for name,p in parts.items() if fnmatch.fnmatchcase(name,pattern)]
        if not hit:
            raise ValueError(f"reference skip: nothing matches {pattern}")
        for p in hit:
            keep[p["start"]:p["stop"]] = False
    return cloud[keep]


def measure(cloud, cfg, parts, load, rows=24):
    """Edges per height: positive numbers mean that the model reaches further out than the drawing."""
    spec,used = views(cfg)
    if not used:
        return None
    image = load(spec["sheet"],"RGBA")
    cloud = kept(cloud,spec,parts)
    result = {}
    for name,view in used.items():
        a = solid(spec,view,image)
        b = silhouette(cloud,cfg,name,view,a.shape)
        ys = np.flatnonzero(a.any(1))
        if not len(ys):
            raise ValueError(f"reference {name}: nothing found inside the crop")
        limit = max(4,.015*(ys[-1]-ys[0]))
        table = []
        for y in np.linspace(ys[0],ys[-1],rows+2)[1:-1].astype(int):
            p,q = np.flatnonzero(a[y]),np.flatnonzero(b[y])
            if not len(p) or not len(q):
                table.append(dict(y=int(y),left=None,right=None))
                continue
            table.append(dict(y=int(y),left=int(p[0]-q[0]),right=int(q[-1]-p[-1])))
        far = [r for r in table if r["left"] is None or max(abs(r["left"]),abs(r["right"]))>limit]
        result[name] = dict(overlap=round(float((a&b).sum()/(a|b).sum()),3),limit=round(float(limit),1),check=far,rows=table)
    return result


def board(cloud, cfg, parts, load, path):
    """Drawing above, model below, at the same height."""
    spec,used = views(cfg)
    if not used:
        return
    image = load(spec["sheet"],"RGBA")
    cloud = kept(cloud,spec,parts)
    w,h = 540,790
    temp = path.with_name("_"+path.name)
    # A left-facing side view shows the model from +X, which is 90 degrees in the preview.
    angles = [ANGLE[n] if n!="side" or v.get("facing",-1)==-1 else 270 for n,v in used.items()]
    preview(cloud,temp,angles=tuple(angles),size=(w,h))
    with Image.open(temp) as im:
        model = np.array(im)
    temp.unlink()
    sheet = Image.new("RGB",(w*len(used),2*h),"white")
    sheet.paste(Image.fromarray(model),(0,h))
    seen = np.flatnonzero((abs(model.astype(int)-[31,35,50]).max(2)>12).any(1))
    for i,(name,view) in enumerate(used.items()):
        mask = solid(spec,view,image)
        ys,xs = np.flatnonzero(mask.any(1)),np.flatnonzero(mask.any(0))
        cut = Image.fromarray(image).crop((xs[0],ys[0],xs[-1]+1,ys[-1]+1)).convert("RGBA")
        k = min((seen[-1]-seen[0])/cut.height,w/cut.width)
        cut = cut.resize((max(1,round(cut.width*k)),max(1,round(cut.height*k))),Image.LANCZOS)
        sheet.paste(cut,(i*w+(w-cut.width)//2,int(seen[0])),cut)
    sheet.save(path)


def portrait(cloud, cfg, parts, load, path, size=520):
    """The face, enlarged: drawing, model at the same scale, then the model at 30 and 60 degrees.

    The outline can match while the face does not, so this picture is judged by eye.
    """
    spec,used = views(cfg)
    if "face" not in (spec or {}) or "front" not in used:
        return []
    l,t,r,b = spec["face"]
    view = used["front"]
    if r<=l or b<=t:
        raise ValueError("reference face: [left, top, right, bottom] in sheet pixels")
    cx,floor,unit = cfg["frame"]
    k = view.get("scale",1)
    ky = view.get("scale_y",k)
    side = max(r-l,b-t)
    # Everything within the crop height, centered on the face, at the scale of the drawing.
    mid = ((l+r)/2-view["origin"])/(k*unit)
    high = (floor-((t+b)/2-view.get("offset_y",0))/ky)/unit
    half = side/2/(k*unit)
    cloud = kept(cloud,spec,parts)
    near = cloud[(abs(cloud[:,2]-high)<half)&(abs(cloud[:,0]-mid)<1.2*half)].copy()
    if not len(near):
        raise ValueError("reference face: the model has nothing there")
    near[:,0] -= mid
    # Two invisible corner points fix the scale that the preview would otherwise fit to the data.
    corner = np.repeat(near[:1],2,0)
    reach = max(np.hypot(near[:,0],near[:,1]).max(),half)*1.02
    corner[:,:3] = [[-reach,-reach,high-reach],[reach,reach,high+reach]]
    corner[:,9],corner[:,10:13] = -60,np.log(1e-6)
    full = int(size*reach/half/.94*1.02)
    temp = path.with_name("_"+path.name)
    preview(np.vstack([near,corner]),temp,angles=(0,30,60),size=(full,full))
    with Image.open(temp) as im:
        model = im.convert("RGB")
    temp.unlink()
    # Measure the scale that was really used: preview fits .47 of twice the size to the widest view.
    wide = max(np.max(abs(near[:,0]*c+near[:,1]*s)+3.2*np.exp(near[:,10])) for c,s in ((1,0),(3**.5/2,.5),(.5,3**.5/2)))
    wide = max(wide,reach*max(1,(3**.5+1)/2))
    scale = .47*full/max(wide,reach)
    window = int(2*half*scale)
    sheet = Image.new("RGB",(4*size,size),"white")
    image = load(spec["sheet"],"RGBA")
    x,y = (l+r-side)//2,(t+b-side)//2
    window_ = (x,y,x+side,y+side)
    inside = np.array(Image.fromarray(solid(spec,view,image)).crop(window_).resize((size,size)))
    cut = Image.fromarray(image).crop(window_).resize((size,size),Image.LANCZOS)
    if "closeup" in spec:
        # The same area in the enlarged drawing: sheet pixels to design pixels to close-up pixels.
        big = Image.fromarray(load(spec["closeup"]["image"],"RGBA"))
        s,move,_ = fit(spec["closeup"]["match"])
        u = ((x-view["origin"])/k+cx)*s+move[0]
        v = (y-view.get("offset_y",0))/ky*s+move[1]
        cut = big.transform((size,size),Image.AFFINE,(side/k*s/size,0,u,0,side/ky*s/size,v),Image.BICUBIC)
    plain = Image.new("RGBA",(size,size),"white")
    plain.alpha_composite(cut)
    cut = plain
    sheet.paste(cut,(0,0),cut)
    for i in range(3):
        a = i*full+(full-window)//2
        c = (full-window)//2
        sheet.paste(model.crop((a,c,a+window,c+window)).resize((size,size),Image.LANCZOS),((i+1)*size,0))
    drawn,front = np.array(cut.convert("RGB")),np.array(sheet.crop((size,0,2*size,size)))
    found = missing(drawn,front,inside)
    pen = ImageDraw.Draw(sheet)
    for n,(px,py) in enumerate(found,1):
        for shift in (0,size):
            pen.ellipse([px+shift-15,py-15,px+shift+15,py+15],outline="yellow" if shift else "blue",width=2)
            pen.text((px+shift+17,py-7),str(n),fill="yellow" if shift else "blue",font_size=15)
    sheet.save(path)
    # Say where to look in design pixels, the unit that parts are written in.
    return [[round((x+px*side/size-view["origin"])/k+cx,1),round((y+py*side/size-view.get("offset_y",0))/ky,1)] for px,py in found]


def quarter(cloud, cfg, parts, host, item, image, path, size=640):
    """The three-quarter drawing, the model through the solved camera, and its bare head with the drawn cheek line."""
    from .quarter_view import project
    info,spec = host.face_info,item["face"]["quarter"]
    cam = np.array(info["camera"])
    seen = np.vstack([np.asarray(m["quarter"],float) for m in spec["marks"].values()]+[np.asarray(spec["cheek"],float)])
    mid,half = (seen.max(0)+seen.min(0))/2,.75*np.ptp(seen,axis=0).max()
    cx,floor,unit = cfg["frame"]
    x,y,z = cloud[:,0]*unit+cx-info["center"],floor-cloud[:,2]*unit-info["mid"],-cloud[:,1]*unit
    flat = cloud.copy()
    p = project(cam,x,y,z)-mid
    depth = (x*np.sin(cam[1])+z*np.cos(cam[1]))*np.cos(cam[2])-y*np.sin(cam[2])
    flat[:,0],flat[:,1],flat[:,2] = p[:,0]/half,-depth*cam[0]/half,-p[:,1]/half
    flat[:,10:13] += np.log(unit*cam[0]/half)
    bare = {i["id"] for i in cfg["parts"] if i["id"]==item["id"] or i.get("host")==item["id"]
            or (i["bone"]==item["bone"] and i["layer"]==item["layer"] and i.get("kind","profile")=="profile")}
    sheet = Image.new("RGB",(3*size,size),"white")
    box = [int(v) for v in np.r_[mid-half,mid+half]]
    sheet.paste(Image.fromarray(image).convert("RGB").crop(box).resize((size,size),Image.LANCZOS),(0,0))
    for k,names in ((1,None),(2,bare)):
        use = np.ones(len(flat),bool)
        if names:
            use[:] = False
            for n in names:
                use[parts[n]["start"]:parts[n]["stop"]] = True
        near = flat[use&(abs(flat[:,[0,2]])<1).all(1)]
        corner = np.repeat(near[:1],2,0)
        corner[:,:3] = [[-1.05,0,-1.05],[1.05,0,1.05]]
        corner[:,9],corner[:,10:13] = -60,np.log(1e-6)
        temp = path.with_name(f"_{k}_{path.name}")
        full = int(size*1.2)
        preview(np.vstack([near,corner]),temp,angles=(0,),size=(full,full))
        with Image.open(temp) as im:
            model = im.convert("RGB")
        temp.unlink()
        wide = max(1.05,(abs(near[:,0])+3.2*np.exp(near[:,10])).max())
        w = int(.94*full/wide)
        a = (full-w)//2
        model = model.crop((a,a,a+w,a+w)).resize((size,size),Image.LANCZOS)
        if names:
            line = [tuple((np.asarray(v,float)-mid+half)*size/2/half) for v in spec["cheek"]]
            ImageDraw.Draw(model).line(line,fill=(40,220,120),width=2)
        sheet.paste(model,(k*size,0))
    sheet.save(path)
