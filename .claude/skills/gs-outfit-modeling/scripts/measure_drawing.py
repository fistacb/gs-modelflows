"""Measure isolated drawing regions and build body-independent Gaussian sections."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import outfit


def region(image, rule, root):
    x,y,r,b = rule["box"]
    if not (0<=x<r<=image.width and 0<=y<b<=image.height):
        raise ValueError("Region outside drawing")
    rgb = np.asarray(image.crop((x,y,r,b)),float)
    if "mask" in rule:
        m = Image.open(root/rule["mask"]).convert("L")
        if m.size==image.size:
            m = m.crop((x,y,r,b))
        mask = np.asarray(m)>127
        if mask.shape!=rgb.shape[:2]:
            raise ValueError("Register the mask to the region or sheet")
    else:
        bg = rule.get("background",np.median(rgb[[0,0,-1,-1],[0,-1,0,-1]],axis=0))
        mask = np.linalg.norm(rgb-bg,axis=2)>rule.get("threshold",35)
        if rule.get("fill",True):
            mask = nd.binary_fill_holes(nd.binary_closing(np.pad(mask,1),iterations=1)[1:-1,1:-1])
        labels,n = nd.label(mask,np.ones((3,3)))
        if n:
            sizes = np.bincount(labels.ravel())
            label = sizes[1:].argmax()+1
            if "seed" in rule:
                u,v = rule["seed"]
                if not (x<=u<r and y<=v<b):
                    raise ValueError("Seed outside region")
                label = labels[v-y,u-x]
                if not label:
                    raise ValueError("Seed must hit foreground")
            mask = labels==label
    yy,xx = mask.nonzero()
    if len(xx)<16 or np.ptp(yy)<3:
        raise ValueError("Insufficient silhouette; supply a registered mask")
    top,bottom = yy.min(),yy.max()+1
    mask,rgb = mask[top:bottom],rgb[top:bottom]
    if not mask.any(1).all():
        raise ValueError("Split disconnected components into separate regions")
    left = mask.argmax(1)
    right = mask.shape[1]-1-mask[:,::-1].argmax(1)
    return dict(rgb=rgb,mask=mask,left=left,right=right,offset=[x,int(y+top)],
                widths=right-left+1,center=(left+right)/2)


def sections(front, rule, side):
    w = front["widths"]
    n = len(w)
    if side is None:
        depth = w*(1 if "body" in rule else rule["depth_ratio"])
    else:
        sw = side["widths"]
        depth = np.interp(np.linspace(0,len(sw)-1,n),np.arange(len(sw)),sw)*rule.get("side_scale",n/len(sw))
    if not np.all(np.isfinite(depth)&(depth>0)):
        raise ValueError("Nonpositive depth")
    return np.column_stack((np.arange(n),front["center"],w,depth))


def cloud(front, rows, back=None):
    # One elliptical shell for each contiguous foreground run. This preserves
    # cutouts and ribbon forks while keeping actual front and back surfaces.
    mask = front["mask"]
    points,colors = [],[]
    for j,line in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.r_[False,line,False]))
        for l,r in edges.reshape(-1,2):
            diameter = r-l
            depth = rows[j,3]*diameter/rows[j,2]
            theta = np.arange(max(10,int(4*max(depth,diameter))))*2*np.pi/max(10,int(4*max(depth,diameter)))
            x = (l+r-1)/2+np.sin(theta)*(diameter-.03)/2
            z = np.cos(theta)*depth/2
            color = front["rgb"][j,np.clip(np.rint(x).astype(int),l,r-1)].copy()
            if back is not None:
                k = round(j*(len(back["widths"])-1)/(len(mask)-1))
                u = (x-front["left"][j]+.5)/front["widths"][j]
                ix = back["right"][k]-np.minimum((u*back["widths"][k]).astype(int),back["widths"][k]-1)
                color[z<0] = back["rgb"][k,ix[z<0]]
            points.append(np.column_stack((x,np.full_like(x,j),z)))
            colors.append(color)
    return np.vstack(points),np.vstack(colors)


def verify(front, pts, color, dest):
    # Rasterize the generated shell with a front depth test in source pixels.
    mask = front["mask"]
    y,x = np.rint(pts[:,[1,0]]).astype(int).T
    order = pts[:,2].argsort()
    hit = np.zeros_like(mask)
    hit[y,x] = True
    img = np.zeros_like(front["rgb"])
    img[y[order],x[order]] = color[order]
    overlay = np.stack((mask,hit,hit),2)*255
    Image.fromarray(np.hstack((front["rgb"],img,overlay)).astype("uint8")).save(dest)
    return dict(iou=float((mask&hit).sum()/(mask|hit).sum()),
                rgb_mae=float(abs(img[mask]-front["rgb"][mask]).mean()))


def body_sections(body, rule, rows, width_scale, spec):
    meta, blocks, measurements = body
    host = spec["host"]
    _,_,length,local = outfit.frame_for(host,measurements,meta["wardrobe"]["anchors"],blocks,meta["frame"])
    lo,hi = spec["range"]
    if hi<=lo:
        raise ValueError("Invalid body section range")
    z = local[:,2]
    y = local[:,1]
    scale = measurements["waist"]["width"]
    step = max(length*.025,scale*.018)
    sections = []
    for h in np.linspace(lo,hi,len(rows)):
        cut = z[abs(y-np.clip(length*h,y.min(),y.max()))<=step]
        if not len(cut):
            raise ValueError("Missing body slice "+host)
        sections.append((cut.min(),cut.max()))
    sections = np.asarray(sections)
    # Map the body back to drawing units using the caller's registration.
    unit = spec["waist_on_sheet"]/scale/width_scale
    if unit<=0 or spec.get("ease",.02)<0:
        raise ValueError("Invalid waist registration")
    measured = (np.ptp(sections,axis=1)+2*scale*spec.get("ease",.02))*unit
    if spec.get("volume"):
        rows[:,3] = np.maximum(measured,rows[:,2]*rule["depth_ratio"])
    else:
        rows[:,3] = measured
    return sections,sections.mean(1)*unit


def measure(image, rules, root, out, body=None):
    out.mkdir(exist_ok=False)
    report, data, placed = {}, [], {}
    for key,rule in rules.items():
        if not key.isidentifier():
            raise ValueError("Use a region identifier")
        f = region(image,rule,root)
        side = region(image,rule["side"],root) if "side" in rule else None
        back = region(image,rule["back"],root) if "back" in rule else None
        rows = sections(f,rule,side)
        x,y,w,h,z = rule["place"]
        result = {}
        if "body" in rule:
            bounds,shift = body_sections(body,rule,rows,w/rows[:,2].max(),rule["body"])
            result["host_z"] = bounds.tolist()
        if "construction" in rule:
            from craft import relief
            if "landmarks" in rule:
                # Measured side/body thickness takes precedence over inferred depth.
                source = "body" if "body" in rule else "side" if side is not None else "estimate"
                if source!="estimate":
                    rule = dict(rule,depth_ratio=float(rows[:,3].max()/(np.ptp(f["mask"].nonzero()[1])+1)))
                result.update(landmarks=rule["landmarks"],depth_source=source,depth_ratio=rule["depth_ratio"])
            pts,color = relief(f,rule)
        else:
            pts,color = cloud(f,rows,back)
        if "body" in rule:
            pts[:,2] += shift[pts[:,1].astype(int)]
        result.update(verify(f,pts,color,out/(key+".png")))
        x,y,w,h,z = rule["place"]
        if min(w,h)<=0:
            raise ValueError("Invalid drawing placement")
        sx,sy = w/rows[:,2].max(),h/len(rows)
        if "knot" in rule.get("landmarks",{}):
            xa,ya,xb,yb = rule["landmarks"]["knot"]
            xx,yy = pts[:,:2].T
            ox,oy = f["offset"]
            focus = (xx+ox>=xa)&(xx+ox<=xb)&(yy+oy>=ya)&(yy+oy<=yb)
            np.save(out/(key+".focus.npy"),focus)
            result["focus_points"] = int(focus.sum())
        pts -= [(f["left"].min()+f["right"].max())/2,0,0]
        pts *= [sx,sy,sx]
        pts += [x,y,z]
        if "attach" in rule:
            # Estimate contact from opposing depth samples at shared XY.
            from scipy.spatial import cKDTree
            host = rule["attach"]
            sign = -1 if rule.get("rear") else 1
            parent = placed[host]
            outside = parent[sign*(parent[:,2]-np.median(parent[:,2]))>=0]
            inner = pts[sign*(pts[:,2]-z)<=0]
            dist,index = cKDTree(outside[:,:2]).query(inner[:,:2])
            hit = dist<=max(2*sx,2*sy,2)
            if not hit.any():
                raise ValueError("No shared footprint with "+host)
            shift = sign*(outside[index[hit],2]-inner[hit,2])
            from fit_rules import contact_shift
            delta = sign*contact_shift(shift,rule,"drawing")
            pts[:,2] += delta
            result.update(parent=host,depth_shift=delta,contact_samples=int(hit.sum()))
        placed[key] = pts
        block = np.zeros((len(pts),17),dtype="<f4")
        block[:,:3] = pts[:,[0,2,1]]*[1,-1,-1]
        block[:,6:9] = (color/255-.5)/.28209479
        block[:,9] = np.log(49)
        block[:,10:13] = np.log(.62*max(sx,sy))
        block[:,13] = 1
        (out/(key+".ply")).write_bytes(outfit.splat_ply_bytes(block))
        data.append(block)
        rgb = f["rgb"][f["mask"]]
        np.savez_compressed(out/(key+".npz"),rgb=f["rgb"].astype("uint8"),mask=f["mask"],rows=rows)
        report[key] = dict(result,offset=f["offset"],rows=rows.tolist(),
            depth="body" if "body" in rule else "side" if side is not None else "estimated",back="measured" if back is not None else "mirrored",
            median=np.median(rgb,axis=0).tolist(),quantiles=np.percentile(rgb,[10,90],axis=0).tolist(),
            points=len(block),place=rule["place"])
    if not data:
        raise ValueError("No measured regions")
    merged = np.vstack(data)
    (out/"garment.ply").write_bytes(outfit.splat_ply_bytes(merged))
    from shared.gaussian_preview import preview
    preview(merged,out/"garment.png",size=(390,570))
    outfit.write(out/"measurements.json",report)
    from fit_rules import DEFAULTS
    if any(r["iou"]<rules[k].get("min_iou",DEFAULTS["quality"]["min_iou"]) or
           r["rgb_mae"]>rules[k].get("max_rgb_mae",DEFAULTS["max_rgb_mae"]) for k,r in report.items()):
        raise ValueError("Inspect drawing reprojection before fitting")
    return report


def apply(panel, spec, report, folder):
    """Keep actual seam/length anchors and transfer the measured shape between them."""
    key = spec["region"]
    r = report[key]
    rows = np.asarray(r["rows"])
    lo,hi = spec.get("range",[0,1])
    if not 0<=lo<hi<=1:
        raise ValueError("Expected a normalized drawing range")
    v = np.linspace(0,1,min(len(rows),49))
    samples = (lo+v*(hi-lo))*(len(rows)-1)
    dims = np.stack([np.interp(samples,rows[:,0],nd.median_filter(r0,3,mode="nearest"))
                     for r0 in rows[:,2:].T],axis=1)
    if "profile" in panel and spec.get("shape",True):
        profile = np.asarray(panel["profile"],float)
        pos = profile[0,0]+v*np.ptp(profile[:,0])
        # Binding dimensions at ends and internal seams come from the fitted
        # pattern; interpolate deviations from its measured reference widths.
        anchors = np.asarray(spec.get("pins",[0,1]),float)
        if len(anchors)<2 or anchors[0]!=0 or anchors[-1]!=1 or np.any(np.diff(anchors)<=0):
            raise ValueError("Ordered fit pins from 0 to 1 required")
        axes = []
        for j in range(2):
            measured = dims[:,j]
            fitted = np.interp(pos,profile[:,0],profile[:,j+1])
            scale = np.interp(anchors,v,fitted)/np.interp(anchors,v,measured)
            axes.append(measured*np.interp(v,anchors,scale))
        panel["profile"] = np.column_stack((pos,*axes)).tolist()
    if "mount" in panel and spec.get("shape",True):
        size = panel["mount"]["size"]
        size[1] = size[0]*(hi-lo)*len(rows)/max(dims[:,0])
        size[2] = size[0]*max(dims[:,1])/max(dims[:,0])
    if "reference_width" in spec:
        if "profile" not in panel or panel.get("fit")!="flare":
            raise ValueError("Absolute profile requires a flare panel")
        # Convert measured width/depth directly to waist units. Only the
        # longitudinal binding anchors come from the target pattern.
        divisor = float(spec["reference_width"])
        if divisor<=0:
            raise ValueError("Specify reference waist in region pixels")
        panel["profile"] = np.column_stack((pos,dims/divisor)).tolist()
    panel["drawing_color"] = dict(file=str((folder/(key+".npz")).resolve()),span=[lo,hi],
                                   amount=spec.get("color",.75))


def paint(color,u,v,source):
    strength = float(source["amount"])
    if not 0<=strength<=1:
        raise ValueError("Color transfer must be in [0,1]")
    if not strength:
        return
    with np.load(source["file"]) as f:
        rgb,mask,rows = f["rgb"],f["mask"],f["rows"]
    a = (u-.5)*2*np.pi
    lo,hi = source["span"]
    j = np.rint((lo+v*(hi-lo))*(len(rows)-1)).astype(int)
    i = np.rint(rows[j,1]+.5*(rows[j,2]-1)*np.sin(a)).astype(int)
    weight = np.clip(np.cos(a)*4,0,1)*mask[j,i]*strength
    color += (rgb[j,i]/255-color)*weight[:,None]
