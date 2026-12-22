"""Check that a model follows the measured procedure and still looks like its drawing from the front."""
import numpy as np
from scipy import ndimage as nd
from .character_projection import ownership
from .texture_sampling import rgb

BANDS = 12
LIMITS = dict(outline=.90, color=16.)


def drawing(spec, load):
    img = load(spec["sheet"],"RGBA")
    solid = img[:,:,3]>127
    if "background" in spec:
        solid &= np.abs(img[:,:,:3].astype(float)-rgb(spec["background"])).sum(2)>spec.get("threshold",40)
    if "crop" in spec["front"]:
        l,t,r,b = spec["front"]["crop"]
        window = np.zeros_like(solid)
        window[t:b,l:r] = True
        solid &= window
    return img[:,:,:3].astype(float), nd.binary_fill_holes(nd.binary_closing(solid))


def check(cloud, cfg, parts, load):
    """Return measured numbers and rule violations as {rule id: explanation}."""
    spec = cfg["projection"]
    broken, report = {}, {}
    items = {i["id"]:i for i in cfg["parts"]}
    for name,item in items.items():
        if item.get("kind","profile") in ("profile","shell") and "masks" not in item and "hidden" not in item:
            broken["rows:"+name] = "sections were typed in. Cut front and side masks from the drawing and use masks"
    if "front" not in spec:
        return report, broken
    image, solid = drawing(spec,load)
    h,w = solid.shape
    plan = spec["front"]
    cx,floor,unit = cfg["frame"]
    u = plan["origin"]+cloud[:,0].astype(float)*unit*plan.get("scale",1)
    v = (floor-cloud[:,2].astype(float)*unit)*plan.get("scale_y",1)+plan.get("offset_y",0)
    depth = -cloud[:,1].astype(float)*unit
    index = np.arange(len(cloud))
    x,y,valid,front,_ = ownership(u,v,depth,index,w,h)
    seen = front>=0
    model = nd.binary_fill_holes(nd.binary_closing(seen,iterations=3)|seen)
    near = nd.distance_transform_edt(~seen,return_distances=False,return_indices=True)
    front = front[tuple(near)]
    colors = ((cloud[:,6:9]*.28209479+.5).clip(0,1)*255)[front]
    labels = np.empty(len(cloud),int)
    for part in parts.values():
        labels[part["start"]:part["stop"]] = part["index"]
    area = np.bincount(labels[front][model],minlength=len(parts))/max(model.sum(),1)
    # Hidden parts are judged on a grid no finer than the splat spacing, or the
    # space between two surface splats would count as a view of what is behind.
    cell = max([cfg.get("step",1.),*(i.get("step",0) for i in items.values())])
    cell = max(1,int(np.ceil(cell*max(plan.get("scale",1),plan.get("scale_y",1)))))
    shown = np.zeros(len(parts))
    for across,dep in ((u,depth),(u.min()+u.max()-u,-depth)):
        own = ownership(across/cell,v/cell,dep,index,w//cell+1,h//cell+1)[3]
        own = own[own>=0]
        shown = np.maximum(shown,np.bincount(labels[own],minlength=len(parts))/max(len(own),1))
    for name,part in parts.items():
        item, share = items[name], area[part["index"]]
        if "hidden" in item and shown[part["index"]]>.0006:
            broken["hidden:"+name] = f"declared hidden but shows on {shown[part['index']]:.2%} of the front or back view. Move it inside or measure it"
        off = item.get("paint",{}).get("views")==[] and not {"front","hidden"}&set(item)
        if off and share>.01:
            broken["paint:"+name] = f"the drawing is switched off on a part covering {share:.1%} of the front view"
    rows = np.flatnonzero(solid.any(1))
    edges = np.linspace(rows[0],rows[-1]+1,BANDS+1).astype(int)
    blur = lambda im: nd.gaussian_filter(im,(1.5,1.5,0))
    delta = np.abs(blur(colors)-blur(image)).mean(2)
    core = nd.binary_erosion(model&solid,iterations=2)
    report["front"] = []
    for k,(a,b) in enumerate(zip(edges,edges[1:])):
        both, either = (model&solid)[a:b].sum(), (model|solid)[a:b].sum()
        outline = both/max(either,1)
        color = float(delta[a:b][core[a:b]].mean()) if core[a:b].any() else 255.
        report["front"].append(dict(y=[int(a),int(b)],outline=round(float(outline),3),color=round(color,1)))
        if outline<LIMITS["outline"] or color>LIMITS["color"]:
            broken[f"front:{k+1}"] = f"front view differs from the drawing at y {a}..{b} (outline {outline:.2f}, color {color:.0f})"
    return report, broken


def settle(cfg, broken):
    """Only a deviation the user approved in words is let through. It stays in the report."""
    allowed = {}
    for note in cfg.get("deviations",[]):
        if not all(isinstance(note.get(k),str) and note[k].strip() for k in ("rule","why","approved")):
            raise ValueError("Each deviation needs rule, why and approved (the words the user agreed with)")
        allowed[note["rule"]] = note
    return {k:v for k,v in broken.items() if k not in allowed}, [n for k,n in allowed.items() if k in broken]
