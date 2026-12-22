"""Fit sampled garments in a bone-local cylindrical frame, before serialization."""
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, gaussian_filter
from tailor import xyz


def properties(mat):
    # Thickness relative to waist, compressibility, stiffness, drape.
    defaults = {"metal": (.012,0,1,0), "leather": (.018,.12,.8,.15),
                "knit": (.026,.8,.2,.8), "lace": (.007,.65,.1,.9),
                "denim": (.019,.3,.65,.3)}
    keys = ("thickness","compressibility","stiffness","drape")
    vals = defaults.get(mat.get("kind"),(.014,.65,.25,.7))
    t,c,s,d = (float(mat.get(k,v)) for k,v in zip(keys,vals))
    mode = mat.get("occlusion","auto")
    if not (0<t<=.2 and 0<=c<=1 and 0<=s<=1 and 0<=d<=1 and mode in ("auto","never")):
        raise ValueError("Invalid stacking material")
    return t,c,s,d,mode=="auto" and mat.get("kind")!="lace" and mat.get("opacity",.98)>=.95


def fit(cfg, blocks, groups, records, frame, waist, anchors, get_frame):
    # Only freshly sampled pieces may move. A path inherits its parent's field.
    items = {p["id"]:p for p in cfg["parts"]}
    changed = set()
    reports = []
    for stack in cfg["stacks"]:
        members = list(stack.get("under",[]))
        for level in stack["layers"]:
            members.extend([level] if isinstance(level,str) else level)
        if any("asset" in items[k] for k in members):
            raise ValueError("Rigid accessories attach after stacking; remove them from layers/under")
        host = stack.get("host","chest")
        origin,basis,_,_ = get_frame(host)
        base = [anchors[k] for k in stack.get("body",[host])]
        levels = []
        for level in stack["layers"]:
            ids = [level] if isinstance(level,str) else level
            if not ids or any("path" in items[k] for k in ids):
                raise ValueError("Specify panel IDs; trims follow their hosts")
            trims = [k for k,p in items.items() if "path" in p and p["host"] in ids]
            names = [n for k in ids+trims for n in groups[k]]
            if changed.intersection(names) or len(names)!=len(set(names)):
                raise ValueError("Repeated stack member")
            changed.update(names)
            levels.append((names, [n for k in ids for n in groups[k]]))
        if not levels:
            raise ValueError("Empty stack")
        coords = {}
        for n in base+[n for k in stack.get("under",[]) for n in groups[k]]+[n for names,_ in levels for n in names]:
            pts = (xyz(blocks[n],frame)-origin)@basis.T/waist
            coords[n] = pts
        low = min(v[:,1].min() for v in coords.values())
        high = max(v[:,1].max() for v in coords.values())
        pitch = max(.016,cfg.get("spacing",.013)*1.6)
        shape = (int((high-low)/pitch)+3,round(4/pitch))
        if np.prod(shape)>4000000:
            raise ValueError("Check host dimensions")
        mode = ("nearest","wrap")
        indices = {}
        radii = {}
        for n,p in coords.items():
            indices[n] = (((p[:,1]-low)/pitch).astype(int)+1,
                          (np.arctan2(p[:,0],p[:,2])*shape[1]/(2*np.pi)).astype(int)%shape[1])
            radii[n] = np.hypot(p[:,0],p[:,2])

        def envelope(names):
            grid = np.zeros(shape)
            for n in names:
                ix = indices[n]
                np.maximum.at(grid,ix,np.where(blocks[n][:,9]>-15,radii[n],0))
            return maximum_filter(grid,3,mode=mode)

        def move(n,delta):
            r = radii[n]
            delta = np.maximum(delta,-.8*r)
            coords[n][:,[0,2]] *= (1+delta/np.maximum(r,1e-9))[:,None]
            r += delta

        def material(n):
            return properties(cfg["materials"][records[n]["surface_material"]])

        floor = envelope(base)
        inner = []
        # Paired limbs are already fitted in their own frames. They contribute
        # support but must not be expanded around the torso as a single ring.
        for k in stack.get("under",[]):
            for n in groups[k]:
                if n in changed:
                    raise ValueError("Repeated stack member")
                changed.add(n)
                inner.append(n)
        cap = float(stack.get("max_expand",.12))
        if not 0<=cap<=.5:
            raise ValueError("Invalid expansion limit")
        for names,panels in levels:
            shell = envelope(panels)
            opaque = envelope([n for n in panels if material(n)[4]])
            cover = minimum_filter(opaque,5,mode=mode)>0
            t = max(material(n)[0] for n in panels)
            stiff = max(material(n)[2] for n in panels)
            drape = max(material(n)[3] for n in panels)
            hidden = squeezed = 0
            # Remove excess ease first. Never force fabric into protected anatomy.
            for n in inner:
                ix = indices[n]
                thick,c,s,_,_ = material(n)
                target = shell[ix]-(t+thick)*.5
                excess = np.where(shell[ix]>0,np.maximum(0,radii[n]-target),0)
                squeeze = np.minimum(np.maximum(0,radii[n]-floor[ix]-thick*.5),
                                     excess*c*(1-s*.5)*(1+stiff*.3))
                move(n,-squeeze)
                pressure = np.clip(squeeze/thick,0,1)
                if cfg.get("anisotropic"):
                    blocks[n][:,12] += np.log1p(-.55*c*pressure)
                squeezed += int(np.count_nonzero(pressure))
            support = np.maximum(floor,envelope(inner))
            demand = np.where(shell>0,np.maximum(0,support+t-shell),0)
            smooth = gaussian_filter(demand,1+2*(1-drape),mode=mode)
            # A limit on stylistic ease cannot override the wearer's size.
            required = np.where(shell>0,np.maximum(0,floor+t-shell),0)
            required = maximum_filter(required,3,mode=mode)
            minimum = np.maximum(required,gaussian_filter(required,2,mode=mode))
            lift = np.maximum(minimum,np.minimum(cap,np.maximum(demand,smooth)))
            for n in names:
                move(n,lift[indices[n]])
            outer = envelope(panels)
            for n in inner:
                ix = indices[n]
                mask = cover[ix] & (radii[n]+t>outer[ix]) & (blocks[n][:,9]>-15)
                blocks[n][mask,9] = -20
                hidden += int(mask.sum())
            reports.append(dict(host=host,panels=panels,compressed=squeezed,hidden=hidden,
                                max_lift=float(lift.max()),limited_cells=int((demand>lift+1e-6).sum()),body_override=int((minimum>cap).sum())))
            inner.extend(names)
        cx,ground,scale = frame
        for n in inner:
            q = (coords[n]*waist)@basis+origin
            blocks[n][:,:3] = (q[:,[0,2,1]]-[cx,0,ground])*[1,-1,-1]/scale
            if not np.isfinite(blocks[n]).all():
                raise ValueError("Invalid fitted splats")
    return changed,reports
