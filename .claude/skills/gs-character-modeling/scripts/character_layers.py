"""Build measured human layers using the shared geometry and PLY helpers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from PIL import Image

# Locate the bundled package, canonical checkout, or repository agent mirror.
_skill = Path(__file__).resolve().parents[1]
for _root in (_skill, _skill.parent.parent, _skill.parent.parent.parent):
    if (_root / "shared" / "geometry.py").is_file():
        sys.path.insert(0, str(_root))
        break
else:
    raise ImportError("Missing shared geometry. Install this skill with install_skills.py --target codex --only gs-character-modeling.")

from shared.geometry import Profile
from shared.surfaces import dull_faces, finish, METAL_POLISH, reflections, shade_ratio, wrap
from shared.themes import apply_looks
from shared.character_shapes import copied_locks, lower, SECTIONS, generate, domed, flat_lids, grey_shadows, turned
from shared.character_projection import project
from shared.closeup import fit
from shared.strands import SPREAD
from shared.fidelity import fidelity, unfinished
from shared.masses import check as check_masses
from shared.outline import outline
from shared.size_report import board, measure as measure_size, portrait, quarter
from shared.veil import veils
from shared.yarn_units import yarn
from shared.form import contact, sunken_eyes
from shared.character_projection import normals
from shared.texture_sampling import rgb, sample, prepare_texture
from shared.ply_io import splat_ply_bytes
from shared.gaussian_preview import preview


def sections(rows):
    """Convert aligned y, left, right, rear, front limits to Profile sections."""
    r = np.asarray(rows, float)
    if r.ndim != 2 or r.shape[1] != 5 or len(r) < 3 or not np.isfinite(r).all():
        raise ValueError("expected at least three finite five-column sections")
    y, left, right, rear, front = r.T
    if (np.diff(y) <= 0).any() or (right < left).any() or (front < rear).any():
        raise ValueError("check row order and silhouette limits")
    return np.column_stack([y, (left + right)/2, (right - left)/2, front, rear])


def measure(front, side, heights, origin, facing=-1):
    """L masks on aligned grids. Do not join separate silhouettes."""
    if facing not in (-1, 1):
        raise ValueError("facing must be -1 or 1")
    rows = []
    for y in heights:
        spans = []
        for mask in (front, side):
            if mask.ndim != 2 or not 0 <= y < len(mask):
                raise ValueError(f"bad mask or height {y}")
            xs = np.flatnonzero(mask[y])
            if not len(xs) or np.any(np.diff(xs) > 1):
                raise ValueError(f"empty or disconnected row {y}, split or repair mask")
            spans.append(xs[[0, -1]])
        depth = sorted(facing * (spans[1] - origin))
        rows.append([y, *spans[0], *depth])
    return np.asarray(rows, float).tolist()


def part_rows(item, load):
    if "masks" not in item:
        return item["rows"], "provided"
    if "rows" in item or len(item["masks"]) not in (1, 2):
        raise ValueError("Choose rows or one/two part masks")
    masks = [load(f, "L") > 127 for f in item["masks"]]
    front = masks[0]
    heights = item.get("heights", np.flatnonzero(front.any(1)).tolist())
    if len(masks) == 1:
        ratio = item.get("depth_ratio")
        if ratio is None or not np.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"{item['id']}: add side mask or explicit positive depth_ratio")
        rows = measure(front, front, heights, 0)
        for row in rows:
            half = (row[2]-row[1])*ratio/2
            row[3:] = [-half, half]
        return rows, "estimated"
    side = masks[1]
    if "anchors" in item:
        pairs = np.asarray(item["anchors"], float)
        if (pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs)<2
                or not np.isfinite(pairs).all() or (np.diff(pairs,axis=0)<=0).any()
                or pairs.min()<0 or pairs[-1,0]>=len(front) or pairs[-1,1]>=len(side)
                or min(heights)<pairs[0,0] or max(heights)>pairs[-1,0]):
            raise ValueError("Use increasing [front_y, side_y] anchors covering all heights")
        sy = np.rint(np.interp(heights, *pairs.T)).astype(int)
        scale = np.ptp(pairs[:,0])/np.ptp(pairs[:,1])
        rows = measure(front[heights], side[sy], range(len(sy)), item["origin"], item["facing"])
        return [[y,l,r,a*scale,b*scale] for y,(_,l,r,a,b) in zip(heights,rows)], "aligned"
    return measure(front, side, heights, item["origin"], item["facing"]), "measured"


def drawn_gradient(spec, load):
    """Read the color of a cloth from top to hem. The median skips lines, shadows and small ornaments."""
    if set(spec)-{"image","x","y","stops"} or not {"image","x","y"}<=set(spec):
        raise ValueError("gradient from a drawing: image, x [left, right], y [top, hem] and optional stops")
    image = load(spec["image"],"RGBA").astype(float)
    (l,r),(t,b),n = map(int,spec["x"]),map(int,spec["y"]),int(spec.get("stops",9))
    if not (0<=l<r<=image.shape[1] and 0<=t<b<=image.shape[0] and 2<=n<=40):
        raise ValueError("gradient: the area must lie inside the image")
    result = []
    for k,rows in enumerate(np.array_split(image[t:b,l:r],n)):
        pixels = rows.reshape(-1,4)
        pixels = pixels[pixels[:,3]>127]
        if len(pixels)<10:
            raise ValueError("gradient: empty area in the drawing")
        result.append([k/(n-1),bytes(np.median(pixels[:,:3],0).round().astype("uint8")).hex()])
    return result


def shadow(cloud, cfg, parts, facing, under):
    """Darken what nearby parts cover: under a hat, a collar or a hem. Off unless the design asks for it."""
    spec = cfg["contact"]
    if not isinstance(spec,dict) or set(spec)-{"strength","reach"} or not 0<=spec.get("strength",.5)<=1 or not spec.get("reach",1)>0:
        raise ValueError("contact takes strength 0..1 and reach in design units")
    unit = cfg["frame"][2]
    q = np.concatenate(under)
    groups = np.zeros(len(q),int)
    for part in parts.values():
        groups[part["start"]:part["stop"]] = part["index"]
    # Strands of one layer are one mass: a hat or a collar shades them, they do not shade each other.
    bundle = np.full(len(q),-1)
    layers = sorted({p["layer"] for p in cfg["parts"]})
    for item in cfg["parts"]:
        if item.get("kind")=="strand" and (RULED&set(item) or len(item.get("locks",[]))>1):
            bundle[parts[item["id"]]["start"]:parts[item["id"]]["stop"]] = layers.index(item["layer"])
    dark = contact(q,groups,cfg["step"],float(spec.get("reach",.07*unit)),np.concatenate(facing),bundle)
    t = ((dark-.12)/.6).clip(0,1)
    t = t*t*(3-2*t)*float(spec.get("strength",.5))
    for item in cfg["parts"]:
        part = parts[item["id"]]
        t[part["start"]:part["stop"]] *= float(item.get("contact",1))
    # Paint shadows in a deeper tone of the same color, so skin turns warm and not grey.
    ink = (cloud[:,6:9]*.28209479+.5).clip(0,1)
    tone = (ink/np.maximum(ink.max(1,keepdims=True),1e-3))**.8
    deep = ink*tone*.42
    for item in cfg["parts"]:
        if "shade_color" in item:
            own = slice(parts[item["id"]]["start"],parts[item["id"]]["stop"])
            deep[own] = np.minimum(ink[own],ink[own]*shade_ratio(item,ink[own])*.9)
    ink = ink*(1-t[:,None])+deep*t[:,None]
    cloud[:,6:9] = (ink.clip(0,1)-.5)/.28209479
    for part in parts.values():
        part["hash"] = hashlib.sha256(cloud[part["start"]:part["stop"]].tobytes()).hexdigest()


def surface_normals(q, item, host, writable, frame):
    """Outward directions in design axes, and which points carry the finish."""
    if frame is not None:
        return frame["normal"].copy(),np.asarray(frame["active"],bool)
    way = wrap(q,item,host)["normal"].copy()
    # End caps face up and down.
    cap = ~np.asarray(writable,bool)
    way[cap] = np.where(q[cap,1]>q[:,1].mean(),1.,-1.)[:,None]*[0,1,0]
    return way,np.ones(len(q),bool)


def feather(cloud, cfg, parts):
    """Let the skin around a painted eye or cheek run into the surface below, so no pale disc shows."""
    unit,cx,floor = cfg["frame"][2],cfg["frame"][0],cfg["frame"][1]
    for item in cfg["parts"]:
        width = item.get("feather",0)
        if not width or "baked" in item:
            continue
        if item.get("kind")!="decal" or not 0<width<=1:
            raise ValueError(f"{item['id']}: feather is for a decal, 0..1 of its radius")
        part,host = parts[item["id"]],parts[item["host"]]
        block,below = cloud[part["start"]:part["stop"]],cloud[host["start"]:host["stop"]]
        x,y = block[:,0]*unit+cx,floor-block[:,2]*unit
        if "front" in item:
            # The drawing's skin is rarely the exact skin color of the model. Its rim shows the difference; shift all of it.
            rim = np.hypot((x-item["center"][0])/item["radii"][0],(y-item["center"][1])/item["radii"][1])>1-width/2
            own = np.median(block[rim,6:9],axis=0)
            skin = 1-((np.linalg.norm(block[:,6:9]-own,axis=1)*.28209479-.05)/.07).clip(0,1)
            block[:,6:9] += (np.median(below[cKDTree(below[:,:3]).query(block[rim,:3])[1],6:9],axis=0)-own)*skin[:,None]
        away = np.hypot((x-item["center"][0])/item["radii"][0],(y-item["center"][1])/item["radii"][1])
        k = ((away-1+width)/width).clip(0,1)
        near = cKDTree(below[:,:3]).query(block[:,:3],k=8)[1]
        base = below[near,6:9].mean(1)
        # Blush, lashes and lines differ from the skin and stay; only skin-like points are blended.
        gap = np.linalg.norm(block[:,6:9]-base,axis=1)*.28209479
        k = k*k*(3-2*k)*(1-((gap-.05)/.07).clip(0,1))
        block[:,6:9] += (base-block[:,6:9])*k[:,None]
        part["hash"] = hashlib.sha256(block.tobytes()).hexdigest()


def centerline(item):
    """Both ends of a limb that follows one path, for joint placement."""
    kind = item.get("kind")
    if kind=="tube_x":
        return [[x,item["y"],item["z"]] for x in item["x"]]
    if kind=="bones":
        return [item["bones"]["own"][0]["a"],item["bones"]["own"][0]["b"]]
    if kind=="hand":
        d = np.asarray(item["direction"],float)
        a = np.asarray(item["wrist"],float)
        return [a.tolist(),(a+d/np.linalg.norm(d)*item["length"]).tolist()]
    if kind in ("tube","strand") and "host" not in item and len(item.get("path",[]))>1:
        ends = [item["path"][0],item["path"][-1]]
        if all(np.shape(p)==(3,) for p in ends):
            return [[float(v) for v in p] for p in ends]
    return None




# Strands whose locks a rule makes. Nobody typed the depth of each lock.
RULED = {"scalp","rose","braid"}


def strand_locks(hair, items, bone):
    """Every lock on this bone with its thickness, or None if its depth follows the head and was not typed."""
    result = {}
    for name,(q,index,_) in hair.items():
        item = items[name]
        if item["bone"]!=bone:
            continue
        specs = item.get("locks",[item])
        for k in np.unique(index):
            spec = {**item,**(specs[k] if k<len(specs) else {})}
            typed = not RULED&set(item) and "around" not in spec and spec.get("host") is None
            thick = float(np.max(spec["thickness"] if "thickness" in spec else np.max(spec["width"])*.45)) if typed else None
            result[f"{name}[{k}]" if index.max() else name] = q[index==k],thick
    return result


def decal_step(item, default):
    """Decals carry fine detail like eyes; keep their sampling fine relative to their size when step is not set."""
    if "step" in item or item.get("kind")!="decal" or "radii" not in item:
        return item.get("step",default)
    return min(default,max(min(item["radii"])/16.,default/8.))


def rest(cfg):
    """Lay decals without a lift flush in their host. What they cover sinks by two standard deviations of its splats.

    Returns {host: [(decal, its own clearance), ..]} from bottom to top."""
    flush = {}
    for item in cfg["parts"]:
        if item.get("kind")=="decal" and "lift" not in item:
            item["lift"] = 0.
            flush.setdefault(item["host"],[]).append((item,2*SPREAD*decal_step(item,cfg["step"])))
    return flush


def build(config, output, before=None, allow=(), theme=None, correction=None, *, select=None, reuse=None):
    import character_audit as audit
    if allow and not before:
        raise ValueError("--allow requires --before")
    baseline = audit.read(before) if before else None
    review = {"depth": {}, "front_without_back": [], "textures": {}, "deviations": [], "flat_lids": []}
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    trace = None
    if "measurements" in cfg:
        import measured_design
        if theme or before or allow:
            raise ValueError("Measured revisions use the same project with --correction")
        cfg,trace,output = measured_design.prepare(config,output,correction)
        review["measurement"] = trace
        measured_cfg = json.loads(json.dumps(cfg))
    # Placement belongs to the measured plan. Rebuilding or dressing an already
    # resolved design must not reshape every part that overlaps a body height.
    if theme:
        from shared.themes import apply_theme
        cfg = apply_theme(cfg,theme)
    cfg = apply_looks(cfg)
    cx, floor, unit = cfg["frame"]
    if not np.isfinite(cfg["frame"]).all() or unit <= 0:
        raise ValueError("invalid frame")
    parts, layers, blocks, start = {}, {}, [], 0

    def load(name, mode):
        with Image.open(config.parent / name) as im:
            return np.array(im.convert(mode))

    hosts, measured, masks, finishes, known, facing, under = {}, {}, [], {}, {}, [], []
    if select is not None:
        if reuse is not None:
            raise ValueError("Select generation or assembly")
        output.mkdir(parents=True,exist_ok=False)
    flush = rest(cfg)
    spots, hair, later = {}, {}, {}
    items = {i["id"]:i for i in cfg["parts"]}
    eyed = {i["bone"] for i in cfg["parts"] if i.get("kind")=="decal"}
    for item in cfg["parts"]:
        if isinstance(item.get("gradient"),dict):
            item["gradient"] = drawn_gradient(item["gradient"],load)
        if item.get("kind","profile") in SECTIONS:
            rows, source = part_rows(item,load)
            measured[item["id"]] = rows,source
            hosts[item["id"]] = Profile(dict(item,sections=sections(domed(item,rows))))
    for item in cfg.get("guides",[]):
        # The measured outside of a mass such as the hair. It is never drawn: locks lie on it.
        if set(item)-{"id","rows","dome","exponent"} or not {"id","rows"}<=set(item) or item["id"] in items:
            raise ValueError("guides: id, rows and optional dome or exponent, with an id of their own")
        hosts[item["id"]] = Profile(dict(item,sections=sections(domed(item,item["rows"]))))
        hosts[item["id"]].guide = True
    review["flat_lids"] = flat_lids(cfg["parts"],measured,hosts,floor-cfg["step"])
    review["grey_shadows"] = grey_shadows(cfg["parts"])
    review["copied_locks"] = copied_locks(cfg)
    for item in cfg["parts"]:
        name = item["id"]
        if not name or name in parts:
            raise ValueError(f"empty or duplicate part {name}")
        rows, source = measured.get(name, ([],item.get("kind")))
        if trace and source=="provided":
            proof = trace["parts"][name]
            source = proof.get("origin","measured")
            if "edges" in proof and proof["edges"]:
                source = "existing+measured"
            if "depth" in proof or "hidden" in proof:
                review["deviations"].append(f"{name}: "+proof.get("depth",proof.get("hidden","")))
                source = "inferred"
        review["depth"][name] = source
        if source == "estimated":
            review["deviations"].append(f"{name}: estimated depth_ratio={item['depth_ratio']}")
        if "front" in item and "back" not in item:
            review["front_without_back"].append(name)
        step = decal_step(item, cfg["step"])
        if not np.isfinite(step) or step <= 0:
            raise ValueError("invalid sampling step")
        if select is not None and name not in select:
            continue
        if reuse is not None:
            # Recompose already sampled parts. Only projection, material finish,
            # contact shadows and the final drawing comparisons run together.
            src = reuse[name]
            with np.load(src,allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                if meta["id"]!=name or meta["host"]!=item.get("host") or meta["frame"]!=cfg["frame"]:
                    raise ValueError(f"{name}: changed attachment or coordinates; regenerate this unit")
                data = z["data"]
                info = meta["part"]
                index = len(parts)
                parts[name] = dict(info,index=index,start=start,stop=start+len(data))
                layers.setdefault(item["layer"],[]).append(index)
                blocks.append(data)
                start += len(data)
                masks.append(z["mask"])
                for label,table in (("gain",finishes),("known",known),("spots",spots)):
                    if label in z:
                        table[name] = z[label]
                if "strand" in z:
                    hair[name] = z["strand"],z["lock"],float(z["pitch"])
                if "contact" in cfg:
                    facing.append(z["facing"])
                    under.append(z["under"])
                review["textures"].update(meta["textures"])
                review["deviations"].extend(meta["deviations"])
            continue
        prior_deviations = len(review["deviations"])
        seed = hashlib.sha256(json.dumps([cfg.get("seed", 0), name]).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], "big"))
        try:
            q, colors, front, writable, frame = generate(item,rows,step,rng,hosts,sections)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if "exposed_front" in item:
            # Keep the rear half. Only open the front where the drawing
            # positively identifies another visible part of the base.
            x,y = np.floor(q[:,:2]).astype(int).T
            spans = np.asarray(item["exposed_front"],int)
            h,w = spans[:,0].max()+1,spans[:,2].max()
            exposed = np.zeros((h,w),bool)
            for row,left,right in spans:
                exposed[row,left:right] = True
            inside = front & (x>=0)&(x<w)&(y>=0)&(y<h)
            keep = np.ones(len(q),bool)
            keep[inside] = ~exposed[y[inside],x[inside]]
            if frame is not None:
                frame = {k:v[keep] if isinstance(v,np.ndarray) and len(v)==len(q) else v
                         for k,v in frame.items()}
            q,colors,front,writable = (np.asarray(v)[keep] for v in (q,colors,front,writable))
        base = item["host"] if item.get("kind")=="decal" else name
        if base in flush:
            q = np.asarray(q,float)
            some = np.asarray(front,bool)&np.asarray(writable,bool)
            q[some] = lower(q[some],name,hosts[base],flush[base],2*SPREAD*step)
        masks.append(writable)
        turn = turned(item,items)
        placed = q if turn is None else turn[0].apply(q-turn[1])+turn[1]
        if item.get("kind")=="decal":
            spots[name] = placed
        elif item.get("kind")=="strand" and item["bone"] in eyed and frame is not None and "lock" in frame:
            hair[name] = placed,frame["lock"],step
        if frame is not None and "exact" in frame and "unit" not in item:
            known[name] = frame["normal"] if turn is None else turn[0].apply(frame["normal"])
        if turn is not None or not len(rows):
            # Joint fitting needs three rows even for non-profile surfaces.
            bands = np.array_split(placed[np.argsort(placed[:,1])],3)
            if len(q)<3: raise ValueError("Decrease step: "+name)
            rows = [[float(g[:,1].mean()),float(g[:,0].min()),float(g[:,0].max()),
                     float(g[:,2].min()),float(g[:,2].max())] for g in bands]
        x, y, z = placed.T
        for key, mask, u in (("front", front, x), ("back", ~front, 2*cx-x)):
            if key in item:
                threshold = item.get("white_threshold", cfg.get("white_threshold"))
                spec = item[key] if isinstance(item[key],dict) else {"image":item[key]}
                if set(spec)-{"image","match"} or "image" not in spec:
                    raise ValueError(f"{name}: {key} is an image, or image and match")
                img = prepare_texture(load(spec["image"], "RGBA"), threshold)
                u,v = np.asarray(u,float),y
                if "match" in spec:
                    # An enlarged drawing of this area holds more detail than the full figure.
                    k,move,off = fit(spec["match"])
                    if off.max()>1.5:
                        review["deviations"].append(f"{name}: {key} match points disagree by up to {off.max():.1f} px")
                    u,v = u*k+move[0],v*k+move[1]
                review["textures"][name + "." + key] = dict(white_threshold=threshold,
                    transparent_pixels=int((img[:,:,3]==0).sum()))
                tex = sample(img, u, v)
                valid = writable & mask & (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < len(img))
                alpha = (tex[:, 3] / 255 * valid)[:, None]
                colors += (tex[:, :3] - colors) * alpha
        if item.get("kind","profile")=="profile":
            gain = finish(cfg,item,q,step,None if frame is not None and "exact" in frame else hosts[name],frame=frame,colors=colors,load=load)
        elif "surface" not in item:
            # A model-wide surface has always covered profiles only. Use look to cover every shape.
            gain = None
        elif frame is not None:
            gain = finish(cfg,item,q,step,frame=frame,colors=colors,load=load)
        elif item["surface"]!="plain":
            raise ValueError("A decal cannot carry a surface: "+name)
        else:
            gain = None
        shine = polish = None
        surface = item.get("surface",cfg.get("surface"))
        surface = {"type":surface} if isinstance(surface,str) else surface or {}
        if gain is not None and surface.get("type")=="metal" and "unit" not in item:
            # Reflections depend on where the finished part faces, so the bake uses the rotated directions.
            shine,on = surface_normals(q,item,hosts.get(name),writable,frame)
            if turn is not None:
                shine = turn[0].apply(shine)
            polish = float(surface.get("polish",METAL_POLISH))
            gain = np.ones((len(q),3))
            gain[on] = reflections(shine[on],polish)[:,None]
            shine[~on] = 0
        elif item.get("kind")=="decal" and len(q)>3:
            # A flat patch would light up all at once. Eyes and buttons shine like a shallow lens.
            flat = normals(q)
            flat *= np.where(flat[:,2]<0,-1,1)[:,None]
            shine = flat+np.c_[(q[:,:2]-item["center"])/item["radii"],np.zeros(len(q))]
            shine /= np.linalg.norm(shine,axis=1,keepdims=True)
            if turn is not None:
                shine = turn[0].apply(shine)
        if gain is not None:
            finishes[name] = gain
        if "contact" in cfg:
            host = hosts.get(name)
            if frame is not None:
                way = frame["normal"]
            elif host is not None and item.get("kind","profile")=="profile":
                way = wrap(q,item,host)["normal"].copy()
                # End caps face up and down.
                cap = ~np.asarray(writable,bool)
                way[cap] = np.where(q[cap,1]>q[:,1].mean(),1.,-1.)[:,None]*[0,1,0]
            else:
                way = normals(q) if len(q)>3 else np.tile([0.,0.,1.],(len(q),1))
                if item.get("kind")=="decal":
                    way *= np.where(way[:,2]<0,-1,1)[:,None]
            smooth = q.copy()
        # overlap: splats this many times wider than their spacing asks for, so that a stretched strip stays closed.
        overlap = float(item.get("overlap",1))
        if not 1<=overlap<=4:
            raise ValueError(f"{name}: overlap must be 1..4")
        size = SPREAD*overlap*(frame["pitch"] if frame is not None and "pitch" in frame else step)
        if "unit" in item:
            if frame is None:
                host = hosts.get(name)
                if host is None:
                    raise ValueError("A decal cannot be made of yarn: "+name)
                frame = wrap(q,item,host)
                frame["active"] = np.ones(len(q),bool)
            if gain is not None:
                colors,gain = colors*gain.reshape(len(q),-1),None
                del finishes[name]
            if "projection" in cfg and item.get("paint",{}).get("views")!=[]:
                # The drawing colors the smooth surface first. Hairs and stitches grow from the colored one.
                later[name] = q,frame,step,rng,turn
            else:
                q, colors, size = yarn(item,q,colors,frame,step,rng)
                masks[-1] = np.zeros(len(q),bool)
        if "contact" in cfg:
            if "unit" in item and name not in later:
                # Hairs and stitches must not shade each other, so the shadow falls on the surface they are built on.
                near = cKDTree(smooth).query(q)[1]
                way,smooth = way[near],smooth[near]
            else:
                smooth = q
            facing.append(way if turn is None else turn[0].apply(way))
            under.append(smooth if turn is None else turn[0].apply(smooth-turn[1])+turn[1])
        if turn is not None:
            q = turn[0].apply(q-turn[1])+turn[1]
        x, y, z = q.T
        data = np.zeros((len(q), 17), "<f4")
        data[:, :3] = np.column_stack([x-cx, -z, floor-y]) / unit
        if shine is not None:
            data[:, 3:6] = np.column_stack([shine[:,0],-shine[:,2],-shine[:,1]])
        data[:, 6:9] = (colors/255 - .5) / .28209479
        data[:, 9] = np.log(49)
        data[:, 10:13] = np.log(np.broadcast_to(size,len(q)) / unit)[:,None]
        data[:, 13] = 1
        if not len(data) or not np.isfinite(data).all():
            raise ValueError(name)
        index = len(parts)
        layers.setdefault(item["layer"], []).append(index)
        parts[name] = dict(index=index, start=start, stop=start+len(data), bone=item["bone"],
                           hash=hashlib.sha256(data.tobytes()).hexdigest(), rows=rows)
        if "kind" in item:
            parts[name]["kind"] = item["kind"]
        ends = centerline(item)
        if ends:
            parts[name]["axis"] = ends
        if "material" in item:
            parts[name]["material"] = item["material"]
        if polish is not None:
            parts[name]["baked_polish"] = polish
        if select is not None:
            if name in later:
                raise ValueError(f"{name}: projected yarn requires a separate material pass")
            arrays = dict(data=data,mask=masks[-1])
            if "contact" in cfg:
                arrays.update(facing=facing[-1],under=under[-1])
            for label,table in (("gain",finishes),("known",known),("spots",spots)):
                if name in table:
                    arrays[label] = table[name]
            if name in hair:
                arrays.update(zip(("strand","lock","pitch"),hair[name]))
            meta = dict(id=name,part=parts[name],frame=cfg["frame"],host=item.get("host"),
                        textures={k:v for k,v in review["textures"].items() if k.startswith(name+".")},
                        deviations=review["deviations"][prior_deviations:])
            np.savez(output/f"{index}.npz",meta=json.dumps(meta),**arrays)
        blocks.append(data)
        start += len(data)
    if select is not None:
        if set(parts)!=set(select) or not parts:
            raise ValueError("Unknown or empty unit")
        # A unit is real geometry before any full-outfit visibility decisions.
        (output/"static.ply").write_bytes(splat_ply_bytes(np.vstack(blocks)))
        (output/"parts.json").write_text(json.dumps(dict(frame=cfg["frame"],parts=parts,layers=layers)),encoding="utf8")
        return
    cloud = np.vstack(blocks)
    if "projection" in cfg:
        review["projection"] = project(cloud,cfg,parts,np.concatenate(masks),load,known)
        for part in parts.values():
            part["hash"] = hashlib.sha256(cloud[part["start"]:part["stop"]].tobytes()).hexdigest()
    for name,gain in finishes.items():
        part = parts[name]
        block = cloud[part["start"]:part["stop"]]
        rgb01 = block[:,6:9]*.28209479+.5
        block[:,6:9] = ((rgb01*gain.reshape(len(block),-1)).clip(0,1)-.5)/.28209479
        part["hash"] = hashlib.sha256(block.tobytes()).hexdigest()
    for item in cfg["parts"]:
        if "baked" not in item:
            continue
        part = parts[item["id"]]
        block = cloud[part["start"]:part["stop"]]
        painted = np.load(config.parent/item["baked"],allow_pickle=False)
        if painted.shape!=(len(block),3) or not np.isfinite(painted).all():
            raise ValueError(f"{item['id']}: the shape changed after its colors were baked. Split again or remove baked")
        block[:,6:9] = painted
        part["hash"] = hashlib.sha256(block.tobytes()).hexdigest()
    if "contact" in cfg:
        shadow(cloud,cfg,parts,facing,under)
    review["dull_faces"] = dull_faces(cfg,parts,cloud)
    feather(cloud,cfg,parts)
    if later:
        blocks,start = [],0
        for name,part in parts.items():
            data = cloud[part["start"]:part["stop"]]
            if name in later:
                q,frame,step,rng,turn = later[name]
                q,colors,size = yarn(items[name],q,(data[:,6:9]*.28209479+.5)*255,frame,step,rng)
                if turn is not None:
                    q = turn[0].apply(q-turn[1])+turn[1]
                data = np.zeros((len(q),17),"<f4")
                data[:,:3] = np.column_stack([q[:,0]-cx,-q[:,2],floor-q[:,1]])/unit
                data[:,6:9] = (colors/255-.5)/.28209479
                data[:,9],data[:,13] = np.log(49),1
                data[:,10:13] = np.log(size/unit)[:,None]
                part["hash"] = hashlib.sha256(data.tobytes()).hexdigest()
            part["start"],part["stop"] = start,start+len(data)
            start += len(data)
            blocks.append(data)
        cloud = np.vstack(blocks)
    payload = splat_ply_bytes(cloud)
    output.mkdir(parents=True, exist_ok=False)
    if trace:
        measured_design.save(measured_cfg,trace,config,output)
    (output / "static.ply").write_bytes(payload)
    (output / "parts.json").write_text(json.dumps(dict(frame=cfg["frame"], parts=parts,
        layers=layers, rig=cfg.get("rig", {})), ensure_ascii=False, indent=2), encoding="utf8")


    review["size"] = measure_size(cloud,cfg,parts,load)
    review["sunken_eyes"],review["face_guessed"],review["veiled_eyes"] = {},[],{}
    review["quarter"] = {n:h.face_info for n,h in hosts.items() if h.face_info}
    for name in {i["host"] for i in cfg["parts"] if i.get("kind")=="decal"}:
        eyes = [i for i in cfg["parts"] if i.get("kind")=="decal" and i["host"]==name and i["bone"]=="head"]
        # Two patches at one height on both sides of the middle are a pair of eyes.
        pair = [(a,b) for a in eyes for b in eyes if a["center"][0]<b["center"][0] and abs(a["center"][1]-b["center"][1])<.3*a["radii"][1]]
        for a,b in pair[:1]:
            sink,angle = sunken_eyes(hosts[name],a["center"][1]-a["radii"][1],a["center"][1]+a["radii"][1])
            review["sunken_eyes"][name] = dict(depth=round(sink,2),angle=angle)
            if items[name].get("face") is None:
                review["face_guessed"].append(name)
            if turned(items[name],items) is None:
                cover,reach = strand_locks(hair,items,a["bone"]),1.2*max([h[2] for h in hair.values()],default=1)
                for eye in (a,b):
                    found = veils(spots[eye["id"]],eye["center"],eye["radii"],cover,hosts[name],reach)
                    if found:
                        review["veiled_eyes"][eye["id"]] = found
    review["fidelity"] = fidelity(cloud,cfg,parts,load)
    review["masses"] = check_masses(cloud,cfg,parts,load)
    review["outline"] = outline(cloud,cfg,parts,load,output/"outline.png")
    review["approved"] = cfg.get("approved",{})
    review["unfinished"] = unfinished(cfg,review)
    report = output / "audit.json"
    review["before"] = str(before) if before else None
    review["allow"] = list(allow)
    try:
        state = audit.read(output)
        review["changed"] = audit.compare(baseline, state, allow) if before else None
        review["status"] = "passed"
    except ValueError as exc:
        review.update(status="failed", error=str(exc))
        raise
    finally:
        report.write_text(json.dumps(review, indent=2, ensure_ascii=False), encoding="utf8")

    # Drawing takes most of the time, so both pictures are made at once.
    with ThreadPoolExecutor(3) as pool:
        face = pool.submit(portrait,cloud,cfg,parts,load,output/"face.png")
        bare = [np.arange(p["start"],p["stop"]) for n,p in parts.items() if items[n].get("layer")=="base"]
        body = [pool.submit(preview,cloud[np.concatenate(bare)],output/"body.png")] if 0<len(bare)<len(parts) else []
        for job in body+[pool.submit(preview,cloud,output/"preview.png"),pool.submit(check_masses,cloud,cfg,parts,load,output/"masses.png"),pool.submit(board,cloud,cfg,parts,load,output/"compare.png")]+[
                    pool.submit(quarter,cloud,cfg,parts,hosts[n],items[n],load(items[n]["face"]["quarter"]["image"],"RGB"),output/f"quarter_{n}.png")
                    for n in review["quarter"] if "image" in items[n]["face"]["quarter"]]:
            job.result()
        faint = face.result()
    if faint:
        print("face: drawn details without a counterpart in the model, circled in face.png. Name each one, then add it or say why not: "
              +", ".join(f"{n} at {at}" for n,at in enumerate(faint,1)))
    for name,found in review["sunken_eyes"].items():
        # A dent smaller than the sampling step cannot be seen.
        if found["depth"]>items[name].get("step",cfg["step"]):
            print(f"{name}: the outline sinks {found['depth']} units at the eyes, seen from {found['angle']} degrees. "
                  "Remove relief beside the eyes and cheeks, or smooth the rows")
    for name,found in review.get("projection",{}).get("bleed",{}).items():
        print(f"{name}: {found['share']:.1%} of it carries the hue of {found['like']}, around {found['at']}. "
              "If the drawing has no such pattern on this part, set paint.hue to \"own\". If it has, set \"any\" (references/surfaces.md)")
    for name,found in review.get("projection",{}).get("lost",{}).items():
        print(f"{name}: paint.hue refused {found['share']:.0%} of the drawing on this part, where it is mostly {found['drawn']}. "
              "If that is the part itself, measure its color in the drawing. If it is a neighbor, correct the shape or the depth")
    for name,found in review["veiled_eyes"].items():
        print(f"{name}: seen from {found['turn']} degrees, hair floating off the face hides {found['hidden']:.0%} of the middle of this eye. "
              f"Laid on the skin it would hide {found['laid']:.0%}. Give these locks host: {', '.join(found['parts']) or 'all front locks'} (references/surfaces.md)")
    if review["copied_locks"]:
        twice = [c["part"] for c in review["copied_locks"] if c["twice"]]
        print("these locks copy their colors from the drawing, which leaves blots where strokes and locks do not coincide: "
              +", ".join(c["part"] for c in review["copied_locks"])+(". Shaded a second time on top: "+", ".join(twice) if twice else "")
              +". For drawn hair use paint views [] with line_color, mass and shade_color (references/surfaces.md)")
    grey = review["grey_shadows"]
    if grey:
        print(f"shade_color is on {grey[0]['like']} but not on other parts of its layer and color, whose shadows turn grey beside it: "
              +", ".join(g["part"] for g in grey))
    for name,given,shown,share in review["dull_faces"]:
        print(f"{name}: skin was given as {given} but {share:.0%} of the front of the face is darker, around {shown}. "
              "Unless the drawing shades the face, paint it flat: give this part surface plain and contact 0 (references/surfaces.md)")
    for name,end in review["flat_lids"]:
        print(f"{name}: the {end} is closed flat while its outline is still rounding. Use dome instead of close")
    for name in review["face_guessed"]:
        print(f"{name}: front and side views leave the roundness of this face open, and nothing decides it. "
              "Measure a three-quarter drawing into face (references/face.md), or write \"face\": false for a snout or a simple head")
    for name,info in review["quarter"].items():
        off = {k:v for k,v in info["landmark_miss"].items() if v>2*items[name].get("step",cfg["step"])}
        if max(abs(info["pitch"]),abs(info["roll"]))>10:
            print(f"{name}: the head in the quarter view comes out tilted by {info['pitch']} and {info['roll']} degrees. "
                  "If the drawing is level, add landmarks that both views show, or read them again")
        print(f"{name}: quarter view solved at {info['angle']} degrees"+(f". These landmarks do not fit it, in design units: {off}" if off else ""))
    for name,view in (review["size"] or {}).items():
        far = ", ".join(f"y{r['y']} {r['left']}/{r['right']}" for r in view["check"])
        print(f"{name}: overlap {view['overlap']:.3f}. Left/right gaps above {view['limit']}px: {far or 'none'}")
    for name,view in review["fidelity"].items():
        print(f"{name}: shows {view['shows']} of the drawn lines and patterns"+(". Less than half on: "
              +", ".join(f"{f['part']} {f['shows']}" for f in view["blank"][:12]) if view["blank"] else ""))
    for name,view in review["outline"].items():
        if view["places"]:
            print(f"{name} outline, places thicker than {view['limit']}px. Numbers as in rows, model > drawing. See outline.png")
            for n,f in enumerate(view["places"][:12],1):
                e = f["edges"]
                ends = ", ".join(f"{'at' if e['edge']=='y' else 'y'} {v:g}: {e['edge']} {p:g} > {q:g}" for v,p,q in e["rows"])
                print(f"  {n} {f['part']} {f['kind']}: {ends or f['at']}")
    for name,found in review["masses"].items():
        for view,m in found.items():
            print(f"{name} {view}: overlap {m['overlap']} with the drawn mass"+(". " if m["places"] else "")
                  +", ".join(f"{p['kind']} {p['share']:.0%} at {p['at']}" for p in m["places"]))
    if review["unfinished"]:
        steps = review["unfinished"]
        print(f"NOT FINISHED, {len(steps)} left: "+"; ".join(f"{s['step']} ({s['why']})" for s in steps[:10])+(" ..." if len(steps)>10 else "")
              +". Do them as references/surfaces.md and references/face.md describe, or ask the user and write the reason they accept into approved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--allow", nargs="+", default=[])
    parser.add_argument("--theme", type=Path)
    parser.add_argument("--existing",action="store_true",help="Rebuild a pre-existing legacy design")
    parser.add_argument("--correction",help="Findings from the preceding measured generation")
    args = parser.parse_args()
    request = json.loads(args.config.read_text(encoding="utf-8-sig"))
    measured = "measurements" in request
    # Preserve single-part inspection for existing workflows.
    probe = len(request.get("parts",[]))==1 and "wardrobe" not in request
    if not measured and (args.correction or not (probe or args.existing or args.before or args.theme)):
        parser.error("New designs require measurements and wardrobe. See references/measured-flow.md. Legacy designs use --existing")
    build(args.config, args.output, args.before, args.allow, args.theme, args.correction)
