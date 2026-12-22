"""Opt-in measured outfit fitting. All outputs are separate candidates."""
import argparse
import copy
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve()
sys.path.append(str(HERE.parents[3]))
import outfit
from quality_cycles import LIMIT, reserve


def silhouette(view, folder):
    if "polygon" in view:
        im = Image.new("L", tuple(view["size"]))
        ImageDraw.Draw(im).polygon(list(map(tuple, view["polygon"])), fill=255)
    else:
        im = Image.open(folder/view["mask"])
    if "background" in view:
        delta = np.asarray(im.convert("RGB"), float)-view["background"]
        mask = np.linalg.norm(delta, axis=2)>view.get("threshold", 30)
    else:
        mask = np.asarray(im.getchannel("A") if view.get("alpha") else im.convert("L"))>127
    if not mask.any():
        raise ValueError("Blank silhouette")
    return mask


def register(view, folder, m, center, dest, side):
    mask = silhouette(view, folder)
    waist = m["waist"]
    length = waist["y"]-m["top"]
    targets = dict(top=m["top"], chest=m["chest"]["y"], waist=waist["y"],
                   knee=m["limbs"]["thigh_L"]["end"][1],
                   ankle=m["limbs"]["shin_L"]["end"][1])
    pairs = sorted((v, targets[k]) for k,v in view["anchors"].items())
    a,b = np.asarray(pairs, float).T
    if len(a)<2 or min(np.diff(a))<=0 or min(np.diff(b))<=0 or view["span"]<=0:
        raise ValueError("Need positive waist span and ordered landmarks")
    scale = waist["depth" if side else "width"]/view["span"]
    h,w = mask.shape
    # Extrapolate beyond named landmarks using the nearest segment.
    idx = np.clip(np.searchsorted(a, np.arange(h))-1, 0, len(a)-2)
    y = b[idx]+(np.arange(h)-a[idx])*(np.diff(b)/np.diff(a))[idx]
    rows = np.flatnonzero(mask.any(1))
    if len(rows)<3 or np.diff(rows).max()>1:
        raise ValueError("Split vertically disconnected panels")
    widths = w-mask[rows].argmax(1)-mask[rows,::-1].argmax(1)
    bands = np.column_stack(((y[rows]-m["top"])/length, widths*scale/waist["width"]))
    pad = max(12,round(.2*max(h,w)))
    dy = (y[-1]-y[0])/(h-1)
    aligned = mask[np.rint(np.interp(y[0]+dy*np.arange(h),y,np.arange(h))).astype(int)]
    Image.fromarray(np.pad(aligned,pad)).save(dest)
    left = center-(view.get("center",w/2)+pad)*scale
    box = [left,y[0]-pad*dy,left+(w+2*pad)*scale,y[-1]+(pad+1)*dy]
    return bands, dict(mask=str(dest.resolve()),box=box,view="side" if side else "front")


def expand(body, brief, out):
    cfg = outfit.read(brief)
    meta, blocks = outfit.load(body)
    m = outfit.inspect_body(meta,blocks)
    z = outfit.frame_for("chest",m,meta["wardrobe"]["anchors"],blocks,meta["frame"])[0][2]
    cfg.pop("approved_source", None)
    measured = {}
    for mat in cfg["materials"].values():
        if "swatch" in mat:
            tile = mat["swatch"]
            tile["image"] = str((brief.parent/tile["image"]).resolve())
        if "sample" in mat:
            sample = mat.pop("sample")
            rgb = np.asarray(Image.open(brief.parent/sample["image"]).convert("RGB"))
            pixels = rgb[silhouette(sample,brief.parent)]
            mat["color"] = bytes(np.median(pixels,axis=0).astype("uint8")).hex()
    parts = []
    guides = cfg.pop("guides",{})
    if "drawing" in cfg:
        cfg.pop("drawing")
        report = outfit.read(out/"drawing/measurements.json")
    else:
        report = {}
    for p in cfg.pop("parts"):
        name = p["id"]
        p.setdefault("host","chest")
        if "asset" in p:
            if any(k in p for k in ("draft","views","trims","trace","mount","path","profile")):
                raise ValueError("Do not mix asset reuse with procedural generation")
            asset = p["asset"]
            if "region" in asset:
                key = asset.pop("region")
                if key not in report or "source" in asset:
                    raise ValueError("Use a measured region or a source asset")
                if report[key].get("focus_points") and asset.get("visibility"):
                    asset["visibility"]["focus_mask"] = str((out/"drawing"/(key+".focus.npy")).resolve())
                asset["source"] = str((out/"drawing"/(key+".ply")).resolve())
            else:
                asset["source"] = str((brief.parent/asset["source"]).resolve())
            parts.append(p)
            continue
        if "draft" in p:
            from drawing import draft
            draft(p,guides,m)
        if "over" in p:
            p["clear"] = p.pop("over")
        if "views" in p:
            views = p.pop("views")
            if not name.isidentifier() or p["host"]!="chest" or p.get("pair") or "front" not in views:
                raise ValueError("Use a single torso panel with front view")
            measured[name] = {}
            for key,view in views.items():
                if key not in ("front","side","back"):
                    raise ValueError(key)
                side = key=="side"
                bands,test = register(view,brief.parent,m,z if side else m["waist"]["center"],
                                      out/f"{name}-{key}.png",side)
                measured[name][key] = bands.tolist()
                cfg.setdefault("references",[]).append(dict(test,parts=[name],quality=view.get("quality",{})))
            front = np.array(measured[name]["front"])
            n = p.pop("stations",17)
            if not 3<=n<=100:
                raise ValueError("Use 3..100 stations")
            t = np.linspace(*front[[0,-1],0],n)
            peak = int(front[:,1].argmax())
            curved = peak>.78*len(front) and front[-1,1]<.6*front[peak,1]
            if p.pop("curved_hem",curved):
                # Across a rounded hem the last scanlines are chords, not girths.
                tail = front[peak:]
                fraction = tail[:,1]/tail[0,1]
                lift = t[-1]-tail[:,0]
                u,ix = np.unique(fraction[::-1],return_index=True)
                p["hem_lift"] = np.column_stack((u,lift[::-1][ix])).tolist()
                front[peak:,1] = tail[0,1]
                t = np.unique(np.append(t,front[peak,0]))
            width = np.interp(t,*front.T)
            if "side" in measured[name]:
                depth = np.interp(t,*np.array(measured[name]["side"]).T)
            else:
                depth = width*p.pop("depth_ratio",m["waist"]["depth"]/m["waist"]["width"])
            p.setdefault("ease",0)
            p.setdefault("clear",["chest"])
            p["fit"] = "flare"
            p["profile"] = np.column_stack((t,width,depth)).tolist()
        if report and "profile" in p and p.get("fit","follow")=="follow":
            p.setdefault("body_depth",dict(volume=True))
        if "trace" in p:
            from measure_drawing import apply
            apply(p,p.pop("trace"),report,out/"drawing")
        parts.append(p)
        for trim in p.pop("trims",[]):
            v = trim.pop("at")
            parts.append(dict(trim,host=name,pair=p.get("pair",False),
                              path=[[0,v,.01],[1,v,.01]]))
        for patch in [p.get("print",{}),*p.get("strips",[])]:
            if "image" in patch:
                patch["image"] = str((brief.parent/patch["image"]).resolve())
    for ref in cfg.get("references",[]):
        ref["mask"] = str((brief.parent/ref["mask"]).resolve())
    if any("sewn_under" in p for p in parts):
        from drawing import nest
        nest(parts,cfg.get("spacing",.013))
    cfg["parts"] = parts
    outfit.write(out/"bands.json",measured)
    return cfg,measured


def evaluate(cfg, folder, measured):
    review = outfit.read(folder/"review.json")
    m = outfit.read(folder/"measurements.json")
    from fit_rules import tolerances, ratios
    policy = tolerances(cfg)
    proposals = {}
    deviations = {}
    errors = []
    for i,(ref,r) in enumerate(zip(cfg.get("references",[]),review["references"])):
        limits = tolerances(cfg,ref)
        errors.extend(ratios(r,limits))
        name = ref["parts"][0]
        if len(ref["parts"])!=1 or name not in measured:
            continue
        p = next(p for p in cfg["parts"] if p["id"]==name)
        masks = np.asarray(Image.open(folder/f"compare-{i}.png"))[:,:,:2]>0
        h,w,_ = masks.shape
        _,top,_,bottom = ref["box"]
        col = 2 if ref.get("view")=="side" else 1
        hem = p.get("hem_lift")
        if hem and col==1:
            # Compare lower contours at shared x positions, normalized by garment height.
            common = masks.any(0).all(1)
            ends = h-masks[::-1,common,:].argmax(0)
            height = np.ptp(np.nonzero(masks[:,:,0])[0])+1
            error = float(np.percentile(abs(ends[:,0]-ends[:,1]),95)/height)
            deviations[f"{name}/{i}/hem_p95"] = error
            errors.append(error/limits["hem"])
        for j,row in enumerate(p["profile"]):
            if hem and col==1 and row[0]>p["profile"][-1][0]-max(v for _,v in hem):
                continue
            y = m["top"]+row[0]*(m["waist"]["y"]-m["top"])
            v = round((y-top)*h/(bottom-top))
            band = masks[max(0,v-3):v+4].any(0)
            if band.any(0).all():
                target,actual = w-band.argmax(0)-band[::-1].argmax(0)
                proposals.setdefault((name,j,col),[]).append(float(target/actual-1))
    candidate = copy.deepcopy(cfg)
    for (name,j,col),values in proposals.items():
        delta = float(np.mean(values))
        deviations[f"{name}/{j}/{col}"] = values
        errors.append(max(map(abs,values))/policy["section"])
        if abs(delta)>policy["deadband"]:
            p = next(p for p in candidate["parts"] if p["id"]==name)
            p["profile"][j][col] *= float(1+np.clip(delta*policy["gain"],-policy["max_step"],policy["max_step"]))
    collisions = sum(v.get("clearance",{}).get("after",0) for v in review["parts"].values())
    outfit.write(folder/"deviations.json",deviations)
    return (collisions,max(errors,default=0),sum(errors)),candidate,review


def run(body, brief, out, response="", rounds=0, db=Path("work/quality/cycles.sqlite"), rig=False):
    if not 0<=rounds<=LIMIT or (rounds and not response.strip()):
        raise ValueError("Supply shared response ID for bounded corrections")
    out.mkdir(parents=True,exist_ok=False)
    spec = outfit.read(brief)
    if "drawing" in spec:
        from measure_drawing import measure
        drawing = spec["drawing"]
        meta,blocks = outfit.load(body)
        with Image.open(brief.parent/drawing["image"]) as source:
            report = measure(source.convert("RGB"),drawing["regions"],brief.parent,out/"drawing",
                             (meta,blocks,outfit.inspect_body(meta,blocks)))
        del meta,blocks
        if not any("trace" in p or "region" in p.get("asset",{}) for p in spec["parts"]):
            raise ValueError("Bind measured regions to the design before fitting")
        outfit.write(out/"unmeasured.json",[p["id"] for p in spec["parts"] if "trace" not in p and "asset" not in p])
    if "approved_source" in spec:
        from preserve_base import assemble
        from refit import refit
        src = spec["approved_source"]
        if not spec.get("replace_only") or not src or set(src)-{"donor","partition","pattern"}:
            raise ValueError("Use approved_source with replace_only and donor/partition or pattern")
        if "donor" in src or "partition" in src:
            assemble(body,brief.parent/src["donor"],outfit.read(brief.parent/src["partition"]),
                     out/"assembled",True)
            body = out/"assembled"
        if "pattern" in src:
            refit(body,outfit.read(brief.parent/src["pattern"]),out/"fitted")
            body = out/"fitted"
    cfg, measured = expand(body,brief,out)
    history = []
    best = None
    for i in range(rounds+1):
        if i:
            try:
                reserve(db,response,uuid.uuid4().hex)
            except RuntimeError as err:
                reason = str(err)
                break
        design = out/f"design-{i}.json"
        dest = out/f"candidate-{i}"
        outfit.write(design,cfg)
        try:
            outfit.build(body,design,dest)
            score,updated,review = evaluate(cfg,dest,measured)
        except ValueError as err:
            if not i:
                raise
            reason = str(err)
            break
        history.append(dict(folder=dest.name,score=score))
        if best is not None and score>=best:
            reason = "no improvement"
            break
        best,selected = score,dest
        passed = review["status"]=="visual_review_required" and score[1]<=1
        reason = "visual check" if passed else "no local adjustment" if updated==cfg else "round limit"
        if passed or updated==cfg:
            break
        cfg = updated
    result = dict(selected=selected.name,history=history,stop=reason,
                  missing_views={k:sorted({"front","side","back"}-v.keys()) for k,v in measured.items()},
                  unmeasured=review_unmeasured(selected),
                  status="visual_review_required" if passed else "correction_required")
    outfit.write(out/"result.json",result)
    if rig:
        if not passed:
            raise ValueError("Check fitting before rigging")
        subprocess.run([sys.executable,str(HERE.parents[2]/"gs-character-rig/scripts/rig.py"),
                        "build",str(selected),str(out/"rig")],check=True)
    return result


def review_unmeasured(dest):
    return outfit.read(dest/"review.json")["unmeasured"]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("body","brief","out"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--response",default="")
    cli.add_argument("--rounds",type=int,default=0)
    cli.add_argument("--db",type=Path,default=Path("work/quality/cycles.sqlite"))
    cli.add_argument("--rig",action="store_true")
    print(run(**vars(cli.parse_args())))
