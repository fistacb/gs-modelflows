"""Build a v1 character package from a layered design or an audited static build."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SKILL = HERE.parent
modeling = SKILL.parent / "gs-character-modeling" / "scripts"
if not (HERE / "character_layers.py").exists():
    sys.path.insert(0, str(modeling))
import character_layers
import character_audit
from joint_stress import stress
from shared import harmonic_dqs as dq
from shared.ply_io import splat_ply_bytes
from shared.gaussian_preview import preview


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def vector(v):
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected three finite coordinates")
    return a


def skeleton(info, settings):
    # Fit pivots in source image coordinates, convert exactly once to Z-up.
    cx, floor, unit = info["frame"]
    hierarchy = dict(root=None, pelvis="root", spine_lower="root", chest="spine_lower",
                     neck="chest", head="neck")
    for side in ("_L", "_R"):
        for chain in (["chest","upper_arm","forearm","hand"], ["root","thigh","shin","foot"]):
            parent = chain[0]
            for link in chain[1:]:
                hierarchy[link+side] = parent
                parent = link+side
    overrides = settings.get("bones", {})
    parts = info["parts"]
    wardrobe = info.get("wardrobe",{})
    sources = {}
    for key in wardrobe.get("base",parts):
        sources.setdefault(parts[key]["bone"],key)
    sources.update(wardrobe.get("anchors",{}))
    for name,spec in overrides.items():
        if wardrobe and spec.get("source") is not None and spec["source"] not in wardrobe["base"]:
            raise ValueError("A joint cannot depend on clothing: "+name)
    # Infer missing trunk anchors from the torso rather than props or hair.
    ref = parts[sources.get("chest", next(iter(parts)))]["rows"]
    top, bottom = ref[0][0], ref[-1][0]
    span = max(bottom-top, 1)
    hip = np.mean([parts[sources[b]]["rows"][0][0] for b in ("thigh_L","thigh_R")
                   if b in sources] or [bottom])
    defaults = {"root": (hip, hip-span*.1), "pelvis": (hip, hip-span*.2),
                "spine_lower": (hip, bottom-span*.25), "chest": (bottom, top),
                "neck": (top, top-span*.15)}
    bones, visiting = {}, set()

    def world(v):
        x,y,z = vector(v)
        return [(x-cx)/unit, -z/unit, (floor-y)/unit]

    def add(name):
        if name in bones:
            return
        if name in visiting or not isinstance(name,str) or not name:
            raise ValueError(f"Invalid bone hierarchy: {name}")
        visiting.add(name)
        spec = overrides.get(name, {})
        if name not in hierarchy and "parent" not in spec:
            raise ValueError(f"Unknown bone {name}: specify rig.bones.{name}.parent")
        parent = spec.get("parent", hierarchy.get(name))
        if not parent and name != "root":
            raise ValueError("Only root may have no parent")
        if parent is not None:
            add(parent)
        source = spec.get("source", sources.get(name))
        if name == "root" or source is None:
            if name not in defaults and not {"head","tail"} <= spec.keys():
                raise ValueError(f"Provide source or head and tail for {name}")
            a,b = defaults.get(name, (0,1))
            h,t = [cx,a,0], [cx,b,0]
        else:
            rows = parts[source]["rows"]
            def center(row):
                y,l,r,a,b = row
                return [(l+r)/2,y,(a+b)/2]
            h,t = center(rows[0]), center(rows[-1])
            if name in ("head","neck","chest","spine_lower","pelvis"):
                h,t = t,h
        h,t = world(spec.get("head",h)), world(spec.get("tail",t))
        if np.linalg.norm(np.subtract(t,h)) < 1e-7:
            raise ValueError(f"Zero length bone {name}: set head and tail")
        bones[name] = dict(parent=parent,head=h,tail=t,source=source)
        visiting.remove(name)
    for name in ["root", *sources, *overrides]:
        add(name)
    return bones


def skin(data, parts, bones, settings):
    names = list(bones)
    weights = np.zeros((len(data), len(names)), "<f4")
    binds = settings.get("bindings", {})
    if set(binds)-parts.keys():
        raise ValueError("Binding names must be part IDs")
    for key, p in parts.items():
        sl = slice(p["start"],p["stop"])
        spec = binds.get(key, {})
        chain = spec.get("bones", [p["bone"]])
        if not isinstance(chain,list) or not chain or len(set(chain))!=len(chain):
            raise ValueError("Bad bone list: "+key)
        ids = [names.index(b) for b in chain]
        if len(ids)==1:
            weights[sl,ids[0]] = 1
            continue
        # Only explicitly allowed segments participate, preventing opposite-limb bleed.
        xyz = data[sl,:3]
        distances = []
        for b in chain:
            start = np.array(bones[b]["head"])
            axis = np.subtract(bones[b]["tail"],start)
            rel = xyz-start
            along = np.clip((rel @ axis)/(axis @ axis),0,1)
            distances.append(np.sum((rel-along[:,None]*axis)**2, axis=1))
        d = np.stack(distances,axis=1)
        width = float(spec.get("blend",.025))
        if not np.isfinite(width) or width<=0:
            raise ValueError("blend must be positive")
        w = np.exp((d.min(1,keepdims=True)-d)/(2*width**2))
        w[w<1e-5] = 0
        weights[sl,ids] = w/w.sum(1,keepdims=True)
    return weights


def expressions(data, parts, settings, out, face=None, cache=None):
    keys = {}
    for i,(name, targets) in enumerate(settings.get("expressions",{}).items()):
        chunks = []
        for part, spec in targets.items():
            p = parts[part]
            ids = np.arange(p["start"],p["stop"])
            xyz = data[ids,:3]
            center = (xyz.min(0)+xyz.max(0))/2
            scale = vector(spec.get("scale",[1,1,1]))
            delta = (xyz-center)*(scale-1)+vector(spec.get("move",[0,0,0]))
            if face:
                from shared.face_fit import adjust
                delta = adjust(face,cache,name,part,xyz,delta)
            rows = np.empty(len(ids),dtype=[("id","<u4"),("delta","<f4",3)])
            rows["id"],rows["delta"] = ids,delta
            chunks.append(rows)
        rows = np.concatenate(chunks)
        filename = f"key_{i:03}.bin"
        rows.tofile(out/filename)
        keys[name] = dict(file=filename,records=len(rows))
    return keys


def clear_skirts(posed, parts):
    """Expand a closed skirt only where a posed leg exceeds its resting envelope."""
    from scipy.ndimage import maximum_filter1d, gaussian_filter1d
    def span(p):
        return slice(p["start"],p["stop"])
    legs = [span(p) for p in parts.values() if p.get("bone","").startswith(("thigh_", "shin_"))]
    skirts = [span(p) for p in parts.values() if p.get("outfit_physics")=="skirt"
              and p.get("kind","profile")=="profile" and p.get("bone")=="root"]
    if not legs or not skirts:
        return
    limb = np.concatenate([posed[s,:3] for s in legs])
    for s in skirts:
        cloth = posed[s,:3]
        lo,hi = cloth[:,2].min(),cloth[:,2].max()
        if hi-lo < 1e-5:
            continue
        count = 24
        def bins(a):
            return np.clip(((a[:,2]-lo)*count/(hi-lo)).astype(int),0,count-1)
        leg = limb[(limb[:,2]>=lo-.006)&(limb[:,2]<=hi)]
        if not len(leg):
            continue
        idx = bins(cloth)
        low = np.full((count,2),np.inf)
        high = -low.copy()
        np.minimum.at(low,idx,cloth[:,:2])
        np.maximum.at(high,idx,cloth[:,:2])
        ok = np.flatnonzero(high[:,0]>low[:,0])
        if len(ok)<2:
            continue
        for bound in (low,high):
            for col in range(2):
                bound[:,col] = np.interp(np.arange(count),ok,bound[ok,col])
        center = (low+high)/2
        radius = np.maximum((high-low)/2,.001)
        j = bins(leg)
        uv = (leg[:,:2]-center[j])/radius[j]
        rel = (cloth[:,:2]-center[idx])/radius[idx]
        for axis in range(2):
            for sign in (-1,1):
                # Directional support on the ellipse, tapered at the waist.
                hit = (np.linalg.norm(uv,axis=1)>1)&(uv[:,axis]*sign>.5)
                if not hit.any():
                    continue
                excess = np.zeros(count)
                factor = np.sqrt(np.maximum(.32,1-uv[hit,1-axis]**2))
                np.maximum.at(excess,j[hit],uv[hit,axis]*sign/factor-1)
                lift = gaussian_filter1d(maximum_filter1d(excess,5),1)
                amount = np.interp((cloth[:,2]-lo)*count/(hi-lo)-.5,np.arange(count),lift)
                amount *= np.clip((hi-cloth[:,2])/(hi-lo)*4,0,1)
                cloth[:,axis] += sign*np.maximum(0,sign*rel[:,axis])*radius[idx,axis]*np.minimum(amount*1.09,1.5)


class Runtime:
    def __init__(self, folder):
        character_audit.read(folder)
        self.root = folder
        self.rig = read(folder/"expressions.json")
        self.bones = read(folder/"rig_skeleton.json")["bones"]
        self.names = list(self.bones)
        self.base = np.frombuffer((folder/"master.ply").read_bytes().split(b"end_header\n",1)[1],
                                  dtype="<f4").reshape(-1,17)
        with np.load(folder/"skin_weights.npz",allow_pickle=False) as f:
            self.weights = f["weights"]

    def pose(self, rotation=None, expression=None, cloth=True):
        result = self.base.copy()
        for key, amount in (expression or {}).items():
            if not 0 <= amount <= 1:
                raise ValueError("Expression weight outside 0..1")
            path = self.root/self.rig["keys"][key]["file"]
            changes = np.fromfile(path,dtype=[("id","<u4"),("delta","<f4",3)])
            result[changes["id"],:3] += changes["delta"]*amount
        if rotation:
            if set(rotation)-self.bones.keys():
                raise ValueError("Unknown rotation bone")
            rotations = {k:dq.euler_xyz(*vector(v)) for k,v in rotation.items()}
            world = dq.compute_fk_transforms(self.bones,self.names,rotations)
            result[:,:3],result[:,13:] = dq.deform_dqs(
                result[:,:3],result[:,13:],self.names,self.weights,world,np.ones(len(result),bool))
            if cloth and any(k.startswith(("thigh_", "shin_")) and any(v) for k,v in rotation.items()):
                clear_skirts(result,self.rig.get("parts",{}))
            if cloth and any(any(v) for v in rotation.values()):
                from shared.outfits import sleeve_clearance
                parts = self.rig.get("parts",{})
                for part in parts.values():
                    spec = part.get("clearance")
                    if not spec:
                        continue
                    sleeve = result[part["start"]:part["stop"],:3]
                    skirt = np.vstack([result[parts[k]["start"]:parts[k]["stop"],:3]
                                       for k in spec["parts"]])
                    sleeve_clearance(skirt,sleeve,spec["margin"],correct=True)
        return result

def build(source, dest, plan=None, theme=None, outfit=None, base_only=False):
    import physics
    if dest.exists():
        raise FileExistsError(dest)
    from_design = source.is_file()
    if from_design:
        source_file = source
        source = dest/"static"
        character_layers.build(source_file,source,theme=theme,outfit=outfit,base_only=base_only)
    elif theme or outfit or base_only:
        raise ValueError("--theme, --outfit and --base-only need a design JSON")
    character_audit.read(source)
    if (source/"audit.json").exists() and read(source/"audit.json")["status"] != "passed":
        raise ValueError("Source audit failed")
    info = read(source/"parts.json")
    cfg = read(plan) if plan else info.get("rig",{})
    parts = info["parts"]
    blob = (source/"static.ply").read_bytes()
    data = np.frombuffer(blob.split(b"end_header\n",1)[1],dtype="<f4").reshape(-1,17)
    for key,p in parts.items():
        if hashlib.sha256(data[p["start"]:p["stop"]].tobytes()).hexdigest()!=p["hash"]:
            raise ValueError("Stale part: "+key)
    sha = hashlib.sha256(blob).hexdigest()
    bones = skeleton(info,cfg)
    w = skin(data,parts,bones,cfg)
    out = dest/"v1"
    out.mkdir(parents=True)
    (out/"master.ply").write_bytes(blob)
    write(out/"rig_skeleton.json",dict(bones=bones))
    write(out/"layers.json",info["layers"])
    np.savez_compressed(out/"skin_weights.npz",bone_names=list(bones),weights=w)
    face = info.get("face_fit")
    cache = {}
    if face and face["keys"]:
        archive = source/"face_keys.npz"
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=face["keys_sha256"]:
            raise ValueError("Stale face keys")
        with np.load(archive,allow_pickle=False) as f:
            cache = dict(f)
        for name,targets in face["keys"].items():
            if set(targets)-set(cfg.get("expressions",{}).get(name,{})):
                raise ValueError("Missing approved expression targets: "+name)
    keys = expressions(data,parts,cfg,out,face,cache)
    write(out/"expressions.json",dict(sha256=sha,frame=info["frame"],parts=parts,keys=keys))
    write(out/"meta.json",dict(master_sha256=sha,points=len(data)))
    write(dest/"rig_plan.json",cfg)
    runtime = Runtime(out)
    for key in keys:
        if not np.isfinite(runtime.pose(expression={key:1})).all():
            raise ValueError("Nonfinite key: "+key)
    tests = cfg.get("tests")
    if tests is None:
        tests = []
        for name in bones:
            family = name.split("_")[0]
            axis, lo, hi = {"forearm":("X",-65,10),"shin":("X",-10,55),
                            "upper":("Y",-35,35),"thigh":("X",-35,25),
                            "head":("Z",-30,30),"neck":("Z",-15,15)}.get(family,("X",-15,15))
            tests.append(dict(bone=name,axis=axis,angles=[0,lo,0,hi,0]))
    write(dest/"joints.json",tests)
    results = stress(runtime,tests)
    if not all(any(r["bone"]==b for r in results) for b in bones):
        raise ValueError("Each bone requires a nonzero test")
    write(dest/"stress.json",results)
    if any(r["outside"] for r in results):
        raise ValueError("Unrelated points moved: inspect stress.json")
    motion = cfg.get("physics",{})
    if motion is not False and not plan and any("outfit_physics" in p for p in parts.values()):
        groups = motion.get("groups",{}).copy()
        infer = not groups
        for key,p in parts.items():
            kind = p.get("outfit_physics",physics.category(key) if infer else "fixed")
            if kind!="fixed":
                if key in groups:
                    raise ValueError("Outfit physics group collision: "+key)
                groups[key] = dict(profile=kind,parts=[key])
        motion = dict(motion,groups=groups) if groups else False
    prepared = False
    if motion is not False and (motion.get("groups") or any(physics.category(p)!="fixed" for p in parts)):
        if "colliders" not in motion:
            motion = dict(motion, colliders=[key for key,p in parts.items()
                          if p["bone"].startswith(("thigh_", "shin_", "foot_"))
                          and physics.category(key) == "fixed"
                          and not any(key in g["parts"] for g in motion.get("groups",{}).values())])
        write(dest/"physics_plan.json",motion)
        physics.build(argparse.Namespace(rig=out, out=dest/"physics", ids=None,plan=dest/"physics_plan.json"))
        prepared = True
    report = dict(points=len(data),bones=list(bones),keys=list(keys),physics=prepared,
                  tests=len(results),inactive=sorted({r["bone"] for r in results if not r["moved"]}),
                  max_p99=max((v for r in results for v in r["p99_by_part"].values()),default=None))
    if from_design:
        import shutil
        shutil.copyfile(source/"preview.png",dest/"preview.png")
    else:
        preview(data,dest/"preview.png")
    if "wardrobe" in info:
        from shared.proportions import measure as body_measure
        report["wardrobe"] = info["wardrobe"]
        report["proportions"] = body_measure(info,bones,info["wardrobe"].get("proportions"))
    write(dest/"report.json",report)
    print(json.dumps(report,ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="op",required=True)
    make = subs.add_parser("build")
    make.add_argument("--theme",type=Path)
    mode = make.add_mutually_exclusive_group()
    mode.add_argument("--outfit",type=Path)
    mode.add_argument("--base-only",action="store_true")
    make.add_argument("source",type=Path)
    make.add_argument("output",type=Path)
    make.add_argument("--plan",type=Path,help="Replace the design's rig object")
    pose = subs.add_parser("pose")
    pose.add_argument("v1",type=Path)
    pose.add_argument("controls",type=Path)
    pose.add_argument("output",type=Path)
    args = parser.parse_args()
    if args.op=="build":
        build(args.source,args.output,args.plan,args.theme,args.outfit,args.base_only)
    else:
        posed = Runtime(args.v1).pose(**read(args.controls))
        image = args.output.with_suffix(".png")
        if image.exists() or image == args.output:
            raise FileExistsError(image)
        with args.output.open("xb") as f:
            f.write(splat_ply_bytes(posed))
        preview(posed,image)
