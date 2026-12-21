"""Measure the neutral upright body in design units without using clothing bounds."""
import math


def measure(info, bones=None, spec=None):
    spec = spec or {}
    if not isinstance(spec,dict) or set(spec)-{"crown","chin","crotch","ranges"}:
        raise ValueError("Invalid proportions settings")
    anchors = info["wardrobe"]["anchors"]
    parts = info["parts"]
    cx,floor,unit = info["frame"]
    def rows(bone):
        return parts[anchors[bone]]["rows"]
    def joint(bone):
        if bones is not None:
            x,_,z = bones[bone]["head"]
            return [cx+unit*x,floor-unit*z]
        override = info.get("rig",{}).get("bones",{}).get(bone,{}).get("head")
        if override is not None:
            return override[:2]
        y,l,r,_,_ = rows(bone)[0]
        return [(l+r)/2,y]
    head = rows("head")
    trunk = rows("chest")
    crown = float(spec.get("crown",head[0][0]))
    chin = float(spec.get("chin",head[-1][0]))
    crotch = float(spec.get("crotch",trunk[-1][0]))
    if not all(map(math.isfinite,(crown,chin,crotch))) or not crown<chin<floor:
        raise ValueError("Invalid head or floor landmarks")
    height = floor-crown
    marks = dict(crown=crown,chin=chin,crotch=crotch,floor=floor)
    issues = []
    for limb,label in (("upper_arm","shoulder"),("thigh","hip"),("shin","knee"),("foot","ankle")):
        marks[label] = [joint(limb+s) for s in ("_L","_R")]
    def middle(k):
        return sum(p[1] for p in marks[k])/2
    def span(k):
        return abs(marks[k][0][0]-marks[k][1][0])
    values = dict(heads=height/(chin-crown),inseam=(floor-crotch)/height,
                  shoulder_span=span("shoulder")/height,pelvis_span=span("hip")/height)
    for key in ("shoulder","hip","knee","ankle"):
        values[key+"_y"] = (middle(key)-crown)/height
    for i,side in enumerate(("_L","_R")):
        hip,knee,ankle = [marks[k][i][1] for k in ("hip","knee","ankle")]
        if not chin<hip<knee<ankle<floor:
            issues.append("joint_order"+side)
        if not hip<crotch<knee:
            issues.append("check_crotch"+side)
        values["sole_offset"+side] = (floor-rows("foot"+side)[-1][0])/height
        if abs(values["sole_offset"+side])>.01:
            issues.append("sole_offset"+side)
    ranges = spec.get("ranges",{})
    for key,limits in ranges.items():
        if key not in values or not isinstance(limits,list) or len(limits)!=2:
            raise ValueError("Unknown metric or invalid limits: "+key)
        lo,hi = map(float,limits)
        if not math.isfinite(lo+hi) or lo>hi:
            raise ValueError("Invalid limits: "+key)
        if not lo<=values[key]<=hi:
            issues.append(key)
    return dict(source="skeleton" if bones is not None else "design",
                landmarks=marks,estimated=[k for k in ("crown","chin","crotch") if k not in spec],
                height=height,ratios=values,ranges=ranges,review=issues)


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("static",type=Path,help="Directory containing parts.json")
    parser.add_argument("--rig",type=Path,help="v1 directory from the same static build")
    parser.add_argument("--spec",type=Path,help="Landmarks and optional ranges JSON")
    args = parser.parse_args()
    def load(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))
    info = load(args.static/"parts.json")
    if "wardrobe" not in info:
        parser.error("Requires a wardrobe build")
    bones = None
    if args.rig:
        import hashlib
        if hashlib.sha256((args.static/"static.ply").read_bytes()).hexdigest()!=load(args.rig/"meta.json")["master_sha256"]:
            parser.error("Static and rig builds do not match")
        bones = load(args.rig/"rig_skeleton.json")["bones"]
    options = load(args.spec) if args.spec else info["wardrobe"].get("proportions",{})
    print(json.dumps(measure(info,bones,options),indent=2,allow_nan=False))
