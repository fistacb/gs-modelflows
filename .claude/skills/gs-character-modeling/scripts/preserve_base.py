"""Partition an approved static character without re-sampling its visible surfaces."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from tailor import load, splat_ply_bytes, xyz


def digest(data):
    return hashlib.sha256(data).hexdigest()


def assemble(master, donor, spec, destination, dressed=False):
    original, source = load(master)
    target, supplement = load(donor)
    if original["frame"] != target["frame"]:
        raise ValueError("Register both designs in one frame first")
    w = target["wardrobe"]
    removed = set(spec["detach"])
    if removed-source.keys():
        raise ValueError("Unknown original parts: "+str(removed-source.keys()))
    retained = [k for k in source if k not in removed]
    fill = list(spec["supplement"])
    if not set(fill)<=set(w["base"]):
        raise ValueError("Supplement must be donor anatomy")
    clothes = list(spec.get("wear",[])) if dressed else []
    if not set(clothes)<=set(w["garments"]):
        raise ValueError("Select garments from donor wardrobe")
    uncovered = []
    if any(np.any(supplement[k][:,9]==-20) for k in fill):
        neutral = np.vstack([supplement[k] for k in w["base"]])
        neutral[neutral[:,9]==-20,9] = np.log(49)
        if digest(neutral.tobytes())!=w.get("base_sha256"):
            raise ValueError("Unverified donor visibility mask")
        if set(clothes)!=set(w["garments"]):
            for k in fill:
                hidden = supplement[k][:,9]==-20
                if hidden.any():
                    supplement[k] = supplement[k].copy()
                    supplement[k][hidden,9] = np.log(49)
                    uncovered.append(k)
    base = retained+fill
    names = base+clothes
    if not retained or len(names)!=len(set(names)):
        raise ValueError("Empty original or duplicate part IDs")
    anchors = dict(w["anchors"],**spec.get("anchors",{}))
    meta = copy.deepcopy(target)
    meta.pop("face_fit",None)
    parts, layers, blocks = {}, {}, []
    rig = meta["rig"]
    rig["bindings"] = {}
    rig["expressions"] = copy.deepcopy(original["rig"].get("expressions",{}))
    if any(set(group)-set(retained) for group in rig["expressions"].values()):
        raise ValueError("Keep original expression targets")
    if original.get("face_fit"):
        meta["face_fit"] = original["face_fit"]
        if meta["face_fit"].get("keys") and digest((master/"face_keys.npz").read_bytes())!=meta["face_fit"]["keys_sha256"]:
            raise ValueError("Stale expression keys")
    corrections = spec.get("color_repair",{})
    if set(corrections)-set(retained):
        raise ValueError("Color repair must reference a retained original")
    corrected = {}
    groups = {}
    cursor = 0
    for i,k in enumerate(names):
        parent, raw = (original,source) if k in retained else (target,supplement)
        part = copy.deepcopy(parent["parts"][k])
        for layer,indices in parent["layers"].items():
            if part["index"] in indices:
                layers.setdefault(layer,[]).append(i)
        block = raw[k]
        if k in uncovered:
            part["hash"] = digest(block.tobytes())
        if k in corrections:
            # Restrict transfer to the same ordered surface, never nearest unrelated parts.
            patch = supplement[k]
            if patch.shape != block.shape or not np.allclose(patch[:,:3],block[:,:3],rtol=0,atol=1e-6):
                raise ValueError("Donor point correspondence required: "+k)
            lo,hi,feather = corrections[k]["bounds"]
            lo,hi = np.asarray(lo,float),np.asarray(hi,float)
            if lo.shape!=(3,) or hi.shape!=(3,) or (hi<=lo).any() or feather<=0:
                raise ValueError("Invalid color repair bounds")
            q = xyz(block,meta["frame"])
            mix = np.clip(np.minimum(q-lo,hi-q).min(axis=1)/feather,0,1)
            idx = mix>0
            if not idx.any() or idx.all():
                raise ValueError("Select only the contaminated region")
            block = block.copy()
            t = mix[idx,None]
            block[idx,6:9] += (patch[idx,6:9]-block[idx,6:9])*(t*t*(3-2*t))
            corrected[k] = int(idx.sum())
            part["hash"] = digest(block.tobytes())
        blocks.append(block)
        part.update(index=i,start=cursor,stop=cursor+len(block))
        cursor += len(block)
        parts[k] = part
        bindings = parent["rig"].get("bindings",{})
        if k in bindings:
            rig["bindings"][k] = bindings[k]
    for bone,k in anchors.items():
        if k not in base or parts[k]["bone"]!=bone:
            raise ValueError("Invalid body anchor: "+bone)
    for parent,subset in [(original,set(retained)),(target,set(fill+clothes))]:
        for key,g in (parent["rig"].get("physics") or {}).get("groups",{}).items():
            members = set(g["parts"])
            if not members & subset:
                continue
            if members-subset or key in groups:
                raise ValueError("Incomplete or conflicting physics group: "+key)
            groups[key] = g
    if rig.get("physics") is not False and (groups or rig.get("physics")):
        motion = rig.setdefault("physics",{})
        motion["groups"] = groups
        if "colliders" in motion:
            motion["colliders"] = [k for k in motion["colliders"] if k in names]
    data = np.vstack(blocks)
    n = parts[base[-1]]["stop"]
    neutral = data[:n].copy()
    neutral[:,9] = np.log(49)
    meta.update(parts=parts,layers=layers)
    meta["wardrobe"].update(base=base,base_points=n,base_sha256=digest(neutral.tobytes()),
                           anchors=anchors,garments=clothes,selected=w.get("selected") if dressed else None)
    destination.mkdir(parents=True,exist_ok=False)
    def save(file, value):
        (destination/file).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
    save("parts.json",meta)
    (destination/"static.ply").write_bytes(splat_ply_bytes(data))
    if meta.get("face_fit",{}).get("keys"):
        shutil.copyfile(master/"face_keys.npz",destination/"face_keys.npz")
    _, check = load(destination)
    for k in names:
        expected = source[k] if k in retained else supplement[k]
        if k in corrected:
            if not np.array_equal(check[k][:,:6],expected[:,:6]) or not np.array_equal(check[k][:,9:],expected[:,9:]):
                raise ValueError("Geometry changed in repaired part: "+k)
            expected = blocks[parts[k]["index"]]
        if check[k].tobytes()!=expected.tobytes():
            raise ValueError("Changed Gaussian attributes: "+k)
    save("partition.json",dict(retained=retained,detached=sorted(removed),supplement=fill,
         wear=clothes,uncovered=uncovered,original_hashes={k:original["parts"][k]["hash"] for k in retained},
         skeleton="donor",color_repair=corrected,verify="identical except listed RGB patches; inspect seams and motion separately"))
    print(destination,len(retained),"original parts",len(fill),"supplements",len(clothes),"garments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["master","donor","spec","output"]:
        parser.add_argument(key,type=Path)
    parser.add_argument("--dressed",action="store_true")
    args = parser.parse_args()
    assemble(args.master,args.donor,json.loads(args.spec.read_text(encoding="utf-8-sig")),
             args.output,args.dressed)
